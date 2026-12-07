"""贵阳捉鸡麻将 AI 零外部依赖高性能 Web 服务端.

提供四大核心模式的完整 JSON API 与静态资源托管:
  1. 实战对战 (1v3 真人对战 AI + 实时 AI 参谋透视 + 观战 AI 互搏)
  2. 牌局参谋 (手动录入真实牌局/残局 -> Lv4 终极五层融合解析 + 蒙特卡洛前瞻)
  3. 复盘分析 (逐回合对比真人出牌与 AI 最优解, 自动标注恶手/疑手与精准度评分)
  4. AI 天梯评测室 (实时多核复式发牌评测 + 神经网络训练指标展示)
"""

from __future__ import annotations

import json
import mimetypes
import os
import traceback
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from .ai.base import BaseAI
from .ai.ev_engine import GuiyangExpertEVAI
from .ai.master_ai import GuiyangMasterAI, get_cached_neural_net
from .benchmark import build_ai_by_key, run_duplicate_benchmark
from .engine import (
    ACT_BAOTING,
    ACT_DIANDOU,
    ACT_DISCARD,
    ACT_MENDOU,
    ACT_PAPODOU,
    ACT_PASS,
    ACT_PONG,
    ACT_RON,
    ACT_ZIMO,
    Action,
    GuiyangGame,
    Observation,
)
from .rules import GuiyangRules
from .scoring import MELD_DIANDOU, MELD_MENDOU, MELD_PAPODOU, MELD_PONG, Meld, can_ron_with_hand
from .shanten import is_hu, is_tenpai, shanten, waiting_tiles
from .tiles import (
    COPIES_PER_TILE,
    NUM_TILE_TYPES,
    TILE_WUGU,
    TILE_YAOJI,
    counts_from_tiles,
    parse_tiles,
    tile_to_cn,
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

# 防止 Windows 多核 CPU 下 PyTorch 单样本前向 OpenMP 线程同步抖动
try:
    import torch as _torch
    _torch.set_num_threads(1)
except Exception:
    pass

ACTION_CN = {
    ACT_DISCARD: "打出",
    ACT_ZIMO: "自摸胡",
    ACT_RON: "点炮胡",
    ACT_PONG: "碰",
    ACT_DIANDOU: "点豆(明杠)",
    ACT_MENDOU: "闷豆(暗杠)",
    ACT_PAPODOU: "爬坡豆(补杠)",
    ACT_BAOTING: "报听打出",
    ACT_PASS: "过",
}


@dataclass
class ReplayDecision:
    turn_number: int
    wall_remaining: int
    phase: str
    obs_snapshot: Observation
    human_action: Action
    board_snapshot: Dict[str, Any]


@dataclass
class GameSession:
    session_id: str
    game: GuiyangGame
    opp_ai_key: str
    opp_ais: List[BaseAI]
    human_seat: int = 0  # -1 表示 4 AI 观战模式
    reveal_ai: bool = False  # 透视AI明牌与弃牌审计开关
    advisor_ai: GuiyangMasterAI = field(
        default_factory=lambda: GuiyangMasterAI(
            rollout_budget=36,
            top_k=4,
            use_neural=True,
            use_rl_net=True,
            use_neural_opp=True,
            load_tuned=True,
            max_plies=24,
            parallel_workers=4,
            rl_weight=0.95,
        )
    )
    event_log: List[Dict[str, Any]] = field(default_factory=list)
    human_decisions: List[ReplayDecision] = field(default_factory=list)
    ai_last_audit: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    ai_audit_history: List[Dict[str, Any]] = field(default_factory=list)
    scores_cumulative: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    duplicate_records: List[Dict[str, Any]] = field(default_factory=list)
    round_count: int = 1


SESSIONS: Dict[str, GameSession] = {}


_SUIT_VOICE_CODE = ("p", "s", "m")
_PATTERN_VOICE_MAP = (
    ("清龙背", "pat_qinglongbei"),
    ("清七对", "pat_qingqidui"),
    ("清大对", "pat_qingdadui"),
    ("清单吊", "pat_qingdandiao"),
    ("清金钩", "pat_qingdandiao"),
    ("龙七对", "pat_longqidui"),
    ("单吊", "pat_dandiao"),
    ("金钩钓", "pat_dandiao"),
    ("七对", "pat_qidui"),
    ("清一色", "pat_qingyise"),
    ("大对子", "pat_daduizi"),
)


def _tile_voice_key(tile: int, wugu_enabled: bool = False) -> str:
    if not (0 <= tile < NUM_TILE_TYPES):
        return ""
    if wugu_enabled and tile == TILE_WUGU:
        return "tile_8p_wugu"
    return f"tile_{(tile % 9) + 1}{_SUIT_VOICE_CODE[tile // 9]}"


def _win_voice_tags(player: int, action: Action, game: GuiyangGame) -> List[str]:
    tags: List[str] = []
    settle = game.settlement
    hu_labels = [tr.label for tr in settle.transfers if tr.category == "hu" and tr.to_player == player] if settle else []
    joined = " ".join(hu_labels)

    if action.kind == ACT_ZIMO:
        tags.append("act_gangkai" if "杠上开花" in joined else "act_zimo")
    else:
        if "抢杠" in joined:
            tags.append("act_qianggang")
        elif "热炮" in joined:
            tags.append("act_repao")
        else:
            tags.append("act_hu")

    for pat_cn, vkey in _PATTERN_VOICE_MAP:
        if pat_cn in joined:
            tags.append(vkey)
            break
    return tags


def _format_event(player: int, action: Action, game: GuiyangGame) -> Dict[str, Any]:
    seat_names = ["南家(你)", "东家(AI)", "北家(AI)", "西家(AI)"]
    tile_str = tile_to_cn(action.tile) if 0 <= action.tile < NUM_TILE_TYPES else ""
    verb = ACTION_CN.get(action.kind, action.kind)
    text = f"{seat_names[player]} {verb}{(' ' + tile_str) if tile_str and action.kind != ACT_PASS else ''}"
    highlight = action.kind in (ACT_ZIMO, ACT_RON, ACT_BAOTING, ACT_MENDOU, ACT_PAPODOU, ACT_DIANDOU, ACT_PONG)
    voice_tags: List[str] = []

    # 检测冲锋鸡 / 横鸡 / 自动报叫 / 同轮跟打事件提示并生成精准语音标签
    if action.kind in (ACT_DISCARD, ACT_BAOTING):
        special_ji_voice = ""
        if game.rules.dushan_mode:
            if game.ji_events and game.ji_events[-1][0] == player and game.ji_events[-1][3] == action.tile:
                jtag = game.ji_events[-1][2]
                if jtag in ("冲锋鸡", "横鸡"):
                    text += f" 【{jtag}!】"
                    highlight = True
                    if jtag == "冲锋鸡":
                        special_ji_voice = "ji_chongfeng_wugu" if action.tile == TILE_WUGU else "ji_chongfeng"
                    else:
                        special_ji_voice = "ji_hengji"
            voice_tags.append(special_ji_voice or _tile_voice_key(action.tile, game.rules.enable_wugu_chicken))
            if game.baoting[player] and game.total_discards <= 4 and game.first_discard_tiles[player] == action.tile:
                text += " 【自动报叫+10!】"
                highlight = True
                voice_tags.append("act_baojiao")
            if game.follow_dealer and game.total_discards == 4:
                text += " 【第一巡同轮跟打!】"
                highlight = True
                voice_tags.append("ji_follow_dealer")
        else:
            if action.tile == TILE_YAOJI and game.last_discard_was_first_yaoji:
                text += " 【冲锋幺鸡!】"
                highlight = True
                special_ji_voice = "ji_chongfeng"
            elif game.rules.enable_wugu_chicken and action.tile == TILE_WUGU and game.last_discard_was_first_wugu:
                text += " 【冲锋乌骨鸡!】"
                highlight = True
                special_ji_voice = "ji_chongfeng_wugu"
            voice_tags.append(special_ji_voice or _tile_voice_key(action.tile, game.rules.enable_wugu_chicken))
            if action.kind == ACT_BAOTING:
                voice_tags.append("act_baoting")
    elif action.kind == ACT_PONG:
        voice_tags.append("act_pong")
        if game.rules.dushan_mode:
            if game.claimed_ji and game.claimed_ji[-1][1] == player and game.claimed_ji[-1][4] == action.tile:
                if game.claimed_ji[-1][2] in ("冲锋鸡", "横鸡"):
                    text += " 【责任鸡!】"
                    voice_tags.append("ji_zeren")
        else:
            if (
                (action.tile == TILE_YAOJI and game.zeren_yaoji_pair and game.zeren_yaoji_pair[1] == player)
                or (action.tile == TILE_WUGU and game.zeren_wugu_pair and game.zeren_wugu_pair[1] == player)
            ):
                text += " 【责任鸡!】"
                voice_tags.append("ji_zeren")
    elif action.kind == ACT_DIANDOU:
        voice_tags.append("act_minggang")
        if game.rules.dushan_mode:
            if game.claimed_ji and game.claimed_ji[-1][1] == player and game.claimed_ji[-1][4] == action.tile:
                if game.claimed_ji[-1][2] in ("冲锋鸡", "横鸡"):
                    text += " 【责任鸡!】"
                    voice_tags.append("ji_zeren")
    elif action.kind == ACT_MENDOU:
        voice_tags.append("act_angang")
    elif action.kind == ACT_PAPODOU:
        voice_tags.append("act_bugang")
    elif action.kind in (ACT_ZIMO, ACT_RON):
        voice_tags.extend(_win_voice_tags(player, action, game))

    return {
        "player": player,
        "kind": action.kind,
        "tile": action.tile,
        "tile_cn": tile_str,
        "text": text,
        "highlight": highlight,
        "voice_tags": [vt for vt in voice_tags if vt],
    }


def _ai_decide_and_record(session: GameSession, player: int, obs: Observation) -> Action:
    """执行 AI 决策并零额外开销地记录该 AI 弃牌/碰杠思考快照 (供透视审计模式查看)."""
    ai = session.opp_ais[player]
    if len(obs.legal_actions) == 1:
        return obs.legal_actions[0]

    evals = ai.analyze(obs)
    chosen = evals[0]
    # 记录非平凡出牌/碰杠胡报听决策 (过牌如果候选里只有 pass+1个非强制动作也一并记录便于审计!)
    audit_entry = {
        "id": len(session.ai_audit_history) + 1,
        "player": player,
        "ai_name": ai.name,
        "turn_number": obs.turn_number,
        "wall_remaining": obs.wall_remaining,
        "phase": obs.phase,
        "hand_before": list(obs.hand),
        "melds_before": [m.to_dict() for m in obs.melds[player]],
        "last_discard_tile": obs.last_discard_tile,
        "chosen": chosen.to_dict(),
        "top4": [e.to_dict() for e in evals[:4]],
    }
    session.ai_last_audit[player] = audit_entry
    session.ai_audit_history.append(audit_entry)
    if len(session.ai_audit_history) > 40:
        session.ai_audit_history = session.ai_audit_history[-40:]
    return chosen.action


def _finalize_score_if_needed(session: GameSession) -> None:
    game = session.game
    if game.is_finished and game.settlement is not None:
        if not getattr(session, "_score_applied", False):
            for i in range(4):
                session.scores_cumulative[i] += game.settlement.deltas[i]
            setattr(session, "_score_applied", True)


def _next_ai_player(session: GameSession) -> Optional[int]:
    """返回下一个即将行动的 AI 玩家座位号 (None 表示已结束或正在等待真人玩家)."""
    game = session.game
    if game.is_finished:
        return None
    active = game.active_players()
    if not active:
        return None
    if game.phase == "self_turn":
        p = game.current_player
        return None if p == session.human_seat else p
    # claim_discard / claim_qianggang: 按顺时针找第一个尚未响应的 AI
    base = game.last_discard_player if game.last_discard_player >= 0 else game.current_player
    for offset in range(1, 4):
        cand = (base + offset) % 4
        if cand in active and cand != session.human_seat:
            return cand
    return None


def _step_one_ai(session: GameSession) -> List[Dict[str, Any]]:
    """严格推进单个 AI 玩家的一步决策 (用于前端逐家顺序出牌动画与思考提示)."""
    game = session.game
    if game.is_finished:
        return []
    active = game.active_players()
    if not active:
        return []

    new_events: List[Dict[str, Any]] = []

    if game.phase == "self_turn":
        p = game.current_player
        if p == session.human_seat:
            return []
        obs = game.get_observation(p)
        act = _ai_decide_and_record(session, p, obs)
        game.step(p, act)
        if act.kind != ACT_PASS:
            ev = _format_event(p, act, game)
            session.event_log.append(ev)
            new_events.append(ev)
        _finalize_score_if_needed(session)
        return new_events

    # claim_discard / claim_qianggang: 依次处理所有待响应的 AI 玩家
    base = game.last_discard_player if game.last_discard_player >= 0 else game.current_player
    for offset in range(1, 4):
        p = (base + offset) % 4
        if p in game.active_players() and p != session.human_seat:
            obs = game.get_observation(p)
            act = _ai_decide_and_record(session, p, obs)
            game.step(p, act)
            if act.kind != ACT_PASS:
                ev = _format_event(p, act, game)
                session.event_log.append(ev)
                new_events.append(ev)
            if game.is_finished:
                break

    _finalize_score_if_needed(session)
    return new_events


def _advance_ai_turns(session: GameSession, max_steps: int = 200) -> List[Dict[str, Any]]:
    """推进所有 AI 玩家回合, 直到轮到真人玩家或对局结束."""
    game = session.game
    new_events: List[Dict[str, Any]] = []
    steps = 0
    while not game.is_finished and steps < max_steps:
        steps += 1
        if _next_ai_player(session) is None:
            break
        evs = _step_one_ai(session)
        new_events.extend(evs)
        if session.human_seat in game.active_players() and _next_ai_player(session) is None:
            break

    _finalize_score_if_needed(session)
    return new_events


def _build_rules_from_payload(payload: Dict[str, Any]) -> GuiyangRules:
    preset = str(payload.get("preset", "standard")).lower()
    if preset == "wugu_high":
        base = GuiyangRules.preset_wugu_high()
    elif preset == "classic":
        base = GuiyangRules.preset_classic_minimal()
    elif preset == "legacy":
        base = GuiyangRules.preset_guiyang_legacy()
    else:
        base = GuiyangRules.preset_standard()

    overrides = payload.get("rules")
    if isinstance(overrides, dict):
        merged = base.to_dict()
        for k, v in overrides.items():
            if k in merged:
                merged[k] = v
        return GuiyangRules.from_dict(merged)
    return base


def _build_session_response(
    session: GameSession,
    new_events: List[Dict[str, Any]],
    include_advisor: bool = False,
    force_pimc: bool = False,
) -> Dict[str, Any]:
    game = session.game
    viewer = max(0, session.human_seat)
    reveal_all = (session.human_seat < 0) or session.reveal_ai
    state = game.to_public_state(viewer=viewer, reveal_all=reveal_all)

    advisor_data = None
    if include_advisor and not game.is_finished and viewer in game.active_players():
        obs = game.get_observation(viewer)
        if obs.legal_actions:
            analysis = session.advisor_ai.full_analysis(obs, force_pimc=force_pimc)
            advisor_data = analysis.to_dict()

    expose_audit = reveal_all or game.is_finished
    return {
        "session_id": session.session_id,
        "opp_ai": session.opp_ai_key,
        "opp_ai_name": session.opp_ais[1].name,
        "reveal_ai": session.reveal_ai,
        "next_ai_player": _next_ai_player(session),
        "round_count": session.round_count,
        "scores_cumulative": session.scores_cumulative,
        "state": state,
        "new_events": new_events,
        "recent_events": session.event_log[-18:],
        "advisor": advisor_data,
        "ai_last_audit": {str(k): v for k, v in session.ai_last_audit.items()} if expose_audit else None,
        "ai_audit_history": session.ai_audit_history[-20:] if expose_audit else None,
    }


def _solve_manual_position(payload: Dict[str, Any]) -> Dict[str, Any]:
    """模式 2: 手动牌局参谋求解器 — 解析用户录入的任意牌面并运行 Lv4 宗师级分析."""
    rules = _build_rules_from_payload(payload)

    # 解析我方手牌 (支持 27 维计数数组 或 简写串如 '123m456p789s1s55p')
    hand_raw = payload.get("hand")
    if isinstance(hand_raw, str):
        tiles = parse_tiles(hand_raw)
        hand = counts_from_tiles(tiles)
    elif isinstance(hand_raw, list) and len(hand_raw) == 27:
        hand = [int(x) for x in hand_raw]
    elif isinstance(hand_raw, list):
        hand = counts_from_tiles([int(x) for x in hand_raw])
    else:
        raise ValueError("请提供有效手牌 (如 '123m456p789s1s55p' 或牌索引数组)")

    # 解析我方副露
    melds_all: List[List[Meld]] = [[], [], [], []]
    for m in payload.get("my_melds", []):
        mtype = str(m.get("type", MELD_PONG))
        tile = int(m["tile"]) if isinstance(m["tile"], int) else parse_tiles(str(m["tile"]))[0]
        melds_all[0].append(Meld(mtype, tile, from_player=int(m.get("from_player", 1))))

    # 解析对手状态 (melds / bean / baoting / discards)
    discards_all: List[List[int]] = [[], [], [], []]
    baoting = [bool(payload.get("my_baoting", False)), False, False, False]

    my_disc_raw = payload.get("my_discards", "")
    if isinstance(my_disc_raw, str) and my_disc_raw.strip():
        discards_all[0] = parse_tiles(my_disc_raw)
    elif isinstance(my_disc_raw, list):
        discards_all[0] = [int(x) for x in my_disc_raw]

    opp_inputs = payload.get("opponents", [])
    for idx_i, odata in enumerate(opp_inputs[:3]):
        p = idx_i + 1
        baoting[p] = bool(odata.get("baoting", False))
        for m in odata.get("melds", []):
            mtype = str(m.get("type", MELD_PONG))
            tile = int(m["tile"]) if isinstance(m["tile"], int) else parse_tiles(str(m["tile"]))[0]
            melds_all[p].append(Meld(mtype, tile, from_player=0))
        # 若用户快捷填了 bean_count / meld_count 而没填具体副露, 自动补虚拟占位副露
        if not melds_all[p]:
            n_beans = int(odata.get("beans", 0))
            n_pongs = int(odata.get("pongs", 0))
            # 寻找尚有4张可用的占位牌 (仅影响豆数/副露数判断)
            used_tmp = [hand[t] for t in range(27)]
            for d in discards_all[0]:
                used_tmp[d] += 1
            for _ in range(n_beans):
                # 选一个没冲突的占位牌
                for cand_t in range(26, -1, -1):
                    if used_tmp[cand_t] == 0:
                        melds_all[p].append(Meld(MELD_MENDOU, cand_t))
                        used_tmp[cand_t] = 4
                        break
            for _ in range(n_pongs):
                for cand_t in range(26, -1, -1):
                    if used_tmp[cand_t] <= 1:
                        melds_all[p].append(Meld(MELD_PONG, cand_t, from_player=0))
                        used_tmp[cand_t] += 3
                        break

        od_raw = odata.get("discards", "")
        if isinstance(od_raw, str) and od_raw.strip():
            discards_all[p] = parse_tiles(od_raw)
        elif isinstance(od_raw, list):
            discards_all[p] = [int(x) for x in od_raw]

    # 额外可见死牌 (简化录入模式)
    extra_seen_raw = payload.get("seen_tiles", "")
    extra_seen = parse_tiles(extra_seen_raw) if isinstance(extra_seen_raw, str) and extra_seen_raw.strip() else []
    for idx_e, et in enumerate(extra_seen):
        discards_all[1 + (idx_e % 3)].append(et)

    # 校验手牌张数与阶段
    n_melds_me = len(melds_all[0])
    hand_sum = sum(hand)
    incoming_raw = payload.get("incoming_tile", "")
    incoming_tile = -1
    if isinstance(incoming_raw, int) and 0 <= incoming_raw < 27:
        incoming_tile = incoming_raw
    elif isinstance(incoming_raw, str) and incoming_raw.strip():
        incoming_tile = parse_tiles(incoming_raw)[0]

    expected_14 = 14 - 3 * n_melds_me
    expected_13 = 13 - 3 * n_melds_me

    if incoming_tile >= 0:
        if hand_sum != expected_13:
            raise ValueError(f"响应他家出牌时, 你的闭合手牌应为 {expected_13} 张 (当前 {hand_sum} 张)")
        phase = "claim_discard"
    else:
        if hand_sum != expected_14:
            raise ValueError(f"轮到你出牌时, 你的闭合手牌应为 {expected_14} 张 (当前 {hand_sum} 张; 若要分析碰/胡他家牌请填写「他家打出牌」)")
        phase = "self_turn"

    # 计算剩余不可见牌池
    unseen = [COPIES_PER_TILE] * NUM_TILE_TYPES
    for t, c in enumerate(hand):
        unseen[t] -= c
    for p in range(4):
        for m in melds_all[p]:
            unseen[m.tile] -= m.tile_count
        for d in discards_all[p]:
            unseen[d] -= 1
    if incoming_tile >= 0:
        unseen[incoming_tile] -= 1
    if any(x < 0 for x in unseen):
        bad = [tile_to_cn(t) for t, x in enumerate(unseen) if x < 0]
        raise ValueError(f"牌张数量超过4张上限, 请检查: {', '.join(bad)}")

    wall_rem = int(payload.get("wall_remaining", 36))
    wall_rem = max(0, min(55, wall_rem))
    chongfeng_yaoji = int(payload.get("chongfeng_yaoji_owner", -1))
    chongfeng_wugu = int(payload.get("chongfeng_wugu_owner", -1))

    open_used = [0] * NUM_TILE_TYPES
    for m in melds_all[0]:
        open_used[m.tile] += m.tile_count

    # 构造合法动作列表
    legal_actions: List[Action] = []
    if phase == "self_turn":
        if is_hu(hand, n_melds_me):
            legal_actions.append(Action(ACT_ZIMO, next(t for t in range(27) if hand[t] > 0)))
        if wall_rem > 0:
            for t in range(27):
                if hand[t] == 4:
                    legal_actions.append(Action(ACT_MENDOU, t))
            for m in melds_all[0]:
                if m.meld_type == MELD_PONG and hand[m.tile] >= 1:
                    legal_actions.append(Action(ACT_PAPODOU, m.tile))
        can_bt = (
            (not rules.baojiao_auto)
            and bool(payload.get("can_baoting", False))
            and rules.enable_baoting
            and not baoting[0]
        )
        for t in range(27):
            if hand[t] > 0:
                legal_actions.append(Action(ACT_DISCARD, t))
                if can_bt:
                    hand[t] -= 1
                    if is_tenpai(hand, n_melds_me, open_used):
                        legal_actions.append(Action(ACT_BAOTING, t))
                    hand[t] += 1
    else:
        t = incoming_tile
        pat = can_ron_with_hand(
            hand, t, melds_all[0], rules,
            is_baoting=baoting[0],
            discarder_baoting=baoting[1],
            is_repao=bool(payload.get("is_after_kong", False)),
        )
        if pat is not None:
            legal_actions.append(Action(ACT_RON, t))
        if not baoting[0]:
            if hand[t] >= 3 and wall_rem > 0:
                legal_actions.append(Action(ACT_DIANDOU, t))
            if hand[t] >= 2:
                legal_actions.append(Action(ACT_PONG, t))
        legal_actions.append(Action(ACT_PASS, t))

    # 构造出牌流水
    disc_hist: List[Tuple[int, int, bool]] = []
    max_len = max((len(ds) for ds in discards_all), default=0)
    for k in range(max_len):
        for p in range(4):
            if k < len(discards_all[p]):
                disc_hist.append((p, discards_all[p][k], False))

    ji_set = {TILE_YAOJI}
    if rules.enable_wugu_chicken:
        ji_set.add(TILE_WUGU)
    for jt in rules.extra_ji:
        if 0 <= jt < NUM_TILE_TYPES:
            ji_set.add(jt)
    init_ji_events = []
    if 0 <= chongfeng_yaoji < 4:
        init_ji_events.append((chongfeng_yaoji, rules.ji_chongfeng, "冲锋鸡", TILE_YAOJI))
    if rules.enable_wugu_chicken and 0 <= chongfeng_wugu < 4:
        init_ji_events.append((chongfeng_wugu, rules.ji_chongfeng, "冲锋鸡", TILE_WUGU))
    first_done = [len(discards_all[p]) > 0 for p in range(4)]

    obs = Observation(
        player=0,
        dealer=0,
        rules=rules,
        phase=phase,
        hand=hand,
        melds=melds_all,
        discards=discards_all,
        discard_history=disc_hist,
        wall_remaining=wall_rem,
        turn_number=len(disc_hist),
        baoting=baoting,
        current_player=0 if phase == "self_turn" else 1,
        last_discard_player=-1 if phase == "self_turn" else 1,
        last_discard_tile=incoming_tile,
        is_after_kong=bool(payload.get("is_after_kong", False)),
        is_qianggang_claim=False,
        chongfeng_yaoji_owner=chongfeng_yaoji,
        zeren_yaoji_pair=None,
        chongfeng_wugu_owner=chongfeng_wugu,
        zeren_wugu_pair=None,
        legal_actions=legal_actions,
        unseen_counts=unseen,
        passed_tiles=[[], [], [], []],
        first_discard_done=first_done,
        ji_tiles=tuple(sorted(ji_set)),
        ji_events=init_ji_events,
        first_discard_tiles=[discards_all[p][0] if discards_all[p] else None for p in range(4)],
        total_discards=len(disc_hist),
    )

    worlds = int(payload.get("rollout_worlds", 32))
    solver = GuiyangMasterAI(
        rollout_budget=max(0, min(64, worlds)),
        top_k=5,
        use_neural=True,
        use_rl_net=True,
        use_neural_opp=True,
        load_tuned=True,
        max_plies=24,
        rl_weight=0.95,
    )
    analysis = solver.full_analysis(obs, force_pimc=(worlds > 0))
    cur_s = shanten(hand, n_melds_me)
    waits = waiting_tiles(hand, n_melds_me, open_used) if phase == "claim_discard" else []

    return {
        "shanten": cur_s,
        "waits": waits,
        "waits_cn": [tile_to_cn(w) for w in waits],
        "analysis": analysis.to_dict(),
    }


def _analyze_replay(session: GameSession) -> Dict[str, Any]:
    """模式 3: 对整局真人决策进行逐回合 AI 复盘与恶手标注."""
    reviewer = GuiyangMasterAI(rollout_budget=16, top_k=3, use_neural=True, use_rl_net=True, rl_weight=0.95)
    steps_report: List[Dict[str, Any]] = []
    total_ev_loss = 0.0
    optimal_cnt = 0
    inacc_cnt = 0
    blunder_cnt = 0

    for idx, dec in enumerate(session.human_decisions):
        obs = dec.obs_snapshot
        if len(obs.legal_actions) <= 1:
            continue
        analysis = reviewer.full_analysis(obs, force_pimc=False)
        evals = analysis.evals
        best = evals[0]
        human_ev_obj = next((e for e in evals if e.action == dec.human_action), None)
        human_ev = human_ev_obj.total_ev if human_ev_obj is not None else best.total_ev
        ev_loss = max(0.0, best.total_ev - human_ev)
        total_ev_loss += ev_loss

        if dec.human_action == best.action or ev_loss < 0.25:
            grade = "神手"
            optimal_cnt += 1
        elif ev_loss < 0.9:
            grade = "良好"
        elif ev_loss < 2.2:
            grade = "疑手"
            inacc_cnt += 1
        else:
            grade = "恶手"
            blunder_cnt += 1

        steps_report.append(
            {
                "index": idx + 1,
                "turn_number": dec.turn_number,
                "wall_remaining": dec.wall_remaining,
                "phase": dec.phase,
                "human_action": dec.human_action.to_dict(),
                "human_ev": round(human_ev, 2),
                "human_reason": human_ev_obj.reason if human_ev_obj else "",
                "best_action": best.action.to_dict(),
                "best_ev": round(best.total_ev, 2),
                "best_reason": best.reason,
                "ev_loss": round(ev_loss, 2),
                "grade": grade,
                "top3": [e.to_dict() for e in evals[:3]],
                "board": dec.board_snapshot,
            }
        )

    n_dec = max(1, len(steps_report))
    avg_loss = total_ev_loss / n_dec
    accuracy = max(0.0, min(100.0, 100.0 - avg_loss * 26.0))
    return {
        "session_id": session.session_id,
        "total_decisions": len(steps_report),
        "optimal_count": optimal_cnt,
        "inaccuracy_count": inacc_cnt,
        "blunder_count": blunder_cnt,
        "avg_ev_loss": round(avg_loss, 3),
        "accuracy_score": round(accuracy, 1),
        "steps": steps_report,
        "settlement": session.game.settlement.to_dict() if session.game.settlement else None,
    }


class GuiyangHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        # 仅记录错误, 保持控制台整洁
        pass

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/info":
            from .ai.ev_engine import DEFAULT_EV_PARAMS_PATH
            from .ai.opponent_read_net import get_cached_opp_read_net
            from .ai.rl_net import get_cached_rl_net
            net_bundle = get_cached_neural_net()
            net_meta = net_bundle[1] if net_bundle is not None else None
            opp_bundle = get_cached_opp_read_net()
            opp_meta = opp_bundle[1] if opp_bundle is not None else None
            rl_bundle = get_cached_rl_net()
            rl_meta = rl_bundle[1] if rl_bundle is not None else None
            rl_params = (
                int(sum(p.numel() for p in rl_bundle[0].parameters()))
                if rl_bundle is not None
                else 0
            )
            self._send_json(
                {
                    "rl_loaded": rl_bundle is not None,
                    "rl_meta": rl_meta,
                    "rl_params": rl_params,
                    "neural_loaded": net_bundle is not None,
                    "neural_meta": net_meta,
                    "opp_net_loaded": opp_bundle is not None,
                    "opp_net_meta": opp_meta,
                    "tuned_params_loaded": DEFAULT_EV_PARAMS_PATH.exists(),
                    "cpu_count": os.cpu_count() or 4,
                    "ai_tiers": [
                        {"key": "lv6", "name": "Lv6 贵阳棋神(18.95M Dual-V7双脑纯RL·终极)", "desc": "跨架构 18.95M 双脑强化学习 Transformer (8.05M 空间强攻骨干 + 10.90M 64步时序交叉注意力 Rao-Blackwell GRPO 读牌骨干, 内置83.6%暗牌读牌, 0搜索~49.5ms)"},
                        {"key": "lv7", "name": "Lv7 贵阳棋神(18.95M纯神经前瞻)", "desc": "18.95M 双脑 Transformer 主脑 + 内置83.6%读牌粒子滤波 + 神经叶估值 CRN PIMC 前瞻"},
                        {"key": "lv6_hybrid", "name": "Lv6-Hybrid 贵阳棋神(RL+EV+前瞻)", "desc": "18.95M RL Transformer + 精确EV-V3 + 读牌网 + PIMC前瞻三柱融合"},
                        {"key": "lv5", "name": "Lv5 贵阳棋圣(经典混合)", "desc": "双神经网络(读牌+策略V3) + SPSA进化参数 + 64世界多核截断PIMC"},
                        {"key": "lv4", "name": "Lv4 贵阳神算(混合)", "desc": "五层融合: 神经读牌 + 专家EV + 策略网 + 24世界PIMC"},
                        {"key": "lv3_v2", "name": "Lv3.5 贵阳EV-V2", "desc": "SPSA进化参数 + 神经读牌 + 快胡烧鸡/碰牌提速 (极速响应)"},
                        {"key": "lv3", "name": "Lv3 贵阳专家EV(经典)", "desc": "纯解析2步DP + 贝叶斯读牌 (历史基准)"},
                        {"key": "rush", "name": "异构·速攻碰杠流", "desc": "狂碰狂杠抢冲锋鸡, 极限节奏施压"},
                        {"key": "sniper", "name": "异构·大牌狙击流", "desc": "专憋清一色/龙七对/大对子高番大炮"},
                        {"key": "iron", "name": "异构·铁血防守流", "desc": "2.25倍严防兜牌, 专打稳健查叫"},
                        {"key": "lv2", "name": "Lv2 通用麻将AI", "desc": "常规麻将AI, 不懂贵阳鸡豆博弈"},
                        {"key": "lv1", "name": "Lv1 贪心向听", "desc": "仅看最小向听与进张, 适合新手热身"},
                    ],
                    "presets": {
                        "standard": GuiyangRules.preset_standard().to_dict(),
                        "wugu_high": GuiyangRules.preset_wugu_high().to_dict(),
                        "classic": GuiyangRules.preset_classic_minimal().to_dict(),
                        "legacy": GuiyangRules.preset_guiyang_legacy().to_dict(),
                    },
                }
            )
            return

        if path == "/api/game/replay":
            qs = parse_qs(parsed.query)
            sid = qs.get("session_id", [""])[0]
            session = SESSIONS.get(sid)
            if session is None:
                self._send_json({"error": "会话不存在"}, status=404)
                return
            self._send_json(_analyze_replay(session))
            return

        # 静态文件服务 (web/)
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        file_path = (WEB_DIR / rel).resolve()
        if not str(file_path).startswith(str(WEB_DIR.resolve())) or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        ctype, _ = mimetypes.guess_type(str(file_path))
        if file_path.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif file_path.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif file_path.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif file_path.suffix.lower() == ".png":
            ctype = "image/png"
        elif file_path.suffix.lower() == ".mp3":
            ctype = "audio/mpeg"
        elif file_path.suffix.lower() == ".json":
            ctype = "application/json; charset=utf-8"

        content = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        cache_hdr = "public, max-age=86400" if file_path.suffix.lower() in (".png", ".mp3") else "no-cache"
        self.send_header("Cache-Control", cache_hdr)
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            payload = self._read_json()

            if path == "/api/game/new":
                rules = _build_rules_from_payload(payload)
                opp_key = str(payload.get("opp_ai", "lv6"))
                prev_sid = payload.get("session_id")
                prev_sess = SESSIONS.get(prev_sid) if prev_sid else None
                spectator = bool(payload.get("spectator", False))
                seed = payload.get("seed")
                if seed is not None and seed != "":
                    seed = int(seed)
                else:
                    seed = None

                dealer = int(payload.get("dealer", (prev_sess.round_count % 4) if prev_sess else 0))
                game = GuiyangGame(rules=rules, dealer=dealer, seed=seed)
                ais = [build_ai_by_key(opp_key) for _ in range(4)]

                sid = prev_sid if prev_sess else uuid.uuid4().hex[:12]
                reveal_ai = bool(payload.get("reveal_ai", prev_sess.reveal_ai if prev_sess else False))
                sess = GameSession(
                    session_id=sid,
                    game=game,
                    opp_ai_key=opp_key,
                    opp_ais=ais,
                    human_seat=-1 if spectator else 0,
                    reveal_ai=reveal_ai,
                    scores_cumulative=list(prev_sess.scores_cumulative) if prev_sess else [0, 0, 0, 0],
                    duplicate_records=list(prev_sess.duplicate_records) if prev_sess else [],
                    round_count=(prev_sess.round_count + 1) if prev_sess else 1,
                )
                SESSIONS[sid] = sess
                advance_ai = bool(payload.get("advance_ai", True))
                new_events = _advance_ai_turns(sess) if (advance_ai and not spectator) else []
                include_adv = bool(payload.get("show_advisor", True)) and not spectator and advance_ai
                self._send_json(_build_session_response(sess, new_events, include_advisor=include_adv))
                return

            if path == "/api/game/ai_step":
                sid = str(payload.get("session_id", ""))
                sess = SESSIONS.get(sid)
                if sess is None:
                    self._send_json({"error": "会话不存在"}, status=404)
                    return
                if "reveal_ai" in payload:
                    sess.reveal_ai = bool(payload["reveal_ai"])
                new_events = _step_one_ai(sess)
                self._send_json(_build_session_response(sess, new_events, include_advisor=False))
                return

            if path == "/api/game/duplicate_replay":
                sid = str(payload.get("session_id", ""))
                sess = SESSIONS.get(sid)
                if sess is None:
                    self._send_json({"error": "会话不存在"}, status=404)
                    return
                if not sess.game.is_finished or sess.game.settlement is None:
                    self._send_json({"error": "请先打完本局再进行同墙复式对比"}, status=400)
                    return

                ai_key = str(payload.get("ai_key", "lv6"))
                mirror_ai = build_ai_by_key(ai_key)
                # 严格复用同一副 108 张初始牌墙、同一庄家、同一规则、同一组对手 AI!
                mirror_game = GuiyangGame(
                    rules=sess.game.rules,
                    dealer=sess.game.dealer,
                    wall=list(sess.game.initial_wall),
                )
                ais = [mirror_ai, sess.opp_ais[1], sess.opp_ais[2], sess.opp_ais[3]]
                while not mirror_game.is_finished:
                    for p in list(mirror_game.active_players()):
                        obs = mirror_game.get_observation(p)
                        mirror_game.step(p, ais[p].choose_action(obs))
                        if mirror_game.is_finished:
                            break

                h_st = sess.game.settlement
                a_st = mirror_game.settlement
                assert a_st is not None

                def _dealt_in(st, seat: int) -> bool:
                    return any(
                        tr.category == "hu"
                        and tr.from_player == seat
                        and "自摸" not in tr.label
                        and "杠上开花" not in tr.label
                        for tr in st.transfers
                    )

                rec = {
                    "round": sess.round_count,
                    "ai_name": mirror_ai.name,
                    "human_delta": h_st.deltas[0],
                    "ai_delta": a_st.deltas[0],
                    "diff": h_st.deltas[0] - a_st.deltas[0],
                    "human_won": 0 in h_st.winners,
                    "ai_won": 0 in a_st.winners,
                    "human_tenpai": 0 in h_st.tenpai_players,
                    "ai_tenpai": 0 in a_st.tenpai_players,
                    "human_dealt_in": _dealt_in(h_st, 0),
                    "ai_dealt_in": _dealt_in(a_st, 0),
                    "human_summary": "；".join(h_st.summary_lines),
                    "ai_summary": "；".join(a_st.summary_lines),
                }
                # 同一局只记一次累计
                sess.duplicate_records = [r for r in sess.duplicate_records if r["round"] != sess.round_count]
                sess.duplicate_records.append(rec)

                n_dup = len(sess.duplicate_records)
                h_sum = sum(r["human_delta"] for r in sess.duplicate_records)
                a_sum = sum(r["ai_delta"] for r in sess.duplicate_records)
                self._send_json(
                    {
                        "current": rec,
                        "cumulative": {
                            "rounds": n_dup,
                            "human_total": h_sum,
                            "ai_total": a_sum,
                            "net_diff": h_sum - a_sum,
                            "avg_diff": round((h_sum - a_sum) / n_dup, 2),
                            "human_wins": sum(1 for r in sess.duplicate_records if r["human_won"]),
                            "ai_wins": sum(1 for r in sess.duplicate_records if r["ai_won"]),
                        },
                        "history": sess.duplicate_records[-10:],
                    }
                )
                return

            if path == "/api/game/reveal":
                sid = str(payload.get("session_id", ""))
                sess = SESSIONS.get(sid)
                if sess is None:
                    self._send_json({"error": "会话不存在"}, status=404)
                    return
                sess.reveal_ai = bool(payload.get("reveal_ai", False))
                self._send_json(_build_session_response(sess, [], include_advisor=False))
                return

            if path == "/api/game/action":
                sid = str(payload.get("session_id", ""))
                sess = SESSIONS.get(sid)
                if sess is None:
                    self._send_json({"error": "会话已过期, 请重新开局"}, status=404)
                    return
                if "reveal_ai" in payload:
                    sess.reveal_ai = bool(payload["reveal_ai"])
                game = sess.game
                if game.is_finished:
                    self._send_json(_build_session_response(sess, []))
                    return

                act = Action(str(payload["kind"]), int(payload.get("tile", -1)))
                obs_before = game.get_observation(0)
                board_before = game.to_public_state(viewer=0, reveal_all=False)
                sess.human_decisions.append(
                    ReplayDecision(
                        turn_number=game.turn_number,
                        wall_remaining=game.wall_remaining,
                        phase=game.phase,
                        obs_snapshot=obs_before,
                        human_action=act,
                        board_snapshot=board_before,
                    )
                )

                game.step(0, act)
                _finalize_score_if_needed(sess)
                new_events: List[Dict[str, Any]] = []
                if act.kind != ACT_PASS:
                    ev = _format_event(0, act, game)
                    sess.event_log.append(ev)
                    new_events.append(ev)

                advance_ai = bool(payload.get("advance_ai", True))
                if advance_ai:
                    ai_events = _advance_ai_turns(sess)
                    new_events.extend(ai_events)
                include_adv = bool(payload.get("show_advisor", True)) and advance_ai
                self._send_json(_build_session_response(sess, new_events, include_advisor=include_adv))
                return

            if path == "/api/game/advisor":
                sid = str(payload.get("session_id", ""))
                sess = SESSIONS.get(sid)
                if sess is None:
                    self._send_json({"error": "会话不存在"}, status=404)
                    return
                game = sess.game
                if game.is_finished or 0 not in game.active_players():
                    self._send_json({"advisor": None})
                    return
                obs = game.get_observation(0)
                force_pimc = bool(payload.get("deep", True))
                worlds = int(payload.get("worlds", 36 if force_pimc else 24))
                adv = GuiyangMasterAI(
                    rollout_budget=worlds,
                    top_k=5,
                    use_neural=True,
                    use_rl_net=True,
                    use_neural_opp=True,
                    load_tuned=True,
                    rl_weight=0.95,
                )
                self._send_json({"advisor": adv.full_analysis(obs, force_pimc=force_pimc).to_dict()})
                return

            if path == "/api/game/autoplay_step":
                sid = str(payload.get("session_id", ""))
                sess = SESSIONS.get(sid)
                if sess is None:
                    self._send_json({"error": "会话不存在"}, status=404)
                    return
                if "reveal_ai" in payload:
                    sess.reveal_ai = bool(payload["reveal_ai"])
                game = sess.game
                new_events: List[Dict[str, Any]] = []
                if not game.is_finished:
                    active = game.active_players()
                    if sess.human_seat in active:
                        # 真人请 AI 代打一步
                        obs = game.get_observation(sess.human_seat)
                        best_act = sess.advisor_ai.choose_action(obs)
                        board_before = game.to_public_state(viewer=0, reveal_all=False)
                        sess.human_decisions.append(
                            ReplayDecision(
                                turn_number=game.turn_number,
                                wall_remaining=game.wall_remaining,
                                phase=game.phase,
                                obs_snapshot=obs,
                                human_action=best_act,
                                board_snapshot=board_before,
                            )
                        )
                        game.step(sess.human_seat, best_act)
                        _finalize_score_if_needed(sess)
                        if best_act.kind != ACT_PASS:
                            ev = _format_event(sess.human_seat, best_act, game)
                            sess.event_log.append(ev)
                            new_events.append(ev)
                        advance_ai = bool(payload.get("advance_ai", True))
                        if advance_ai:
                            new_events.extend(_advance_ai_turns(sess))
                    else:
                        new_events.extend(_step_one_ai(sess))

                include_adv = (
                    bool(payload.get("show_advisor", True))
                    and sess.human_seat >= 0
                    and bool(payload.get("advance_ai", True))
                )
                self._send_json(_build_session_response(sess, new_events, include_advisor=include_adv))
                return

            if path == "/api/advisor/solve":
                res = _solve_manual_position(payload)
                self._send_json(res)
                return

            if path == "/api/arena/benchmark":
                subject_key = str(payload.get("subject", "lv4_fast"))
                opp_key = str(payload.get("opponent", "lv2"))
                num_walls = max(4, min(200, int(payload.get("num_walls", 30))))
                rules = _build_rules_from_payload(payload)
                stats = run_duplicate_benchmark(
                    subject_key=subject_key,
                    opponent_key=opp_key,
                    num_walls=num_walls,
                    rules=rules,
                )
                self._send_json({"stats": stats.to_dict(), "report": stats.format_report()})
                return

            self._send_json({"error": f"未知接口: {path}"}, status=404)
        except Exception as exc:
            self._send_json(
                {"error": str(exc), "trace": traceback.format_exc(limit=3)},
                status=400,
            )


def run_server(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    """启动贵阳麻将 AI Web 服务."""
    # 预热查表与神经网络权重
    from .ai.rl_net import get_cached_rl_net
    from .shanten import get_suit_table
    get_suit_table()
    net_bundle = get_cached_neural_net()
    rl_bundle = get_cached_rl_net()
    rl_desc = (
        f"已加载 ({sum(p.numel() for p in rl_bundle[0].parameters()) / 1e6:.2f}M)"
        if rl_bundle is not None
        else "未加载"
    )
    print(f"[贵阳麻将AI] 精确向听查表已就绪 | Lv6棋神RL网络: {rl_desc} | 经典策略网: {'已加载' if net_bundle else '未加载'}")
    url = f"http://{host}:{port}"
    server = ThreadingHTTPServer((host, port), GuiyangHTTPHandler)
    print(f"[贵阳麻将AI] Web 服务已启动: {url}")
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[贵阳麻将AI] 服务已停止")
    finally:
        server.server_close()
