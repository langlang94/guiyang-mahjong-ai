"""贵州捉鸡麻将（独山/贵阳标准口径）完整 4 人状态机引擎.

严格支持:
  - 108张牌发牌 (支持固定随机种子与复式牌墙 Duplicate Wall, 用于公平评测!)
  - 100% 对齐独山/贵州捉鸡标准规则 (`dushan_mode=True`, 默认):
      * 碰后须先出牌 (`drawn=False` 时禁止自摸和自杠)
      * 首张打出后听牌自动报叫 (`baojiao_auto`: 严禁碰杠, 可自由出牌, 他家吃胡免通行证)
      * 冲锋鸡(3) / 按牌种独立横鸡轮(2, 同轮跟打, 再次出牌收口) / 普通打鸡(1)
      * 捉炮鸡 (点炮/热炮鸡牌转归胡牌者) / 双向责任鸡溢价 (按碰杠者终局听牌决定方向)
      * 全烧 (热炮放炮者 / 被抢杠者 鸡杠全作废) / 包鸡倒赔 / 第一巡同轮跟打 / 黄庄包大牌面
      * 按单张过水 (`pass_lock`), 热炮无视过水, 摸牌/碰/杠清除
      * 开局翻鸡 (`kaiju_fanji`) 与结算翻鸡 (`jiesuan_fanji`), 金鸡×2 / 四倍金鸡×4
  - 向下兼容传统旧贵阳捉鸡规则 (`preset_guiyang_legacy()`)
  - 严格防作弊观测接口 (`Observation` 仅包含玩家合法可见信息)
  - 极速 `clone()` 供 PIMC 蒙特卡洛前瞻推演
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .rules import GuiyangRules
from .scoring import (
    MELD_DIANDOU,
    MELD_MENDOU,
    MELD_PAPODOU,
    MELD_PONG,
    Meld,
    RoundSettlement,
    WinEvent,
    can_ron_with_hand,
    count_valid_beans,
    evaluate_hand_pattern,
    fanji_tiles_from,
    settle_round,
)
from .shanten import is_hu, is_tenpai, shanten, waiting_tiles
from .tiles import (
    COPIES_PER_TILE,
    NUM_TILE_TYPES,
    TILE_WUGU,
    TILE_YAOJI,
    tile_to_cn,
)

# 动作类型常量
ACT_DISCARD = "discard"
ACT_ZIMO = "zimo"
ACT_RON = "ron"
ACT_PONG = "pong"
ACT_DIANDOU = "diandou"
ACT_MENDOU = "mendou"
ACT_PAPODOU = "papodou"
ACT_BAOTING = "baoting"   # 传统旧档手动报听打出 (独山模式自动报叫, 不使用此动作)
ACT_PASS = "pass"


@dataclass(frozen=True)
class Action:
    kind: str
    tile: int = -1   # 出牌/暗杠/补杠/报听打出/碰杠胡目标牌

    def to_dict(self) -> Dict:
        return {
            "kind": self.kind,
            "tile": self.tile,
            "tile_cn": tile_to_cn(self.tile) if 0 <= self.tile < NUM_TILE_TYPES else "",
        }


@dataclass
class Observation:
    """单个玩家视角的严格合法信息集 (Information Set) 观测."""
    player: int
    dealer: int
    rules: GuiyangRules
    phase: str                            # "self_turn" | "claim_discard" | "claim_qianggang"
    hand: List[int]                       # 自己 27 维闭合手牌计数
    melds: List[List[Meld]]               # 四家明牌/副露
    discards: List[List[int]]             # 四家保留在牌河中的弃牌序列
    discard_history: List[Tuple[int, int, bool]]  # 全局出牌流水: (player, tile, was_claimed)
    wall_remaining: int                   # 剩余未摸牌墙张数
    turn_number: int                      # 总出牌巡数
    baoting: List[bool]                   # 四家是否已报叫/报听
    current_player: int                   # 当前回合玩家
    last_discard_player: int              # 最近出牌/补杠玩家
    last_discard_tile: int                # 最近出牌/补杠的牌 (-1 表示无)
    is_after_kong: bool                   # 当前是否处于杠后(杠上花/热炮)状态
    is_qianggang_claim: bool              # 当前响应是否为抢杠胡窗口
    chongfeng_yaoji_owner: int            # 兼容显示: 冲锋幺鸡归属 (-1未打, -2被碰转责任)
    zeren_yaoji_pair: Optional[Tuple[int, int]]
    chongfeng_wugu_owner: int
    zeren_wugu_pair: Optional[Tuple[int, int]]
    legal_actions: List[Action]
    # 自己视角下每种牌的剩余不可见张数 (4 - 自手 - 全部公开副露 - 全部河牌 - 桌上待响应牌)
    unseen_counts: List[int]
    # 记录每位对手曾经放弃响应的牌 (供高级贝叶斯读牌使用)
    passed_tiles: List[List[int]]
    # 全局出牌流水含摸切/手切标记: (player, tile, was_claimed, was_tsumogiri)
    tsumogiri_history: List[Tuple[int, int, bool, bool]] = field(default_factory=list)
    # ---- 独山/贵州标准公开桌面信息 (严格无隐藏信息泄露) ----
    first_discard_done: List[bool] = field(default_factory=lambda: [False, False, False, False])
    ji_tiles: Tuple[int, ...] = (TILE_YAOJI,)
    kaiju_flip: Optional[int] = None
    hengji_done_tiles: Tuple[int, ...] = ()
    hengji_active_rounds: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    ji_events: List[Tuple[int, int, str, int]] = field(default_factory=list)
    claimed_ji: List[Tuple[int, int, str, bool, int]] = field(default_factory=list)
    follow_dealer: bool = False
    follow_tile: Optional[int] = None
    first_discard_tiles: List[Optional[int]] = field(default_factory=lambda: [None, None, None, None])
    total_discards: int = 0
    drawn: bool = True

    def ji_name_if_discarded(self, p: int, tile: int) -> str:
        """预测玩家 `p` 此时打出 `tile` 会记成何种鸡牌 ('冲锋鸡'|'横鸡'|'幺鸡'|'')."""
        if tile not in self.ji_tiles:
            return ""
        if not self.rules.dushan_mode:
            if tile == TILE_YAOJI and self.chongfeng_yaoji_owner == -1:
                return "冲锋鸡"
            if self.rules.enable_wugu_chicken and tile == TILE_WUGU and self.chongfeng_wugu_owner == -1:
                return "冲锋鸡"
            return "幺鸡"
        if not self.first_discard_done[p]:
            return "冲锋鸡"
        if tile in self.hengji_done_tiles:
            seats = self.hengji_active_rounds.get(tile)
            return "横鸡" if (seats is not None and p not in seats) else "幺鸡"
        return "横鸡"


@dataclass
class HistoryStep:
    step_idx: int
    player: int
    phase: str
    action: Action
    hand_snapshot: List[int]
    wall_remaining: int
    note: str = ""


class GuiyangGame:
    """完整的贵州捉鸡麻将单局状态机 (默认 100% 独山标准规则)."""

    def __init__(
        self,
        rules: Optional[GuiyangRules] = None,
        dealer: int = 0,
        seed: Optional[int] = None,
        wall: Optional[List[int]] = None,
    ) -> None:
        self.rules: GuiyangRules = rules or GuiyangRules.preset_standard()
        self.dealer: int = dealer % 4
        self.rng = random.Random(seed)

        if wall is not None:
            if len(wall) != NUM_TILE_TYPES * COPIES_PER_TILE:
                raise ValueError("牌墙必须恰好包含 108 张牌")
            self.initial_wall = list(wall)
        else:
            self.initial_wall = [t for t in range(NUM_TILE_TYPES) for _ in range(COPIES_PER_TILE)]
            self.rng.shuffle(self.initial_wall)

        self.wall: List[int] = list(self.initial_wall)
        self.wall_head: int = 0

        self.hands: List[List[int]] = [[0] * NUM_TILE_TYPES for _ in range(4)]
        self.melds: List[List[Meld]] = [[] for _ in range(4)]
        self.discards_kept: List[List[int]] = [[] for _ in range(4)]
        self.discard_history: List[Tuple[int, int, bool]] = []
        self.tsumogiri_history: List[Tuple[int, int, bool, bool]] = []
        self.last_discard_was_tsumogiri: bool = False

        self.baoting: List[bool] = [False] * 4
        self.has_discarded: List[bool] = [False] * 4
        self.any_meld_happened: bool = False
        self.guoshou_locked: List[bool] = [False] * 4
        self.pass_lock: List[Set[int]] = [set() for _ in range(4)]
        self.passed_tiles: List[List[int]] = [[] for _ in range(4)]

        # 传统旧档兼容鸡归属字段 (独山模式也会同步更新便于 UI 提示)
        self.yaoji_first_seen: bool = False
        self.last_discard_was_first_yaoji: bool = False
        self.chongfeng_yaoji_owner: int = -1
        self.zeren_yaoji_pair: Optional[Tuple[int, int]] = None
        self.wugu_first_seen: bool = False
        self.last_discard_was_first_wugu: bool = False
        self.chongfeng_wugu_owner: int = -1
        self.zeren_wugu_pair: Optional[Tuple[int, int]] = None

        # ---- 独山标准状态 ----
        self.ji_tiles: Set[int] = {TILE_YAOJI}
        if self.rules.enable_wugu_chicken:
            self.ji_tiles.add(TILE_WUGU)
        for _t in self.rules.extra_ji:
            if 0 <= int(_t) < NUM_TILE_TYPES:
                self.ji_tiles.add(int(_t))
        self.kaiju_flip: Optional[int] = None

        self.first_discard_tiles: List[Optional[int]] = [None] * 4
        self.first_discard_order: List[int] = []
        self.total_discards: int = 0
        self.follow_dealer: bool = False
        self.follow_tile: Optional[int] = None

        self.ji_events: List[Tuple[int, int, str, int]] = []  # (player, val, tag, tile)
        self._hengji_done: Set[int] = set()
        self._hengji_rounds: Dict[int, Dict[str, object]] = {}
        self.hengji_events: List[Tuple[int, int, str]] = []
        self._ji_tag_of_last: List[str] = ["幺鸡"] * 4
        self.claimed_ji: List[Tuple[int, int, str, bool, int]] = []  # (discarder, claimer, tag, is_mg, tile)
        self.captured_ji: List[Tuple[int, int, str, int]] = []       # (winner, val, tag, tile)
        self.repao_discard: bool = False
        self.after_gang_draw: bool = False
        self.drawn: bool = True

        # 当前状态机游标
        self.current_player: int = self.dealer
        self.phase: str = "self_turn"  # "self_turn" | "claim_discard" | "claim_qianggang" | "finished"
        self.turn_number: int = 0
        self.last_drawn_tile: int = -1
        self.last_discard_player: int = -1
        self.last_discard_tile: int = -1
        self.pending_kong_meld_idx: int = -1
        self.after_kong_player: int = -1
        self.pending_claims: Dict[int, List[Action]] = {}
        self.claim_responses: Dict[int, Action] = {}
        self.pending_papodou_tile: int = -1
        self.pending_papodou_player: int = -1

        self.settlement: Optional[RoundSettlement] = None
        self.last_win_events: List[WinEvent] = []
        self.last_void_player: Optional[int] = None
        self.history: List[HistoryStep] = []
        self.record_history: bool = True

        self._deal_initial_hands()

    def _draw_tile(self) -> Optional[int]:
        if self.wall_head >= len(self.wall):
            return None
        t = self.wall[self.wall_head]
        self.wall_head += 1
        return t

    @property
    def wall_remaining(self) -> int:
        return len(self.wall) - self.wall_head

    @property
    def is_finished(self) -> bool:
        return self.phase == "finished"

    def _deal_initial_hands(self) -> None:
        if self.rules.dushan_mode:
            # 对齐 zhuoji/rules.py: 始终按 0, 1, 2, 3 顺序发 13 轮, 第 53 张给庄家
            for _ in range(13):
                for p in range(4):
                    t = self._draw_tile()
                    assert t is not None
                    self.hands[p][t] += 1
        else:
            for _ in range(13):
                for offset in range(4):
                    p = (self.dealer + offset) % 4
                    t = self._draw_tile()
                    assert t is not None
                    self.hands[p][t] += 1
        t14 = self._draw_tile()
        assert t14 is not None
        self.hands[self.dealer][t14] += 1
        self.last_drawn_tile = t14
        self.drawn = True
        self.current_player = self.dealer
        self.phase = "self_turn"

        # 开局翻鸡 (只看牌墙尾张, 不移出牌墙)
        kj_mode = self.rules.effective_kaiju_fanji()
        if self.rules.dushan_mode and kj_mode != "off" and self.wall:
            self.kaiju_flip = self.wall[-1]
            self.ji_tiles.update(fanji_tiles_from(self.kaiju_flip, kj_mode))

    def ji_name_if_discarded(self, player: int, tile: int) -> str:
        """玩家 `player` 此时打出 `tile` 会记成何种鸡牌 ('冲锋鸡'|'横鸡'|'幺鸡'|'')."""
        if tile not in self.ji_tiles:
            return ""
        if not self.rules.dushan_mode:
            if tile == TILE_YAOJI and not self.yaoji_first_seen:
                return "冲锋鸡"
            if self.rules.enable_wugu_chicken and tile == TILE_WUGU and not self.wugu_first_seen:
                return "冲锋鸡"
            return "幺鸡"
        if not self.has_discarded[player]:
            return "冲锋鸡"
        if tile in self._hengji_done:
            rnd = self._hengji_rounds.get(tile)
            return "横鸡" if (rnd is not None and player not in rnd["seats"]) else "幺鸡"
        return "横鸡"

    def _close_hengji_rounds(self, player: int) -> None:
        """弃牌前收口: 开轮者或轮内已吃横鸡者再次出牌 -> 该种横鸡轮结束."""
        to_close = [sp for sp, rnd in self._hengji_rounds.items() if player in rnd["seats"]]
        for sp in to_close:
            del self._hengji_rounds[sp]
            self.hengji_events.append((player, sp, "close"))

    def _check_first_round_follow(self) -> bool:
        """第一巡同轮跟打: 全场前 4 次弃牌恰为四家首弃且同张, 庄家起手被跟打."""
        if self.follow_dealer or not self.rules.first_round_follow:
            return False
        if self.total_discards != 4 or len(self.first_discard_order) != 4:
            return False
        if self.first_discard_order[0] != self.dealer:
            return False
        if len(set(self.first_discard_order)) != 4:
            return False
        if any(x is None for x in self.first_discard_tiles):
            return False
        t0 = self.first_discard_tiles[self.dealer]
        assert t0 is not None
        if any(x != t0 for x in self.first_discard_tiles):
            return False
        self.follow_dealer = True
        self.follow_tile = t0
        return True

    def _open_used_for(self, player: int) -> List[int]:
        used = [0] * NUM_TILE_TYPES
        for m in self.melds[player]:
            used[m.tile] += m.tile_count
        return used

    def _can_declare_baoting(self, player: int) -> bool:
        """传统旧档手动软报听条件 (独山模式下由 baojiao_auto 自动触发, 此函数返回 False)."""
        if self.rules.baojiao_auto:
            return False
        if not self.rules.enable_baoting:
            return False
        if self.baoting[player]:
            return False
        if self.has_discarded[player]:
            return False
        if self.any_meld_happened:
            return False
        return True

    def get_legal_actions(self, player: int) -> List[Action]:
        if self.phase == "finished":
            return []

        if self.phase == "self_turn":
            if player != self.current_player:
                return []
            return self._get_self_turn_actions(player)

        if self.phase in ("claim_discard", "claim_qianggang"):
            return list(self.pending_claims.get(player, []))

        return []

    def _get_self_turn_actions(self, player: int) -> List[Action]:
        hand = self.hands[player]
        melds = self.melds[player]
        actions: List[Action] = []

        # 1. 自摸胡 (独山模式碰后未摸牌 drawn=False 严禁自摸)
        can_tsumo = (not self.rules.dushan_mode or self.drawn) and is_hu(hand, len(melds))
        if can_tsumo:
            actions.append(Action(ACT_ZIMO, self.last_drawn_tile))

        # 传统旧档报听: 锁定只能打出刚摸到的牌
        if self.baoting[player] and not self.rules.baojiao_auto:
            if self.last_drawn_tile >= 0 and hand[self.last_drawn_tile] > 0:
                actions.append(Action(ACT_DISCARD, self.last_drawn_tile))
            else:
                for t in range(NUM_TILE_TYPES):
                    if hand[t] > 0:
                        actions.append(Action(ACT_DISCARD, t))
                        break
            return actions

        # 2. 暗杠 (闷豆) 与 补杠 (爬坡豆):
        #    - 独山模式: 报叫者严禁杠; 碰后未摸牌(drawn=False)严禁杠; 不限制 wall_remaining > 0
        #    - 传统旧档: 需 wall_remaining > 0
        allow_self_kong = (
            not self.baoting[player]
            and ((self.drawn if self.rules.dushan_mode else True))
            and (True if self.rules.dushan_mode else self.wall_remaining > 0)
        )
        if allow_self_kong:
            for t in range(NUM_TILE_TYPES):
                if hand[t] == 4:
                    actions.append(Action(ACT_MENDOU, t))
            for m in melds:
                if m.meld_type == MELD_PONG and hand[m.tile] >= 1:
                    actions.append(Action(ACT_PAPODOU, m.tile))

        # 3. 传统旧档手动报听
        can_bt = self._can_declare_baoting(player)
        open_used = self._open_used_for(player) if can_bt else None

        # 4. 正常出牌 (独山报叫后仍可自由出任意手牌!)
        for t in range(NUM_TILE_TYPES):
            if hand[t] > 0:
                actions.append(Action(ACT_DISCARD, t))
                if can_bt:
                    hand[t] -= 1
                    if is_tenpai(hand, len(melds), open_used):
                        actions.append(Action(ACT_BAOTING, t))
                    hand[t] += 1

        return actions

    def active_players(self) -> List[int]:
        if self.phase == "finished":
            return []
        if self.phase == "self_turn":
            return [self.current_player]
        return [p for p in self.pending_claims if p not in self.claim_responses]

    def get_observation(self, player: int) -> Observation:
        """构建严格无作弊的玩家视角信息集观测."""
        unseen = [COPIES_PER_TILE] * NUM_TILE_TYPES
        for t, c in enumerate(self.hands[player]):
            unseen[t] -= c
        for p in range(4):
            for m in self.melds[p]:
                unseen[m.tile] -= m.tile_count
        for p in range(4):
            for d in self.discards_kept[p]:
                unseen[d] -= 1
        if self.phase == "claim_discard" and 0 <= self.last_discard_tile < NUM_TILE_TYPES:
            unseen[self.last_discard_tile] -= 1
        elif (
            self.phase == "claim_qianggang"
            and player != self.pending_papodou_player
            and 0 <= self.pending_papodou_tile < NUM_TILE_TYPES
        ):
            unseen[self.pending_papodou_tile] -= 1
        unseen = [max(0, x) for x in unseen]

        is_after_kong = (
            self.repao_discard
            if self.phase == "claim_discard"
            else (self.after_kong_player == self.current_player)
        )

        return Observation(
            player=player,
            dealer=self.dealer,
            rules=self.rules,
            phase=self.phase,
            hand=list(self.hands[player]),
            melds=[[copy.copy(m) for m in ms] for ms in self.melds],
            discards=[list(ds) for ds in self.discards_kept],
            discard_history=list(self.discard_history),
            tsumogiri_history=list(self.tsumogiri_history),
            wall_remaining=self.wall_remaining,
            turn_number=self.turn_number,
            baoting=list(self.baoting),
            current_player=self.current_player,
            last_discard_player=self.last_discard_player,
            last_discard_tile=self.last_discard_tile,
            is_after_kong=is_after_kong,
            is_qianggang_claim=(self.phase == "claim_qianggang"),
            chongfeng_yaoji_owner=self.chongfeng_yaoji_owner,
            zeren_yaoji_pair=self.zeren_yaoji_pair,
            chongfeng_wugu_owner=self.chongfeng_wugu_owner,
            zeren_wugu_pair=self.zeren_wugu_pair,
            legal_actions=self.get_legal_actions(player),
            unseen_counts=unseen,
            passed_tiles=[list(ps) for ps in self.passed_tiles],
            first_discard_done=list(self.has_discarded),
            ji_tiles=tuple(sorted(self.ji_tiles)),
            kaiju_flip=self.kaiju_flip,
            hengji_done_tiles=tuple(sorted(self._hengji_done)),
            hengji_active_rounds={
                sp: tuple(sorted(rnd["seats"])) for sp, rnd in self._hengji_rounds.items()
            },
            ji_events=list(self.ji_events),
            claimed_ji=list(self.claimed_ji),
            follow_dealer=self.follow_dealer,
            follow_tile=self.follow_tile,
            first_discard_tiles=list(self.first_discard_tiles),
            total_discards=self.total_discards,
            drawn=self.drawn,
        )

    def step(self, player: int, action: Action) -> None:
        if self.phase == "finished":
            raise RuntimeError("对局已结束")
        legal = self.get_legal_actions(player)
        if action not in legal:
            raise ValueError(f"玩家{player}非法动作 {action}, 合法动作: {legal}")

        if self.record_history:
            self.history.append(
                HistoryStep(
                    step_idx=len(self.history),
                    player=player,
                    phase=self.phase,
                    action=action,
                    hand_snapshot=list(self.hands[player]),
                    wall_remaining=self.wall_remaining,
                )
            )

        if self.phase == "self_turn":
            self._handle_self_turn(player, action)
        elif self.phase == "claim_discard":
            self.claim_responses[player] = action
            if len(self.claim_responses) == len(self.pending_claims):
                self._resolve_discard_claims()
        elif self.phase == "claim_qianggang":
            self.claim_responses[player] = action
            if len(self.claim_responses) == len(self.pending_claims):
                self._resolve_qianggang_claims()

    def _handle_self_turn(self, player: int, action: Action) -> None:
        hand = self.hands[player]
        melds = self.melds[player]

        if action.kind == ACT_ZIMO:
            # 独山口径: 自摸不传 win_tile (-1), 含四张即算龙七对 (与 zhuoji/dushan.py L526 一致)
            pattern = evaluate_hand_pattern(hand, melds, self.rules, win_tile=-1)
            assert pattern is not None
            is_tianhu = (
                not self.rules.dushan_mode
                and player == self.dealer
                and not self.has_discarded[player]
                and not self.any_meld_happened
                and self.after_kong_player != player
            )
            is_dihu_zimo = (
                not self.rules.dushan_mode
                and player != self.dealer
                and not self.has_discarded[player]
                and not self.any_meld_happened
                and self.after_kong_player != player
            )
            is_gsh = self.after_gang_draw if self.rules.dushan_mode else (self.after_kong_player == player)
            ev = WinEvent(
                winner=player,
                win_tile=self.last_drawn_tile,
                is_zimo=True,
                from_player=-1,
                pattern=pattern,
                is_gangshanghua=is_gsh,
                is_tianhu=is_tianhu,
                is_dihu=is_dihu_zimo,
                winner_baoting=self.baoting[player],
            )
            self._finish_game([ev])
            return

        if action.kind == ACT_MENDOU:
            t = action.tile
            hand[t] -= 4
            meld = Meld(MELD_MENDOU, t, from_player=-1, turn_created=self.turn_number)
            melds.append(meld)
            self.any_meld_happened = True
            self.pending_kong_meld_idx = len(melds) - 1
            self.after_kong_player = player
            self._draw_for_player(player, keep_kong_flag=True)
            return

        if action.kind == ACT_PAPODOU:
            t = action.tile
            qianggang_claims: Dict[int, List[Action]] = {}
            for offset in range(1, 4):
                opp = (player + offset) % 4
                if self.rules.guoshou_hu:
                    if self.rules.dushan_mode:
                        if t in self.pass_lock[opp]:
                            continue
                    elif self.guoshou_locked[opp]:
                        continue
                pat = can_ron_with_hand(
                    self.hands[opp],
                    t,
                    self.melds[opp],
                    self.rules,
                    is_baoting=self.baoting[opp],
                    discarder_baoting=self.baoting[player],
                    is_qianggang=True,
                )
                if pat is not None:
                    qianggang_claims[opp] = [Action(ACT_RON, t), Action(ACT_PASS, t)]
                    # 独山引擎 (zhuoji/dushan.py L508) 仅由顺时针最近一位抢杠者响应
                    if self.rules.dushan_mode:
                        break

            if qianggang_claims:
                self.pending_papodou_tile = t
                self.pending_papodou_player = player
                self.last_discard_player = player
                self.last_discard_tile = t
                self.pending_claims = qianggang_claims
                self.claim_responses = {}
                self.phase = "claim_qianggang"
                return

            self._complete_papodou(player, t)
            return

        if action.kind in (ACT_DISCARD, ACT_BAOTING):
            t = action.tile
            self.last_discard_was_tsumogiri = (
                self.drawn and self.last_drawn_tile == t and self.last_drawn_tile >= 0
            )
            if action.kind == ACT_BAOTING:
                self.baoting[player] = True

            self.total_discards += 1
            is_repao = self.after_kong_player == player
            self.repao_discard = is_repao

            hand[t] -= 1
            self.turn_number += 1
            self.last_discard_player = player
            self.last_discard_tile = t

            if self.rules.dushan_mode:
                # 1) 横鸡轮收口 (弃牌前, 与本次打牌牌种无关)
                self._close_hengji_rounds(player)

                # 2) 独山鸡牌分类 (冲锋鸡 3 / 横鸡 2 / 普通打鸡 1)
                self.last_discard_was_first_yaoji = False
                self.last_discard_was_first_wugu = False
                if t in self.ji_tiles:
                    if not self.has_discarded[player]:
                        tag = "冲锋鸡"
                    elif t in self._hengji_done:
                        tag = "横鸡" if t in self._hengji_rounds else "幺鸡"
                    else:
                        self._hengji_done.add(t)
                        self._hengji_rounds[t] = {"start": player, "seats": {player}}
                        self.hengji_events.append((player, t, "open"))
                        tag = "横鸡"
                    rnd = self._hengji_rounds.get(t)
                    if rnd is not None:
                        rnd["seats"].add(player)
                    val = self.rules.ji_value_for_tag(tag)
                    self.ji_events.append((player, val, tag, t))
                    self._ji_tag_of_last[player] = tag

                    # 同步兼容展示字段
                    if t == TILE_YAOJI and tag == "冲锋鸡" and self.chongfeng_yaoji_owner == -1:
                        self.chongfeng_yaoji_owner = player
                        self.last_discard_was_first_yaoji = True
                    if t == TILE_WUGU and tag == "冲锋鸡" and self.chongfeng_wugu_owner == -1:
                        self.chongfeng_wugu_owner = player
                        self.last_discard_was_first_wugu = True

                # 3) 首次出牌: 检查第一巡同轮跟打 + 自动报叫
                if not self.has_discarded[player]:
                    self.has_discarded[player] = True
                    self.first_discard_tiles[player] = t
                    self.first_discard_order.append(player)
                    self._check_first_round_follow()
                    if self.rules.enable_baoting and self.rules.baojiao_auto:
                        if is_tenpai(hand, len(melds), None):
                            self.baoting[player] = True
            else:
                self.has_discarded[player] = True
                self.last_discard_was_first_yaoji = False
                self.last_discard_was_first_wugu = False
                if t == TILE_YAOJI and not self.yaoji_first_seen:
                    self.yaoji_first_seen = True
                    self.last_discard_was_first_yaoji = True
                    self.chongfeng_yaoji_owner = player
                if self.rules.enable_wugu_chicken and t == TILE_WUGU and not self.wugu_first_seen:
                    self.wugu_first_seen = True
                    self.last_discard_was_first_wugu = True
                    self.chongfeng_wugu_owner = player

            # 收集其他三家响应 (胡 / 明杠 / 碰)
            is_dihu_candidate = (
                not self.rules.dushan_mode
                and player == self.dealer
                and self.turn_number == 1
                and not self.any_meld_happened
            )
            claims: Dict[int, List[Action]] = {}
            for offset in range(1, 4):
                opp = (player + offset) % 4
                opp_actions: List[Action] = []
                # 1. 点炮胡
                if self.rules.dushan_mode:
                    locked = self.rules.guoshou_hu and (t in self.pass_lock[opp]) and (not is_repao)
                else:
                    locked = self.rules.guoshou_hu and self.guoshou_locked[opp]
                if not locked:
                    pat = can_ron_with_hand(
                        self.hands[opp],
                        t,
                        self.melds[opp],
                        self.rules,
                        is_baoting=self.baoting[opp],
                        discarder_baoting=self.baoting[player],
                        is_repao=is_repao,
                        is_dihu=is_dihu_candidate,
                        follow_dealer_passport=(self.follow_dealer and opp == self.dealer),
                    )
                    if pat is not None:
                        opp_actions.append(Action(ACT_RON, t))
                # 2. 碰 / 明杠 (报叫者严禁碰杠)
                if not self.baoting[opp] and len(self.melds[opp]) < 4:
                    can_mg = self.hands[opp][t] >= 3 and (True if self.rules.dushan_mode else self.wall_remaining > 0)
                    if can_mg:
                        opp_actions.append(Action(ACT_DIANDOU, t))
                    if self.hands[opp][t] >= 2:
                        opp_actions.append(Action(ACT_PONG, t))

                if opp_actions:
                    opp_actions.append(Action(ACT_PASS, t))
                    claims[opp] = opp_actions

            if claims:
                self.pending_claims = claims
                self.claim_responses = {}
                self.phase = "claim_discard"
                return

            # 无人响应, 牌入河, 轮到下家摸牌
            self.discards_kept[player].append(t)
            self.discard_history.append((player, t, False))
            self.tsumogiri_history.append((player, t, False, self.last_discard_was_tsumogiri))
            self.after_kong_player = -1
            self.pending_kong_meld_idx = -1
            self.repao_discard = False
            self.after_gang_draw = False
            self._advance_to_next_draw((player + 1) % 4)

    def _complete_papodou(self, player: int, t: int) -> None:
        self.hands[player][t] -= 1
        for idx, m in enumerate(self.melds[player]):
            if m.meld_type == MELD_PONG and m.tile == t:
                m.meld_type = MELD_PAPODOU
                m.turn_created = self.turn_number
                self.pending_kong_meld_idx = idx
                break
        self.any_meld_happened = True
        self.after_kong_player = player
        self._draw_for_player(player, keep_kong_flag=True)

    def _resolve_qianggang_claims(self) -> None:
        player = self.pending_papodou_player
        t = self.pending_papodou_tile
        ron_players: List[int] = []
        for offset in range(1, 4):
            opp = (player + offset) % 4
            act = self.claim_responses.get(opp)
            if act is not None and act.kind == ACT_RON:
                ron_players.append(opp)
            elif opp in self.pending_claims:
                if not self.rules.dushan_mode:
                    self.guoshou_locked[opp] = True
                self.passed_tiles[opp].append(t)

        self.pending_claims = {}
        self.claim_responses = {}

        if ron_players:
            if not self.rules.allow_multi_ron:
                ron_players = ron_players[:1]
            # 独山规则: 抢杠时从被抢者手中移走该牌 (以便终局准确判定被抢者听牌状态), 且被抢者全烧!
            if self.rules.dushan_mode and self.hands[player][t] > 0:
                self.hands[player][t] -= 1
            void_p = player if (self.rules.dushan_mode and self.rules.full_burn_on_repao_robkong) else None

            events: List[WinEvent] = []
            for wp in ron_players:
                self.hands[wp][t] += 1
                pat = evaluate_hand_pattern(self.hands[wp], self.melds[wp], self.rules, win_tile=t)
                assert pat is not None
                events.append(
                    WinEvent(
                        winner=wp,
                        win_tile=t,
                        is_zimo=False,
                        from_player=player,
                        pattern=pat,
                        is_qianggang=True,
                        winner_baoting=self.baoting[wp],
                        loser_baoting=self.baoting[player],
                    )
                )
            self._finish_game(events, void_player=void_p)
            return

        self._complete_papodou(player, t)

    def _transfer_discarded_ji(self, discarder: int, winners: List[int], tile: int) -> None:
        """捉炮鸡: 点炮/热炮张若是鸡牌, 把打出者最后一条鸡事件转归各胡牌者."""
        if tile not in self.ji_tiles:
            return
        idx = -1
        for i in range(len(self.ji_events) - 1, -1, -1):
            if self.ji_events[i][0] == discarder:
                idx = i
                break
        if idx < 0:
            return
        _p, val, tag, _t = self.ji_events.pop(idx)
        for w in winners:
            self.captured_ji.append((w, val, tag, tile))

    def _resolve_discard_claims(self) -> None:
        discarder = self.last_discard_player
        t = self.last_discard_tile
        is_repao = self.repao_discard if self.rules.dushan_mode else (self.after_kong_player == discarder)
        is_dihu = (
            not self.rules.dushan_mode
            and discarder == self.dealer
            and self.turn_number == 1
            and not self.any_meld_happened
        )

        # 优先级: 胡 > 明杠 / 碰
        ron_players: List[int] = []
        for offset in range(1, 4):
            opp = (discarder + offset) % 4
            act = self.claim_responses.get(opp)
            if act is not None and act.kind == ACT_RON:
                ron_players.append(opp)

        # 记录过水
        for opp, legal in self.pending_claims.items():
            act = self.claim_responses[opp]
            if act.kind == ACT_PASS:
                self.passed_tiles[opp].append(t)
                if self.rules.dushan_mode:
                    self.pass_lock[opp].add(t)
                elif any(a.kind == ACT_RON for a in legal):
                    self.guoshou_locked[opp] = True

        if ron_players:
            if not self.rules.allow_multi_ron:
                ron_players = ron_players[:1]

            void_p: Optional[int] = None
            if self.rules.dushan_mode:
                if is_repao and self.rules.full_burn_on_repao_robkong:
                    void_p = discarder
                self._transfer_discarded_ji(discarder, ron_players, t)
            else:
                if is_repao and 0 <= self.pending_kong_meld_idx < len(self.melds[discarder]):
                    self.melds[discarder][self.pending_kong_meld_idx].burned = True

            events: List[WinEvent] = []
            for wp in ron_players:
                self.hands[wp][t] += 1
                pat = evaluate_hand_pattern(self.hands[wp], self.melds[wp], self.rules, win_tile=t)
                assert pat is not None
                events.append(
                    WinEvent(
                        winner=wp,
                        win_tile=t,
                        is_zimo=False,
                        from_player=discarder,
                        pattern=pat,
                        is_repao=is_repao,
                        is_dihu=is_dihu,
                        winner_baoting=self.baoting[wp],
                        loser_baoting=self.baoting[discarder],
                    )
                )
            self.pending_claims = {}
            self.claim_responses = {}
            self._finish_game(events, void_player=void_p)
            return

        # 检查 明杠 / 碰
        claim_winner: Optional[Tuple[int, Action]] = None
        for offset in range(1, 4):
            opp = (discarder + offset) % 4
            act = self.claim_responses.get(opp)
            if act is not None and act.kind in (ACT_DIANDOU, ACT_PONG):
                claim_winner = (opp, act)
                break

        self.pending_claims = {}
        self.claim_responses = {}

        if claim_winner is not None:
            claimer, act = claim_winner
            self.discard_history.append((discarder, t, True))
            self.tsumogiri_history.append((discarder, t, True, self.last_discard_was_tsumogiri))
            self.any_meld_happened = True
            self.after_kong_player = -1
            self.pending_kong_meld_idx = -1
            self.repao_discard = False
            self.after_gang_draw = False
            self.guoshou_locked[claimer] = False
            self.pass_lock[claimer].clear()

            if self.rules.dushan_mode:
                if t in self.ji_tiles:
                    ji_tag = self._ji_tag_of_last[discarder]
                    self.claimed_ji.append((discarder, claimer, ji_tag, act.kind == ACT_DIANDOU, t))
                    if t == TILE_YAOJI and ji_tag == "冲锋鸡":
                        if self.chongfeng_yaoji_owner == discarder:
                            self.chongfeng_yaoji_owner = -2
                        self.zeren_yaoji_pair = (discarder, claimer)
                    if t == TILE_WUGU and ji_tag == "冲锋鸡":
                        if self.chongfeng_wugu_owner == discarder:
                            self.chongfeng_wugu_owner = -2
                        self.zeren_wugu_pair = (discarder, claimer)
            else:
                if self.last_discard_was_first_yaoji and t == TILE_YAOJI:
                    self.chongfeng_yaoji_owner = -2
                    self.zeren_yaoji_pair = (discarder, claimer)
                if self.last_discard_was_first_wugu and t == TILE_WUGU:
                    self.chongfeng_wugu_owner = -2
                    self.zeren_wugu_pair = (discarder, claimer)

            if act.kind == ACT_PONG:
                self.hands[claimer][t] -= 2
                self.melds[claimer].append(
                    Meld(MELD_PONG, t, from_player=discarder, turn_created=self.turn_number)
                )
                self.current_player = claimer
                self.last_drawn_tile = -1
                self.drawn = False  # 碰后未摸牌, 严禁自摸或立即自杠!
                self.phase = "self_turn"
                return

            if act.kind == ACT_DIANDOU:
                self.hands[claimer][t] -= 3
                self.melds[claimer].append(
                    Meld(MELD_DIANDOU, t, from_player=discarder, turn_created=self.turn_number)
                )
                self.pending_kong_meld_idx = len(self.melds[claimer]) - 1
                self.after_kong_player = claimer
                self._draw_for_player(claimer, keep_kong_flag=True)
                return

        # 全部过牌 -> 牌入河, 下家摸牌
        self.discards_kept[discarder].append(t)
        self.discard_history.append((discarder, t, False))
        self.tsumogiri_history.append((discarder, t, False, self.last_discard_was_tsumogiri))
        self.after_kong_player = -1
        self.pending_kong_meld_idx = -1
        self.repao_discard = False
        self.after_gang_draw = False
        self._advance_to_next_draw((discarder + 1) % 4)

    def _advance_to_next_draw(self, next_player: int) -> None:
        self._draw_for_player(next_player, keep_kong_flag=False)

    def _draw_for_player(self, player: int, keep_kong_flag: bool) -> None:
        drawn = self._draw_tile()
        if drawn is None:
            self._finish_game([])
            return
        self.hands[player][drawn] += 1
        self.last_drawn_tile = drawn
        self.drawn = True
        self.current_player = player
        self.guoshou_locked[player] = False
        self.pass_lock[player].clear()
        if keep_kong_flag:
            self.after_gang_draw = True
        else:
            self.after_kong_player = -1
            self.pending_kong_meld_idx = -1
            self.after_gang_draw = False
            self.repao_discard = False
        self.phase = "self_turn"

    def _finish_game(self, win_events: List[WinEvent], void_player: Optional[int] = None) -> None:
        self.last_win_events = list(win_events)
        self.last_void_player = void_player
        flipped: Optional[int] = None
        if win_events and self.wall_remaining > 0:
            flipped = self.wall[self.wall_head]

        self.settlement = settle_round(
            rules=self.rules,
            hands=self.hands,
            melds_list=self.melds,
            discards_kept=self.discards_kept,
            baoting_flags=self.baoting,
            win_events=win_events,
            flipped_tile=flipped,
            chongfeng_yaoji_owner=self.chongfeng_yaoji_owner,
            zeren_yaoji_pair=self.zeren_yaoji_pair,
            chongfeng_wugu_owner=self.chongfeng_wugu_owner,
            zeren_wugu_pair=self.zeren_wugu_pair,
            dealer=self.dealer,
            ji_tiles=self.ji_tiles,
            kaiju_flip=self.kaiju_flip,
            ji_events=self.ji_events,
            claimed_ji=self.claimed_ji,
            captured_ji=self.captured_ji,
            follow_dealer=self.follow_dealer,
            follow_tile=self.follow_tile,
            void_player=void_player,
        )
        self.phase = "finished"

    def rao_blackwell_deltas(self) -> List[float]:
        """精确 Rao-Blackwell 化终局翻鸡条件期望结算 (仅用于 RL 训练降方差, 推理零访问).

        终局所有动作结束后, 未摸牌墙池 `pool` 上的翻鸡牌 `wall[wall_head]` 服从精确均匀分布.
        对 `pool` 中各异花色牌按精确剩余张数加权求期望, 100% 数学无偏 (`E[RB|obs,a] == E[MC|obs,a]`),
        严格零和 (`sum == 0`), 且彻底消除局末随机翻鸡/金鸡带来的 ~30% 纯彩票梯度噪声!
        """
        if self.settlement is None:
            return [0.0, 0.0, 0.0, 0.0]
        if not self.last_win_events or self.wall_remaining <= 0:
            return [float(d) for d in self.settlement.deltas]
        if self.kaiju_flip is not None:
            if self.wall_remaining == 1:
                return [float(d) for d in self.settlement.deltas]
            pool = self.wall[self.wall_head : -1]
        else:
            pool = self.wall[self.wall_head :]
        n_pool = len(pool)
        if n_pool <= 1:
            return [float(d) for d in self.settlement.deltas]

        counts: Dict[int, int] = {}
        for t in pool:
            counts[t] = counts.get(t, 0) + 1
        if len(counts) <= 1:
            return [float(d) for d in self.settlement.deltas]

        acc = [0.0, 0.0, 0.0, 0.0]
        inv_n = 1.0 / float(n_pool)
        cur_flip = self.settlement.flipped_tile
        for ft, cnt in counts.items():
            w = float(cnt) * inv_n
            if ft == cur_flip:
                ds = self.settlement.deltas
            else:
                st_ft = settle_round(
                    rules=self.rules,
                    hands=self.hands,
                    melds_list=self.melds,
                    discards_kept=self.discards_kept,
                    baoting_flags=self.baoting,
                    win_events=self.last_win_events,
                    flipped_tile=ft,
                    chongfeng_yaoji_owner=self.chongfeng_yaoji_owner,
                    zeren_yaoji_pair=self.zeren_yaoji_pair,
                    chongfeng_wugu_owner=self.chongfeng_wugu_owner,
                    zeren_wugu_pair=self.zeren_wugu_pair,
                    dealer=self.dealer,
                    ji_tiles=self.ji_tiles,
                    kaiju_flip=self.kaiju_flip,
                    ji_events=self.ji_events,
                    claimed_ji=self.claimed_ji,
                    captured_ji=self.captured_ji,
                    follow_dealer=self.follow_dealer,
                    follow_tile=self.follow_tile,
                    void_player=self.last_void_player,
                )
                ds = st_ft.deltas
            acc[0] += w * float(ds[0])
            acc[1] += w * float(ds[1])
            acc[2] += w * float(ds[2])
            acc[3] += w * float(ds[3])
        return acc

    def clone(self) -> "GuiyangGame":
        """极速浅层结构体拷贝 (专为 PIMC 蒙特卡洛前瞻推演优化)."""
        g = GuiyangGame.__new__(GuiyangGame)
        g.rules = self.rules
        g.dealer = self.dealer
        g.rng = self.rng
        g.initial_wall = self.initial_wall
        g.wall = self.wall
        g.wall_head = self.wall_head

        g.hands = [list(h) for h in self.hands]
        g.melds = [
            [Meld(m.meld_type, m.tile, m.from_player, m.burned, m.turn_created) for m in ms]
            for ms in self.melds
        ]
        g.discards_kept = [list(ds) for ds in self.discards_kept]
        g.discard_history = list(self.discard_history)
        g.tsumogiri_history = list(self.tsumogiri_history)
        g.last_discard_was_tsumogiri = self.last_discard_was_tsumogiri

        g.baoting = list(self.baoting)
        g.has_discarded = list(self.has_discarded)
        g.any_meld_happened = self.any_meld_happened
        g.guoshou_locked = list(self.guoshou_locked)
        g.pass_lock = [set(s) for s in self.pass_lock]
        g.passed_tiles = [list(ps) for ps in self.passed_tiles]

        g.yaoji_first_seen = self.yaoji_first_seen
        g.last_discard_was_first_yaoji = self.last_discard_was_first_yaoji
        g.chongfeng_yaoji_owner = self.chongfeng_yaoji_owner
        g.zeren_yaoji_pair = self.zeren_yaoji_pair
        g.wugu_first_seen = self.wugu_first_seen
        g.last_discard_was_first_wugu = self.last_discard_was_first_wugu
        g.chongfeng_wugu_owner = self.chongfeng_wugu_owner
        g.zeren_wugu_pair = self.zeren_wugu_pair

        g.ji_tiles = set(self.ji_tiles)
        g.kaiju_flip = self.kaiju_flip
        g.first_discard_tiles = list(self.first_discard_tiles)
        g.first_discard_order = list(self.first_discard_order)
        g.total_discards = self.total_discards
        g.follow_dealer = self.follow_dealer
        g.follow_tile = self.follow_tile
        g.ji_events = list(self.ji_events)
        g._hengji_done = set(self._hengji_done)
        g._hengji_rounds = {
            sp: {"start": rnd["start"], "seats": set(rnd["seats"])}
            for sp, rnd in self._hengji_rounds.items()
        }
        g.hengji_events = list(self.hengji_events)
        g._ji_tag_of_last = list(self._ji_tag_of_last)
        g.claimed_ji = list(self.claimed_ji)
        g.captured_ji = list(self.captured_ji)
        g.repao_discard = self.repao_discard
        g.after_gang_draw = self.after_gang_draw
        g.drawn = self.drawn

        g.current_player = self.current_player
        g.phase = self.phase
        g.turn_number = self.turn_number
        g.last_drawn_tile = self.last_drawn_tile
        g.last_discard_player = self.last_discard_player
        g.last_discard_tile = self.last_discard_tile
        g.pending_kong_meld_idx = self.pending_kong_meld_idx
        g.after_kong_player = self.after_kong_player
        g.pending_claims = {k: list(v) for k, v in self.pending_claims.items()}
        g.claim_responses = dict(self.claim_responses)
        g.pending_papodou_tile = self.pending_papodou_tile
        g.pending_papodou_player = self.pending_papodou_player

        g.settlement = None
        g.last_win_events = list(getattr(self, "last_win_events", ()))
        g.last_void_player = getattr(self, "last_void_player", None)
        g.history = []
        g.record_history = False
        return g

    def to_public_state(self, viewer: int = 0, reveal_all: bool = False) -> Dict:
        """序列化当前桌面状态供 Web 前端渲染."""
        show_all = reveal_all or self.is_finished
        players_data = []
        for p in range(4):
            open_used = None if self.rules.dushan_mode else self._open_used_for(p)
            show_hand = show_all or (p == viewer)
            waits = []
            cur_sh = None
            if show_hand:
                cur_sh = shanten(self.hands[p], len(self.melds[p]))
                if sum(self.hands[p]) % 3 == 1:
                    waits = waiting_tiles(self.hands[p], len(self.melds[p]), open_used)
            players_data.append(
                {
                    "id": p,
                    "is_dealer": p == self.dealer,
                    "baoting": self.baoting[p],
                    "hand_count": sum(self.hands[p]),
                    "hand": list(self.hands[p]) if show_hand else None,
                    "melds": [m.to_dict() for m in self.melds[p]],
                    "discards": list(self.discards_kept[p]),
                    "valid_beans": count_valid_beans(self.melds[p]),
                    "waits": waits if show_hand else None,
                    "shanten": cur_sh,
                }
            )
        return {
            "phase": self.phase,
            "dealer": self.dealer,
            "current_player": self.current_player,
            "wall_remaining": self.wall_remaining,
            "turn_number": self.turn_number,
            "last_discard_player": self.last_discard_player,
            "last_discard_tile": self.last_discard_tile,
            "last_drawn_tile": self.last_drawn_tile if (show_all or self.current_player == viewer) else -1,
            "chongfeng_yaoji_owner": self.chongfeng_yaoji_owner,
            "zeren_yaoji_pair": list(self.zeren_yaoji_pair) if self.zeren_yaoji_pair else None,
            "chongfeng_wugu_owner": self.chongfeng_wugu_owner,
            "zeren_wugu_pair": list(self.zeren_wugu_pair) if self.zeren_wugu_pair else None,
            "ji_tiles": sorted(self.ji_tiles),
            "ji_tiles_cn": [tile_to_cn(t) for t in sorted(self.ji_tiles)],
            "kaiju_flip": self.kaiju_flip,
            "kaiju_flip_cn": tile_to_cn(self.kaiju_flip) if self.kaiju_flip is not None else None,
            "hengji_active": sorted(self._hengji_rounds.keys()),
            "follow_dealer": self.follow_dealer,
            "follow_tile": self.follow_tile,
            "follow_tile_cn": tile_to_cn(self.follow_tile) if self.follow_tile is not None else None,
            "ji_events": [
                {"player": p, "val": v, "tag": tg, "tile": t, "tile_cn": tile_to_cn(t)}
                for p, v, tg, t in self.ji_events
            ],
            "claimed_ji": [
                {
                    "discarder": d,
                    "claimer": c,
                    "tag": tg,
                    "is_kong": mg,
                    "tile": t,
                    "tile_cn": tile_to_cn(t),
                }
                for d, c, tg, mg, t in self.claimed_ji
            ],
            "players": players_data,
            "active_players": self.active_players(),
            "legal_actions": [a.to_dict() for a in self.get_legal_actions(viewer)],
            "settlement": self.settlement.to_dict() if self.settlement else None,
            "rules": self.rules.to_dict(),
        }
