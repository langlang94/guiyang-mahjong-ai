"""异构多风格强对抗基准机器人池 (全面适配独山规则, 用于反过拟合训练与天梯挑战):
  - RushMeldBot      (速攻碰杠流): 极致推进速度, 抢冲锋鸡/横鸡/成杠, 专门测试 AI 抗速攻与防包鸡/烧鸡能力
  - BigHandSniperBot (清一色七对狙击流): 专注做清一色/七对/龙七对/大对子高番大牌, 测试读牌避大炮能力
  - IronDefenseBot   (铁血防守查叫流): 见高危立刻兜牌保安全, 专打稳健自摸与黄庄包大牌面
"""

from __future__ import annotations

import math
from typing import List

from ..engine import (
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
    Observation,
)
from ..shanten import (
    effective_tiles,
    shanten,
    shanten_daduizi,
    shanten_qidui,
    shanten_qingyise,
    waiting_tiles,
)
from ..tiles import (
    NUM_TILE_TYPES,
    TILE_WUGU,
    TILE_YAOJI,
    is_terminal,
    tile_suit,
)
from .base import ActionEval, BaseAI
from .opponent_model import OpponentModel


def _open_used(obs: Observation) -> List[int]:
    used = [0] * NUM_TILE_TYPES
    for m in obs.melds[obs.player]:
        used[m.tile] += m.tile_count
    return used


class RushMeldBot(BaseAI):
    """异构对手 A: 速攻碰杠流 — 见冲锋/横鸡必抢、见杠必成、积极碰牌提速, 强压包鸡与烧鸡."""

    name = "异构·速攻碰杠流"
    level = 3

    def analyze(self, obs: Observation) -> List[ActionEval]:
        hand = obs.hand
        me = obs.player
        melds = obs.melds[me]
        num_melds = len(melds)
        open_used = _open_used(obs)
        rem = obs.unseen_counts
        rules = obs.rules
        ji_set = set(obs.ji_tiles)
        eff_open = None if rules.dushan_mode else open_used
        evals: List[ActionEval] = []

        for act in obs.legal_actions:
            if act.kind in (ACT_ZIMO, ACT_RON):
                evals.append(ActionEval(act, 120.0, win_ev=120.0, shanten_after=-1, reason="速攻立胡"))
            elif act.kind in (ACT_MENDOU, ACT_PAPODOU, ACT_DIANDOU):
                if obs.wall_remaining == 0:
                    evals.append(ActionEval(act, -20.0, reason="牌墙已空不开杠"))
                else:
                    evals.append(ActionEval(act, 22.0, chicken_bean_ev=22.0, reason="速攻成杠抢通行证"))
            elif act.kind == ACT_BAOTING:
                work = list(hand)
                work[act.tile] -= 1
                wl = sum(rem[w] for w in waiting_tiles(work, num_melds, eff_open))
                sc = 18.0 + wl * 1.5 if wl >= 1 else -10.0
                evals.append(ActionEval(act, sc, win_ev=sc, shanten_after=0, live_ukeire=wl, reason="速攻报听"))
            elif act.kind == ACT_PONG:
                cur_s = shanten(hand, num_melds)
                work = list(hand)
                work[act.tile] -= 2
                ou2 = list(open_used)
                ou2[act.tile] += 3
                eo2 = None if rules.dushan_mode else ou2
                best_s = 99
                best_live = -1
                for t in range(NUM_TILE_TYPES):
                    if work[t] > 0:
                        work[t] -= 1
                        s, _, live = effective_tiles(work, num_melds + 1, rem, eo2)
                        work[t] += 1
                        if s < best_s or (s == best_s and live > best_live):
                            best_s, best_live = s, live
                is_ck = (act.tile in ji_set) if rules.dushan_mode else (
                    act.tile == TILE_YAOJI or (rules.enable_wugu_chicken and act.tile == TILE_WUGU)
                )
                sc = (cur_s - best_s) * 9.0 + (6.0 if is_ck else 0.0) + (3.5 if best_s == 0 else 0.0) + best_live * 0.08 + 0.4
                evals.append(ActionEval(act, sc, win_ev=sc, shanten_after=best_s, live_ukeire=best_live, reason="积极碰牌提速"))
            elif act.kind == ACT_PASS:
                evals.append(ActionEval(act, 0.0, reason="过"))
            elif act.kind == ACT_DISCARD:
                work = list(hand)
                work[act.tile] -= 1
                s, _, live = effective_tiles(work, num_melds, rem, eff_open)
                sc = -s * 12.0 + math.log1p(live) * 2.4
                if rules.dushan_mode:
                    if not obs.first_discard_done[me] and rules.baojiao_auto and s == 0:
                        sc += 10.0
                    jtag = obs.ji_name_if_discarded(me, act.tile)
                    if jtag == "冲锋鸡" and obs.wall_remaining >= 22:
                        sc += 5.5
                    elif jtag == "横鸡" and obs.wall_remaining >= 20:
                        sc += 3.5
                elif rules.enable_chongfeng_chicken:
                    if act.tile == TILE_YAOJI and obs.chongfeng_yaoji_owner == -1 and obs.wall_remaining >= 22:
                        sc += 5.0
                    elif rules.enable_wugu_chicken and act.tile == TILE_WUGU and obs.chongfeng_wugu_owner == -1 and obs.wall_remaining >= 22:
                        sc += 7.0
                if hand[act.tile] == 3:
                    sc -= 1.8
                elif hand[act.tile] == 2:
                    sc -= 0.45
                if is_terminal(act.tile):
                    sc += 0.1
                evals.append(ActionEval(act, sc, win_ev=sc, shanten_after=s, live_ukeire=live, reason=f"速攻 {s}向听 进张{live}"))

        evals.sort(key=lambda e: e.total_ev, reverse=True)
        return evals


class BigHandSniperBot(BaseAI):
    """异构对手 B: 清一色/七对/大对子狙击流 — 专攻高番大牌自带通行证, 考验对手清一色读牌防炮."""

    name = "异构·大牌狙击流"
    level = 3

    def _target_suit(self, hand: List[int], melds) -> int:
        meld_suits = set(tile_suit(m.tile) for m in melds)
        if len(meld_suits) > 1:
            return -1
        if len(meld_suits) == 1:
            return next(iter(meld_suits))
        suit_cnt = [sum(hand[s * 9 : s * 9 + 9]) for s in range(3)]
        best_s = max(range(3), key=lambda s: suit_cnt[s])
        return best_s if suit_cnt[best_s] >= 7 else -1

    def _eval_hand(self, obs: Observation, work: List[int], num_melds: int, open_used: List[int], melds) -> tuple[float, int, int]:
        rem = obs.unseen_counts
        eff_open = None if obs.rules.dushan_mode else open_used
        s_std, _, live = effective_tiles(work, num_melds, rem, eff_open)
        s_ddz = shanten_daduizi(work, num_melds, open_used)
        s_qd = shanten_qidui(work, num_melds) if num_melds == 0 else 99
        open_mask = 0
        for m in melds:
            open_mask |= 1 << tile_suit(m.tile)
        t_suit = self._target_suit(work, melds)
        s_qys = shanten_qingyise(work, t_suit, num_melds, open_mask) if t_suit >= 0 else 99

        score = -s_std * 6.0 + math.log1p(live) * 1.4
        if s_qys <= 3:
            score = max(score, -s_qys * 7.2 + 9.5 + sum(work[t_suit * 9 : t_suit * 9 + 9]) * 0.45)
        if s_qd <= 2:
            dragons = sum(1 for c in work if c == 4)
            score = max(score, -s_qd * 7.0 + 7.5 + dragons * 3.5)
        if s_ddz <= 2:
            score = max(score, -s_ddz * 6.8 + 5.0)
        if s_std == 0:
            waits = waiting_tiles(work, num_melds, eff_open)
            w_live = sum(rem[w] for w in waits)
            score += 4.0 + w_live * 0.4
        return score, min(s_std, s_qd), live

    def analyze(self, obs: Observation) -> List[ActionEval]:
        hand = obs.hand
        melds = obs.melds[obs.player]
        num_melds = len(melds)
        open_used = _open_used(obs)
        t_suit = self._target_suit(hand, melds)
        evals: List[ActionEval] = []

        for act in obs.legal_actions:
            if act.kind in (ACT_ZIMO, ACT_RON):
                evals.append(ActionEval(act, 120.0, win_ev=120.0, shanten_after=-1, reason="大牌胡牌"))
            elif act.kind == ACT_MENDOU:
                if obs.wall_remaining == 0 or (num_melds == 0 and shanten_qidui(hand, 0) <= 2):
                    evals.append(ActionEval(act, -5.0, reason="保留龙七对/防空墙杠"))
                else:
                    evals.append(ActionEval(act, 16.0, chicken_bean_ev=16.0, reason="成暗杠"))
            elif act.kind in (ACT_PAPODOU, ACT_DIANDOU):
                if obs.wall_remaining == 0 or (t_suit >= 0 and tile_suit(act.tile) != t_suit):
                    evals.append(ActionEval(act, -4.0, reason="不破清一色/防空墙杠"))
                else:
                    evals.append(ActionEval(act, 14.0, chicken_bean_ev=14.0, reason="大牌成杠"))
            elif act.kind == ACT_BAOTING:
                work = list(hand)
                work[act.tile] -= 1
                wl = sum(obs.unseen_counts[w] for w in waiting_tiles(work, num_melds, open_used))
                evals.append(ActionEval(act, 16.0 + wl if wl >= 2 else -8.0, shanten_after=0, reason="报听"))
            elif act.kind == ACT_PONG:
                if num_melds == 0 and shanten_qidui(hand, 0) <= 1:
                    evals.append(ActionEval(act, -6.0, reason="保留七对不碰"))
                    continue
                if t_suit >= 0 and tile_suit(act.tile) != t_suit:
                    evals.append(ActionEval(act, -8.0, reason="非目标清一色花色不碰"))
                    continue
                cur_sc, _, _ = self._eval_hand(obs, hand, num_melds, open_used, melds)
                work = list(hand)
                work[act.tile] -= 2
                ou2 = list(open_used)
                ou2[act.tile] += 3
                best_after = -1e9
                best_s = 99
                for d in range(NUM_TILE_TYPES):
                    if work[d] > 0:
                        work[d] -= 1
                        sc2, s2, _ = self._eval_hand(obs, work, num_melds + 1, ou2, melds)
                        work[d] += 1
                        if sc2 > best_after:
                            best_after, best_s = sc2, s2
                evals.append(ActionEval(act, best_after - cur_sc + 1.5, shanten_after=best_s, reason="清一色/大对碰牌"))
            elif act.kind == ACT_PASS:
                evals.append(ActionEval(act, 0.0, reason="过"))
            elif act.kind == ACT_DISCARD:
                work = list(hand)
                work[act.tile] -= 1
                sc, s, live = self._eval_hand(obs, work, num_melds, open_used, melds)
                if t_suit >= 0 and tile_suit(act.tile) != t_suit:
                    sc += 2.2
                evals.append(ActionEval(act, sc, win_ev=sc, shanten_after=s, live_ukeire=live, reason=f"狙击大牌 {s}向听"))

        evals.sort(key=lambda e: e.total_ev, reverse=True)
        return evals


class IronDefenseBot(BaseAI):
    """异构对手 C: 铁血防守查叫流 — 极低放炮率, 见威胁立即兜牌安全打法."""

    name = "异构·铁血防守流"
    level = 3

    def __init__(self) -> None:
        self.opp_model = OpponentModel(use_neural=False)

    def analyze(self, obs: Observation) -> List[ActionEval]:
        from .ev_engine import GuiyangExpertEVAI
        base_ai = GuiyangExpertEVAI(use_neural_opp=False, load_tuned=False)
        evals = base_ai.analyze(obs)
        adjusted: List[ActionEval] = []
        for e in evals:
            extra_def = e.danger_ev * 1.25
            if e.action.kind == ACT_PONG and e.shanten_after >= 1 and obs.wall_remaining <= 28:
                extra_def -= 1.8
            adjusted.append(
                ActionEval(
                    action=e.action,
                    total_ev=e.total_ev + extra_def,
                    win_ev=e.win_ev,
                    chicken_bean_ev=e.chicken_bean_ev,
                    danger_ev=e.danger_ev + extra_def,
                    shanten_after=e.shanten_after,
                    live_ukeire=e.live_ukeire,
                    reason=f"铁血防守 | {e.reason}",
                )
            )
        adjusted.sort(key=lambda x: x.total_ev, reverse=True)
        return adjusted
