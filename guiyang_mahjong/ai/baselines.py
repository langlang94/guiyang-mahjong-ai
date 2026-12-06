"""对照组基准 AI:
  - Lv1 GreedyShantenAI: 仅看最小向听数 + 最大即时进张 (普通初级机器人水平)
  - Lv2 GenericMahjongAI: 通用麻将 AI (具备多步效率 + 基础筋牌/现物防炮 + 牌型倾向,
                          但缺乏贵阳麻将专属的豆通行证/鸡/冲锋/责任/查叫烧鸡博弈模型)
"""

from __future__ import annotations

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
from ..tiles import NUM_TILE_TYPES, is_middle, is_terminal, suji_partners, tile_suit
from .base import ActionEval, BaseAI


def _open_used(obs: Observation) -> List[int]:
    used = [0] * NUM_TILE_TYPES
    for m in obs.melds[obs.player]:
        used[m.tile] += m.tile_count
    return used


class GreedyShantenAI(BaseAI):
    """Lv1 贪心向听 AI: 经典入门级麻将机器人."""

    name = "Lv1 贪心向听"
    level = 1

    def analyze(self, obs: Observation) -> List[ActionEval]:
        hand = obs.hand
        num_melds = len(obs.melds[obs.player])
        open_used = _open_used(obs)
        rem = obs.unseen_counts
        evals: List[ActionEval] = []

        for act in obs.legal_actions:
            if act.kind in (ACT_ZIMO, ACT_RON):
                evals.append(ActionEval(act, 100.0, win_ev=100.0, shanten_after=-1, reason="立即和牌"))
            elif act.kind in (ACT_MENDOU, ACT_PAPODOU, ACT_DIANDOU):
                evals.append(ActionEval(act, 12.0, chicken_bean_ev=12.0, reason="有杠必杠"))
            elif act.kind == ACT_BAOTING:
                evals.append(ActionEval(act, 25.0, win_ev=25.0, shanten_after=0, reason="起手报听"))
            elif act.kind == ACT_PONG:
                cur_s = shanten(hand, num_melds)
                work = list(hand)
                work[act.tile] -= 2
                # 找碰后最佳出牌的向听
                best_s = 99
                best_live = -1
                for t in range(NUM_TILE_TYPES):
                    if work[t] > 0:
                        work[t] -= 1
                        s, _, live = effective_tiles(work, num_melds + 1, rem, open_used)
                        work[t] += 1
                        if s < best_s or (s == best_s and live > best_live):
                            best_s, best_live = s, live
                score = (cur_s - best_s) * 8.0 + best_live * 0.05 - 0.5
                evals.append(ActionEval(act, score, win_ev=score, shanten_after=best_s, live_ukeire=best_live, reason="贪心碰牌"))
            elif act.kind == ACT_PASS:
                evals.append(ActionEval(act, 0.0, reason="过"))
            elif act.kind == ACT_DISCARD:
                work = list(hand)
                work[act.tile] -= 1
                s, _, live = effective_tiles(work, num_melds, rem, open_used)
                # 偏爱保留中张
                tie = 0.02 if is_terminal(act.tile) else (-0.02 if is_middle(act.tile) else 0.0)
                score = -s * 10.0 + live * 0.25 + tie
                evals.append(ActionEval(act, score, win_ev=score, shanten_after=s, live_ukeire=live, reason=f"{s}向听 进张{live}"))

        evals.sort(key=lambda e: e.total_ev, reverse=True)
        return evals


class GenericMahjongAI(BaseAI):
    """Lv2 通用麻将 AI: 具备常规效率/牌型/基础防炮能力, 但不懂贵阳鸡豆/通行证/查叫规则."""

    name = "Lv2 通用麻将AI"
    level = 2

    def _basic_tile_danger(self, obs: Observation, tile: int) -> float:
        """通用麻将基础危险度 (不区分贵阳有豆/无豆, 不计算鸡豆烧毁)."""
        me = obs.player
        danger = 0.0
        for opp in range(4):
            if opp == me:
                continue
            opp_turns = len(obs.discards[opp]) + len(obs.melds[opp])
            p_tp = 1.0 if obs.baoting[opp] else min(0.75, max(0.0, (opp_turns - 3) * 0.075 + len(obs.melds[opp]) * 0.14))
            if p_tp <= 0.05:
                continue
            if tile in obs.discards[opp]:
                d_tile = 0.04
            else:
                d_tile = 0.12 if is_middle(tile) else (0.06 if is_terminal(tile) else 0.09)
                for sp in suji_partners(tile):
                    if sp in obs.discards[opp]:
                        d_tile *= 0.65
                if obs.unseen_counts[tile] == 0:
                    d_tile *= 0.45
            danger += p_tp * d_tile * (12.0 if obs.baoting[opp] else 4.5)
        return danger

    def _eval_hand13(self, obs: Observation, hand13: List[int], num_melds: int, open_used: List[int]) -> tuple[float, int, int]:
        rem = obs.unseen_counts
        s, imp, live = effective_tiles(hand13, num_melds, rem, open_used)
        # 2步粗评估 + 基础牌型加分
        open_mask = 0
        for m in obs.melds[obs.player]:
            open_mask |= 1 << tile_suit(m.tile)

        val = -s * 6.5 + min(live, 36) * 0.28
        if s == 0:
            waits = waiting_tiles(hand13, num_melds, open_used)
            w_live = sum(rem[w] for w in waits)
            val = 6.0 + w_live * 0.85

        # 大牌倾向 (通用麻将)
        s_ddz = shanten_daduizi(hand13, num_melds, open_used)
        if s_ddz <= s + 1 and s_ddz <= 2:
            val += (3 - s_ddz) * 0.9
        if num_melds == 0:
            s_qd = shanten_qidui(hand13, 0)
            if s_qd <= s and s_qd <= 2:
                val += (3 - s_qd) * 1.1
        for su in range(3):
            s_qys = shanten_qingyise(hand13, su, num_melds, open_mask)
            if s_qys <= s + 1 and s_qys <= 2:
                val += (3 - s_qys) * 1.4
        return val, s, live

    def analyze(self, obs: Observation) -> List[ActionEval]:
        hand = obs.hand
        num_melds = len(obs.melds[obs.player])
        open_used = _open_used(obs)
        evals: List[ActionEval] = []

        for act in obs.legal_actions:
            if act.kind in (ACT_ZIMO, ACT_RON):
                evals.append(ActionEval(act, 100.0, win_ev=100.0, shanten_after=-1, reason="立即和牌"))
            elif act.kind == ACT_BAOTING:
                work = list(hand)
                work[act.tile] -= 1
                waits = waiting_tiles(work, num_melds, open_used)
                w_live = sum(obs.unseen_counts[w] for w in waits)
                score = 8.0 + w_live * 1.2
                evals.append(ActionEval(act, score, win_ev=score, shanten_after=0, live_ukeire=w_live, reason="通用报听"))
            elif act.kind in (ACT_MENDOU, ACT_PAPODOU, ACT_DIANDOU):
                # 通用 AI 不懂贵阳豆的重要性, 保守对待明杠/暗杠
                score = 3.2 if act.kind == ACT_MENDOU else (2.5 if act.kind == ACT_PAPODOU else 0.6)
                evals.append(ActionEval(act, score, chicken_bean_ev=score, reason="常规杠牌"))
            elif act.kind == ACT_PONG:
                cur_val, cur_s, _ = self._eval_hand13(obs, hand, num_melds, open_used)
                work = list(hand)
                work[act.tile] -= 2
                ou2 = list(open_used)
                ou2[act.tile] += 3
                best_after = -1e9
                best_s = 99
                best_live = 0
                for t in range(NUM_TILE_TYPES):
                    if work[t] > 0:
                        work[t] -= 1
                        v, s, live = self._eval_hand13(obs, work, num_melds + 1, ou2)
                        v -= self._basic_tile_danger(obs, t)
                        work[t] += 1
                        if v > best_after:
                            best_after, best_s, best_live = v, s, live
                # 通用麻将往往偏爱门清, 对副露有一定惩罚
                delta = best_after - cur_val - 1.2
                evals.append(ActionEval(act, delta, win_ev=delta, shanten_after=best_s, live_ukeire=best_live, reason="通用碰牌评估"))
            elif act.kind == ACT_PASS:
                evals.append(ActionEval(act, 0.0, reason="过"))
            elif act.kind == ACT_DISCARD:
                work = list(hand)
                work[act.tile] -= 1
                v, s, live = self._eval_hand13(obs, work, num_melds, open_used)
                danger = self._basic_tile_danger(obs, act.tile)
                # 若自己离听牌远, 提高防守权重
                def_w = 1.6 if s >= 2 else (1.0 if s == 1 else 0.7)
                total = v - danger * def_w
                evals.append(
                    ActionEval(
                        act,
                        total,
                        win_ev=v,
                        danger_ev=-danger * def_w,
                        shanten_after=s,
                        live_ukeire=live,
                        reason=f"{s}向听 进张{live} 风险{-danger*def_w:.1f}",
                    )
                )

        evals.sort(key=lambda e: e.total_ev, reverse=True)
        return evals
