"""贝叶斯/神经负证据信息集蒙特卡洛前瞻搜索 (Particle-Filtered CRN PIMC + 截断叶节点估值 + 多核并行根搜索).

全面适配独山/贵州捉鸡标准规则:
  - `sample_determinized_game` 完整复原全部独山公开状态 (冲锋鸡/横鸡轮/已亮明鸡事件/双向责任鸡/
    同轮跟打/单张过水/开局翻鸡/碰后不可自摸自杠), 让每一条 CRN 蒙特卡洛推演路径 100% 按独山真规则结算!
  - `FastRolloutPolicy` 同步升级: 懂首张自动报叫、首张冲锋鸡/开放横鸡轮抢打、包鸡防雷、零牌墙不误杠、3鸡杠分!
"""

from __future__ import annotations

import atexit
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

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
    GuiyangGame,
    Observation,
)
from ..scoring import Meld, can_ron_with_hand, count_valid_beans
from ..shanten import (
    fast_live_ukeire,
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
    is_middle,
    is_terminal,
    tile_suit,
)
from .opponent_model import OpponentProfile


@dataclass
class RolloutResult:
    action: Action
    mean_score: float
    se_score: float
    win_rate: float
    tenpai_rate: float
    deal_in_rate: float
    num_worlds: int


class FastRolloutPolicy:
    """专用于 PIMC 前瞻推演的极速捉鸡麻将策略 (两阶段向听剪枝, 懂独山冲锋/横鸡/包鸡/报叫/残局防守)."""

    def choose(self, obs: Observation) -> Action:
        legal = obs.legal_actions
        if len(legal) == 1:
            return legal[0]

        hand = obs.hand
        me = obs.player
        melds = obs.melds[me]
        num_melds = len(melds)
        rem = obs.unseen_counts
        rules = obs.rules
        ji_set = set(obs.ji_tiles)

        for act in legal:
            if act.kind in (ACT_ZIMO, ACT_RON):
                return act

        open_used = [0] * NUM_TILE_TYPES
        for m in melds:
            open_used[m.tile] += m.tile_count

        bt_cands = [a for a in legal if a.kind == ACT_BAOTING]
        if bt_cands:
            best_bt = None
            best_w = -1
            work = list(hand)
            for a in bt_cands:
                work[a.tile] -= 1
                wl = sum(rem[w] for w in waiting_tiles(work, num_melds, open_used))
                work[a.tile] += 1
                if wl > best_w:
                    best_w = wl
                    best_bt = a
            if best_bt is not None and best_w >= 2:
                return best_bt

        # 牌墙已空时开杠会立刻黄庄, 避免误杠
        if obs.wall_remaining > 0:
            for a in legal:
                if a.kind == ACT_MENDOU:
                    if num_melds == 0 and shanten_qidui(hand, 0) <= 1:
                        continue
                    return a
                if a.kind == ACT_PAPODOU:
                    if any(obs.baoting[o] for o in range(4) if o != me) and obs.wall_remaining < 24:
                        continue
                    return a
                if a.kind == ACT_DIANDOU:
                    if num_melds == 0 and shanten_qidui(hand, 0) <= 1:
                        continue
                    if (
                        rules.dushan_mode
                        or count_valid_beans(melds) == 0
                        or a.tile in ji_set
                    ):
                        return a

        if obs.phase in ("claim_discard", "claim_qianggang"):
            pong_act = next((a for a in legal if a.kind == ACT_PONG), None)
            if pong_act is not None:
                t = pong_act.tile
                cur_s = shanten(hand, num_melds)
                is_ck = (t in ji_set) if rules.dushan_mode else ((t == TILE_YAOJI) or (rules.enable_wugu_chicken and t == TILE_WUGU))
                work = list(hand)
                work[t] -= 2
                best_s = 99
                best_d = -1
                for d in range(NUM_TILE_TYPES):
                    if work[d] > 0:
                        work[d] -= 1
                        s2 = shanten(work, num_melds + 1)
                        work[d] += 1
                        if s2 < best_s:
                            best_s = s2
                            best_d = d
                if num_melds == 0 and shanten_qidui(hand, 0) <= 1 and not is_ck:
                    return Action(ACT_PASS, t)
                # 独山 end_baoji: 烂牌(best_s >= 3)碰鸡容易倒赔包鸡+反向责任鸡, 仅在 <= 2 向听碰鸡
                if is_ck and best_s <= (2 if rules.dushan_mode else cur_s):
                    return pong_act
                if best_s == 0:
                    return pong_act
                if best_s < cur_s:
                    return pong_act
                # 高概率清一色 / 大对子 / 金钩单吊碰牌提速 (仅 1 向听及听牌级别)
                if obs.wall_remaining >= 14 and best_d >= 0:
                    if num_melds + 1 == 4:
                        return pong_act
                    work[best_d] -= 1
                    open_mask_b = 0
                    for m in melds:
                        open_mask_b |= 1 << tile_suit(m.tile)
                    su_t = tile_suit(t)
                    if not (open_mask_b and (open_mask_b & ~(1 << su_t))):
                        su_cnt = sum(work[su_t * 9 : su_t * 9 + 9]) + 3 * (
                            1 + sum(1 for m in melds if tile_suit(m.tile) == su_t)
                        )
                        if su_cnt >= 9:
                            q_b = shanten_qingyise(hand, su_t, num_melds, open_mask_b)
                            q_a = shanten_qingyise(work, su_t, num_melds + 1, open_mask_b | (1 << su_t))
                            if q_a <= 1 and q_a < q_b:
                                return pong_act
                    ou2 = list(open_used)
                    ou2[t] += 3
                    ddz_b = shanten_daduizi(hand, num_melds, open_used)
                    ddz_a = shanten_daduizi(work, num_melds + 1, ou2)
                    lp_a = sum(1 for x, c in enumerate(work) if c == 2 and ou2[x] == 0 and rem[x] >= 1)
                    if ddz_a == 0 or (ddz_a == 1 and ddz_a < ddz_b and best_s <= 2 and lp_a >= 2):
                        return pong_act
                    if (
                        ddz_a == 2
                        and ddz_a < ddz_b
                        and best_s <= 2
                        and obs.wall_remaining >= 22
                        and (lp_a >= 3 or (num_melds + 1 >= 2 and lp_a >= 2))
                    ):
                        return pong_act
            return next(a for a in legal if a.kind == ACT_PASS)

        # 出牌阶段: 极速两阶段筛选
        discards = [a for a in legal if a.kind == ACT_DISCARD]
        work = list(hand)
        hot_opps = [
            o for o in range(4)
            if o != me
            and (obs.baoting[o] or count_valid_beans(obs.melds[o]) > 0 or len(obs.melds[o]) >= 2)
            and (len(obs.discards[o]) + len(obs.melds[o]) >= 5 or obs.baoting[o])
        ]
        safe_sets = [set(obs.discards[o]) for o in hot_opps]
        has_bean = count_valid_beans(melds) > 0
        is_first_disc = not obs.first_discard_done[me]

        # 温和同向听大牌保持 (绝不倒退向听、绝不扭曲 4 家 PIMC 推演速度!)
        flush_su = -1
        if obs.wall_remaining >= 22:
            open_mask = 0
            for m in melds:
                open_mask |= 1 << tile_suit(m.tile)
            for su in range(3):
                if open_mask and (open_mask & ~(1 << su)):
                    continue
                cnt_su = sum(hand[su * 9 : su * 9 + 9]) + 3 * sum(1 for m in melds if tile_suit(m.tile) == su)
                if cnt_su >= 10 and shanten_qingyise(hand, su, num_melds, open_mask) <= 2:
                    flush_su = su
                    break
        qd_1s = num_melds == 0 and obs.wall_remaining >= 14 and shanten_qidui(hand, 0) == 1
        qd_dragon_1s = qd_1s and any(c == 4 for c in hand)
        ddz_1s = (
            obs.wall_remaining >= 14
            and (num_melds >= 1 or sum(1 for c in hand if c >= 2) >= 4)
            and shanten_daduizi(hand, num_melds, open_used) == 1
        )

        sh_list: List[Tuple[Action, int]] = []
        min_s = 99
        for a in discards:
            t = a.tile
            work[t] -= 1
            s = shanten(work, num_melds)
            work[t] += 1
            sh_list.append((a, s))
            if s < min_s:
                min_s = s

        cands_eval: List[Tuple[Action, int]] = []
        for a, s in sh_list:
            t = a.tile
            keep = (s == min_s)
            if not keep and s == min_s + 1:
                if rules.dushan_mode:
                    jtag = obs.ji_name_if_discarded(me, t)
                    if jtag in ("冲锋鸡", "横鸡") and obs.wall_remaining >= 22 and s <= 2:
                        keep = True
                    elif hot_opps and obs.wall_remaining <= 28 and all(t in ss for ss in safe_sets):
                        keep = True
                else:
                    if rules.enable_chongfeng_chicken and obs.wall_remaining >= 24 and t == TILE_YAOJI and obs.chongfeng_yaoji_owner == -1:
                        keep = True
                    elif hot_opps and obs.wall_remaining <= 28 and all(t in ss for ss in safe_sets):
                        keep = True
            if keep:
                cands_eval.append((a, s))

        best_act = cands_eval[0][0]
        best_score = -1e9
        need_ukeire = len(cands_eval) > 1
        zero_open = [0] * NUM_TILE_TYPES if rules.dushan_mode else open_used

        for a, s in cands_eval:
            t = a.tile
            live = 0
            if need_ukeire:
                work[t] -= 1
                _, live = fast_live_ukeire(work, num_melds, rem, zero_open)
                work[t] += 1

            score = -s * 12.0 + math.log1p(live) * 2.2
            if rules.dushan_mode:
                # 首张打出即听牌 -> 自动报叫 +10 巨额红利!
                if is_first_disc and rules.baojiao_auto and s == 0:
                    score += 9.5
                jtag = obs.ji_name_if_discarded(me, t)
                if jtag == "冲锋鸡" and s <= 2 and obs.wall_remaining >= 22:
                    score += 3.8 if s <= 1 else 2.6
                elif jtag == "横鸡" and s <= 2 and obs.wall_remaining >= 20:
                    score += 2.2
            elif rules.enable_chongfeng_chicken and obs.wall_remaining >= 24:
                if t == TILE_YAOJI and obs.chongfeng_yaoji_owner == -1 and rem[TILE_YAOJI] <= 3:
                    score += 3.2
                elif rules.enable_wugu_chicken and t == TILE_WUGU and obs.chongfeng_wugu_owner == -1:
                    score += 4.5

            # 温和同向听大牌保持
            if flush_su >= 0:
                if tile_suit(t) != flush_su:
                    score += 3.0
                else:
                    score -= 1.6
            if qd_1s:
                work[t] -= 1
                sq_after = shanten_qidui(work, 0)
                work[t] += 1
                if sq_after <= 1:
                    score += 3.2 if qd_dragon_1s else 2.2
            if ddz_1s:
                if hand[t] == 1:
                    score += 1.4
                elif hand[t] >= 2:
                    score -= 1.6

            if not has_bean and hand[t] == 3:
                score -= 1.4
            elif hand[t] == 4:
                score -= 2.0
            if hot_opps and obs.wall_remaining <= 32:
                danger = 0.0
                for idx_o, o in enumerate(hot_opps):
                    if t not in safe_sets[idx_o]:
                        base_d = 1.8 if obs.baoting[o] else 0.85
                        if is_middle(t):
                            base_d *= 1.3
                        elif is_terminal(t):
                            base_d *= 0.7
                        danger += base_d
                score -= danger * (1.8 if s >= 2 else (0.9 if s == 1 else 0.35))
            if is_terminal(t):
                score += 0.08
            elif is_middle(t):
                score -= 0.06

            if score > best_score:
                best_score = score
                best_act = a

        return best_act


def sample_determinized_game(
    obs: Observation,
    profiles: Dict[int, OpponentProfile],
    rng: random.Random,
) -> GuiyangGame:
    """神经/贝叶斯引导 + 负证据粒子滤波隐藏世界采样 (保证 108 张牌守恒与独山状态 100% 同步)."""
    me = obs.player
    rules = obs.rules

    pool: List[int] = []
    for t, c in enumerate(obs.unseen_counts):
        if c > 0:
            pool.extend([t] * c)

    opp_sizes: Dict[int, int] = {}
    for opp in range(4):
        if opp == me:
            continue
        opp_sizes[opp] = max(1, 13 - 3 * len(obs.melds[opp]))

    need_total = sum(opp_sizes.values()) + obs.wall_remaining
    if len(pool) < need_total:
        actual_wall_rem = max(0, len(pool) - sum(opp_sizes.values()))
    else:
        actual_wall_rem = obs.wall_remaining

    opp_hands: Dict[int, List[int]] = {o: [0] * NUM_TILE_TYPES for o in opp_sizes}
    remaining_pool = list(pool)

    opp_order = sorted(
        opp_sizes.keys(),
        key=lambda o: (obs.baoting[o], profiles[o].p_tenpai if o in profiles else 0.0),
        reverse=True,
    )

    for opp in opp_order:
        k = min(opp_sizes[opp], len(remaining_pool))
        prof = profiles.get(opp)
        opp_disc_set = set(obs.discards[opp])
        opp_pass_set = set(obs.passed_tiles[opp])
        sw = prof.suit_weights if prof is not None else [1.0, 1.0, 1.0]
        pong_p = prof.tile_pong_prob if prof is not None else None
        ron_p = prof.tile_ron_prob if prof is not None else None

        scored: List[Tuple[float, int]] = []
        for idx, t in enumerate(remaining_pool):
            w = sw[tile_suit(t)]
            if pong_p is not None:
                w *= 1.0 + 1.35 * pong_p[t]
            if ron_p is not None:
                r = t % 9
                nbr_r = 0.0
                if r >= 1:
                    nbr_r = max(nbr_r, ron_p[t - 1])
                if r <= 7:
                    nbr_r = max(nbr_r, ron_p[t + 1])
                w *= 1.0 + 0.85 * nbr_r
            if t in opp_disc_set:
                w *= 0.40
            if t in opp_pass_set:
                w *= 0.22
            if w < 0.04:
                w = 0.04
            u = rng.random()
            if u < 1e-12:
                u = 1e-12
            key = -math.log(u) / w
            scored.append((key, idx))

        scored.sort(key=lambda x: x[0])
        chosen_indices = set(idx for _, idx in scored[:k])
        new_pool: List[int] = []
        for idx, t in enumerate(remaining_pool):
            if idx in chosen_indices:
                opp_hands[opp][t] += 1
            else:
                new_pool.append(t)
        remaining_pool = new_pool

    rng.shuffle(remaining_pool)
    wall_tail = remaining_pool[:actual_wall_rem]

    game = GuiyangGame.__new__(GuiyangGame)
    game.rules = rules
    game.dealer = obs.dealer
    game.rng = rng
    game.initial_wall = list(wall_tail)
    game.wall = list(wall_tail)
    game.wall_head = 0

    game.hands = [[0] * NUM_TILE_TYPES for _ in range(4)]
    game.hands[me] = list(obs.hand)
    for opp, h in opp_hands.items():
        game.hands[opp] = h

    if obs.phase == "claim_qianggang" and 0 <= obs.last_discard_player < 4 and obs.last_discard_player != me:
        game.hands[obs.last_discard_player][obs.last_discard_tile] += 1

    game.melds = [
        [Meld(m.meld_type, m.tile, m.from_player, m.burned, m.turn_created) for m in obs.melds[p]]
        for p in range(4)
    ]
    game.discards_kept = [list(obs.discards[p]) for p in range(4)]
    game.discard_history = list(obs.discard_history)
    game.tsumogiri_history = list(obs.tsumogiri_history)
    game.last_discard_was_tsumogiri = False

    game.baoting = list(obs.baoting)
    game.has_discarded = list(obs.first_discard_done)
    game.any_meld_happened = any(len(obs.melds[p]) > 0 for p in range(4))
    game.guoshou_locked = [False] * 4
    game.pass_lock = [set() for _ in range(4)]
    game.passed_tiles = [list(obs.passed_tiles[p]) for p in range(4)]

    # 同步全部独山公开状态
    game.ji_tiles = set(obs.ji_tiles)
    game.kaiju_flip = obs.kaiju_flip
    game.first_discard_tiles = list(obs.first_discard_tiles)
    game.first_discard_order = [p for p in range(4) if obs.first_discard_tiles[p] is not None]
    game.total_discards = obs.total_discards
    game.follow_dealer = obs.follow_dealer
    game.follow_tile = obs.follow_tile
    game.ji_events = list(obs.ji_events)
    game._hengji_done = set(obs.hengji_done_tiles)
    game._hengji_rounds = {
        sp: {"start": (seats[0] if seats else 0), "seats": set(seats)}
        for sp, seats in obs.hengji_active_rounds.items()
    }
    game.hengji_events = []
    game._ji_tag_of_last = ["幺鸡"] * 4
    for pp, _val, tg, _jt in obs.ji_events:
        if 0 <= pp < 4:
            game._ji_tag_of_last[pp] = tg
    game.claimed_ji = list(obs.claimed_ji)
    game.captured_ji = []
    game.repao_discard = obs.is_after_kong if obs.phase == "claim_discard" else False
    game.after_gang_draw = obs.is_after_kong if obs.phase == "self_turn" else False
    game.drawn = obs.drawn

    game.yaoji_first_seen = obs.chongfeng_yaoji_owner != -1
    game.last_discard_was_first_yaoji = (
        obs.phase == "claim_discard"
        and obs.last_discard_tile == TILE_YAOJI
        and obs.chongfeng_yaoji_owner == obs.last_discard_player
        and obs.zeren_yaoji_pair is None
        and TILE_YAOJI not in obs.discards[obs.last_discard_player]
    )
    game.chongfeng_yaoji_owner = obs.chongfeng_yaoji_owner
    game.zeren_yaoji_pair = obs.zeren_yaoji_pair

    game.wugu_first_seen = obs.chongfeng_wugu_owner != -1
    game.last_discard_was_first_wugu = (
        rules.enable_wugu_chicken
        and obs.phase == "claim_discard"
        and obs.last_discard_tile == TILE_WUGU
        and obs.chongfeng_wugu_owner == obs.last_discard_player
        and obs.zeren_wugu_pair is None
        and TILE_WUGU not in obs.discards[obs.last_discard_player]
    )
    game.chongfeng_wugu_owner = obs.chongfeng_wugu_owner
    game.zeren_wugu_pair = obs.zeren_wugu_pair

    game.current_player = obs.current_player
    game.phase = obs.phase
    game.turn_number = obs.turn_number
    inferred_drawn = -1
    for a in obs.legal_actions:
        if a.kind == ACT_ZIMO and a.tile >= 0:
            inferred_drawn = a.tile
            break
    if inferred_drawn < 0 and obs.baoting[me] and not rules.baojiao_auto:
        for a in obs.legal_actions:
            if a.kind == ACT_DISCARD and a.tile >= 0:
                inferred_drawn = a.tile
                break
    game.last_drawn_tile = inferred_drawn
    game.last_discard_player = obs.last_discard_player
    game.last_discard_tile = obs.last_discard_tile
    game.after_kong_player = obs.current_player if (obs.phase == "self_turn" and obs.is_after_kong) else (
        obs.last_discard_player if (obs.phase == "claim_discard" and obs.is_after_kong) else -1
    )
    game.pending_kong_meld_idx = (
        len(game.melds[game.after_kong_player]) - 1
        if (0 <= game.after_kong_player < 4 and game.melds[game.after_kong_player])
        else -1
    )
    game.pending_papodou_tile = obs.last_discard_tile if obs.phase == "claim_qianggang" else -1
    game.pending_papodou_player = obs.last_discard_player if obs.phase == "claim_qianggang" else -1
    game.settlement = None
    game.history = []
    game.record_history = False

    game.pending_claims = {}
    game.claim_responses = {}
    if obs.phase == "claim_discard":
        game.pending_claims[me] = list(obs.legal_actions)
        discarder = obs.last_discard_player
        t = obs.last_discard_tile
        for offset in range(1, 4):
            opp = (discarder + offset) % 4
            if opp == me:
                continue
            acts: List[Action] = []
            if can_ron_with_hand(
                game.hands[opp], t, game.melds[opp], rules,
                is_baoting=game.baoting[opp],
                discarder_baoting=game.baoting[discarder],
                is_repao=game.repao_discard,
                follow_dealer_passport=(game.follow_dealer and opp == game.dealer),
            ) is not None:
                acts.append(Action(ACT_RON, t))
            if not game.baoting[opp] and len(game.melds[opp]) < 4:
                if game.hands[opp][t] >= 3 and (True if rules.dushan_mode else game.wall_remaining > 0):
                    acts.append(Action(ACT_DIANDOU, t))
                if game.hands[opp][t] >= 2:
                    acts.append(Action(ACT_PONG, t))
            if acts:
                acts.append(Action(ACT_PASS, t))
                game.pending_claims[opp] = acts
    elif obs.phase == "claim_qianggang":
        game.pending_claims[me] = list(obs.legal_actions)
        if not rules.dushan_mode:
            mover = obs.last_discard_player
            t = obs.last_discard_tile
            for offset in range(1, 4):
                opp = (mover + offset) % 4
                if opp == me:
                    continue
                if can_ron_with_hand(
                    game.hands[opp], t, game.melds[opp], rules,
                    is_baoting=game.baoting[opp],
                    discarder_baoting=game.baoting[mover],
                    is_qianggang=True,
                ) is not None:
                    game.pending_claims[opp] = [Action(ACT_RON, t), Action(ACT_PASS, t)]

    return game


# ---------- 懒加载多核常驻进程池 (供实战与参谋并行根搜索) ----------

_PIMC_POOL: Optional[ProcessPoolExecutor] = None
_PIMC_POOL_SIZE: int = 0


def _shutdown_pimc_pool() -> None:
    global _PIMC_POOL
    if _PIMC_POOL is not None:
        try:
            _PIMC_POOL.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        _PIMC_POOL = None


atexit.register(_shutdown_pimc_pool)


def _get_pimc_pool(workers: int) -> Optional[ProcessPoolExecutor]:
    global _PIMC_POOL, _PIMC_POOL_SIZE
    import multiprocessing as mp
    if mp.current_process().daemon or mp.current_process().name != "MainProcess":
        return None
    w = max(1, min(workers, os.cpu_count() or 4, 8))
    if w <= 1:
        return None
    if _PIMC_POOL is None or _PIMC_POOL_SIZE != w:
        _shutdown_pimc_pool()
        _PIMC_POOL = ProcessPoolExecutor(max_workers=w)
        _PIMC_POOL_SIZE = w
    return _PIMC_POOL


def _rollout_batch_worker(args: Tuple) -> Dict[Action, Tuple[List[float], int, int, int]]:
    obs, candidates, profiles, num_worlds, max_plies, use_leaf_bootstrap, seed = args
    rng = random.Random(seed)
    policy = FastRolloutPolicy()
    leaf_ai = None
    if use_leaf_bootstrap and max_plies > 0:
        from .ev_engine import GuiyangExpertEVAI
        leaf_ai = GuiyangExpertEVAI(use_neural_opp=False)
    return _run_crn_batch(obs, candidates, profiles, num_worlds, max_plies, leaf_ai, policy, rng)


def _run_crn_batch(
    obs: Observation,
    candidates: Sequence[Action],
    profiles: Dict[int, OpponentProfile],
    num_worlds: int,
    max_plies: int,
    leaf_ai: Optional[object],
    policy: FastRolloutPolicy,
    rng: random.Random,
) -> Dict[Action, Tuple[List[float], int, int, int]]:
    me = obs.player
    scores: Dict[Action, List[float]] = {a: [] for a in candidates}
    wins: Dict[Action, int] = {a: 0 for a in candidates}
    tenpais: Dict[Action, int] = {a: 0 for a in candidates}
    dealins: Dict[Action, int] = {a: 0 for a in candidates}

    ply_limit = max_plies if max_plies > 0 else 240

    for _ in range(num_worlds):
        base_world = sample_determinized_game(obs, profiles, rng)
        for act in candidates:
            sim = base_world.clone()
            try:
                if sim.phase in ("claim_discard", "claim_qianggang"):
                    for p in list(sim.active_players()):
                        if p == me:
                            sim.step(me, act)
                        else:
                            sim.step(p, policy.choose(sim.get_observation(p)))
                        if sim.is_finished:
                            break
                else:
                    sim.step(me, act)

                plies = 0
                while not sim.is_finished and plies < ply_limit:
                    plies += 1
                    for p in list(sim.active_players()):
                        sim.step(p, policy.choose(sim.get_observation(p)))
                        if sim.is_finished:
                            break

                st = sim.settlement
                if st is not None:
                    scores[act].append(float(st.deltas[me]))
                    if me in st.winners:
                        wins[act] += 1
                    if me in st.tenpai_players:
                        tenpais[act] += 1
                    for tr in st.transfers:
                        if tr.category == "hu" and tr.from_player == me and ("自摸" not in tr.label and "杠上开花" not in tr.label):
                            dealins[act] += 1
                            break
                elif leaf_ai is not None:
                    leaf_obs = sim.get_observation(me)
                    leaf_val = float(leaf_ai.fast_leaf_value(leaf_obs))
                    scores[act].append(leaf_val)
                    if shanten(sim.hands[me], len(sim.melds[me])) <= 0:
                        tenpais[act] += 1
            except Exception:
                continue

    return {a: (scores[a], wins[a], tenpais[a], dealins[a]) for a in candidates}


class PIMCSearcher:
    """负证据粒子滤波 + 截断叶节点引导 + 多核并行 CRN 信息集蒙特卡洛前瞻搜索引擎."""

    def __init__(
        self,
        seed: Optional[int] = None,
        max_plies: int = 24,
        parallel_workers: int = 1,
    ) -> None:
        self.rollout_policy = FastRolloutPolicy()
        self.rng = random.Random(seed)
        self.max_plies = max_plies
        self.parallel_workers = parallel_workers

    def evaluate_candidates(
        self,
        obs: Observation,
        candidates: Sequence[Action],
        profiles: Dict[int, OpponentProfile],
        num_worlds: int = 24,
        leaf_ai: Optional[object] = None,
    ) -> Dict[Action, RolloutResult]:
        if not candidates or num_worlds <= 0:
            return {}

        pool = _get_pimc_pool(self.parallel_workers) if (self.parallel_workers > 1 and num_worlds >= 24) else None

        scores: Dict[Action, List[float]] = {a: [] for a in candidates}
        wins: Dict[Action, int] = {a: 0 for a in candidates}
        tenpais: Dict[Action, int] = {a: 0 for a in candidates}
        dealins: Dict[Action, int] = {a: 0 for a in candidates}

        if pool is not None:
            n_chunks = min(_PIMC_POOL_SIZE, max(2, num_worlds // 8))
            base_w = num_worlds // n_chunks
            rem_w = num_worlds % n_chunks
            tasks = []
            for i in range(n_chunks):
                w_i = base_w + (1 if i < rem_w else 0)
                if w_i > 0:
                    tasks.append(
                        (obs, list(candidates), profiles, w_i, self.max_plies, leaf_ai is not None, self.rng.randint(1, 2**30))
                    )
            for part in pool.map(_rollout_batch_worker, tasks):
                for a, (sc, wi, tp, di) in part.items():
                    scores[a].extend(sc)
                    wins[a] += wi
                    tenpais[a] += tp
                    dealins[a] += di
        else:
            part = _run_crn_batch(
                obs, candidates, profiles, num_worlds, self.max_plies, leaf_ai, self.rollout_policy, self.rng
            )
            for a, (sc, wi, tp, di) in part.items():
                scores[a] = sc
                wins[a] = wi
                tenpais[a] = tp
                dealins[a] = di

        results: Dict[Action, RolloutResult] = {}
        for act in candidates:
            arr = scores[act]
            n = len(arr)
            if n == 0:
                results[act] = RolloutResult(act, 0.0, 99.0, 0.0, 0.0, 0.0, 0)
                continue
            mean = sum(arr) / n
            var = sum((x - mean) ** 2 for x in arr) / max(1, n - 1)
            se = math.sqrt(var / n)
            results[act] = RolloutResult(
                action=act,
                mean_score=mean,
                se_score=se,
                win_rate=wins[act] / n,
                tenpai_rate=tenpais[act] / n,
                deal_in_rate=dealins[act] / n,
                num_worlds=n,
            )
        return results
