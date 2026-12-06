"""贝叶斯 + PyTorch OpponentReadNet 混合多对手读牌与放炮期望损失模型 (全面适配独山规则).

融合两大优势:
  1. 独山/贵州捉鸡硬约束与精确边际损失:
     - 「无杠平胡不可点炮」通行证门控 (含同轮跟打庄家通行证、报叫、热炮、抢杠)
     - 摸切(Tsumogiri) vs 手切(Tedashi) 连续摸切听牌信号与手切邻张高危信号
     - 壁牌(Kabe)剩余搭子与筋牌(Suji)物理边界
     - 独山精确放炮边际净损失: 点炮3/热炮5/抢杠3 + 叠加牌型(0/5/10/15/20/30) + 报叫10
       + 热炮/抢杠全烧自身全部鸡杠 + 捉炮鸡转移损失 + 对手明面鸡杠/未听牌包鸡倒赔价值!
  2. 独立监督训练的 PyTorch OpponentReadNet (10万+ 真实暗牌上帝标签)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..engine import Observation
from ..scoring import MELD_DIANDOU, MELD_MENDOU, MELD_PAPODOU, count_valid_beans
from ..tiles import (
    NUM_TILE_TYPES,
    TILE_WUGU,
    TILE_YAOJI,
    is_middle,
    is_terminal,
    next_chicken_tile,
    prev_chicken_tile,
    tile_rank,
    tile_suit,
)


@dataclass
class OpponentProfile:
    player: int
    p_tenpai: float
    has_bean: bool
    num_melds: int
    hidden_hand_size: int
    p_qingyise: List[float]        # len 3
    p_daduizi: float
    p_qidui: float
    p_can_ron: float               # 在听牌前提下能点炮胡我的概率
    suit_weights: List[float]      # len 3, 归一化均值约为 1.0
    tile_ron_prob: List[float]     # len 27: 打出 t 对该对手放炮的概率
    tile_loss_if_ron: List[float]  # len 27: 放炮给该对手时的边际期望净损失
    tile_danger_ev: List[float]    # len 27: tile_ron_prob[t] * tile_loss_if_ron[t]
    tile_pong_prob: List[float]    # len 27: 打出 t 被该对手碰/明杠的概率
    opp_bank_value: float = 0.0    # 该对手当前明面累计的 杠+冲锋/横/副露鸡 收益 (含未听牌包鸡价值)
    opp_revealed_ji: float = 0.0   # 该对手已亮明的鸡分单份值 (未听牌时每家收包鸡 +opp_revealed_ji!)
    tail_tsumogiri: int = 0        # 末尾连续摸切次数
    neural_used: bool = False
    threat_label: str = ""

    def to_dict(self) -> Dict:
        return {
            "player": self.player,
            "p_tenpai": round(self.p_tenpai, 3),
            "has_bean": self.has_bean,
            "p_qingyise": [round(x, 2) for x in self.p_qingyise],
            "p_daduizi": round(self.p_daduizi, 2),
            "p_qidui": round(self.p_qidui, 2),
            "p_can_ron": round(self.p_can_ron, 2),
            "opp_bank_value": round(self.opp_bank_value, 1),
            "opp_revealed_ji": round(self.opp_revealed_ji, 1),
            "tail_tsumogiri": self.tail_tsumogiri,
            "neural_used": self.neural_used,
            "threat_label": self.threat_label,
        }


def _hypergeom_at_least_two(u: int, h: int, total_u: int) -> float:
    if u < 2 or h < 2 or total_u < 2 or h > total_u:
        return 0.0
    denom = math.comb(total_u, h)
    if denom == 0:
        return 0.0
    p0 = math.comb(total_u - u, h) / denom if total_u - u >= h else 0.0
    p1 = (u * math.comb(total_u - u, h - 1) / denom) if (total_u - u >= h - 1 and h >= 1) else 0.0
    return max(0.0, min(1.0, 1.0 - p0 - p1))


def _ev_gold_mult(obs: Observation, tile: int) -> float:
    """估算鸡牌 `tile` 在结算翻鸡下的期望金鸡倍率."""
    rules = obs.rules
    js_mode = rules.effective_jiesuan_fanji()
    if js_mode == "off":
        return 1.0
    unseen = obs.unseen_counts
    total_unseen = max(1, sum(unseen))
    p_hit = 0.0
    if js_mode in ("up", "both"):
        p_hit += unseen[prev_chicken_tile(tile)] / total_unseen
    if js_mode in ("down", "both"):
        p_hit += unseen[next_chicken_tile(tile)] / total_unseen
    p_hit = min(0.5, p_hit)
    return 1.0 + p_hit * (rules.chicken_gold_mult - 1.0)


class OpponentModel:
    """贝叶斯 + PyTorch OpponentReadNet 多对手读牌引擎."""

    def __init__(self, use_neural: bool = True) -> None:
        self.use_neural = use_neural

    def analyze_all(
        self,
        obs: Observation,
        self_burn_at_risk: float = 0.0,
        is_qianggang_eval: bool = False,
        extra_repao_loss: float = 0.0,
    ) -> Dict[int, OpponentProfile]:
        nn_preds = None
        if self.use_neural:
            try:
                from .opponent_read_net import get_cached_opp_read_net
                bundle = get_cached_opp_read_net()
                if bundle is not None:
                    net, _ = bundle
                    nn_preds = net.predict_opponents(obs, is_qianggang_eval=is_qianggang_eval)
            except Exception:
                nn_preds = None

        profiles: Dict[int, OpponentProfile] = {}
        for opp in range(4):
            if opp == obs.player:
                continue
            profiles[opp] = self._analyze_one(
                obs,
                opp,
                self_burn_at_risk=self_burn_at_risk,
                is_qianggang_eval=is_qianggang_eval,
                extra_repao_loss=extra_repao_loss,
                nn_pred=nn_preds.get(opp) if nn_preds is not None else None,
            )
        return profiles

    def combined_tile_danger(
        self,
        profiles: Dict[int, OpponentProfile],
    ) -> List[float]:
        total = [0.0] * NUM_TILE_TYPES
        for prof in profiles.values():
            for t in range(NUM_TILE_TYPES):
                total[t] += prof.tile_danger_ev[t]
        return total

    def combined_pong_prob(
        self,
        profiles: Dict[int, OpponentProfile],
        tile: int,
    ) -> float:
        no_pong = 1.0
        for prof in profiles.values():
            no_pong *= 1.0 - prof.tile_pong_prob[tile]
        return 1.0 - no_pong

    def _analyze_one(
        self,
        obs: Observation,
        opp: int,
        self_burn_at_risk: float,
        is_qianggang_eval: bool,
        extra_repao_loss: float,
        nn_pred: Optional[Tuple] = None,
    ) -> OpponentProfile:
        rules = obs.rules
        me = obs.player
        melds = obs.melds[opp]
        num_melds = len(melds)
        hidden_size = max(1, 13 - 3 * num_melds)
        has_bean = count_valid_beans(melds) > 0
        is_bt = obs.baoting[opp]
        me_bt = obs.baoting[me]
        has_follow_pass = obs.follow_dealer and (opp == obs.dealer)
        ji_set = set(obs.ji_tiles)

        # 提取弃牌与摸切/手切流水
        opp_discards_all: List[int] = []
        opp_tsumogiri: List[bool] = []
        if obs.tsumogiri_history:
            for p, t, _claimed, wt in obs.tsumogiri_history:
                if p == opp:
                    opp_discards_all.append(t)
                    opp_tsumogiri.append(wt)
        else:
            for p, t, _claimed in obs.discard_history:
                if p == opp:
                    opp_discards_all.append(t)
                    opp_tsumogiri.append(False)

        n_disc = len(opp_discards_all)
        unseen = obs.unseen_counts
        total_unseen = max(1, sum(unseen))

        tail_tsumogiri = 0
        for wt in reversed(opp_tsumogiri):
            if wt:
                tail_tsumogiri += 1
            else:
                break

        recent_tedashi_tiles: List[int] = [
            opp_discards_all[i]
            for i in range(max(0, n_disc - 3), n_disc)
            if not opp_tsumogiri[i]
        ]

        # 1. 花色分布分析 -> 识别清一色倾向
        suit_disc_cnt = [0, 0, 0]
        for t in opp_discards_all:
            suit_disc_cnt[tile_suit(t)] += 1
        meld_suits = set(tile_suit(m.tile) for m in melds)

        p_qys = [0.0, 0.0, 0.0]
        suit_weights = [1.0, 1.0, 1.0]
        if n_disc >= 3 or num_melds >= 1:
            for s in range(3):
                if meld_suits and any(ms != s for ms in meld_suits):
                    p_qys[s] = 0.0
                    continue
                other_disc = n_disc - suit_disc_cnt[s]
                same_disc = suit_disc_cnt[s]
                same_melds = sum(1 for m in melds if tile_suit(m.tile) == s)
                if other_disc >= 4 and same_disc == 0:
                    base = 0.35 + 0.10 * min(other_disc - 4, 4) + 0.18 * same_melds
                    p_qys[s] = min(0.92, base)
                elif other_disc >= 5 and same_disc == 1 and same_melds >= 1:
                    p_qys[s] = min(0.75, 0.25 + 0.15 * same_melds + 0.06 * (other_disc - 5))
                elif same_melds >= 2 and same_disc <= 1 and other_disc >= 2:
                    p_qys[s] = min(0.85, 0.42 + 0.15 * same_melds)
                elif n_disc >= 3 and other_disc >= 3 and same_disc == 0:
                    p_qys[s] = 0.18 + 0.12 * same_melds

            max_qys = max(p_qys)
            for s in range(3):
                if max_qys >= 0.35:
                    if p_qys[s] == max_qys:
                        suit_weights[s] = 1.0 + 1.45 * max_qys
                    else:
                        suit_weights[s] = max(0.16, 1.0 - 0.86 * max_qys)
                else:
                    ratio = suit_disc_cnt[s] / max(1, n_disc)
                    suit_weights[s] = max(0.55, min(1.35, 1.25 - 0.75 * ratio))
                    if s in meld_suits:
                        suit_weights[s] = min(1.45, suit_weights[s] + 0.12)

        avg_sw = sum(suit_weights) / 3.0
        if avg_sw > 0:
            suit_weights = [w / avg_sw for w in suit_weights]

        # 2. 大对子 / 单吊 / 七对 倾向
        if num_melds >= 4:
            p_ddz = 1.0
        elif num_melds == 3:
            p_ddz = 0.65
        elif num_melds == 2:
            mid_ratio_2 = (sum(1 for t in opp_discards_all if is_middle(t)) / n_disc) if n_disc > 0 else 0.4
            p_ddz = 0.20 + 0.22 * max(0.0, min(1.0, (mid_ratio_2 - 0.35) * 2.0))
        elif num_melds == 1:
            p_ddz = 0.08
        else:
            p_ddz = 0.03

        if num_melds == 0 and n_disc >= 4:
            mid_disc = sum(1 for t in opp_discards_all if is_middle(t))
            mid_ratio = mid_disc / n_disc
            p_qd = min(0.32, max(0.05, 0.08 + 0.25 * max(0.0, mid_ratio - 0.45)))
        else:
            p_qd = 0.0

        # 3. 解析贝叶斯听牌概率 (融入摸切连续信号)
        if is_bt or num_melds >= 4:
            analytic_tp = 1.0
        else:
            progress = n_disc * 0.42 + num_melds * 1.45
            if n_disc >= 4:
                late_mids = sum(1 for t in opp_discards_all[-3:] if is_middle(t))
                progress += late_mids * 0.30
            if tail_tsumogiri >= 2 and n_disc >= 4:
                progress += min(2.8, (tail_tsumogiri - 1) * 0.78)
            max_qys = max(p_qys)
            if max_qys >= 0.45:
                progress -= 0.70 * max_qys
            if obs.wall_remaining <= 16:
                progress += (16 - obs.wall_remaining) * 0.08

            analytic_tp = 1.0 / (1.0 + math.exp(-0.82 * (progress - 4.1)))
            if n_disc <= 1 and num_melds == 0:
                analytic_tp = min(analytic_tp, 0.04)
            elif n_disc == 2 and num_melds == 0:
                analytic_tp = min(analytic_tp, 0.12)
            analytic_tp = max(0.0, min(0.96, analytic_tp))

        neural_used = nn_pred is not None
        if is_bt or num_melds >= 4:
            p_tenpai = 1.0
        elif nn_pred is not None:
            nn_tp = float(nn_pred[0])
            p_tenpai = max(0.0, min(0.98, 0.78 * nn_tp + 0.22 * analytic_tp))
        else:
            p_tenpai = analytic_tp

        # 4. 通行证门控 P(can_ron | opp is tenpai)
        p_big_hand = min(1.0, max(p_qys) + p_ddz * (1.0 - max(p_qys)) + p_qd * 0.7)
        bypass_bean = (
            (not rules.pinghu_ron_needs_bean)
            or has_bean
            or is_bt
            or me_bt
            or has_follow_pass
            or obs.is_after_kong
            or is_qianggang_eval
        )
        p_can_ron = 1.0 if bypass_bean else max(0.14, min(0.95, p_big_hand))

        # 5. 对手明面累计鸡杠银行 + 未听牌包鸡倒赔价值!
        opp_bean_per_payer = 0.0
        opp_bank_total = 0.0
        opp_revealed_ji = 0.0
        for m in melds:
            if not m.burned:
                if m.meld_type == MELD_MENDOU:
                    opp_bean_per_payer += rules.bean_mendou
                    opp_bank_total += 3.0 * rules.bean_mendou
                elif m.meld_type == MELD_PAPODOU:
                    opp_bean_per_payer += rules.bean_papodou
                    opp_bank_total += 3.0 * rules.bean_papodou
                elif m.meld_type == MELD_DIANDOU:
                    opp_bank_total += 1.0 * rules.bean_diandou
                if rules.dushan_mode:
                    if m.tile in ji_set:
                        mj = float(m.tile_count * rules.ji_hold) * _ev_gold_mult(obs, m.tile)
                        opp_revealed_ji += mj
                        opp_bank_total += 3.0 * mj
                else:
                    if m.tile == TILE_YAOJI:
                        opp_bank_total += 3.0 * rules.chicken_normal_val * m.tile_count
                    elif rules.enable_wugu_chicken and m.tile == TILE_WUGU:
                        opp_bank_total += 3.0 * rules.chicken_wugu_val * m.tile_count

        opp_chicken_cost = 1.2
        if rules.dushan_mode:
            # 精确汇总对手已打出且未被碰/杠走的冲锋鸡/横鸡/普通打鸡
            alive = [True] * len(obs.ji_events)
            for dsc, _cl, tag, _mg, _t in obs.claimed_ji:
                for i in range(len(obs.ji_events) - 1, -1, -1):
                    if alive[i] and obs.ji_events[i][0] == dsc and obs.ji_events[i][2] == tag:
                        alive[i] = False
                        break
            for i, (pp, val, _tg, jt) in enumerate(obs.ji_events):
                if alive[i] and pp == opp:
                    jv = float(val) * _ev_gold_mult(obs, jt)
                    opp_revealed_ji += jv
                    opp_chicken_cost += jv
                    opp_bank_total += 3.0 * jv
            if has_follow_pass and obs.follow_tile is not None:
                fv = float(rules.follow_hold_chickens * rules.ji_hold) * _ev_gold_mult(obs, obs.follow_tile)
                opp_chicken_cost += fv
                opp_bank_total += 3.0 * fv
        else:
            if obs.chongfeng_yaoji_owner == opp:
                opp_chicken_cost += 2.2
                opp_bank_total += 3.0 * rules.chicken_normal_val * 2.1
            if rules.enable_wugu_chicken and obs.chongfeng_wugu_owner == opp:
                opp_chicken_cost += 4.2
                opp_bank_total += 3.0 * rules.chicken_wugu_val * 2.1
            if obs.zeren_yaoji_pair is not None and obs.zeren_yaoji_pair[1] == opp:
                opp_bank_total += 2.1 * rules.chicken_normal_val

        opp_disc_set = set(opp_discards_all)
        opp_recent_set = set(opp_discards_all[-3:]) if opp_discards_all else set()
        opp_passed_set = set(obs.passed_tiles[opp])

        # 解析逐牌危险权重 (壁牌/筋牌/手切邻张)
        raw_weights = [0.0] * NUM_TILE_TYPES
        for t in range(NUM_TILE_TYPES):
            s = tile_suit(t)
            r = tile_rank(t)

            if is_bt and not rules.baojiao_auto and t in opp_disc_set:
                raw_weights[t] = 0.015
                continue

            left_seq = (unseen[t - 2] / 4.0) * (unseen[t - 1] / 4.0) if r >= 2 else 0.0
            right_seq = (unseen[t + 1] / 4.0) * (unseen[t + 2] / 4.0) if r <= 6 else 0.0
            if r >= 3 and (t - 3) in opp_disc_set:
                left_seq *= 0.25
            if r <= 5 and (t + 3) in opp_disc_set:
                right_seq *= 0.25

            kanchan = 0.55 * (unseen[t - 1] / 4.0) * (unseen[t + 1] / 4.0) if 1 <= r <= 7 else 0.0
            shanpon = 0.85 * ((unseen[t] * (unseen[t] - 1)) / 12.0) if unseen[t] >= 2 else 0.0
            tanki = 0.45 * (unseen[t] / 4.0) if unseen[t] >= 1 else 0.0

            non_seq_ratio = min(0.95, p_ddz + p_qd)
            seq_part = (left_seq + right_seq + kanchan) * (1.0 - 0.85 * non_seq_ratio)
            pair_part = shanpon * (0.65 + 1.5 * p_ddz) + tanki * (0.5 + 1.8 * p_qd + (2.5 if num_melds == 4 else 0.0))

            w = (seq_part + pair_part) * suit_weights[s]

            for td in recent_tedashi_tiles:
                if tile_suit(td) == s and 1 <= abs(tile_rank(td) - r) <= 2:
                    w *= 1.15
                    break

            if t in opp_recent_set:
                w *= 0.08
            elif t in opp_disc_set:
                w *= 0.18
            if t in opp_passed_set:
                w *= 0.35

            if not bypass_bean and p_qys[s] < 0.25:
                w = pair_part * suit_weights[s] + seq_part * suit_weights[s] * 0.25

            raw_weights[t] = max(0.0, w)

        sum_w = sum(raw_weights)
        avg_wait_types = 1.95 if num_melds <= 1 else (1.45 if num_melds <= 3 else 1.0)
        if p_qd >= 0.25:
            avg_wait_types = min(avg_wait_types, 1.15)

        nn_ron_arr = nn_pred[1] if nn_pred is not None else None
        nn_fan_arr = nn_pred[2] if nn_pred is not None else None
        nn_pong_arr = nn_pred[3] if nn_pred is not None else None

        tile_ron_prob = [0.0] * NUM_TILE_TYPES
        tile_loss = [0.0] * NUM_TILE_TYPES
        tile_danger = [0.0] * NUM_TILE_TYPES
        tile_pong = [0.0] * NUM_TILE_TYPES

        for t in range(NUM_TILE_TYPES):
            s = tile_suit(t)
            cond_p = min(0.68, (raw_weights[t] / sum_w) * avg_wait_types) if sum_w > 1e-9 else 0.0
            analytic_ron_p = analytic_tp * p_can_ron * cond_p

            if nn_ron_arr is not None:
                nn_rp = float(nn_ron_arr[t])
                if is_qianggang_eval and not has_bean:
                    ron_p = max(analytic_ron_p, nn_rp * 1.4)
                else:
                    ron_p = 0.76 * nn_rp + 0.24 * analytic_ron_p
                if is_bt and not rules.baojiao_auto and t in opp_disc_set:
                    ron_p = min(ron_p, 0.01)
            else:
                ron_p = analytic_ron_p

            tile_ron_prob[t] = max(0.0, min(0.85, ron_p))

            # 解析条件牌型分
            q_s = p_qys[s]
            if num_melds >= 4:
                analytic_fan = float((rules.fan_dandiao + rules.fan_qingyise) if q_s >= 0.4 else rules.fan_dandiao)
            elif bypass_bean:
                e_pat = (
                    rules.fan_pinghu * max(0.0, 1.0 - q_s - p_ddz * 0.7 - p_qd * 0.7)
                    + rules.fan_daduizi * p_ddz * (1.0 - q_s)
                    + rules.fan_qidui * p_qd * (1.0 - q_s)
                    + rules.fan_qingyise * q_s * (1.0 - p_ddz)
                    + (rules.fan_qingyise + rules.fan_daduizi) * q_s * p_ddz
                )
                analytic_fan = max(float(rules.fan_pinghu), e_pat)
            else:
                analytic_fan = max(
                    float(rules.fan_daduizi),
                    rules.fan_daduizi * (1.0 - q_s) + rules.fan_qingyise * q_s + rules.fan_qidui * p_qd * 0.5,
                )

            if nn_fan_arr is not None:
                base_fan = max(float(rules.fan_pinghu), 0.65 * float(nn_fan_arr[t]) + 0.35 * analytic_fan)
            else:
                base_fan = analytic_fan

            if rules.dushan_mode:
                # 独山精准胡法底分: 抢杠 3 / 热炮 5 / 点炮 3 + 报叫 10 + 全烧损失 + 捉炮鸡转移!
                if is_qianggang_eval:
                    how_base = float(rules.rob_kong_base)
                elif obs.is_after_kong:
                    how_base = float(rules.gang_pao_base)
                else:
                    how_base = float(rules.dian_pao_base)
                bonus = how_base + (float(rules.baoting_bonus) if is_bt else 0.0)
                if obs.is_after_kong or is_qianggang_eval:
                    # 热炮 / 被抢杠触发全烧: 自身全部鸡杠作废!
                    bonus += extra_repao_loss
                # 捉炮鸡风险: 若打出的牌 t 是鸡牌且放炮, 该张鸡(冲锋3/横2/普通1)全额转给赢家!
                captured_extra = 0.0
                if not is_qianggang_eval and t in ji_set:
                    tag_me = obs.ji_name_if_discarded(me, t)
                    if tag_me:
                        cap_v = float(rules.ji_value_for_tag(tag_me)) * _ev_gold_mult(obs, t)
                        # 对手收我 +cap_v (且从另两家也收), 同时我失去这张鸡 -> 对我净边际约 2.0 * cap_v
                        captured_extra = 2.0 * cap_v
                loss = (
                    (base_fan + bonus + captured_extra + 0.35 * (opp_bean_per_payer + opp_chicken_cost))
                    * rules.base_score
                    + 0.45 * self_burn_at_risk
                )
            else:
                bonus = 0.0
                if is_bt:
                    bonus += rules.baoting_bonus
                if me_bt:
                    bonus += rules.shabao_penalty
                if obs.is_after_kong:
                    bonus += rules.repao_bonus + extra_repao_loss
                if is_qianggang_eval:
                    bonus += rules.qianggang_bonus
                loss = (
                    (base_fan + bonus + 0.35 * (opp_bean_per_payer + opp_chicken_cost)) * rules.base_score
                    + 0.35 * self_burn_at_risk
                )

            tile_loss[t] = loss
            tile_danger[t] = tile_ron_prob[t] * loss

            # 持对碰牌概率
            if is_bt or num_melds >= 4 or unseen[t] < 2:
                tile_pong[t] = 0.0
            else:
                p_pair = _hypergeom_at_least_two(unseen[t], hidden_size, total_unseen)
                adj = suit_weights[s] * (0.25 if t in opp_disc_set else 1.0)
                will_pong = 0.94 if (t in ji_set) else 0.72
                analytic_pong = min(0.85, p_pair * adj * will_pong)
                if nn_pong_arr is not None:
                    nn_pp = float(nn_pong_arr[t]) * will_pong
                    tile_pong[t] = max(0.0, min(0.90, 0.74 * nn_pp + 0.26 * analytic_pong))
                else:
                    tile_pong[t] = analytic_pong

        # 可读威胁情报标签
        tags: List[str] = []
        if is_bt:
            tags.append("已报叫(+10高危)" if rules.dushan_mode else "已报听(杀报高危)")
        if has_follow_pass:
            tags.append("同轮跟打(有通行证)")
        if tail_tsumogiri >= 2 and not is_bt:
            tags.append(f"连摸切{tail_tsumogiri}巡")
        max_qys = max(p_qys)
        if max_qys >= 0.40:
            qs = p_qys.index(max_qys)
            tags.append(f"疑似清一色·{('筒','条','万')[qs]}({int(max_qys*100)}%)")
        if num_melds >= 4:
            tags.append("单吊(+10)")
        elif p_ddz >= 0.40:
            tags.append(f"大对子倾向({int(p_ddz*100)}%)")
        if has_bean:
            tags.append("有杠(可平胡点炮)")
        elif not is_bt and not has_follow_pass and max_qys < 0.35 and p_ddz < 0.35:
            tags.append("无杠(平胡不可点炮)")
        if opp_revealed_ji >= 2.0 and rules.dushan_mode:
            tags.append(f"明鸡{opp_revealed_ji:.0f}分")
        if not tags:
            tags.append("常规推进")

        return OpponentProfile(
            player=opp,
            p_tenpai=p_tenpai,
            has_bean=has_bean,
            num_melds=num_melds,
            hidden_hand_size=hidden_size,
            p_qingyise=p_qys,
            p_daduizi=p_ddz,
            p_qidui=p_qd,
            p_can_ron=p_can_ron,
            suit_weights=suit_weights,
            tile_ron_prob=tile_ron_prob,
            tile_loss_if_ron=tile_loss,
            tile_danger_ev=tile_danger,
            tile_pong_prob=tile_pong,
            opp_bank_value=opp_bank_total * rules.base_score,
            opp_revealed_ji=opp_revealed_ji * rules.base_score,
            tail_tsumogiri=tail_tsumogiri,
            neural_used=neural_used,
            threat_label=" · ".join(tags),
        )
