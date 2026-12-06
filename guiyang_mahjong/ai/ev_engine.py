"""贵州捉鸡麻将（独山/贵阳标准口径）专家多步期望 DP + 鸡/杠/通行证/包鸡/全烧/同轮跟打求解核心 (V3).

V3 独山规则深度精通升级:
  1. 精准拆解「明鸡 (打出+副露)」与「暗鸡 (手中)」:
     - 精确计算 `end_baoji` 双向期望: `p_hu * (p_tp * total_bank - (1 - p_tp) * 3 * revealed_ji)`
     - 自动权衡「首张冲锋鸡(+3) / 横鸡轮(+2) 抢打收益」vs「烂牌未听牌倒赔包鸡风险」
  2. 精确非满堂上下翻鸡概率估值: 实时按墙内剩余 `prev(t)` / `next(t)` 不可见张数评估手牌/副露翻鸡期望!
  3. 精准建模 独山全套机制:
     - 3/5 鸡胡法底分 (自摸9 / 杠开15 / 点炮3 / 热炮5 / 抢杠3) + 叠加牌型 + 严格龙七对
     - 首张听牌自动报叫 (+10, 严禁碰杠但可自由换听)
     - 双向责任鸡溢价 (碰杠者听牌收溢价, 未听牌倒赔打出者!)
     - 热炮/抢杠全烧自身全部鸡杠风险 + 捉炮鸡转移风险
     - 第一巡同轮跟打 (+3 赔付 vs 庄家通行证+4手中鸡)
     - 黄庄包大牌面 (`自摸3 + 最大牌型分`) 与 牌墙=0开杠即流局评估
     - 「快胡烧未听对手明鸡」双重红利 (既省赔对手又直接收包鸡!)
  4. 全套 14 维超参数支持 24 核 SPSA 复式发牌进化寻优 + 极速叶节点估值器 `fast_leaf_value()`
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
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
    Observation,
)
from ..scoring import (
    MELD_DIANDOU,
    MELD_MENDOU,
    MELD_PAPODOU,
    MELD_PONG,
    Meld,
    count_valid_beans,
    evaluate_hand_pattern,
    fanji_tiles_from,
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
    TILE_NINE_BAMBOO,
    TILE_SEVEN_DOTS,
    TILE_WUGU,
    TILE_YAOJI,
    is_middle,
    is_terminal,
    next_chicken_tile,
    prev_chicken_tile,
    tile_rank,
    tile_suit,
    tile_to_cn,
)
from .base import ActionEval, BaseAI
from .opponent_model import OpponentModel, OpponentProfile

DEFAULT_EV_PARAMS_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "tuned_ev_params.json"


@dataclass
class EVParams:
    """14 维核心捉鸡博弈超参数 (可由 24 核 SPSA 复式进化自动寻优)."""
    defense_weight: float = 1.00       # 全局放炮防御权重
    late_fold_mult: float = 1.18       # 残局远向听兜牌倍率
    opp_burn_bonus_w: float = 0.58     # 「快胡烧未听对手明鸡/杠并收包鸡」战术加成权重
    call_speed_boost: float = 0.42     # 108张碰牌提速估值权重
    chongfeng_aggr: float = 1.05       # 冲锋鸡 / 横鸡轮抢打激进度
    zero_bean_tp_val: float = 4.20     # 无杠2向听锚定听牌分 (独山自摸9起!)
    has_bean_tp_val: float = 6.20      # 有杠2向听锚定听牌分
    pong_flex_nobean: float = 1.05     # 无杠普通平胡碰牌弹性代价
    pong_flex_bean: float = 0.25       # 有杠/大牌碰牌弹性代价
    big_hand_weight: float = 1.05      # 大对子/七对/清一色高番追逐权重
    mendou_draw_scale: float = 1.05    # 暗杠/明杠免费补摸价值系数
    baoting_shabao_w: float = 1.00     # 报听/报叫风险厌恶系数
    chajiao_weight: float = 1.00       # 黄庄包大牌面/查叫收益与风险权重
    feed_pong_weight: float = 1.00     # 避免喂大牌对手碰牌权重

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "EVParams":
        valid = {k: float(v) for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def save(self, path: Path = DEFAULT_EV_PARAMS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_or_default(cls, path: Path = DEFAULT_EV_PARAMS_PATH) -> "EVParams":
        if path.exists():
            try:
                return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                pass
        return cls()


def _open_used_from_melds(melds: Sequence[Meld]) -> List[int]:
    used = [0] * NUM_TILE_TYPES
    for m in melds:
        used[m.tile] += m.tile_count
    return used


def _draw_prob(live_tiles: float, total_unseen: float, draws: float) -> float:
    if live_tiles <= 0.0 or draws <= 0.0 or total_unseen <= 0.0:
        return 0.0
    if live_tiles >= total_unseen:
        return 1.0
    eff_pool = max(live_tiles + 1.0, total_unseen - 1.5 * draws)
    p_single = min(0.95, live_tiles / eff_pool)
    return 1.0 - math.pow(1.0 - p_single, draws)


def _erlang_reach_prob(rem_draws: float, expected_draws: float, stages: int) -> float:
    if stages <= 0 or expected_draws <= 1e-6:
        return 1.0
    if rem_draws <= 0.0:
        return 0.0
    x = stages * (rem_draws / expected_draws)
    if x > 30.0:
        return 1.0
    term = 1.0
    acc = 1.0
    for j in range(1, stages):
        term *= x / j
        acc += term
    return max(0.0, min(1.0, 1.0 - math.exp(-x) * acc))


class GuiyangExpertEVAI(BaseAI):
    """Lv3 / V3 贵州捉鸡专家级数学期望与贝叶斯/神经读牌 AI (深度适配独山规则)."""

    name = "Lv3 贵阳专家EV"
    level = 3

    def __init__(
        self,
        params: Optional[EVParams] = None,
        use_neural_opp: bool = False,
        load_tuned: bool = False,
        v2_tactics: Optional[bool] = None,
        chicken_rush: Optional[bool] = None,
    ) -> None:
        if params is not None:
            self.params = params
        elif load_tuned:
            self.params = EVParams.load_or_default()
        else:
            self.params = EVParams()
        self.v2_tactics = (use_neural_opp or load_tuned) if v2_tactics is None else v2_tactics
        self.chicken_rush = self.v2_tactics if chicken_rush is None else chicken_rush
        self.opp_model = OpponentModel(use_neural=use_neural_opp)
        self.last_profiles: Optional[Dict[int, OpponentProfile]] = None
        if use_neural_opp or load_tuned or self.v2_tactics:
            self.name = "Lv3.5 贵阳专家EV-V3"
        self._last_big_info: Tuple[float, int, int, str] = (0.0, -1, 0, "")

    # ---------- 辅助: 金鸡倍率 / 银行与明鸡包鸡拆分 / 快胡烧鸡 ----------

    def _ev_gold_mult(self, obs: Observation, tile: int) -> float:
        rules = obs.rules
        js_mode = rules.effective_jiesuan_fanji()
        kj_mode = rules.effective_kaiju_fanji()
        unseen = obs.unseen_counts
        total_unseen = max(1, sum(unseen))

        kaiju_gold = (
            tile == TILE_YAOJI
            and obs.kaiju_flip is not None
            and kj_mode != "off"
            and TILE_YAOJI in fanji_tiles_from(obs.kaiju_flip, kj_mode)
        )
        p_hit = 0.0
        if js_mode != "off":
            if js_mode in ("up", "both"):
                p_hit += unseen[prev_chicken_tile(tile)] / total_unseen
            if js_mode in ("down", "both"):
                p_hit += unseen[next_chicken_tile(tile)] / total_unseen
            p_hit = min(0.5, p_hit)

        jin = float(rules.chicken_gold_mult)
        if kaiju_gold:
            # 开局已确定金鸡 (x jin), 结算再翻出升级四倍金鸡 (x 2*jin)
            return jin * (1.0 + p_hit)
        return 1.0 + p_hit * (jin - 1.0)

    def _burnable_opponent_bank(self, obs: Observation, profiles: Dict[int, OpponentProfile]) -> float:
        """计算桌上未听牌对手的累计鸡杠银行 (独山包鸡开启时: 既省赔又直接收对方包鸡!)."""
        rules = obs.rules
        burn_save = 0.0
        for prof in profiles.values():
            if prof.opp_bank_value > 0.5 or prof.opp_revealed_ji > 0.5:
                p_untenpai = max(0.0, 1.0 - prof.p_tenpai)
                extra_baoji = prof.opp_revealed_ji if (rules.dushan_mode and rules.end_baoji) else 0.0
                burn_save += p_untenpai * (prof.opp_bank_value / 3.0 + extra_baoji)
        return burn_save * self.params.opp_burn_bonus_w

    def _current_bank_split(
        self,
        obs: Observation,
        hand: Sequence[int],
        melds: Sequence[Meld],
        extra_chongfeng_yaoji: bool = False,
        extra_chongfeng_wugu: bool = False,
        discard_tile_kept: int = -1,
        discard_ji_tag: str = "",
    ) -> Tuple[float, float]:
        """返回 `(total_bank, revealed_ji_single)`:
        - `total_bank`: 有人胡牌且我听牌时, 我的全部鸡+杠从三家合计净收分
        - `revealed_ji_single`: 独山口径下我已亮明的鸡分(打出+副露)单家值, 未听牌时向其余三家各倒赔一份!
        """
        rules = obs.rules
        me = obs.player
        unseen = obs.unseen_counts
        total_unseen = max(1, sum(unseen))

        if rules.dushan_mode:
            ji_set = set(obs.ji_tiles)
            total = 0.0
            revealed_ji = 0.0

            # 1) 杠分 (暗杠/补杠 3×3=9, 明杠 1×3=3)
            for m in melds:
                if not m.is_bean or m.burned:
                    continue
                if m.meld_type == MELD_MENDOU:
                    total += 3.0 * rules.bean_mendou
                elif m.meld_type == MELD_PAPODOU:
                    total += 3.0 * rules.bean_papodou
                elif m.meld_type == MELD_DIANDOU:
                    total += 1.0 * rules.bean_diandou

            # 2) 已打出且未被碰/杠走的鸡 (明鸡, 参与 end_baoji!)
            alive = [True] * len(obs.ji_events)
            for dsc, _cl, tag, _mg, _t in obs.claimed_ji:
                for i in range(len(obs.ji_events) - 1, -1, -1):
                    if alive[i] and obs.ji_events[i][0] == dsc and obs.ji_events[i][2] == tag:
                        alive[i] = False
                        break
            for i, (pp, val, _tg, jt) in enumerate(obs.ji_events):
                if alive[i] and pp == me:
                    v = float(val) * self._ev_gold_mult(obs, jt)
                    revealed_ji += v
                    total += 3.0 * v

            # 3) 本手拟打出的鸡 (若未被人碰/杠, 计入明鸡)
            if discard_tile_kept >= 0 and discard_tile_kept in ji_set and discard_ji_tag:
                v_new = float(rules.ji_value_for_tag(discard_ji_tag)) * self._ev_gold_mult(obs, discard_tile_kept)
                revealed_ji += v_new
                total += 3.0 * v_new

            # 4) 副露里的固定鸡 (明鸡, 参与 end_baoji!)
            melded_by_tile: Dict[int, int] = {}
            for m in melds:
                melded_by_tile[m.tile] = melded_by_tile.get(m.tile, 0) + m.tile_count
                if m.tile in ji_set:
                    v_m = float(m.tile_count * rules.ji_hold) * self._ev_gold_mult(obs, m.tile)
                    revealed_ji += v_m
                    total += 3.0 * v_m

            # 5) 暗手里的固定鸡 (不参与 end_baoji, 零倒赔风险!)
            for jt in ji_set:
                if hand[jt] > 0:
                    total += 3.0 * float(hand[jt] * rules.ji_hold) * self._ev_gold_mult(obs, jt)

            # 6) 第一巡同轮跟打: 庄家额外 4 只手中鸡 (不参与包鸡)
            if obs.follow_dealer and me == obs.dealer and obs.follow_tile is not None:
                v_f = float(rules.follow_hold_chickens * rules.ji_hold) * self._ev_gold_mult(obs, obs.follow_tile)
                total += 3.0 * v_f

            # 7) 精确非满堂结算翻鸡期望 (按墙内 prev(x) / next(x) 实际不可见张数计算!)
            js_mode = rules.effective_jiesuan_fanji()
            if js_mode != "off" and rules.ji_fanji > 0:
                use_up = js_mode in ("up", "both")
                use_dn = js_mode in ("down", "both")
                inv_u = 3.0 * float(rules.ji_fanji) / float(total_unseen)
                for x in range(NUM_TILE_TYPES):
                    if x in ji_set:
                        continue
                    c_x = hand[x] + melded_by_tile.get(x, 0)
                    if rules.enable_mantang_chicken:
                        c_x += obs.discards[me].count(x)
                        if discard_tile_kept == x:
                            c_x += 1
                    if c_x <= 0:
                        continue
                    trigger_u = 0
                    if use_up:
                        trigger_u += unseen[prev_chicken_tile(x)]
                    if use_dn:
                        trigger_u += unseen[next_chicken_tile(x)]
                    if trigger_u > 0:
                        total += c_x * trigger_u * inv_u

            return total * rules.base_score, revealed_ji * rules.base_score

        # ---- 传统旧贵阳档口径 ----
        p_gold_yaoji = (unseen[TILE_NINE_BAMBOO] / total_unseen) if rules.enable_flipped_chicken else 0.0
        if rules.enable_flipped_chicken and rules.enable_yaobai_chicken:
            p_gold_yaoji += unseen[TILE_YAOJI + 1] / total_unseen
        p_gold_yaoji = min(0.5, p_gold_yaoji)
        yaoji_ev_unit = rules.chicken_normal_val * (1.0 + p_gold_yaoji * (rules.chicken_gold_mult - 1.0))

        total = 0.0
        for m in melds:
            if not m.is_bean or m.burned:
                continue
            if m.meld_type == MELD_MENDOU:
                total += 3.0 * rules.bean_mendou
            elif m.meld_type == MELD_PAPODOU:
                total += 3.0 * rules.bean_papodou
            elif m.meld_type == MELD_DIANDOU:
                total += 1.0 * rules.bean_diandou

        cnt_yaoji = hand[TILE_YAOJI]
        for m in melds:
            if m.tile == TILE_YAOJI:
                cnt_yaoji += m.tile_count
        cnt_yaoji += sum(1 for d in obs.discards[me] if d == TILE_YAOJI)
        if discard_tile_kept == TILE_YAOJI:
            cnt_yaoji += 1

        has_cf_yaoji = rules.enable_chongfeng_chicken and (
            obs.chongfeng_yaoji_owner == me or extra_chongfeng_yaoji
        )
        if cnt_yaoji > 0:
            if has_cf_yaoji:
                total += 3.0 * yaoji_ev_unit * 2.0 + 3.0 * yaoji_ev_unit * (cnt_yaoji - 1)
            else:
                total += 3.0 * yaoji_ev_unit * cnt_yaoji

        if rules.enable_zeren_chicken and obs.zeren_yaoji_pair is not None:
            if obs.zeren_yaoji_pair[1] == me:
                total += yaoji_ev_unit * 2.0

        if rules.enable_wugu_chicken:
            p_gold_wg = (unseen[TILE_SEVEN_DOTS] / total_unseen) if rules.enable_flipped_chicken else 0.0
            if rules.enable_flipped_chicken and rules.enable_yaobai_chicken:
                p_gold_wg += unseen[TILE_WUGU + 1] / total_unseen
            p_gold_wg = min(0.5, p_gold_wg)
            wg_unit = rules.chicken_wugu_val * (1.0 + p_gold_wg * (rules.chicken_gold_mult - 1.0))
            cnt_wg = hand[TILE_WUGU]
            for m in melds:
                if m.tile == TILE_WUGU:
                    cnt_wg += m.tile_count
            cnt_wg += sum(1 for d in obs.discards[me] if d == TILE_WUGU)
            if discard_tile_kept == TILE_WUGU:
                cnt_wg += 1
            has_cf_wg = rules.enable_chongfeng_chicken and (
                obs.chongfeng_wugu_owner == me or extra_chongfeng_wugu
            )
            if cnt_wg > 0:
                if has_cf_wg:
                    total += 3.0 * wg_unit * 2.0 + 3.0 * wg_unit * (cnt_wg - 1)
                else:
                    total += 3.0 * wg_unit * cnt_wg
            if rules.enable_zeren_chicken and obs.zeren_wugu_pair is not None:
                if obs.zeren_wugu_pair[1] == me:
                    total += wg_unit * 2.0

        if rules.enable_flipped_chicken and not rules.enable_mantang_chicken:
            num_in_hand = sum(hand) + sum(m.tile_count for m in melds)
            total += num_in_hand * (3.0 / 27.0) * (2.0 if rules.enable_yaobai_chicken else 1.0)

        return total * rules.base_score, 0.0

    def _current_bank_value(
        self,
        obs: Observation,
        hand: Sequence[int],
        melds: Sequence[Meld],
        extra_chongfeng_yaoji: bool = False,
        extra_chongfeng_wugu: bool = False,
        discard_tile_kept: int = -1,
        discard_ji_tag: str = "",
    ) -> float:
        total, _ = self._current_bank_split(
            obs, hand, melds,
            extra_chongfeng_yaoji=extra_chongfeng_yaoji,
            extra_chongfeng_wugu=extra_chongfeng_wugu,
            discard_tile_kept=discard_tile_kept,
            discard_ji_tag=discard_ji_tag,
        )
        return total

    def _fixed_chicken_bean_value(
        self,
        obs: Observation,
        hand: Sequence[int],
        melds: Sequence[Meld],
    ) -> float:
        """统计已落袋的硬鸡杠听牌摇摆价值 (含独山明鸡包鸡的 2x 摇摆!)."""
        rules = obs.rules
        me = obs.player
        if rules.dushan_mode:
            total, rev = self._current_bank_split(obs, hand, melds)
            # 听牌vs未听牌在独山中的总摇摆 = 失去 total + 倒赔 3*rev (去除翻鸡期望底座 ~2.5)
            swing = max(0.0, total - 2.5) + (3.0 * rev if rules.end_baoji else 0.0)
            return swing

        val = 0.0
        for m in melds:
            if not m.is_bean or m.burned:
                continue
            if m.meld_type == MELD_MENDOU:
                val += 3.0 * rules.bean_mendou
            elif m.meld_type == MELD_PAPODOU:
                val += 3.0 * rules.bean_papodou
            elif m.meld_type == MELD_DIANDOU:
                val += 1.0 * rules.bean_diandou
        cnt_y = hand[TILE_YAOJI] + sum(m.tile_count for m in melds if m.tile == TILE_YAOJI) + sum(
            1 for d in obs.discards[me] if d == TILE_YAOJI
        )
        if cnt_y > 0:
            has_cf = rules.enable_chongfeng_chicken and obs.chongfeng_yaoji_owner == me
            val += 3.0 * rules.chicken_normal_val * (cnt_y + (1 if has_cf else 0))
        if rules.enable_wugu_chicken:
            cnt_w = hand[TILE_WUGU] + sum(m.tile_count for m in melds if m.tile == TILE_WUGU) + sum(
                1 for d in obs.discards[me] if d == TILE_WUGU
            )
            if cnt_w > 0:
                has_cf_w = rules.enable_chongfeng_chicken and obs.chongfeng_wugu_owner == me
                val += 3.0 * rules.chicken_wugu_val * (cnt_w + (1 if has_cf_w else 0))
        return val * rules.base_score

    def _expected_draws_to_tenpai(self, sh: int, live_ukeire: int, total_unseen: int) -> float:
        if sh <= 0:
            return 0.0
        u = float(max(18, total_unseen))
        cur_step = u / max(1.0, float(live_ukeire))
        if sh == 1:
            return cur_step
        if sh == 2:
            return cur_step + (u * 0.85) / 14.0
        if sh == 3:
            return cur_step + (u * 0.85) / 24.0 + (u * 0.78) / 14.0
        return cur_step + (u * 0.85) / 34.0 + (u * 0.80) / 24.0 + (u * 0.75) / 14.0 + (sh - 4) * 2.2

    def _estimate_tenpai_prob(
        self,
        sh: int,
        live_ukeire: int,
        rem_draws: float,
        total_unseen: int,
        opp_tp_avg: float = 0.25,
    ) -> float:
        if sh <= 0:
            return 1.0
        if rem_draws <= 0.25 or live_ukeire <= 0:
            return 0.0
        eff_rem = rem_draws / (1.0 + 0.45 * opp_tp_avg * min(1.0, rem_draws / 8.0))
        exp_d = self._expected_draws_to_tenpai(sh, live_ukeire, total_unseen)
        raw = _erlang_reach_prob(eff_rem, exp_d, min(sh, 4))
        caps = (1.0, 0.86, 0.62, 0.38, 0.20)
        cap = caps[sh] if sh < len(caps) else 0.10
        return cap * (1.0 - math.exp(-1.55 * raw)) / (1.0 - math.exp(-1.55))

    def fast_leaf_value(self, obs: Observation) -> float:
        """供截断 PIMC 蒙特卡洛前瞻使用的极速叶节点净分期望估值 (~0.1ms)."""
        me = obs.player
        rules = obs.rules
        hand = obs.hand
        melds = obs.melds[me]
        open_used = _open_used_from_melds(melds)
        fast_profs = OpponentModel(use_neural=False).analyze_all(obs)

        if sum(hand) % 3 == 2:
            work = list(hand)
            best_d = next(t for t in range(27) if work[t] > 0)
            best_s = 99
            for t in range(27):
                if work[t] > 0:
                    work[t] -= 1
                    s = shanten(work, len(melds))
                    work[t] += 1
                    if s < best_s:
                        best_s, best_d = s, t
            work[best_d] -= 1
            hand13 = work
        else:
            hand13 = list(hand)

        off_ev, cb_ev, _, _, _ = self._evaluate_hand13(
            obs, hand13, melds, open_used, fast_profs, do_two_step=False
        )
        opp_threat = 0.0
        win_base = 2.8 if rules.dushan_mode else 1.8
        for prof in fast_profs.values():
            opp_win_share = prof.p_tenpai * (win_base + 1.4 * prof.p_can_ron)
            opp_bank_share = prof.p_tenpai * (prof.opp_bank_value / 3.0) * 0.75
            # 独山未听对手还会给我包鸡收益!
            baoji_gain = (1.0 - prof.p_tenpai) * prof.opp_revealed_ji * 0.55 if (rules.dushan_mode and rules.end_baoji) else 0.0
            opp_threat += opp_win_share + opp_bank_share - baoji_gain
        return off_ev + cb_ev - opp_threat

    # ---------- 核心: 13张听牌 & 1向听 & 多向听统一期望评估 ----------

    def _evaluate_tenpai_hand(
        self,
        obs: Observation,
        hand13: Sequence[int],
        melds: Sequence[Meld],
        open_used: Sequence[int],
        rem_draws: float,
        is_baoting: bool,
        profiles: Dict[int, OpponentProfile],
    ) -> Tuple[float, int, float]:
        rules = obs.rules
        rem = obs.unseen_counts
        total_unseen = max(1, sum(rem))
        waits = waiting_tiles(hand13, len(melds), None if rules.dushan_mode else open_used)
        if not waits:
            return -2.0, 0, 0.0

        valid_beans = count_valid_beans(melds)
        has_follow_pass = rules.dushan_mode and obs.follow_dealer and obs.player == obs.dealer
        work = list(hand13)

        live_total = 0
        weighted_zimo_fan = 0.0
        ron_live_total = 0.0
        weighted_ron_fan = 0.0
        max_base_fan = 0.0

        opp_bt_any = any(obs.baoting[o] for o in range(4) if o != obs.player)
        opp_tp_avg = sum(p.p_tenpai for p in profiles.values()) / 3.0
        burn_bonus = self._burnable_opponent_bank(obs, profiles)

        for w in waits:
            cnt_live = rem[w]
            work[w] += 1
            pat = evaluate_hand_pattern(work, melds, rules, win_tile=w)
            pat_zimo = evaluate_hand_pattern(work, melds, rules, win_tile=-1) if rules.dushan_mode else pat
            work[w] -= 1
            if pat is None:
                continue

            max_base_fan = max(max_base_fan, float(pat.base_fan))
            if cnt_live <= 0:
                continue

            live_total += cnt_live
            if rules.dushan_mode:
                z_base = pat_zimo.base_fan if pat_zimo is not None else pat.base_fan
                zimo_fan = (rules.zi_mo_base + z_base + (rules.baoting_bonus if is_baoting else 0)) * 3.0
            else:
                zimo_fan = (pat.base_fan + rules.zimo_bonus + (rules.baoting_bonus if is_baoting else 0)) * 3.0
            weighted_zimo_fan += cnt_live * zimo_fan

            can_ron = (
                (not rules.pinghu_ron_needs_bean)
                or pat.is_big_hand
                or valid_beans > 0
                or is_baoting
                or has_follow_pass
            )
            if can_ron:
                disc_ease = 1.22 if is_terminal(w) else (0.80 if is_middle(w) else 1.0)
                if pat.is_qingyise:
                    disc_ease *= 0.72
                ron_live_total += cnt_live * disc_ease
                if rules.dushan_mode:
                    ron_fan = float(rules.dian_pao_base + pat.base_fan + (rules.baoting_bonus if is_baoting else 0))
                else:
                    ron_fan = float(pat.base_fan + (rules.baoting_bonus if is_baoting else 0))
                weighted_ron_fan += cnt_live * disc_ease * ron_fan
            elif opp_bt_any:
                ron_live_total += cnt_live * 0.35
                if rules.dushan_mode:
                    ron_fan = float(rules.dian_pao_base + pat.base_fan)
                else:
                    ron_fan = float(pat.base_fan + rules.shabao_penalty)
                weighted_ron_fan += cnt_live * 0.35 * ron_fan

        if live_total == 0:
            p_draw = math.exp(-0.18 * rem_draws * (0.5 + opp_tp_avg))
            if rules.dushan_mode:
                draw_unit = float(rules.zi_mo_base + max_base_fan) if rules.huang_baodapai else 0.0
            else:
                draw_unit = float(max_base_fan + (rules.baoting_bonus if is_baoting else 0))
            chajiao_ev = p_draw * draw_unit * 1.4 * self.params.chajiao_weight
            return chajiao_ev * rules.base_score, 0, max_base_fan

        avg_zimo_val = weighted_zimo_fan / live_total
        avg_ron_val = (weighted_ron_fan / ron_live_total) if ron_live_total > 0 else 0.0

        eff_draws = rem_draws / (1.0 + 0.55 * opp_tp_avg * min(1.0, rem_draws / 8.0))
        p_zimo = _draw_prob(float(live_total), float(total_unseen), eff_draws)
        p_ron = _draw_prob(ron_live_total * 1.15, float(total_unseen), eff_draws * 1.65) if ron_live_total > 0 else 0.0

        p_win_total = 1.0 - (1.0 - p_zimo) * (1.0 - p_ron)
        denom = p_zimo + p_ron + 1e-9
        win_ev = p_win_total * (((p_zimo * avg_zimo_val + p_ron * avg_ron_val) / denom) + burn_bonus)

        p_no_win = 1.0 - p_win_total
        p_draw = p_no_win * math.exp(-0.22 * rem_draws * (0.4 + opp_tp_avg))
        untenpai_opps_exp = max(0.2, 3.0 * (1.0 - min(0.85, opp_tp_avg + 0.15)))
        if rules.dushan_mode:
            draw_unit = float(rules.zi_mo_base + max_base_fan) if rules.huang_baodapai else 0.0
        else:
            draw_unit = float(max_base_fan + (rules.baoting_bonus if is_baoting else 0))
        chajiao_ev = p_draw * draw_unit * untenpai_opps_exp * 0.65 * self.params.chajiao_weight

        return (win_ev + chajiao_ev) * rules.base_score, live_total, max_base_fan

    def _evaluate_hand13(
        self,
        obs: Observation,
        hand13: List[int],
        melds: Sequence[Meld],
        open_used: Sequence[int],
        profiles: Dict[int, OpponentProfile],
        do_two_step: bool = True,
        extra_chongfeng_yaoji: bool = False,
        extra_chongfeng_wugu: bool = False,
        discard_tile_kept: int = -1,
        discard_ji_tag: str = "",
        auto_baojiao_if_tenpai: bool = False,
    ) -> Tuple[float, float, int, int, str]:
        rules = obs.rules
        num_melds = len(melds)
        rem = obs.unseen_counts
        total_unseen = max(1, sum(rem))
        rem_draws = max(0.5, obs.wall_remaining / 4.0)
        valid_beans = count_valid_beans(melds)
        has_follow_pass = rules.dushan_mode and obs.follow_dealer and obs.player == obs.dealer
        is_bt = obs.baoting[obs.player]
        opp_tp_avg = sum(p.p_tenpai for p in profiles.values()) / 3.0
        opp_tp_sum = opp_tp_avg * 3.0

        self._last_big_info = (0.0, -1, 0, "")
        eff_open = None if rules.dushan_mode else open_used
        cur_s, imp_tiles, live_ukeire = effective_tiles(hand13, num_melds, rem, eff_open)
        bank_val, revealed_ji = self._current_bank_split(
            obs,
            hand13,
            melds,
            extra_chongfeng_yaoji=extra_chongfeng_yaoji,
            extra_chongfeng_wugu=extra_chongfeng_wugu,
            discard_tile_kept=discard_tile_kept,
            discard_ji_tag=discard_ji_tag,
        )

        # A. 已经听牌 (shanten == 0)
        if cur_s == 0:
            eff_bt = is_bt or auto_baojiao_if_tenpai
            off_ev, w_live, max_fan = self._evaluate_tenpai_hand(
                obs, hand13, melds, open_used, rem_draws, eff_bt, profiles
            )
            if auto_baojiao_if_tenpai and not is_bt:
                # 独山自动报叫: 除+10高红利外, 略扣“他人吃胡我弃牌免通行证”的微弱暴露风险
                off_ev -= 1.2 * self.params.baoting_shabao_w
            upgrade_tag = ""
            if max_fan >= rules.fan_daduizi:
                # 已听大牌: 记录大牌基准分供 v2_tactics 避免误退向听
                self._last_big_info = (min(6.0, float(max_fan) * 0.45) * rules.base_score, -1, 0, "")
            elif (
                not eff_bt
                and obs.wall_remaining >= 14
                and max_fan <= rules.fan_pinghu
                and w_live >= 2
            ):
                # 零风险免费升级 (Free-Roll!): 同为听牌(不丢听牌/不增包鸡风险), 若保留活对子可随时碰转大对子/单吊,
                # 或仅差1张进清一色, 给与真实升级期权价值 (如2副露+3344556万留3活对听牌 vs 拆对变纯平胡)!
                t_up = max(0.0, min(1.0, (obs.wall_remaining - 12.0) / 18.0))
                up_pass = 1.25 if (valid_beans == 0 and rules.pinghu_ron_needs_bean and not has_follow_pass) else 0.75
                s_ddz_tp = shanten_daduizi(hand13, num_melds, open_used)
                up_ev = 0.0
                if s_ddz_tp == 1:
                    lp_cnt = sum(1 for t, c in enumerate(hand13) if c == 2 and open_used[t] == 0 and rem[t] >= 1)
                    lp_tiles = sum(rem[t] for t, c in enumerate(hand13) if c == 2 and open_used[t] == 0 and rem[t] >= 1)
                    if lp_tiles >= 2 and (lp_cnt >= 2 or (num_melds == 3 and lp_cnt >= 1)):
                        p_up = _draw_prob(float(lp_tiles), float(total_unseen), rem_draws * 2.6)
                        fan_up = float(rules.fan_dandiao if num_melds == 3 else rules.fan_daduizi)
                        up_ev = max(up_ev, p_up * fan_up * 0.34 * t_up * up_pass)
                        upgrade_tag = "可碰转大对"
                open_mask_tp = 0
                for m in melds:
                    open_mask_tp |= 1 << tile_suit(m.tile)
                for su in range(3):
                    if open_mask_tp and (open_mask_tp & ~(1 << su)):
                        continue
                    su_t = sum(hand13[su * 9 : su * 9 + 9]) + 3 * sum(1 for m in melds if tile_suit(m.tile) == su)
                    if su_t >= 11 and shanten_qingyise(hand13, su, num_melds, open_mask_tp) == 1:
                        up_ev = max(up_ev, float(rules.fan_qingyise) * 0.16 * t_up * up_pass)
                        upgrade_tag = "可转清一色"
                if up_ev > 0.0:
                    up_ev = min(2.2, up_ev) * rules.base_score * self.params.big_hand_weight
                    off_ev += up_ev
                    self._last_big_info = (up_ev, -1, 0, upgrade_tag)
            p_hu_round = 1.0 - math.exp(-0.26 * rem_draws)
            if rules.dushan_mode:
                cb_ev = bank_val * p_hu_round
            else:
                chicken_factor = 1.0 if rules.draw_settle_chickens_beans else (0.35 + 0.65 * p_hu_round)
                cb_ev = bank_val * chicken_factor
            tag = f"听牌(活{w_live}张" + (f" +{int(max_fan)}牌型)" if rules.dushan_mode else f" 最高{int(max_fan)}番)")
            if auto_baojiao_if_tenpai and not is_bt:
                tag = "自动报叫+10! " + tag
            elif valid_beans == 0 and max_fan <= rules.fan_pinghu and not eff_bt and not has_follow_pass:
                tag += "[无杠仅自摸]"
            if upgrade_tag:
                tag += f"[{upgrade_tag}]"
            return off_ev, cb_ev, 0, w_live, tag

        p_reach_tp = self._estimate_tenpai_prob(cur_s, live_ukeire, rem_draws, total_unseen, opp_tp_avg)
        p_draw = math.exp(-0.22 * rem_draws * (0.45 + opp_tp_avg))
        p_hu_round = 1.0 - p_draw

        if rules.dushan_mode:
            avg_opp_draw_pay = (float(rules.zi_mo_base) + 2.2) if rules.huang_baodapai else 0.0
            chajiao_risk = (1.0 - p_reach_tp) * p_draw * opp_tp_sum * avg_opp_draw_pay * rules.base_score * self.params.chajiao_weight
            baoji_downside = (3.0 * revealed_ji) if rules.end_baoji else 0.0
            cb_ev_cur = p_hu_round * (p_reach_tp * bank_val - (1.0 - p_reach_tp) * baoji_downside)
        else:
            chajiao_risk = (1.0 - p_reach_tp) * p_draw * opp_tp_sum * 4.0 * rules.base_score * self.params.chajiao_weight
            cb_ev_cur = bank_val * p_reach_tp * (0.40 + 0.60 * p_hu_round)

        big_ev, big_qys_suit, big_qys_tiles, big_tag = self._high_prob_big_hand_profile(
            obs, hand13, melds, open_used, cur_s, rem_draws, revealed_ji
        )
        self._last_big_info = (big_ev, big_qys_suit, big_qys_tiles, big_tag)

        # B. 一向听 (shanten == 1): 精确 2 步进张期望 DP!
        if cur_s == 1 and do_two_step and imp_tiles:
            work = list(hand13)
            sum_w = 0
            weighted_tp_ev = 0.0
            best_wait_seen = 0
            exp_d1 = self._expected_draws_to_tenpai(1, live_ukeire, total_unseen)
            rem_after_1 = max(0.5, rem_draws - min(rem_draws * 0.72, max(1.2, exp_d1 * 0.85)))
            for u in imp_tiles:
                cnt_u = rem[u]
                if cnt_u <= 0:
                    continue
                work[u] += 1
                best_branch_ev = -1e9
                best_branch_w = 0
                for d in range(NUM_TILE_TYPES):
                    if work[d] == 0 or d == u:
                        continue
                    work[d] -= 1
                    if shanten(work, num_melds) == 0:
                        ev_tp, wl, _ = self._evaluate_tenpai_hand(
                            obs, work, melds, open_used, rem_after_1, is_bt, profiles
                        )
                        if ev_tp > best_branch_ev:
                            best_branch_ev = ev_tp
                            best_branch_w = wl
                    work[d] += 1
                work[u] -= 1
                if best_branch_ev > -1e8:
                    weighted_tp_ev += cnt_u * best_branch_ev
                    sum_w += cnt_u
                    if best_branch_w > best_wait_seen:
                        best_wait_seen = best_branch_w

            avg_tp_ev = (weighted_tp_ev / sum_w) if sum_w > 0 else 0.0
            race_disc = math.exp(-0.11 * exp_d1 * (0.65 + opp_tp_avg))
            off_ev = p_reach_tp * avg_tp_ev * race_disc - chajiao_risk
            call_boost = self._call_speed_bonus(obs, hand13, melds, open_used, cur_s)
            off_ev += (
                0.08 * math.log1p(live_ukeire)
                + self._shape_quality(hand13, valid_beans == 0) * 0.08
                + call_boost
                + big_ev
            )
            tag_b = f"1向听 进张{live_ukeire}(最高听{best_wait_seen})"
            if big_tag:
                tag_b += f" [{big_tag}]"
            return off_ev, cb_ev_cur, 1, live_ukeire, tag_b

        # C. 2向听及以上 (以及快速模式): 连续锚定估值
        exp_tp = self._expected_draws_to_tenpai(cur_s, live_ukeire, total_unseen)
        has_pass = (valid_beans > 0) or has_follow_pass or (not rules.pinghu_ron_needs_bean)
        base_tp_val = self.params.has_bean_tp_val if has_pass else self.params.zero_bean_tp_val
        burn_bonus = self._burnable_opponent_bank(obs, profiles) * 0.45
        big_lift = self._big_hand_potential(obs, hand13, melds, open_used, cur_s, rem_draws)
        race_factor = math.exp(-0.16 * exp_tp * (0.75 + 0.55 * opp_tp_avg))
        step_discount = math.pow(0.62, cur_s - 1) if cur_s >= 2 else 0.85

        off_ev = p_reach_tp * (base_tp_val + big_lift + burn_bonus) * race_factor * step_discount - chajiao_risk
        call_boost = self._call_speed_bonus(obs, hand13, melds, open_used, cur_s)
        off_ev += (
            0.24 * math.log1p(live_ukeire)
            - 0.85 * (cur_s - 1)
            + self._shape_quality(hand13, valid_beans == 0) * 0.16
            + call_boost
            + big_ev * 0.85
        )
        tag_c = f"{cur_s}向听 进张{live_ukeire}"
        if big_tag:
            tag_c += f" [{big_tag}]"
        return off_ev, cb_ev_cur, cur_s, live_ukeire, tag_c

    def _call_speed_bonus(
        self,
        obs: Observation,
        hand13: Sequence[int],
        melds: Sequence[Meld],
        open_used: Sequence[int],
        cur_s: int,
    ) -> float:
        if self.params.call_speed_boost <= 0.0 or cur_s > 2 or obs.baoting[obs.player]:
            return 0.0
        rem = obs.unseen_counts
        num_melds = len(melds)
        s_ddz = shanten_daduizi(hand13, num_melds, open_used)
        has_bean = count_valid_beans(melds) > 0
        live_pairs = 0.0
        for t, c in enumerate(hand13):
            if c == 2 and rem[t] >= 1:
                live_pairs += rem[t] * (1.30 if is_terminal(t) else 0.95)
            elif c == 3 and rem[t] >= 1:
                live_pairs += rem[t] * 1.15
        if live_pairs <= 0.0:
            return 0.0
        mult = 1.25 if (s_ddz <= 2 or has_bean or num_melds >= 1) else 0.85
        return min(1.05, live_pairs * 0.085 * mult) * self.params.call_speed_boost

    def _shape_quality(self, hand13: Sequence[int], needs_bean: bool) -> float:
        score = 0.0
        for t, c in enumerate(hand13):
            if c == 0:
                continue
            r = tile_rank(t)
            if c == 4:
                score += 1.35 if needs_bean else 0.90
            elif c == 3:
                score += 0.65 if needs_bean else 0.30
            elif c == 2:
                score += 0.28 if needs_bean else 0.20

            conn = 0.0
            if r >= 1 and hand13[t - 1] > 0:
                conn += 1.0
            if r <= 7 and hand13[t + 1] > 0:
                conn += 1.0
            if r >= 2 and hand13[t - 2] > 0:
                conn += 0.35
            if r <= 6 and hand13[t + 2] > 0:
                conn += 0.35
            score += min(c, 2) * (conn * 0.08 + (0.04 if is_middle(t) else 0.0))
        return score

    def _big_hand_potential(
        self,
        obs: Observation,
        hand13: Sequence[int],
        melds: Sequence[Meld],
        open_used: Sequence[int],
        cur_s: int,
        rem_draws: float,
    ) -> float:
        rules = obs.rules
        num_melds = len(melds)
        valid_beans = count_valid_beans(melds)
        pass_boost = 1.40 if (valid_beans == 0 and rules.pinghu_ron_needs_bean) else 1.0
        time_scale = min(1.0, rem_draws / 9.0)
        bonus = 0.0

        s_ddz = shanten_daduizi(hand13, num_melds, open_used)
        if s_ddz <= 2 and s_ddz <= cur_s + 1:
            p_ddz = 0.55 if s_ddz == 0 else (0.26 if s_ddz == 1 else 0.09)
            bonus = max(bonus, p_ddz * rules.fan_daduizi * 0.60 * pass_boost * time_scale)

        if num_melds == 0:
            s_qd = shanten_qidui(hand13, 0)
            if s_qd <= 2 and s_qd <= cur_s + 1:
                dragons = sum(1 for c in hand13 if c == 4)
                triplets = sum(1 for c in hand13 if c == 3)
                fan_est = rules.fan_longqidui if dragons >= 1 else (rules.fan_qidui + 3.0 * min(1, triplets))
                p_qd = 0.60 if s_qd == 0 else (0.26 if s_qd == 1 else 0.08)
                bonus = max(bonus, p_qd * fan_est * 0.52 * pass_boost * time_scale)

        open_mask = 0
        for m in melds:
            open_mask |= 1 << tile_suit(m.tile)
        for su in range(3):
            s_qys = shanten_qingyise(hand13, su, num_melds, open_mask)
            if s_qys <= 2 and s_qys <= cur_s + 1:
                suit_tiles = sum(hand13[su * 9 : su * 9 + 9]) + 3 * sum(
                    1 for m in melds if tile_suit(m.tile) == su
                )
                if suit_tiles >= 9:
                    p_qys = 0.62 if s_qys == 0 else (0.27 if s_qys == 1 else 0.10)
                    fan_est = (rules.fan_qingyise + rules.fan_daduizi) if s_ddz <= 2 else rules.fan_qingyise
                    bonus = max(bonus, p_qys * fan_est * 0.58 * pass_boost * time_scale)

        return bonus * rules.base_score * self.params.big_hand_weight

    def _high_prob_big_hand_profile(
        self,
        obs: Observation,
        hand13: Sequence[int],
        melds: Sequence[Meld],
        open_used: Sequence[int],
        cur_s: int,
        rem_draws: float,
        revealed_ji: float,
    ) -> Tuple[float, int, int, str]:
        """评估高概率大牌路线 (清一色 / 七对龙七对 / 大对子 / 金钩单吊) 的温和期望增量.

        严格纪律 (避免牺牲听牌率、暗杠收益与放炮防御):
        - 清一色: 仅 >=10 张且 <=2 向听触发; 10张仅作同向听微调, >=11张才赋予较强保花色分;
        - 七对/龙七对: 仅 1 向听(已有5对且活进张>=4)触发, 2向听绝不干扰正常暗杠/进张;
        - 大对子/单吊: 仅 1 向听(活对子可3家碰入听)触发;
        - 已亮明鸡牌 (包鸡风险) 或牌墙不足时自动收手, 总增量硬顶 2.4 底分.
        返回: (direct_big_ev, qys_suit_or_neg1, qys_suit_tiles, tag)
        """
        rules = obs.rules
        if obs.baoting[obs.player] or obs.wall_remaining <= 12 or cur_s >= 3:
            return 0.0, -1, 0, ""

        num_melds = len(melds)
        rem = obs.unseen_counts
        total_unseen = max(1, sum(rem))
        valid_beans = count_valid_beans(melds)
        has_pass = (
            (valid_beans > 0)
            or (rules.dushan_mode and obs.follow_dealer and obs.player == obs.dealer)
            or (not rules.pinghu_ron_needs_bean)
        )
        pass_mult = 1.22 if (not has_pass and rules.pinghu_ron_needs_bean) else 0.90
        ji_damp = (
            max(0.22, 1.0 - revealed_ji * 0.20)
            if (rules.dushan_mode and rules.end_baoji and revealed_ji > 0.0)
            else 1.0
        )
        t_s1 = max(0.0, min(1.0, (obs.wall_remaining - 10.0) / 18.0))
        t_s2 = max(0.0, min(1.0, (obs.wall_remaining - 20.0) / 22.0))
        dushan_scale = 1.0 if rules.dushan_mode else 0.72

        s_ddz = shanten_daduizi(hand13, num_melds, open_used)
        s_qd = shanten_qidui(hand13, 0) if num_melds == 0 else 99

        open_mask = 0
        for m in melds:
            open_mask |= 1 << tile_suit(m.tile)

        # 1. 清一色 / 清大对 / 清七对 (必须 >=10 张同花色且 <=2 向听)
        qys_bonus = 0.0
        qys_suit = -1
        qys_tiles = 0
        qys_tag = ""
        for su in range(3):
            if open_mask and (open_mask & ~(1 << su)):
                continue
            closed_su = sum(hand13[su * 9 : su * 9 + 9])
            suit_tiles = closed_su + 3 * sum(1 for m in melds if tile_suit(m.tile) == su)
            if suit_tiles < 10:
                continue
            s_qys = shanten_qingyise(hand13, su, num_melds, open_mask)
            if s_qys > 2 or s_qys > cur_s + 1:
                continue

            if suit_tiles >= 13:
                purity = 1.35
            elif suit_tiles == 12:
                purity = 1.12
            elif suit_tiles == 11:
                purity = 0.88
            else:
                purity = 0.58

            su_live_pairs = sum(
                1
                for t in range(su * 9, su * 9 + 9)
                if hand13[t] == 2 and open_used[t] == 0 and rem[t] >= 1
            )
            call_acc = 1.0 + 0.09 * min(3, su_live_pairs)
            if s_ddz <= 1:
                fan_qys = float(rules.fan_qingdadui)
            elif num_melds == 0 and s_qd <= 1:
                fan_qys = float(rules.fan_qingqidui)
            else:
                fan_qys = float(rules.fan_qingyise)

            if s_qys == 1:
                st = (0.17 if cur_s == 1 else 0.27) * t_s1
            else:
                st = (0.16 if cur_s == 1 else 0.20) * t_s2

            val = fan_qys * st * purity * call_acc
            if val > qys_bonus:
                qys_bonus = val
                if suit_tiles >= 10 and (s_qys <= 1 or t_s2 > 0.20):
                    qys_suit = su
                    qys_tiles = suit_tiles
                qys_tag = f"冲清一色({suit_tiles}张/{s_qys}向听)"

        # 2. 七对 / 龙七对 (仅限 1 向听: 已有 5 对且活进张 >= 4! 绝不干扰 2 向听暗杠)
        qd_bonus = 0.0
        qd_tag = ""
        if num_melds == 0 and s_qd == 1 and s_qd <= cur_s and t_s1 > 0.0:
            dragons = sum(1 for c in hand13 if c == 4)
            triplets = sum(1 for c in hand13 if c == 3)
            live_qd_outs = sum(rem[t] for t, c in enumerate(hand13) if (c == 1 or c == 3) and rem[t] >= 1)
            if live_qd_outs >= 4:
                out_scale = min(1.10, live_qd_outs / 7.5)
                if dragons >= 1:
                    qd_bonus = float(rules.fan_longqidui) * 0.11 * out_scale * t_s1
                    qd_tag = "冲龙七对(1向听)"
                else:
                    fan_qd = float(rules.fan_qidui) + (3.5 if triplets >= 1 else 0.0)
                    qd_bonus = fan_qd * 0.10 * out_scale * t_s1
                    qd_tag = "冲七对(1向听)"

        # 3. 大对子 / 金钩单吊 (3家弃牌皆可碰入听, 独山无杠时更是核心大牌与点炮通行证!)
        ddz_bonus = 0.0
        ddz_tag = ""
        if s_ddz <= 3 and s_ddz <= cur_s + 1:
            live_pairs = sum(
                1 for t, c in enumerate(hand13) if c == 2 and open_used[t] == 0 and rem[t] >= 1
            )
            live_pair_tiles = sum(
                rem[t] for t, c in enumerate(hand13) if c == 2 and open_used[t] == 0 and rem[t] >= 1
            )
            closed_trips = sum(
                1 for t, c in enumerate(hand13) if c >= 3 and open_used[t] == 0
            )
            if (
                s_ddz == 1
                and live_pair_tiles >= 2
                and (live_pairs >= 2 or (num_melds == 3 and live_pairs >= 1))
                and t_s1 > 0.0
            ):
                p_pong_tp = _draw_prob(float(live_pair_tiles), float(total_unseen), rem_draws * 2.8)
                fan_ddz = float(rules.fan_dandiao if num_melds == 3 else rules.fan_daduizi)
                ddz_bonus = p_pong_tp * fan_ddz * (0.32 if cur_s == 1 else 0.40) * t_s1
                ddz_tag = "冲大单吊(1向听)" if num_melds == 3 else "冲大对子(1向听)"
            elif (
                s_ddz == 2
                and live_pair_tiles >= 4
                and (
                    (num_melds + closed_trips >= 2 and live_pairs >= 2)
                    or (num_melds + closed_trips >= 1 and live_pairs >= 3)
                )
                and t_s2 > 0.0
            ):
                p_pong_2 = _draw_prob(float(live_pair_tiles), float(total_unseen), rem_draws * 2.5)
                ddz_bonus = p_pong_2 * float(rules.fan_daduizi) * (0.28 if num_melds >= 1 else 0.24) * t_s2
                ddz_tag = "冲大对子(2向听)"
            elif (
                s_ddz == 3
                and live_pairs >= 4
                and live_pair_tiles >= 6
                and t_s2 > 0.0
            ):
                # 4+活对子(或1副露+3活对): 同向听下保对子不轻易拆对打平胡!
                p_pong_3 = _draw_prob(float(live_pair_tiles), float(total_unseen), rem_draws * 2.2)
                ddz_bonus = p_pong_3 * float(rules.fan_daduizi) * 0.17 * t_s2
                ddz_tag = "多对大对倾向"

        best_b = qys_bonus
        best_tag = qys_tag
        if qd_bonus > best_b:
            best_b = qd_bonus
            best_tag = qd_tag
        if ddz_bonus > best_b:
            best_b = ddz_bonus
            best_tag = ddz_tag

        if best_b <= 0.0:
            return 0.0, qys_suit, qys_tiles, ""

        raw = best_b * pass_mult * ji_damp * dushan_scale * rules.base_score * self.params.big_hand_weight
        big_ev = min(3.2 * rules.base_score, raw)
        return big_ev, qys_suit, qys_tiles, (best_tag if big_ev >= 0.75 else "")

    # ---------- 冲锋鸡 / 横鸡轮 / 双向责任鸡 出牌专属博弈 ----------

    def _chicken_discard_delta(
        self,
        obs: Observation,
        tile: int,
        sh_after: int,
        live_after: int,
        profiles: Dict[int, OpponentProfile],
    ) -> Tuple[float, str]:
        rules = obs.rules
        me = obs.player
        rem_draws = max(0.5, obs.wall_remaining / 4.0)
        total_unseen = max(1, sum(obs.unseen_counts))
        opp_tp_avg = sum(p.p_tenpai for p in profiles.values()) / 3.0
        p_draw = math.exp(-0.22 * rem_draws * (0.45 + opp_tp_avg))
        p_hu = 1.0 - p_draw

        if rules.dushan_mode:
            if tile not in obs.ji_tiles:
                return 0.0, ""
            tag = obs.ji_name_if_discarded(me, tile)
            if not tag:
                return 0.0, ""
            g_mult = self._ev_gold_mult(obs, tile)
            val = float(rules.ji_value_for_tag(tag)) * g_mult
            hold_v = float(rules.ji_hold) * g_mult
            prem = max(0.0, val - hold_v)

            p_pong = self.opp_model.combined_pong_prob(profiles, tile)
            p_tp_me = self._estimate_tenpai_prob(sh_after, live_after, rem_draws, total_unseen, opp_tp_avg)

            # 1) 被他家碰/杠走时的净差值修正 (注意: _current_bank_split 已计入未碰走时的打出鸡值!)
            #    若被碰走:
            #      - 我不再拥有该张打出鸡 (听牌则少收 3*val, 未听牌反而省了 3*val 包鸡!)
            #      - 碰家净增 +1 只手中鸡并亮明3张副露鸡 (碰家听牌收我 ~1*hold_v, 未听牌倒赔我 ~3*hold_v)
            #      - 双向责任鸡溢价: 碰家听牌我赔 prem, 碰家未听牌碰家赔我 prem!
            my_own_net_if_unponged = 3.0 * val * (p_tp_me - ((1.0 - p_tp_me) if rules.end_baoji else 0.0))
            opp_claim_cost = (
                opp_tp_avg * hold_v
                - ((1.0 - opp_tp_avg) * 3.0 * hold_v if rules.end_baoji else 0.0)
                + ((2.0 * opp_tp_avg - 1.0) * prem if rules.enable_zeren_chicken else 0.0)
            )
            pong_adj = -p_pong * p_hu * (my_own_net_if_unponged + opp_claim_cost)

            # 2) 限时窗口红利: 冲锋鸡(首张唯一机会) / 横鸡轮(跟打窗口随时收口!)
            window_bonus = 0.0
            if tag == "冲锋鸡":
                window_bonus = (1.0 - p_pong) * p_hu * 0.55 * prem * p_tp_me * self.params.chongfeng_aggr
            elif tag == "横鸡":
                in_open_round = tile in obs.hengji_active_rounds
                w_mult = 0.65 if in_open_round else 0.40
                window_bonus = (1.0 - p_pong) * p_hu * w_mult * prem * p_tp_me * self.params.chongfeng_aggr

            delta = (pong_adj + window_bonus) * rules.base_score
            note = f"{tag}(+{int(rules.ji_value_for_tag(tag))},碰率{int(p_pong*100)}%)"
            return delta, note

        # ---- 传统旧贵阳档口径 ----
        if not rules.enable_chongfeng_chicken:
            return 0.0, ""
        is_cf_yaoji = tile == TILE_YAOJI and obs.chongfeng_yaoji_owner == -1
        is_cf_wugu = (
            rules.enable_wugu_chicken
            and tile == TILE_WUGU
            and obs.chongfeng_wugu_owner == -1
        )
        if not is_cf_yaoji and not is_cf_wugu:
            if tile == TILE_YAOJI or (rules.enable_wugu_chicken and tile == TILE_WUGU):
                p_pong = self.opp_model.combined_pong_prob(profiles, tile)
                unit = rules.chicken_wugu_val if tile == TILE_WUGU else rules.chicken_normal_val
                mult = 1.65 if self.v2_tactics else 4.2
                penalty = -p_pong * unit * mult
                return penalty, ("防喂鸡" if penalty < -0.5 else "")
            return 0.0, ""

        unseen = obs.unseen_counts
        if is_cf_yaoji:
            p_gold = unseen[TILE_NINE_BAMBOO] / total_unseen
            unit = rules.chicken_normal_val * (1.0 + p_gold * (rules.chicken_gold_mult - 1.0))
            name = "冲锋幺鸡"
        else:
            p_gold = unseen[TILE_SEVEN_DOTS] / total_unseen
            unit = rules.chicken_wugu_val * (1.0 + p_gold * (rules.chicken_gold_mult - 1.0))
            name = "冲锋乌骨鸡"

        p_pong = self.opp_model.combined_pong_prob(profiles, tile)
        p_tp_me = self._estimate_tenpai_prob(sh_after, live_after, rem_draws, total_unseen, opp_tp_avg)
        deny_opp_gain = (1.0 - p_pong) * (unit * 1.45) * (0.45 + 0.55 * p_tp_me) * self.params.chongfeng_aggr
        zeren_loss = p_pong * (
            3.0 * unit * 2.0 * p_tp_me
            + 3.0 * unit * 0.85
            + (2.0 * unit if rules.enable_zeren_chicken else 0.0) * 0.85
        )
        delta = (deny_opp_gain - zeren_loss) * rules.base_score
        return delta, f"抢{name}(被碰率{int(p_pong*100)}%)"

    # ---------- 主入口: 分析全部合法动作 ----------

    def analyze(self, obs: Observation) -> List[ActionEval]:
        rules = obs.rules
        hand = obs.hand
        melds = obs.melds[obs.player]
        num_melds = len(melds)
        open_used = _open_used_from_melds(melds)
        rem_draws = max(0.5, obs.wall_remaining / 4.0)

        cur_sh = shanten(hand, num_melds)
        cur_bank, cur_rev_ji = self._current_bank_split(obs, hand, melds)
        if rules.dushan_mode:
            # 正常点炮不烧听牌者鸡杠; 未听牌放炮既烧自身又触发包鸡!
            burn_risk = (cur_bank + (3.0 * cur_rev_ji if rules.end_baoji else 0.0)) * (0.85 if cur_sh > 0 else 0.0)
            # 热炮 / 抢杠无论是否听牌都会触发「全烧」(自身鸡+杠归零!)
            extra_repao_loss = cur_bank if (obs.is_after_kong and rules.full_burn_on_repao_robkong) else 0.0
        else:
            burn_risk = cur_bank * (0.85 if cur_sh > 0 else 0.0)
            extra_repao_loss = 0.0
            if obs.is_after_kong and melds:
                last_m = melds[-1]
                if last_m.meld_type == MELD_MENDOU:
                    extra_repao_loss = 3.0 * rules.bean_mendou
                elif last_m.meld_type == MELD_PAPODOU:
                    extra_repao_loss = 3.0 * rules.bean_papodou
                elif last_m.meld_type == MELD_DIANDOU:
                    extra_repao_loss = 1.0 * rules.bean_diandou

        profiles = self.opp_model.analyze_all(
            obs,
            self_burn_at_risk=burn_risk,
            is_qianggang_eval=False,
            extra_repao_loss=extra_repao_loss,
        )
        self.last_profiles = profiles
        tile_danger = self.opp_model.combined_tile_danger(profiles)
        qg_profiles: Optional[Dict[int, OpponentProfile]] = None

        evals: List[ActionEval] = []

        pass_base_ev = 0.0
        pass_off_ev = 0.0
        pass_cb_ev = 0.0
        pass_sh = cur_sh
        pass_live = 0
        if obs.phase in ("claim_discard", "claim_qianggang"):
            pass_off_ev, pass_cb_ev, pass_sh, pass_live, _ = self._evaluate_hand13(
                obs, hand, melds, open_used, profiles, do_two_step=(cur_sh == 1)
            )
            pass_base_ev = pass_off_ev + pass_cb_ev

        discard_evals: List[ActionEval] = []
        other_actions: List[Action] = []

        for act in obs.legal_actions:
            if act.kind == ACT_DISCARD:
                ev = self._eval_discard(obs, act, hand, melds, open_used, profiles, tile_danger)
                discard_evals.append(ev)
            else:
                other_actions.append(act)

        if self.v2_tactics and len(discard_evals) > 1:
            min_sh_d = min(e.shanten_after for e in discard_evals)
            max_live_ref = max((e.live_ukeire for e in discard_evals if e.shanten_after == min_sh_d), default=0)
            best_min_sh_cb = max((e.chicken_bean_ev for e in discard_evals if e.shanten_after == min_sh_d), default=0.0)
            best_min_sh_big = max(
                (float(e.extra.get("big_ev", 0.0)) for e in discard_evals if e.shanten_after == min_sh_d),
                default=0.0,
            )
            best_min_sh_win = max((e.win_ev for e in discard_evals if e.shanten_after == min_sh_d), default=0.0)
            log_ref = math.log1p(max_live_ref)
            fixed_cb_val = self._fixed_chicken_bean_value(obs, hand, melds) if self.chicken_rush else 0.0
            auto_bj_avail = (
                rules.dushan_mode
                and rules.enable_baoting
                and rules.baojiao_auto
                and not obs.first_discard_done[obs.player]
                and min_sh_d == 0
            )
            has_valid_bean = count_valid_beans(melds) > 0
            for e in discard_evals:
                dt = e.action.tile
                e_big_ev = float(e.extra.get("big_ev", 0.0))
                e_qys_suit = int(e.extra.get("big_qys_suit", -1))
                e_suit_tiles = int(e.extra.get("big_suit_tiles", 0))
                big_gain = e_big_ev - best_min_sh_big
                adj = 0.0

                # 仅阻止无高危、无重大冲锋/横鸡收益、且非极高概率清一色绕道的倒退向听!
                # 铁律: 绝不主动拆听牌 (min_sh_d == 0 严禁退向听), 仅 >=11张高概率清一色且牌墙充裕/无包鸡/低危时允许 1->2 绕道!
                if e.shanten_after > min_sh_d and abs(e.danger_ev) < 2.2 and (e.chicken_bean_ev - best_min_sh_cb) < 4.5:
                    allow_big_detour = (
                        min_sh_d >= 1
                        and e.shanten_after == min_sh_d + 1
                        and not auto_bj_avail
                        and not obs.baoting[obs.player]
                        and e_qys_suit >= 0
                        and e_suit_tiles >= (12 if has_valid_bean else 11)
                        and tile_suit(dt) != e_qys_suit
                        and big_gain >= 1.25
                        and obs.wall_remaining >= 24
                        and cur_rev_ji < 2.5
                        and abs(e.danger_ev) < 1.0
                    )
                    if allow_big_detour:
                        adj -= 0.95
                    else:
                        adj -= 6.0 * (e.shanten_after - min_sh_d)

                # 高概率大牌路线适度减轻重复的平胡宽听惩罚
                ukeire_w = 0.52 if e_big_ev >= 0.90 else 0.90
                adj += ukeire_w * (math.log1p(e.live_ukeire) - log_ref)

                is_offsuit_qys = e_qys_suit >= 0 and e_suit_tiles >= 10 and tile_suit(dt) != e_qys_suit
                # 多对/有副露且无杠时, 同向听保护活对子(防止像 111+456+77筒+237799条 那样拆7条对打23条无杠平胡!)
                pair_heavy_hand = (
                    not has_valid_bean
                    and obs.wall_remaining >= 18
                    and (
                        (num_melds >= 1 and sum(1 for x, c in enumerate(hand) if c == 2 and obs.unseen_counts[x] >= 1) >= 2)
                        or sum(1 for x, c in enumerate(hand) if c == 2 and obs.unseen_counts[x] >= 1) >= 4
                        or (
                            sum(1 for c in hand if c >= 3) >= 1
                            and sum(1 for x, c in enumerate(hand) if c == 2 and obs.unseen_counts[x] >= 1) >= 3
                        )
                    )
                )
                if hand[dt] == 3:
                    if is_offsuit_qys and e_suit_tiles >= 12:
                        has_iso_off = False
                        for x in range(NUM_TILE_TYPES):
                            if hand[x] == 1 and tile_suit(x) != e_qys_suit:
                                rx = tile_rank(x)
                                if not ((rx >= 1 and hand[x - 1] > 0) or (rx <= 7 and hand[x + 1] > 0)):
                                    has_iso_off = True
                                    break
                        adj -= 1.20 if has_iso_off else 0.35
                    else:
                        adj -= 1.20
                elif hand[dt] == 2:
                    if not is_offsuit_qys:
                        adj -= 0.85 if (pair_heavy_hand and obs.unseen_counts[dt] >= 1) else 0.40
                elif hand[dt] == 1 and is_terminal(dt):
                    adj += 0.08
                if self.chicken_rush and e.shanten_after == 0 and fixed_cb_val >= 6.0:
                    adj += min(2.8, (fixed_cb_val - 4.0) * 0.22)
                e.win_ev += adj
                e.total_ev += adj

        evals.extend(discard_evals)
        best_discard_ev = max((e.total_ev for e in discard_evals), default=-1e9)

        for act in other_actions:
            if act.kind == ACT_ZIMO:
                pat = evaluate_hand_pattern(hand, melds, rules, win_tile=-1)
                if rules.dushan_mode:
                    how_v = rules.gang_kai_base if obs.is_after_kong else rules.zi_mo_base
                    fan = how_v + (pat.base_fan if pat else 0) + (rules.baoting_bonus if obs.baoting[obs.player] else 0)
                else:
                    fan = (pat.base_fan if pat else 1) + rules.zimo_bonus
                    if obs.is_after_kong:
                        fan += rules.gangshanghua_bonus
                    if obs.baoting[obs.player]:
                        fan += rules.baoting_bonus
                win_pts = 3.0 * fan * rules.base_score + cur_bank
                evals.append(
                    ActionEval(
                        act,
                        total_ev=win_pts + 30.0,
                        win_ev=3.0 * fan * rules.base_score,
                        chicken_bean_ev=cur_bank,
                        shanten_after=-1,
                        reason=f"自摸{pat.name if pat else ''}({fan}鸡×3 + 鸡杠{cur_bank:.1f})",
                    )
                )
            elif act.kind == ACT_RON:
                work = list(hand)
                work[act.tile] += 1
                pat = evaluate_hand_pattern(work, melds, rules, win_tile=act.tile)
                if rules.dushan_mode:
                    if obs.is_qianggang_claim:
                        how_v = rules.rob_kong_base
                    elif obs.is_after_kong:
                        how_v = rules.gang_pao_base
                    else:
                        how_v = rules.dian_pao_base
                    fan = how_v + (pat.base_fan if pat else 0) + (rules.baoting_bonus if obs.baoting[obs.player] else 0)
                else:
                    fan = pat.base_fan if pat else 1
                    if obs.is_qianggang_claim:
                        fan += rules.qianggang_bonus
                    if obs.is_after_kong:
                        fan += rules.repao_bonus
                    if obs.baoting[obs.player]:
                        fan += rules.baoting_bonus
                    if 0 <= obs.last_discard_player < 4 and obs.baoting[obs.last_discard_player]:
                        fan += rules.shabao_penalty
                win_pts = fan * rules.base_score + cur_bank
                evals.append(
                    ActionEval(
                        act,
                        total_ev=win_pts + 18.0,
                        win_ev=fan * rules.base_score,
                        chicken_bean_ev=cur_bank,
                        shanten_after=-1,
                        reason=f"荣和{pat.name if pat else ''}({fan}鸡 + 鸡杠{cur_bank:.1f})",
                    )
                )
            elif act.kind == ACT_PASS:
                evals.append(
                    ActionEval(
                        act,
                        total_ev=pass_base_ev,
                        win_ev=pass_off_ev,
                        chicken_bean_ev=pass_cb_ev,
                        shanten_after=pass_sh,
                        live_ukeire=pass_live,
                        reason=f"保持原手牌({pass_sh}向听)",
                    )
                )
            elif act.kind == ACT_BAOTING:
                evals.append(
                    self._eval_baoting(obs, act, hand, melds, open_used, profiles, tile_danger, rem_draws)
                )
            elif act.kind == ACT_MENDOU:
                evals.append(
                    self._eval_mendou(obs, act, hand, melds, open_used, profiles, rem_draws, best_discard_ev, cur_bank)
                )
            elif act.kind == ACT_PAPODOU:
                if qg_profiles is None:
                    qg_burn = cur_bank if (rules.dushan_mode and rules.full_burn_on_repao_robkong) else 0.0
                    qg_profiles = self.opp_model.analyze_all(
                        obs,
                        self_burn_at_risk=burn_risk,
                        is_qianggang_eval=True,
                        extra_repao_loss=qg_burn,
                    )
                evals.append(
                    self._eval_papodou(obs, act, hand, melds, open_used, profiles, qg_profiles, rem_draws, cur_bank)
                )
            elif act.kind == ACT_PONG:
                evals.append(
                    self._eval_pong(obs, act, hand, melds, open_used, profiles, tile_danger)
                )
            elif act.kind == ACT_DIANDOU:
                evals.append(
                    self._eval_diandou(obs, act, hand, melds, open_used, profiles, rem_draws, cur_bank)
                )

        evals.sort(key=lambda e: e.total_ev, reverse=True)
        return evals

    # ---------- 各类动作精确 EV 子函数 ----------

    def _eval_discard(
        self,
        obs: Observation,
        act: Action,
        hand: Sequence[int],
        melds: Sequence[Meld],
        open_used: Sequence[int],
        profiles: Dict[int, OpponentProfile],
        tile_danger: Sequence[float],
    ) -> ActionEval:
        rules = obs.rules
        me = obs.player
        t = act.tile
        work = list(hand)
        work[t] -= 1

        is_cf_yaoji_cand = (
            not rules.dushan_mode and rules.enable_chongfeng_chicken and t == TILE_YAOJI and obs.chongfeng_yaoji_owner == -1
        )
        is_cf_wugu_cand = (
            not rules.dushan_mode
            and rules.enable_chongfeng_chicken
            and rules.enable_wugu_chicken
            and t == TILE_WUGU
            and obs.chongfeng_wugu_owner == -1
        )
        ji_tag = obs.ji_name_if_discarded(me, t) if rules.dushan_mode else ""
        auto_bj = (
            rules.dushan_mode
            and rules.enable_baoting
            and rules.baojiao_auto
            and not obs.first_discard_done[me]
        )

        off_ev, cb_ev, sh_after, live_after, tag = self._evaluate_hand13(
            obs,
            work,
            melds,
            open_used,
            profiles,
            do_two_step=True,
            extra_chongfeng_yaoji=is_cf_yaoji_cand,
            extra_chongfeng_wugu=is_cf_wugu_cand,
            discard_tile_kept=t,
            discard_ji_tag=ji_tag,
            auto_baojiao_if_tenpai=auto_bj,
        )
        big_ev_d, big_qys_suit_d, big_suit_tiles_d, _ = self._last_big_info

        cf_delta, cf_note = self._chicken_discard_delta(obs, t, sh_after, live_after, profiles)
        cb_ev += cf_delta

        # 第一巡同轮跟打: 若前三家首弃皆同张 t, 我跟打 t 立即净收庄家 +follow_pay (扣除庄家拿通行证与4鸡的份额)
        follow_note = ""
        if (
            rules.dushan_mode
            and rules.first_round_follow
            and not obs.follow_dealer
            and obs.total_discards == 3
            and not obs.first_discard_done[me]
            and me != obs.dealer
        ):
            t0 = obs.first_discard_tiles[obs.dealer]
            if t0 is not None and t == t0:
                others_ok = all(
                    obs.first_discard_tiles[p] == t0
                    for p in range(4)
                    if p != me
                )
                if others_ok:
                    # 我实收 +3 (胡牌与流局均照收!), 庄家获4手中鸡+通行证对我方期望代价约 ~1.6
                    cb_ev += (float(rules.follow_pay) - 1.6) * rules.base_score
                    follow_note = f"同轮跟打(+{rules.follow_pay})"

        danger = tile_danger[t] * self.params.defense_weight
        feed_pong_cost = 0.0
        for prof in profiles.values():
            if prof.p_daduizi >= 0.55 or max(prof.p_qingyise) >= 0.45:
                feed_pong_cost += prof.tile_pong_prob[t] * (1.2 + 2.6 * prof.p_daduizi) * self.params.feed_pong_weight
        danger_ev = -(danger + feed_pong_cost)

        if sh_after >= 2 and obs.wall_remaining <= 24 and danger >= 1.2:
            danger_ev *= self.params.late_fold_mult

        total_ev = off_ev + cb_ev + danger_ev

        parts = [tag]
        if cf_note:
            parts.append(cf_note)
        if follow_note:
            parts.append(follow_note)
        if danger >= 1.5:
            parts.append(f"放炮高危({-danger:.1f})")
        elif danger <= 0.25 and any(p.p_tenpai >= 0.45 for p in profiles.values()):
            parts.append("安全牌")

        return ActionEval(
            action=act,
            total_ev=total_ev,
            win_ev=off_ev,
            chicken_bean_ev=cb_ev,
            danger_ev=danger_ev,
            shanten_after=sh_after,
            live_ukeire=live_after,
            reason=" | ".join(parts),
            extra={
                "big_ev": big_ev_d,
                "big_qys_suit": big_qys_suit_d,
                "big_suit_tiles": big_suit_tiles_d,
            },
        )

    def _eval_baoting(
        self,
        obs: Observation,
        act: Action,
        hand: Sequence[int],
        melds: Sequence[Meld],
        open_used: Sequence[int],
        profiles: Dict[int, OpponentProfile],
        tile_danger: Sequence[float],
        rem_draws: float,
    ) -> ActionEval:
        rules = obs.rules
        t = act.tile
        work = list(hand)
        work[t] -= 1

        off_ev, w_live, _ = self._evaluate_tenpai_hand(
            obs, work, melds, open_used, rem_draws, is_baoting=True, profiles=profiles
        )
        cb_ev = self._current_bank_value(obs, work, melds, discard_tile_kept=t)

        p_win_fast = _draw_prob(float(max(0, w_live)), float(max(1, sum(obs.unseen_counts))), rem_draws * 1.4)
        exposure = (1.0 - p_win_fast) * min(1.0, rem_draws / 12.0)
        shabao_risk = exposure * 0.22 * (14.0 + rules.shabao_penalty) * rules.base_score * self.params.baoting_shabao_w
        danger_ev = -(tile_danger[t] * self.params.defense_weight + shabao_risk)

        if w_live == 0:
            danger_ev -= 14.0

        total_ev = off_ev + cb_ev + danger_ev
        return ActionEval(
            action=act,
            total_ev=total_ev,
            win_ev=off_ev,
            chicken_bean_ev=cb_ev,
            danger_ev=danger_ev,
            shanten_after=0,
            live_ukeire=w_live,
            reason=f"报听+{rules.baoting_bonus}番(活{w_live}张, 杀报风险{-shabao_risk:.1f})",
        )

    def _zero_wall_huangzhuang_ev(
        self,
        obs: Observation,
        work: Sequence[int],
        new_melds: Sequence[Meld],
        profiles: Dict[int, OpponentProfile],
    ) -> ActionEval:
        """独山牌墙=0时开杠会立刻触发黄庄 (无杠分无鸡分, 仅结算包大牌面)."""
        rules = obs.rules
        waits = waiting_tiles(work, len(new_melds), None)
        opp_tp_sum = sum(p.p_tenpai for p in profiles.values())
        if waits:
            max_pat = 0
            w2 = list(work)
            for wt in waits:
                w2[wt] += 1
                pat = evaluate_hand_pattern(w2, new_melds, rules, win_tile=wt)
                w2[wt] -= 1
                if pat is not None and pat.base_fan > max_pat:
                    max_pat = pat.base_fan
            ev = ((rules.zi_mo_base + max_pat) * (3.0 - opp_tp_sum) if rules.huang_baodapai else 0.0) * rules.base_score
            return ActionEval(Action(ACT_PASS), total_ev=ev, win_ev=ev, shanten_after=0, reason="牌墙尽开杠即流局(听牌)")
        ev = (-(opp_tp_sum * (rules.zi_mo_base + 2.2)) if rules.huang_baodapai else 0.0) * rules.base_score
        return ActionEval(Action(ACT_PASS), total_ev=ev, win_ev=ev, shanten_after=shanten(work, len(new_melds)), reason="牌墙尽开杠即流局(未听)")

    def _eval_mendou(
        self,
        obs: Observation,
        act: Action,
        hand: Sequence[int],
        melds: Sequence[Meld],
        open_used: Sequence[int],
        profiles: Dict[int, OpponentProfile],
        rem_draws: float,
        best_discard_ev: float,
        cur_bank: float,
    ) -> ActionEval:
        rules = obs.rules
        t = act.tile
        work = list(hand)
        work[t] -= 4
        new_melds = list(melds) + [Meld(MELD_MENDOU, t)]
        ou2 = list(open_used)
        ou2[t] += 4

        if rules.dushan_mode and obs.wall_remaining == 0:
            hz = self._zero_wall_huangzhuang_ev(obs, work, new_melds, profiles)
            hz.action = act
            return hz

        off_ev, cb_ev, sh_after, live_after, tag = self._evaluate_hand13(
            obs, work, new_melds, ou2, profiles, do_two_step=(shanten(work, len(new_melds)) == 1)
        )
        total_unseen = max(1, sum(obs.unseen_counts))
        opp_tp_avg = sum(p.p_tenpai for p in profiles.values()) / 3.0
        p_tp = self._estimate_tenpai_prob(sh_after, live_after, rem_draws, total_unseen, opp_tp_avg)

        if not rules.dushan_mode and rules.draw_keep_mendou_for_tenpai and not rules.draw_settle_chickens_beans:
            cb_ev += 3.0 * rules.bean_mendou * rules.base_score * p_tp * 0.30

        ds = self.params.mendou_draw_scale
        gsh_mult = 3.0 * (rules.gang_kai_base + 2.5) if rules.dushan_mode else 3.0 * (rules.gangshanghua_bonus + rules.zimo_bonus + 2.5)
        if sh_after == 0:
            waits = waiting_tiles(work, len(new_melds), None if rules.dushan_mode else ou2)
            w_live = sum(obs.unseen_counts[w] for w in waits)
            p_gsh = w_live / total_unseen
            off_ev += p_gsh * gsh_mult * ds
        elif sh_after == 1:
            off_ev += ((live_after / total_unseen) * 4.5 + 0.6) * ds
        else:
            off_ev += ((min(live_after, 40) / total_unseen) * 3.2 + 0.8) * ds

        repao_burn = (cur_bank + 3.0 * rules.bean_mendou) if rules.dushan_mode else (3.0 * rules.bean_mendou)
        repao_profiles = self.opp_model.analyze_all(
            obs, self_burn_at_risk=0.0, extra_repao_loss=repao_burn
        )
        repao_dangers = self.opp_model.combined_tile_danger(repao_profiles)
        in_hand_dangers = sorted(repao_dangers[x] for x in range(NUM_TILE_TYPES) if work[x] > 0)
        safest_after = in_hand_dangers[0] if in_hand_dangers else 0.0
        danger_ev = -safest_after * 0.75 * self.params.defense_weight

        total_ev = off_ev + cb_ev + danger_ev
        pts_lbl = 3 * rules.bean_mendou
        return ActionEval(
            action=act,
            total_ev=total_ev,
            win_ev=off_ev,
            chicken_bean_ev=cb_ev,
            danger_ev=danger_ev,
            shanten_after=sh_after,
            live_ukeire=live_after,
            reason=f"暗杠{tile_to_cn(t)}(+{pts_lbl}鸡+通行证) | {tag}",
        )

    def _eval_papodou(
        self,
        obs: Observation,
        act: Action,
        hand: Sequence[int],
        melds: Sequence[Meld],
        open_used: Sequence[int],
        profiles: Dict[int, OpponentProfile],
        qg_profiles: Dict[int, OpponentProfile],
        rem_draws: float,
        cur_bank: float,
    ) -> ActionEval:
        rules = obs.rules
        t = act.tile
        work = list(hand)
        work[t] -= 1
        new_melds = [
            Meld(MELD_PAPODOU, m.tile, m.from_player) if (m.meld_type == MELD_PONG and m.tile == t) else m
            for m in melds
        ]
        ou2 = list(open_used)
        ou2[t] += 1

        if rules.dushan_mode and obs.wall_remaining == 0:
            hz = self._zero_wall_huangzhuang_ev(obs, work, new_melds, profiles)
            # 仍需考虑先被抢杠的风险
            qg_d = sum(p.tile_danger_ev[t] for p in qg_profiles.values()) * self.params.defense_weight
            hz.action = act
            hz.danger_ev = -qg_d
            hz.total_ev -= qg_d
            return hz

        off_ev, cb_ev, sh_after, live_after, tag = self._evaluate_hand13(
            obs, work, new_melds, ou2, profiles, do_two_step=(shanten(work, len(new_melds)) == 1)
        )
        total_unseen = max(1, sum(obs.unseen_counts))
        gsh_mult = 3.0 * (rules.gang_kai_base + 2.5) if rules.dushan_mode else 3.0 * (rules.gangshanghua_bonus + rules.zimo_bonus + 2.5)
        if sh_after == 0:
            waits = waiting_tiles(work, len(new_melds), None if rules.dushan_mode else ou2)
            w_live = sum(obs.unseen_counts[w] for w in waits)
            p_gsh = w_live / total_unseen
            off_ev += p_gsh * gsh_mult * self.params.mendou_draw_scale
        else:
            off_ev += ((min(live_after, 40) / total_unseen) * 3.5 + 0.5) * self.params.mendou_draw_scale

        qg_danger = sum(p.tile_danger_ev[t] for p in qg_profiles.values())
        p_qg_any = 1.0
        for p in qg_profiles.values():
            p_qg_any *= 1.0 - p.tile_ron_prob[t]
        p_qg_any = 1.0 - p_qg_any
        # 被抢杠既拿不到补杠分, 独山模式下还全烧 cur_bank (已含在 qg_profiles extra_repao_loss 中!)
        qg_total_risk = (qg_danger + p_qg_any * (3.0 * rules.bean_papodou * rules.base_score)) * self.params.defense_weight

        repao_burn = (cur_bank + 3.0 * rules.bean_papodou) if rules.dushan_mode else (3.0 * rules.bean_papodou)
        repao_profiles = self.opp_model.analyze_all(obs, self_burn_at_risk=0.0, extra_repao_loss=repao_burn)
        repao_dangers = self.opp_model.combined_tile_danger(repao_profiles)
        in_hand_dangers = sorted(repao_dangers[x] for x in range(NUM_TILE_TYPES) if work[x] > 0)
        safest_after = in_hand_dangers[0] if in_hand_dangers else 0.0
        danger_ev = -(qg_total_risk + safest_after * 0.7 * self.params.defense_weight)

        total_ev = off_ev + cb_ev + danger_ev
        pts_lbl = 3 * rules.bean_papodou
        return ActionEval(
            action=act,
            total_ev=total_ev,
            win_ev=off_ev,
            chicken_bean_ev=cb_ev,
            danger_ev=danger_ev,
            shanten_after=sh_after,
            live_ukeire=live_after,
            reason=f"补杠{tile_to_cn(t)}(+{pts_lbl}鸡 抢杠风险{-qg_total_risk:.1f}) | {tag}",
        )

    def _dushan_claim_ji_ev(
        self,
        obs: Observation,
        tile: int,
        p_tp_me: float,
        profiles: Dict[int, OpponentProfile],
        rem_draws: float,
    ) -> Tuple[float, str]:
        """计算碰/明杠对手打出的鸡牌带来的 双向责任鸡溢价 + 剥夺对手明鸡 净收益."""
        rules = obs.rules
        if tile not in obs.ji_tiles:
            return 0.0, ""
        discarder = obs.last_discard_player
        tag = "幺鸡"
        if obs.ji_events:
            last_ev = obs.ji_events[-1]
            if last_ev[0] == discarder and last_ev[3] == tile:
                tag = last_ev[2]

        g_mult = self._ev_gold_mult(obs, tile)
        val = float(rules.ji_value_for_tag(tag)) * g_mult
        hold_v = float(rules.ji_hold) * g_mult
        prem = max(0.0, val - hold_v)

        opp_tp_avg = sum(p.p_tenpai for p in profiles.values()) / 3.0
        p_draw = math.exp(-0.22 * rem_draws * (0.45 + opp_tp_avg))
        p_hu = 1.0 - p_draw

        disc_prof = profiles.get(discarder)
        p_disc_tp = disc_prof.p_tenpai if disc_prof is not None else opp_tp_avg

        # 1) 双向责任鸡溢价: 我听牌则收 +prem, 我未听牌则倒赔 -prem!
        zeren_ev = (2.0 * p_tp_me - 1.0) * prem if rules.enable_zeren_chicken else 0.0
        # 2) 剥夺打出者的明鸡: 打出者听牌时本来要收我 val, 未听牌时本来要赔我包鸡 val
        deny_ev = (p_disc_tp - ((1.0 - p_disc_tp) if rules.end_baoji else 0.0)) * val
        net = p_hu * (zeren_ev + deny_ev) * rules.base_score
        note = f"吃{tag}(溢价{prem:.0f})" if prem > 0 else "吃鸡牌"
        return net, note

    def _eval_diandou(
        self,
        obs: Observation,
        act: Action,
        hand: Sequence[int],
        melds: Sequence[Meld],
        open_used: Sequence[int],
        profiles: Dict[int, OpponentProfile],
        rem_draws: float,
        cur_bank: float,
    ) -> ActionEval:
        rules = obs.rules
        t = act.tile
        work = list(hand)
        work[t] -= 3
        new_melds = list(melds) + [Meld(MELD_DIANDOU, t, from_player=obs.last_discard_player)]
        ou2 = list(open_used)
        ou2[t] += 4

        if rules.dushan_mode and obs.wall_remaining == 0:
            hz = self._zero_wall_huangzhuang_ev(obs, work, new_melds, profiles)
            hz.action = act
            return hz

        off_ev, cb_ev, sh_after, live_after, tag = self._evaluate_hand13(
            obs, work, new_melds, ou2, profiles, do_two_step=(shanten(work, len(new_melds)) == 1)
        )
        total_unseen = max(1, sum(obs.unseen_counts))
        opp_tp_avg = sum(p.p_tenpai for p in profiles.values()) / 3.0
        p_tp = self._estimate_tenpai_prob(sh_after, live_after, rem_draws, total_unseen, opp_tp_avg)

        zeren_note = ""
        if rules.dushan_mode:
            z_ev, zeren_note = self._dushan_claim_ji_ev(obs, t, p_tp, profiles, rem_draws)
            cb_ev += z_ev
        elif rules.enable_zeren_chicken:
            if t == TILE_YAOJI and obs.chongfeng_yaoji_owner == obs.last_discard_player and obs.zeren_yaoji_pair is None:
                if TILE_YAOJI not in obs.discards[obs.last_discard_player]:
                    cb_ev += 2.2 * rules.chicken_normal_val * p_tp
            if rules.enable_wugu_chicken and t == TILE_WUGU and obs.chongfeng_wugu_owner == obs.last_discard_player and obs.zeren_wugu_pair is None:
                if TILE_WUGU not in obs.discards[obs.last_discard_player]:
                    cb_ev += 2.2 * rules.chicken_wugu_val * p_tp

        ds = self.params.mendou_draw_scale
        gsh_mult = 3.0 * (rules.gang_kai_base + 2.5) if rules.dushan_mode else 3.0 * (rules.gangshanghua_bonus + 2.5)
        if sh_after == 0:
            waits = waiting_tiles(work, len(new_melds), None if rules.dushan_mode else ou2)
            w_live = sum(obs.unseen_counts[w] for w in waits)
            off_ev += (w_live / total_unseen) * gsh_mult * ds
        elif sh_after == 1:
            off_ev += ((live_after / total_unseen) * 4.0 + 0.7) * ds
        else:
            off_ev += ((min(live_after, 40) / total_unseen) * 2.8 + 0.7) * ds

        skip_turns = (obs.player - obs.last_discard_player - 1) % 4
        off_ev += skip_turns * 0.25

        repao_burn = (cur_bank + rules.bean_diandou) if rules.dushan_mode else rules.bean_diandou
        repao_profiles = self.opp_model.analyze_all(obs, self_burn_at_risk=0.0, extra_repao_loss=repao_burn)
        repao_dangers = self.opp_model.combined_tile_danger(repao_profiles)
        in_hand_dangers = sorted(repao_dangers[x] for x in range(NUM_TILE_TYPES) if work[x] > 0)
        safest_after = in_hand_dangers[0] if in_hand_dangers else 0.0
        danger_ev = -safest_after * 0.75 * self.params.defense_weight

        total_ev = off_ev + cb_ev + danger_ev
        head = f"明杠{tile_to_cn(t)}(+{rules.bean_diandou}鸡+通行证)"
        if zeren_note:
            head = f"{zeren_note} | {head}"
        return ActionEval(
            action=act,
            total_ev=total_ev,
            win_ev=off_ev,
            chicken_bean_ev=cb_ev,
            danger_ev=danger_ev,
            shanten_after=sh_after,
            live_ukeire=live_after,
            reason=f"{head} | {tag}",
        )

    def _eval_pong(
        self,
        obs: Observation,
        act: Action,
        hand: Sequence[int],
        melds: Sequence[Meld],
        open_used: Sequence[int],
        profiles: Dict[int, OpponentProfile],
        tile_danger: Sequence[float],
    ) -> ActionEval:
        rules = obs.rules
        t = act.tile
        work = list(hand)
        work[t] -= 2
        new_melds = list(melds) + [Meld(MELD_PONG, t, from_player=obs.last_discard_player)]
        ou2 = list(open_used)
        ou2[t] += 3

        best_total = -1e9
        best_off = 0.0
        best_cb = 0.0
        best_danger = 0.0
        best_sh = 99
        best_live = 0
        best_tag = ""
        best_d = -1

        cur_hand_dangers = [tile_danger[x] for x in range(NUM_TILE_TYPES) if hand[x] > 0]
        baseline_disc_danger = min(cur_hand_dangers) if cur_hand_dangers else 0.0

        for d in range(NUM_TILE_TYPES):
            if work[d] == 0:
                continue
            work[d] -= 1
            d_tag = obs.ji_name_if_discarded(obs.player, d) if rules.dushan_mode else ""
            off_ev, cb_ev, sh_after, live_after, tag = self._evaluate_hand13(
                obs,
                work,
                new_melds,
                ou2,
                profiles,
                do_two_step=(shanten(work, len(new_melds)) == 1),
                discard_tile_kept=d,
                discard_ji_tag=d_tag,
            )
            inc_danger = max(0.0, tile_danger[d] - baseline_disc_danger * 0.75)
            danger_ev = -inc_danger * self.params.defense_weight
            tot = off_ev + cb_ev + danger_ev
            work[d] += 1
            if tot > best_total:
                best_total, best_off, best_cb, best_danger = tot, off_ev, cb_ev, danger_ev
                best_sh, best_live, best_tag = sh_after, live_after, tag
                best_d = d

        best_work = list(work)
        if best_d >= 0 and best_work[best_d] > 0:
            best_work[best_d] -= 1

        cur_sh_before = shanten(hand, len(melds))
        s_ddz_before = shanten_daduizi(hand, len(melds), open_used)
        s_ddz_after = shanten_daduizi(best_work, len(new_melds), ou2)
        open_mask_before = 0
        for m in melds:
            open_mask_before |= 1 << tile_suit(m.tile)
        open_mask = open_mask_before | (1 << tile_suit(t))
        su_t = tile_suit(t)
        qys_before = shanten_qingyise(hand, su_t, len(melds), open_mask_before)
        qys_after = shanten_qingyise(best_work, su_t, len(new_melds), open_mask)
        suit_tiles_after = sum(best_work[su_t * 9 : su_t * 9 + 9]) + 3 * sum(
            1 for m in new_melds if tile_suit(m.tile) == su_t
        )
        best_qys = min(shanten_qingyise(best_work, su, len(new_melds), open_mask) for su in range(3))

        live_pairs_after = sum(
            1 for x, c in enumerate(best_work) if c == 2 and ou2[x] == 0 and obs.unseen_counts[x] >= 1
        )
        live_pair_tiles_after = sum(
            obs.unseen_counts[x] for x, c in enumerate(best_work) if c == 2 and ou2[x] == 0 and obs.unseen_counts[x] >= 1
        )
        is_chicken_tile = (t in obs.ji_tiles) if rules.dushan_mode else ((t == TILE_YAOJI) or (rules.enable_wugu_chicken and t == TILE_WUGU))
        preserve_qd_before = len(melds) == 0 and shanten_qidui(hand, 0) <= 1 and not is_chicken_tile
        _, rev_ji_before = self._current_bank_split(obs, hand, melds)
        ddz_ji_damp = (
            max(0.30, 1.0 - rev_ji_before * 0.20)
            if (rules.dushan_mode and rules.end_baoji and rev_ji_before > 0.0)
            else 1.0
        )

        is_big_qys_pong = (
            (
                (qys_after <= 1 and suit_tiles_after >= 9 and best_sh <= 2 and obs.wall_remaining >= 14)
                or (qys_after == 2 and suit_tiles_after >= 11 and best_sh <= 2 and obs.wall_remaining >= 24)
            )
            and (qys_after < qys_before or qys_after == 0)
        )
        is_big_ddz_pong = (
            not preserve_qd_before
            and obs.wall_remaining >= 12
            and (
                (s_ddz_after == 0 and best_live >= 2)
                or (
                    s_ddz_after == 1
                    and s_ddz_after < s_ddz_before
                    and best_sh <= 2
                    and live_pair_tiles_after >= 2
                    and (live_pairs_after >= 2 or (len(new_melds) == 3 and live_pairs_after >= 1))
                )
                or (len(new_melds) == 4 and best_live >= 1)
            )
        )
        is_ddz_stage1_pong = (
            not preserve_qd_before
            and not is_big_ddz_pong
            and s_ddz_after < s_ddz_before
            and best_sh <= 2
            and (
                (
                    s_ddz_after == 2
                    and obs.wall_remaining >= 20
                    and live_pair_tiles_after >= 4
                    and (live_pairs_after >= 3 or (len(new_melds) >= 2 and live_pairs_after >= 2))
                )
                or (
                    len(new_melds) == 1
                    and s_ddz_after == 3
                    and count_valid_beans(melds) == 0
                    and obs.wall_remaining >= 28
                    and live_pairs_after >= 3
                    and live_pair_tiles_after >= 5
                )
            )
        )

        skip_turns = (obs.player - obs.last_discard_player - 1) % 4
        tempo_bonus = skip_turns * 0.28
        if best_sh < cur_sh_before:
            tempo_bonus += (1.15 if best_sh == 0 else (0.72 if best_sh == 1 else 0.45)) * max(0.5, self.params.call_speed_boost)
        elif is_big_qys_pong:
            tempo_bonus += (1.05 if qys_after == 0 else (0.78 if qys_after == 1 else 0.48)) * max(0.55, self.params.call_speed_boost)
        if is_big_ddz_pong:
            tempo_bonus += (1.10 if (s_ddz_after == 0 or len(new_melds) == 4) else 0.90) * ddz_ji_damp
        elif is_ddz_stage1_pong:
            tempo_bonus += (0.72 if s_ddz_after == 2 else 0.45) * ddz_ji_damp
        best_off += tempo_bonus
        best_total += tempo_bonus

        rem_draws = max(0.5, obs.wall_remaining / 4.0)
        total_unseen = max(1, sum(obs.unseen_counts))
        opp_tp_avg = sum(p.p_tenpai for p in profiles.values()) / 3.0
        p_tp = self._estimate_tenpai_prob(best_sh, best_live, rem_draws, total_unseen, opp_tp_avg)
        if self.chicken_rush:
            fixed_cb_p = self._fixed_chicken_bean_value(obs, hand, melds)
            if fixed_cb_p >= 6.0:
                boost = min(2.8, (fixed_cb_p - 4.0) * 0.22)
                if best_sh == 0:
                    best_cb += boost
                    best_total += boost
                elif best_sh < cur_sh_before:
                    best_cb += boost * 0.65
                    best_total += boost * 0.65

        zeren_note = ""
        if rules.dushan_mode:
            z_ev, zeren_note = self._dushan_claim_ji_ev(obs, t, p_tp, profiles, rem_draws)
            best_cb += z_ev
            best_total += z_ev
        elif rules.enable_zeren_chicken:
            if t == TILE_YAOJI and obs.chongfeng_yaoji_owner == obs.last_discard_player and obs.zeren_yaoji_pair is None:
                if TILE_YAOJI not in obs.discards[obs.last_discard_player]:
                    bonus = (2.2 * rules.chicken_normal_val + 2.0) * p_tp * rules.base_score
                    best_cb += bonus
                    best_total += bonus
                    zeren_note = "吃责任幺鸡!"
            if (
                rules.enable_wugu_chicken
                and t == TILE_WUGU
                and obs.chongfeng_wugu_owner == obs.last_discard_player
                and obs.zeren_wugu_pair is None
            ):
                if TILE_WUGU not in obs.discards[obs.last_discard_player]:
                    bonus = (2.2 * rules.chicken_wugu_val + 3.0) * p_tp * rules.base_score
                    best_cb += bonus
                    best_total += bonus
                    zeren_note = "吃责任乌骨鸡!"

        if best_sh == 0 or (is_chicken_tile and best_sh <= 1) or is_big_qys_pong or is_big_ddz_pong or is_ddz_stage1_pong:
            flex_cost = 0.0
        elif best_sh < cur_sh_before:
            if count_valid_beans(new_melds) == 0 and s_ddz_after > 2 and best_qys > 2:
                flex_cost = self.params.pong_flex_nobean * 0.42
            else:
                flex_cost = self.params.pong_flex_bean * 0.55
        else:
            flex_cost = self.params.pong_flex_nobean if count_valid_beans(new_melds) == 0 else self.params.pong_flex_bean

        if obs.unseen_counts[t] >= 1:
            p_papo = _draw_prob(1.0, float(total_unseen), rem_draws)
            papo_opt = p_papo * 3.0 * rules.bean_papodou * p_tp * 0.65
            best_cb += papo_opt
            best_total += papo_opt

        best_total -= flex_cost
        parts = [f"碰{tile_to_cn(t)}", best_tag]
        if zeren_note:
            parts.insert(0, zeren_note)

        return ActionEval(
            action=act,
            total_ev=best_total,
            win_ev=best_off - flex_cost,
            chicken_bean_ev=best_cb,
            danger_ev=best_danger,
            shanten_after=best_sh,
            live_ukeire=best_live,
            reason=" | ".join(parts),
        )
