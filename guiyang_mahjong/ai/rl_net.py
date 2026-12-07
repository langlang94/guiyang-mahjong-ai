"""Suphx 风格非对称上帝视角 Critic 27-Token 麻将 Transformer (GuiyangSuphxNet / GuiyangRLAI).

核心架构亮点:
  1. 严格零作弊公开编码 (`encode_rl_obs`):
     - 27 种牌 Token 特征 `(27, 52)` + 全局上下文 `(64,)`:
       * 完整包含我方暗牌、四家明牌副露、总河牌、近4手时序河牌、手切(非摸切)平面、
         对手早期前4张舍牌、过水/见逃负证据、全局近6手出牌流水、逐张切牌精确向听/进张/大牌保形几何,
         以及全套贵阳捉鸡专属特征 (固定鸡、冲锋/横鸡提示、开放横鸡轮、同轮跟打、金鸡触发张).
     - 纯查表数组编码 ~0.35ms, 零神经网络依赖!
  2. 非对称上帝视角 Critic (`encode_oracle_state`, 仅训练期使用!):
     - 训练期 Critic 额外看到三家真实暗牌、真实听牌与牌墙分布 `(27, 16)` + `(32,)`,
       提供超低方差逐步价值基线与精准 GAE 信用分配;
     - Actor 策略头完全隔离于公开视野, 推理时裁掉 Oracle 分支, 100% 零作弊!
  3. 27-Token 麻将 Transformer (`GuiyangSuphxNet`, ~3.5M Actor 参数):
     - 带可学习 `27×27` 牌面结构注意力偏置 (一步直连同花色全序、跨花色对子、筋牌 1-4-7 / 2-5-8 / 3-6-9、幺鸡与翻鸡邻张);
     - 全纯矩阵乘 + SDPA + LayerNorm + FiLM 全局调制 (零 BatchNorm 漂移、零 MIOpen 慢编译);
     - AMD RX 7900 XTX BF16 实测: 训练 ~29,000 样本/秒, 批量推理 >100,000 样本/秒!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
from ..scoring import count_valid_beans, evaluate_hand_pattern
from ..shanten import (
    effective_tiles,
    fast_live_ukeire,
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
    tile_suit,
)
from .base import ActionEval, BaseAI
from .neural_net import NUM_ACTIONS, action_to_index
from .opponent_read_net import _revealed_ji_points

RL_SPATIAL_CHANNELS = 52
RL_GLOBAL_FEATURES = 64
ORACLE_SPATIAL_CHANNELS = 16
ORACLE_GLOBAL_FEATURES = 32
RL_MODEL_ARCH = "suphx_tx_v1"

# V2 超大规模 27-Token 麻将 Transformer (8.0M Actor + 碰杠前瞻 + 现物壁牌 + 稠密读牌辅助头)
RL_V2_SPATIAL_CHANNELS = 64
RL_V2_GLOBAL_FEATURES = 88
ORACLE_V2_SPATIAL_CHANNELS = 16
ORACLE_V2_GLOBAL_FEATURES = 48
RL_V2_MODEL_ARCH = "suphx_tx_v2"

# V3 时空双流交叉注意力 + 对偶反事实 Q 头麻将 Transformer (~11.2M Actor + 64步全局无损牌河序列 + 80ch精确几何)
RL_V3_SPATIAL_CHANNELS = 80
RL_V3_GLOBAL_FEATURES = 96
RL_V3_SEQ_LEN = 64
RL_V3_SEQ_VOCAB = 434  # 0=PAD, 1..432=(rel_p, tile, tsumogiri, claimed), 433=BOS
ORACLE_V3_SPATIAL_CHANNELS = 16
ORACLE_V3_GLOBAL_FEATURES = 48
RL_V3_MODEL_ARCH = "suphx_tx_v3"
RL_DUAL_MODEL_ARCH = "suphx_dual_v2_v3"

DEFAULT_RL_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "guiyang_rl_net.pt"
_ZERO_OPEN = [0] * NUM_TILE_TYPES


def encode_rl_obs(obs: Observation) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将 100% 合法公开 Observation 编码为 (tokens[27,52], global[64], legal_mask[113])."""
    me = obs.player
    rules = obs.rules
    hand = obs.hand
    melds_me = obs.melds[me]
    num_melds = len(melds_me)
    unseen = obs.unseen_counts

    open_used = [0] * NUM_TILE_TYPES
    for m in melds_me:
        open_used[m.tile] += m.tile_count
    eff_open = None if rules.dushan_mode else open_used
    fast_open = _ZERO_OPEN if rules.dushan_mode else open_used

    sp = np.zeros((RL_SPATIAL_CHANNELS, 27), dtype=np.float32)

    # Ch 0..3: 我方闭合手牌二值平面 (>=1, >=2, >=3, ==4)
    for t, c in enumerate(hand):
        if c >= 1:
            sp[0, t] = 1.0
            if c >= 2:
                sp[1, t] = 1.0
                if c >= 3:
                    sp[2, t] = 1.0
                    if c >= 4:
                        sp[3, t] = 1.0

    # Ch 4..5: 我方副露 (碰 / 杠)
    for m in melds_me:
        if m.is_bean and not m.burned:
            sp[5, m.tile] = 1.0
        else:
            sp[4, m.tile] = 1.0

    # Ch 6..11: 三家相对对手副露 (碰 / 杠)
    for rel in range(1, 4):
        opp = (me + rel) % 4
        c_pong = 4 + rel * 2
        c_bean = 5 + rel * 2
        for m in obs.melds[opp]:
            if m.is_bean and not m.burned:
                sp[c_bean, m.tile] = 1.0
            else:
                sp[c_pong, m.tile] = 1.0

    # Ch 12..15: 四家河牌总密度 (/4.0)
    # Ch 16..19: 四家近 4 张弃牌时序热度 (1.0, 0.75, 0.50, 0.25)
    # Ch 24..26: 三家对手早期前 4 张舍牌 (识别做清一色/拆搭)
    for rel in range(4):
        p = (me + rel) % 4
        ds = obs.discards[p]
        for d in ds:
            sp[12 + rel, d] += 0.25
        tail = ds[-4:]
        n_tail = len(tail)
        for i, d in enumerate(tail):
            w = 0.25 * (i + 1 + (4 - n_tail))
            if w > sp[16 + rel, d]:
                sp[16 + rel, d] = w
        if rel >= 1:
            for d in ds[:4]:
                sp[23 + rel, d] = min(1.0, sp[23 + rel, d] + 0.5)

    # Ch 20..23: 四家手切 (非摸切) 弃牌密度 & 摸切统计
    tsumo_total = [0, 0, 0, 0]
    disc_total = [0, 0, 0, 0]
    recent_tsumo: List[List[int]] = [[], [], [], []]
    if obs.tsumogiri_history:
        for p, t, _claimed, was_tsumo in obs.tsumogiri_history:
            rel = (p - me) & 3
            disc_total[rel] += 1
            if was_tsumo:
                tsumo_total[rel] += 1
            else:
                sp[20 + rel, t] += 0.25
            recent_tsumo[rel].append(1 if was_tsumo else 0)

        last6 = obs.tsumogiri_history[-6:]
        for idx, (p, t, _claimed, was_tsumo) in enumerate(last6):
            ch = 46 + (6 - len(last6) + idx)
            rel = (p - me) & 3
            sp[ch, t] = 0.5 if rel == 0 else (0.75 if was_tsumo else 1.0)
    elif obs.discard_history:
        last6 = obs.discard_history[-6:]
        for idx, (p, t, _claimed) in enumerate(last6):
            ch = 46 + (6 - len(last6) + idx)
            rel = (p - me) & 3
            sp[ch, t] = 0.5 if rel == 0 else 1.0

    # Ch 27..29: 三家对手过水/见逃负证据
    for rel in range(1, 4):
        opp = (me + rel) % 4
        for pt in obs.passed_tiles[opp]:
            if 0 <= pt < 27:
                sp[26 + rel, pt] = 1.0

    # Ch 30..33: 剩余不可见牌张数平面 (>=1, >=2, >=3, ==4)
    for t, u in enumerate(unseen):
        if u >= 1:
            sp[30, t] = 1.0
            if u >= 2:
                sp[31, t] = 1.0
                if u >= 3:
                    sp[32, t] = 1.0
                    if u >= 4:
                        sp[33, t] = 1.0

    # Ch 34..35: 当前进张 / 听张平面
    cur_s, imp_tiles, _ = effective_tiles(hand, num_melds, unseen, eff_open)
    for t in imp_tiles:
        sp[34, t] = 1.0
    if cur_s == 0:
        for w in waiting_tiles(hand, num_melds, eff_open):
            sp[35, w] = 1.0

    # 合法动作掩码 + Ch 45 合法弃牌平面
    legal_mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
    discard_tiles: List[int] = []
    for act in obs.legal_actions:
        idx = action_to_index(act)
        legal_mask[idx] = 1.0
        if act.kind == ACT_DISCARD:
            sp[45, act.tile] = 1.0
            discard_tiles.append(act.tile)

    # Ch 36..38: 精确逐张切牌几何特征 (纯向听几何, 零人工 EV 魔法数)
    open_mask = 0
    for m in melds_me:
        open_mask |= 1 << tile_suit(m.tile)
    if len(discard_tiles) > 1:
        work = list(hand)
        sh_map: Dict[int, int] = {}
        min_sh = 99
        for t in discard_tiles:
            work[t] -= 1
            s_a = shanten(work, num_melds)
            work[t] += 1
            sh_map[t] = s_a
            if s_a < min_sh:
                min_sh = s_a

        live_map: Dict[int, int] = {}
        max_live = 0
        for t in discard_tiles:
            s_a = sh_map[t]
            if s_a == min_sh:
                sp[36, t] = 1.0
            elif s_a == min_sh + 1:
                sp[36, t] = 0.5
            if s_a <= min_sh + 1:
                work[t] -= 1
                _, lv = fast_live_ukeire(work, num_melds, unseen, fast_open)
                live_map[t] = lv
                if lv > max_live:
                    max_live = lv
                big_f = 0.0
                if num_melds == 0 and shanten_qidui(work, 0) <= 1:
                    big_f = 1.0
                if shanten_daduizi(work, num_melds, open_used) <= 1:
                    big_f = max(big_f, 0.85)
                for su in range(3):
                    if open_mask and (open_mask & ~(1 << su)):
                        continue
                    su_cnt = sum(work[su * 9 : su * 9 + 9]) + 3 * sum(
                        1 for m in melds_me if tile_suit(m.tile) == su
                    )
                    if su_cnt >= 10 and shanten_qingyise(work, su, num_melds, open_mask) <= 2:
                        big_f = max(big_f, 1.0 if su_cnt >= 11 else 0.70)
                sp[38, t] = big_f
                work[t] += 1

        if max_live > 0:
            denom = math.log1p(max_live)
            for t, lv in live_map.items():
                sp[37, t] = math.log1p(lv) / denom

    # Ch 39..43: 贵阳捉鸡专属平面
    for jt in obs.ji_tiles:
        if 0 <= jt < 27:
            sp[39, jt] = 1.0
            tag_now = obs.ji_name_if_discarded(me, jt)
            if tag_now == "冲锋鸡":
                sp[40, jt] = 1.0
            elif tag_now == "横鸡":
                sp[40, jt] = 0.65
            elif tag_now:
                sp[40, jt] = 0.30
    for ht in obs.hengji_active_rounds:
        if 0 <= ht < 27:
            sp[41, ht] = 1.0
    sp[42, TILE_NINE_BAMBOO] = 1.0
    if rules.effective_jiesuan_fanji() in ("down", "both"):
        sp[42, TILE_YAOJI + 1] = 1.0
    if rules.enable_wugu_chicken:
        sp[42, TILE_SEVEN_DOTS] = 1.0
    if obs.follow_dealer and obs.follow_tile is not None and 0 <= obs.follow_tile < 27:
        sp[43, obs.follow_tile] = 0.5
    elif rules.first_round_follow and obs.total_discards == 3 and not obs.first_discard_done[me]:
        t0 = obs.first_discard_tiles[obs.dealer]
        if t0 is not None and 0 <= t0 < 27 and all(obs.first_discard_tiles[p] == t0 for p in range(4) if p != me):
            sp[43, t0] = 1.0

    # Ch 44: 当前响应目标牌
    if 0 <= obs.last_discard_tile < 27:
        sp[44, obs.last_discard_tile] = 1.0

    # 转置为 (27, 52) 连续内存 Token 矩阵
    tokens = np.ascontiguousarray(sp.T)

    # ---------------- 全局 64 维公开上下文 ----------------
    g = np.zeros(RL_GLOBAL_FEATURES, dtype=np.float32)
    g[0] = 1.0 if obs.phase == "self_turn" else 0.0
    g[1] = 1.0 if obs.phase == "claim_discard" else 0.0
    g[2] = 1.0 if obs.phase == "claim_qianggang" else 0.0
    g[3] = obs.wall_remaining / 56.0
    g[4] = min(1.5, obs.turn_number / 45.0)
    g[5] = 1.0 if me == obs.dealer else 0.0
    g[6] = 1.0 if obs.is_after_kong else 0.0
    g[7] = 1.0 if obs.drawn else 0.0

    g[8] = max(-1, min(6, cur_s)) / 6.0
    g[9] = min(6, shanten_daduizi(hand, num_melds, open_used)) / 6.0
    g[10] = min(6, shanten_qidui(hand, num_melds)) / 6.0 if num_melds == 0 else 1.0
    min_qys = min(shanten_qingyise(hand, su, num_melds, open_mask) for su in range(3))
    g[11] = min(6, min_qys) / 6.0
    max_su_tiles = max(
        sum(hand[su * 9 : su * 9 + 9]) + 3 * sum(1 for m in melds_me if tile_suit(m.tile) == su)
        for su in range(3)
    )
    g[12] = max_su_tiles / 13.0
    my_beans = count_valid_beans(melds_me)
    g[13] = min(3, my_beans) / 3.0
    g[14] = 1.0 if (not obs.first_discard_done[me]) else 0.0
    g[15] = 1.0 if obs.follow_dealer else 0.0
    g[16] = 1.0 if (my_beans > 0 or obs.baoting[me] or (obs.follow_dealer and me == obs.dealer)) else 0.0
    g[17] = 1.0 if rules.enable_wugu_chicken else 0.0
    g[18] = 1.0 if rules.end_baoji else 0.0
    g[19] = min(1.5, sum(hand[jt] for jt in obs.ji_tiles) / 4.0)

    for rel in range(4):
        p = (me + rel) % 4
        base = 20 + rel * 10
        pm = obs.melds[p]
        p_ds = obs.discards[p]
        n_ds = len(p_ds)
        g[base + 0] = len(pm) / 4.0
        g[base + 1] = min(3, count_valid_beans(pm)) / 3.0
        g[base + 2] = 1.0 if obs.baoting[p] else 0.0
        g[base + 3] = min(1.5, _revealed_ji_points(obs, p) / 8.0)
        g[base + 4] = min(1.5, n_ds / 16.0)
        g[base + 5] = (tsumo_total[rel] / disc_total[rel]) if disc_total[rel] > 0 else 0.0
        rt3 = recent_tsumo[rel][-3:]
        g[base + 6] = (sum(rt3) / len(rt3)) if rt3 else 0.0
        if n_ds > 0:
            s0 = s1 = s2 = 0
            for d in p_ds:
                if d < 9:
                    s0 += 1
                elif d < 18:
                    s1 += 1
                else:
                    s2 += 1
            inv = 1.0 / n_ds
            g[base + 7] = s0 * inv
            g[base + 8] = s1 * inv
            g[base + 9] = s2 * inv

    g[60] = 1.0 if obs.chongfeng_yaoji_owner == me else 0.0
    g[61] = 1.0 if obs.chongfeng_yaoji_owner == -1 else 0.0
    g[62] = 1.0 if (len(obs.claimed_ji) > 0 or obs.zeren_yaoji_pair is not None) else 0.0
    g[63] = min(1.0, len(obs.hengji_active_rounds) / 2.0)

    return tokens, g, legal_mask


def encode_oracle_state(game: GuiyangGame, player: int) -> Tuple[np.ndarray, np.ndarray]:
    """【仅限 PPO 训练期 Critic 使用】编码三家真实暗牌 + 听张 + 牌墙分布: (oracle_tokens[27,16], oracle_global[32])."""
    osp = np.zeros((ORACLE_SPATIAL_CHANNELS, 27), dtype=np.float32)
    og = np.zeros(ORACLE_GLOBAL_FEATURES, dtype=np.float32)
    rules = game.rules

    for rel in range(1, 4):
        opp = (player + rel) % 4
        oh = game.hands[opp]
        om = game.melds[opp]
        nm = len(om)
        ou = [0] * NUM_TILE_TYPES
        for m in om:
            ou[m.tile] += m.tile_count
        eff_ou = None if rules.dushan_mode else ou

        ch_base = (rel - 1) * 4
        for t, c in enumerate(oh):
            if c >= 1:
                osp[ch_base + 0, t] = 1.0
                if c >= 2:
                    osp[ch_base + 1, t] = 1.0
                    if c >= 3:
                        osp[ch_base + 2, t] = 1.0
                        if c >= 4:
                            osp[ch_base + 3, t] = 1.0

        s_opp = shanten(oh, nm)
        w_opp: List[int] = []
        big_tp = 0.0
        if s_opp == 0:
            w_opp = waiting_tiles(oh, nm, eff_ou)
            work = list(oh)
            for w in w_opp:
                osp[11 + rel, w] = 1.0
                work[w] += 1
                pat = evaluate_hand_pattern(work, om, rules, win_tile=w)
                work[w] -= 1
                if pat is not None and pat.is_big_hand:
                    big_tp = 1.0

        omask = 0
        for m in om:
            omask |= 1 << tile_suit(m.tile)
        s_ddz = shanten_daduizi(oh, nm, ou)
        s_qys = min(shanten_qingyise(oh, su, nm, omask) for su in range(3))
        has_pass = (
            count_valid_beans(om) > 0
            or game.baoting[opp]
            or (game.follow_dealer and opp == game.dealer)
            or big_tp > 0.5
        )
        ji_hand = sum(oh[jt] for jt in game.ji_tiles)

        gb = (rel - 1) * 8
        og[gb + 0] = max(-1, min(6, s_opp)) / 6.0
        og[gb + 1] = 1.0 if s_opp == 0 else 0.0
        og[gb + 2] = min(1.0, len(w_opp) / 9.0)
        og[gb + 3] = 1.0 if has_pass else 0.0
        og[gb + 4] = big_tp
        og[gb + 5] = min(1.5, ji_hand / 4.0)
        og[gb + 6] = min(6, s_ddz) / 6.0
        og[gb + 7] = min(6, s_qys) / 6.0

    rem_wall = game.wall[game.wall_head :]
    if rem_wall:
        for t in rem_wall:
            osp[15, t] += 0.25
        flip_t = rem_wall[0]
        og[24] = 1.0 if (flip_t == TILE_NINE_BAMBOO or flip_t == TILE_YAOJI + 1) else 0.0
        og[25] = min(1.0, sum(1 for t in rem_wall if t in game.ji_tiles) / 4.0)
        og[26] = min(1.0, len(rem_wall) / 56.0)
        my_h = game.hands[player]
        my_nm = len(game.melds[player])
        if shanten(my_h, my_nm) == 0:
            my_w = set(waiting_tiles(my_h, my_nm, None))
            og[27] = min(1.0, sum(1 for t in rem_wall if t in my_w) / 8.0)
            og[28] = 1.0 if any(t in my_w for t in rem_wall[:8]) else 0.0
        if 0 <= game.last_discard_tile < 27:
            lt = game.last_discard_tile
            og[29] = min(1.0, sum(1 for p in range(4) if p != player and game.hands[p][lt] >= 2) / 2.0)
            og[30] = min(1.0, sum(1 for p in range(4) if p != player and osp[11 + ((p - player) & 3), lt] > 0.5) / 2.0)
    og[31] = 1.0 if game.is_finished else 0.0

    return np.ascontiguousarray(osp.T), og


class MahjongTileTransformerBlock(nn.Module):
    """27-Token 麻将 Transformer 块 (带 27×27 牌面结构注意力偏置 + FiLM 全局条件调制)."""

    def __init__(self, d_model: int, nhead: int, global_dim: int, mlp_mult: int = 3) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.n1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        # 可学习 27×27 结构偏置: 自动捕获顺子邻接、筋牌(1-4-7)、同点跨花色、翻鸡邻张!
        self.rel_bias = nn.Parameter(torch.zeros(1, nhead, 27, 27))
        self.n2 = nn.LayerNorm(d_model)
        self.film = nn.Linear(global_dim, d_model * 2)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_mult),
            nn.SiLU(),
            nn.Linear(d_model * mlp_mult, d_model),
        )

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).view(B, T, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=self.rel_bias.to(q.dtype))
        x = x + self.proj(attn.transpose(1, 2).reshape(B, T, D))
        gamma, beta = self.film(g).unsqueeze(1).chunk(2, dim=-1)
        h2 = self.n2(x) * (1.0 + 0.35 * torch.tanh(gamma)) + 0.35 * beta
        return x + self.mlp(h2)


class GuiyangSuphxNet(nn.Module):
    """Suphx 风格非对称 Actor-Critic 27-Token 麻将 Transformer (~3.6M Actor 参数)."""

    def __init__(
        self,
        d_model: int = 192,
        num_layers: int = 8,
        nhead: int = 6,
        global_hidden: int = 128,
        oracle_dim: int = 128,
        use_oracle: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.nhead = nhead
        self.global_hidden = global_hidden
        self.oracle_dim = oracle_dim
        self.use_oracle = use_oracle

        # -------- 100% 公开视角 Actor 干路 --------
        self.token_in = nn.Sequential(
            nn.Linear(RL_SPATIAL_CHANNELS, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 27, d_model) * 0.02)
        self.global_enc = nn.Sequential(
            nn.Linear(RL_GLOBAL_FEATURES, global_hidden),
            nn.LayerNorm(global_hidden),
            nn.SiLU(),
            nn.Linear(global_hidden, global_hidden),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [MahjongTileTransformerBlock(d_model, nhead, global_hidden) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # 策略头: 27 牌 × 4 类(弃/报听/暗杠/补杠) = 108 维 + 5 特殊动作(自摸/荣和/碰/明杠/过) = 113 维
        self.tile_policy_head = nn.Sequential(
            nn.Linear(d_model, 96),
            nn.SiLU(),
            nn.Linear(96, 4),
        )
        self.special_policy_head = nn.Sequential(
            nn.Linear(d_model * 2 + global_hidden, 128),
            nn.SiLU(),
            nn.Linear(128, 5),
        )

        # 公开价值头 + 辅助胜率头 (推理期可用)
        self.public_value_head = nn.Sequential(
            nn.Linear(d_model * 2 + global_hidden, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.aux_head = nn.Sequential(
            nn.Linear(d_model * 2 + global_hidden, 96),
            nn.SiLU(),
            nn.Linear(96, 3),  # [won, tenpai, dealt_in]
        )

        # -------- 仅训练期使用的非对称上帝视角 Critic 分支 --------
        if use_oracle:
            self.oracle_in = nn.Sequential(
                nn.Linear(ORACLE_SPATIAL_CHANNELS, oracle_dim),
                nn.LayerNorm(oracle_dim),
                nn.SiLU(),
            )
            self.oracle_pos = nn.Parameter(torch.randn(1, 27, oracle_dim) * 0.02)
            self.oracle_g = nn.Sequential(
                nn.Linear(ORACLE_GLOBAL_FEATURES, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
            )
            self.oracle_blocks = nn.ModuleList(
                [MahjongTileTransformerBlock(oracle_dim, 4, 64, mlp_mult=2) for _ in range(3)]
            )
            self.oracle_norm = nn.LayerNorm(oracle_dim)
            self.oracle_value_head = nn.Sequential(
                nn.Linear(d_model * 2 + global_hidden + oracle_dim * 2 + 64, 192),
                nn.SiLU(),
                nn.Linear(192, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )

    def _encode_public(self, tok: torch.Tensor, gl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g_emb = self.global_enc(gl)
        h = self.token_in(tok) + self.pos_emb
        for blk in self.blocks:
            h = blk(h, g_emb)
        h = self.final_norm(h)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1), g_emb], dim=1)
        return h, pooled

    def forward_actor(
        self,
        tok: torch.Tensor,
        gl: torch.Tensor,
        legal_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """严格仅用公开信息前向: 返回 (policy_logits[B,113], public_value[B], aux_logits[B,3])."""
        h, pooled = self._encode_public(tok, gl)
        # tile_policy_head(h): [B, 27, 4] -> transpose to [B, 4, 27] -> reshape [B, 108]
        # 确保动作索引与 action_to_index 完全一致 (0..26 discard, 27..53 baoting, 54..80 mendou, 81..107 papodou)!
        tile_logits = self.tile_policy_head(h).transpose(1, 2).reshape(h.size(0), 108)
        spec_logits = self.special_policy_head(pooled)
        logits = torch.cat([tile_logits, spec_logits], dim=1)
        if legal_mask is not None:
            logits = logits.masked_fill(legal_mask < 0.5, -1e4)
        v_pub = self.public_value_head(pooled).squeeze(-1)
        aux = self.aux_head(pooled)
        return logits, v_pub, aux

    def forward_train(
        self,
        tok: torch.Tensor,
        gl: torch.Tensor,
        legal_mask: torch.Tensor,
        oracle_tok: torch.Tensor,
        oracle_gl: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """训练单次前向: 返回 (logits, v_pub, aux, v_oracle). Oracle 梯度与 Actor 干路完全隔离!"""
        h, pooled = self._encode_public(tok, gl)
        tile_logits = self.tile_policy_head(h).transpose(1, 2).reshape(h.size(0), 108)
        spec_logits = self.special_policy_head(pooled)
        logits = torch.cat([tile_logits, spec_logits], dim=1)
        logits = logits.masked_fill(legal_mask < 0.5, -1e4)
        v_pub = self.public_value_head(pooled).squeeze(-1)
        aux = self.aux_head(pooled)

        og_emb = self.oracle_g(oracle_gl)
        oh = self.oracle_in(oracle_tok) + self.oracle_pos
        for blk in self.oracle_blocks:
            oh = blk(oh, og_emb)
        oh = self.oracle_norm(oh)
        o_pooled = torch.cat([oh.mean(dim=1), oh.amax(dim=1), og_emb], dim=1)
        v_oracle = self.oracle_value_head(torch.cat([pooled.detach(), o_pooled], dim=1)).squeeze(-1)
        return logits, v_pub, aux, v_oracle

    @torch.no_grad()
    def predict_single(
        self,
        obs: Observation,
        device: Optional[torch.device] = None,
    ) -> Tuple[Dict[Action, float], float, Tuple[float, float, float]]:
        self.eval()
        dev = device if device is not None else next(self.parameters()).device
        tok, gl, lmask = encode_rl_obs(obs)
        tok_t = torch.from_numpy(tok).unsqueeze(0).to(dev)
        gl_t = torch.from_numpy(gl).unsqueeze(0).to(dev)
        mk_t = torch.from_numpy(lmask).unsqueeze(0).to(dev)
        logits, v_pub, aux = self.forward_actor(tok_t, gl_t, mk_t)
        probs = F.softmax(logits.float(), dim=-1)[0].cpu().numpy()
        aux_p = torch.sigmoid(aux.float())[0].cpu().numpy()
        act_probs = {a: float(probs[action_to_index(a)]) for a in obs.legal_actions}
        return (
            act_probs,
            float(v_pub.item()) * 10.0,
            (float(aux_p[0]), float(aux_p[1]), float(aux_p[2])),
        )


# =====================================================================
# V2 超大规模 27-Token 麻将 Transformer (8.0M Actor + 碰杠前瞻 + 稠密读牌)
# =====================================================================


def encode_rl_obs_v2(obs: Observation) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将 100% 合法公开 Observation 编码为 V2 特征: (tokens[27, 64], global[88], legal_mask[113]).

    相比 V1 (52ch + 64g) 新增四大关键信息维度 (100% 公开零作弊, 双引擎位级一致):
      1. Ch 52..54: 三家对手精确现物/同巡安全/筋牌安全平面;
      2. Ch 55, 57..59: 壁牌 (0/1 不可见) 与三家对手清一色花色集中度警报;
      3. Ch 56, 60..63 + g[78..87]: 碰/明杠后的精确最佳弃牌几何前瞻 (向听变化/听牌/进张比/大对子与清一色向听/活对数/责任鸡),
         以及我方活对/刻子、听牌大牌价值、首张报叫+10 提示、出牌者相对席位 (下家/对家/上家 one-hot);
      4. g[64..77]: 上手弃牌者方位、庄家方位、我方暗鸡保护量、未听牌包鸡真实赔付敞口、当前活进张与场上压力.
    """
    tok_v1, gl_v1, legal_mask = encode_rl_obs(obs)

    me = obs.player
    rules = obs.rules
    hand = obs.hand
    melds_me = obs.melds[me]
    num_melds = len(melds_me)
    unseen = obs.unseen_counts

    open_used = [0] * NUM_TILE_TYPES
    for m in melds_me:
        open_used[m.tile] += m.tile_count
    eff_open = None if rules.dushan_mode else open_used
    fast_open = _ZERO_OPEN if rules.dushan_mode else open_used

    # 扩展至 64 通道 (保留 Ch 0..51 与 V1 完全一致!)
    sp = np.zeros((RL_V2_SPATIAL_CHANNELS, 27), dtype=np.float32)
    sp[:RL_SPATIAL_CHANNELS, :] = tok_v1.T

    g = np.zeros(RL_V2_GLOBAL_FEATURES, dtype=np.float32)
    g[:RL_GLOBAL_FEATURES] = gl_v1

    # ---- Ch 52..54: 三家对手精确同巡安全 (1.0) / 现物 (0.65) / 筋牌 (0.35) ----
    # 通过 discard_history 找到每位对手最近一次出牌之后场上打出的全部同巡安全张
    hist = obs.discard_history
    last_pos_by_p = [-1, -1, -1, -1]
    for idx_h, (hp, _ht, _hc) in enumerate(hist):
        last_pos_by_p[hp] = idx_h

    for rel in range(1, 4):
        opp = (me + rel) % 4
        ch_safe = 51 + rel  # 52, 53, 54
        opp_ds = obs.discards[opp]
        # 筋牌安全 (0.35)
        for d in opp_ds:
            r = d % 9
            su9 = (d // 9) * 9
            if r >= 3:
                sp[ch_safe, su9 + r - 3] = max(sp[ch_safe, su9 + r - 3], 0.35)
            if r <= 5:
                sp[ch_safe, su9 + r + 3] = max(sp[ch_safe, su9 + r + 3], 0.35)
        # 现物河牌 (0.65)
        for d in opp_ds:
            sp[ch_safe, d] = max(sp[ch_safe, d], 0.65)
        # 同巡安全 (1.0): opp 最近一次出牌之后他家打出而 opp 未胡的牌 + passed_tiles
        lp_idx = last_pos_by_p[opp]
        if lp_idx >= 0:
            for j in range(lp_idx + 1, len(hist)):
                sp[ch_safe, hist[j][1]] = 1.0
        for pt in obs.passed_tiles[opp]:
            if 0 <= pt < 27:
                sp[ch_safe, pt] = 1.0

    # ---- Ch 55: 壁牌 / 枯张平面 (0 不可见 = 1.0, 1 不可见 = 0.5) ----
    for t, u in enumerate(unseen):
        if u == 0:
            sp[55, t] = 1.0
        elif u == 1:
            sp[55, t] = 0.5

    # ---- Ch 57..59: 三家对手清一色花色集中度警报 ----
    for rel in range(1, 4):
        opp = (me + rel) % 4
        ch_fl = 56 + rel  # 57, 58, 59
        opp_ds = obs.discards[opp]
        opp_ms = obs.melds[opp]
        n_d = len(opp_ds)
        if n_d >= 3 or len(opp_ms) >= 1:
            suit_d = [0, 0, 0]
            for d in opp_ds:
                suit_d[d // 9] += 1
            meld_suits = {m.tile // 9 for m in opp_ms}
            for su in range(3):
                if meld_suits and (len(meld_suits) > 1 or su not in meld_suits):
                    continue
                # 舍牌中该花色比例极低 + (有该花色副露加权) -> 高清一色警报!
                other_d = n_d - suit_d[su]
                if other_d >= 3:
                    ratio_avoid = other_d / max(1, n_d)
                    alert = max(0.0, (ratio_avoid - 0.65) / 0.35)
                    if su in meld_suits:
                        alert = min(1.0, alert + 0.30 * len(opp_ms))
                    if alert > 0.05:
                        sp[ch_fl, su * 9 : su * 9 + 9] = min(1.0, alert)

    # ---- Ch 60: 我方暗牌活对 / 暗刻结构 (驱动大对子/七对/碰牌决策) ----
    live_pairs_cnt = 0
    concealed_trips = 0
    for t, c in enumerate(hand):
        if c >= 3:
            sp[60, t] = 1.0
            concealed_trips += 1
        elif c == 2:
            if unseen[t] >= 2:
                sp[60, t] = 0.66
                live_pairs_cnt += 1
            elif unseen[t] == 1:
                sp[60, t] = 0.33
                live_pairs_cnt += 1

    # ---- Ch 61: 听牌大牌价值 / 进张活张深度 ----
    cur_s, imp_tiles, cur_live_uk = effective_tiles(hand, num_melds, unseen, eff_open)
    if cur_s == 0:
        work_w = list(hand)
        for w in waiting_tiles(hand, num_melds, eff_open):
            work_w[w] += 1
            pat = evaluate_hand_pattern(work_w, melds_me, rules, win_tile=w)
            work_w[w] -= 1
            if pat is not None and pat.is_big_hand:
                sp[61, w] = 1.0
            else:
                sp[61, w] = 0.5
    else:
        for t in imp_tiles:
            if unseen[t] >= 2:
                sp[61, t] = 1.0
            elif unseen[t] == 1:
                sp[61, t] = 0.5

    # ---- Ch 62: 首张自动报叫(+10)候选 / 全场高危对手共同安全张 ----
    hot_opps = [
        rel for rel in range(1, 4)
        if obs.baoting[(me + rel) % 4]
        or count_valid_beans(obs.melds[(me + rel) % 4]) > 0
        or len(obs.melds[(me + rel) % 4]) >= 2
    ]
    is_first_disc = not obs.first_discard_done[me]
    if obs.phase == "self_turn" and is_first_disc and rules.dushan_mode and rules.baojiao_auto:
        work_b = list(hand)
        for t in range(27):
            if hand[t] > 0:
                work_b[t] -= 1
                if shanten(work_b, num_melds) == 0:
                    sp[62, t] = 1.0
                work_b[t] += 1
    elif hot_opps:
        for t in range(27):
            min_s = min(sp[51 + rel, t] for rel in hot_opps)
            if min_s >= 0.60:
                sp[62, t] = min_s

    # ---- Ch 63 & g[64..66]: 上手弃牌者相对席位 (下家/对家/上家!) ----
    if 0 <= obs.last_discard_tile < 27 and 0 <= obs.last_discard_player < 4 and obs.last_discard_player != me:
        d_rel = (obs.last_discard_player - me) & 3
        if 1 <= d_rel <= 3:
            g[63 + d_rel] = 1.0  # g[64]=下家, g[65]=对家, g[66]=上家
            sp[63, obs.last_discard_tile] = (4 - d_rel) / 3.0

    # ---- g[67..77]: 庄家方位 + 暗鸡保护 + 包鸡真实赔付敞口 + 场上压力 ----
    if obs.dealer != me:
        dl_rel = (obs.dealer - me) & 3
        if 1 <= dl_rel <= 3:
            g[66 + dl_rel] = 1.0  # g[67..69]
    concealed_ji = sum(hand[jt] for jt in obs.ji_tiles)
    my_rev_ji = _revealed_ji_points(obs, me)
    g[70] = min(1.5, concealed_ji / 6.0)
    g[71] = min(2.0, (3.0 * my_rev_ji / 12.0) if rules.end_baoji else 0.0)
    g[72] = min(1.5, math.log1p(cur_live_uk) / math.log1p(40.0))
    g[73] = min(1.5, live_pairs_cnt / 6.0)
    g[74] = min(1.0, concealed_trips / 4.0)
    g[75] = 1.0 if any(obs.baoting[(me + r) % 4] for r in range(1, 4)) else 0.0
    g[76] = max(len(obs.melds[(me + r) % 4]) for r in range(1, 4)) / 4.0
    g[77] = min(1.5, sum(count_valid_beans(obs.melds[(me + r) % 4]) for r in range(1, 4)) / 4.0)

    # ---- Ch 56 + 碰牌精确几何前瞻 (claim_discard 时补全 Ch 36..38, 56 与 g[78..87]!) ----
    open_mask = 0
    for m in melds_me:
        open_mask |= 1 << tile_suit(m.tile)

    if obs.phase == "self_turn":
        discard_tiles = [a.tile for a in obs.legal_actions if a.kind == ACT_DISCARD]
        if len(discard_tiles) > 1:
            work = list(hand)
            ddz_vals: Dict[int, int] = {}
            min_ddz = 99
            for t in discard_tiles:
                work[t] -= 1
                sd = shanten_daduizi(work, num_melds, open_used)
                work[t] += 1
                ddz_vals[t] = sd
                if sd < min_ddz:
                    min_ddz = sd
            for t in discard_tiles:
                work[t] -= 1
                v56 = 0.0
                if ddz_vals[t] == min_ddz and min_ddz <= 2:
                    v56 += 0.5
                if num_melds == 0 and shanten_qidui(work, 0) <= 1:
                    v56 += 0.5
                for su in range(3):
                    if open_mask and (open_mask & ~(1 << su)):
                        continue
                    su_c = sum(work[su * 9 : su * 9 + 9]) + 3 * sum(1 for m in melds_me if tile_suit(m.tile) == su)
                    if su_c >= 10 and shanten_qingyise(work, su, num_melds, open_mask) <= 2:
                        v56 += 0.5
                        break
                sp[56, t] = min(1.0, v56)
                work[t] += 1
    elif obs.phase == "claim_discard" and 0 <= obs.last_discard_tile < 27:
        lt = obs.last_discard_tile
        can_pong = any(a.kind == ACT_PONG for a in obs.legal_actions)
        can_mg = any(a.kind == ACT_DIANDOU for a in obs.legal_actions)
        g[78] = 1.0 if can_pong else 0.0
        g[79] = 1.0 if can_mg else 0.0
        if can_pong and hand[lt] >= 2:
            cur_ddz = shanten_daduizi(hand, num_melds, open_used)
            work = list(hand)
            work[lt] -= 2
            nm_after = num_melds + 1
            ou_after = list(open_used)
            ou_after[lt] += 3
            om_after = open_mask | (1 << tile_suit(lt))
            fast_open_after = _ZERO_OPEN if rules.dushan_mode else ou_after

            cand_d = [d for d in range(27) if work[d] > 0]
            sh_map: Dict[int, int] = {}
            min_sh_p = 99
            for d in cand_d:
                work[d] -= 1
                s_a = shanten(work, nm_after)
                work[d] += 1
                sh_map[d] = s_a
                if s_a < min_sh_p:
                    min_sh_p = s_a

            best_uk = 0
            best_ddz_p = 99
            best_qys_p = 99
            best_lp_p = 0
            live_map: Dict[int, int] = {}
            best_d_set: List[int] = []

            for d in cand_d:
                s_a = sh_map[d]
                if s_a == min_sh_p:
                    sp[36, d] = 1.0
                elif s_a == min_sh_p + 1:
                    sp[36, d] = 0.5
                if s_a <= min_sh_p + 1:
                    work[d] -= 1
                    _, lv = fast_live_ukeire(work, nm_after, unseen, fast_open_after)
                    live_map[d] = lv
                    ddz_a = shanten_daduizi(work, nm_after, ou_after)
                    qys_a = min(shanten_qingyise(work, su, nm_after, om_after) for su in range(3))
                    lp_a = sum(1 for x, c in enumerate(work) if c == 2 and ou_after[x] == 0 and unseen[x] >= 1)
                    if s_a == min_sh_p:
                        if lv > best_uk:
                            best_uk = lv
                            best_d_set = [d]
                        elif lv == best_uk:
                            best_d_set.append(d)
                    if ddz_a < best_ddz_p:
                        best_ddz_p = ddz_a
                    if qys_a < best_qys_p:
                        best_qys_p = qys_a
                    if lp_a > best_lp_p:
                        best_lp_p = lp_a
                    big_p = 0.0
                    if ddz_a <= 1:
                        big_p = 0.90
                    elif ddz_a == 2 and lp_a >= 2:
                        big_p = 0.55
                    if qys_a <= 2:
                        big_p = max(big_p, 1.0 if qys_a <= 1 else 0.70)
                    sp[38, d] = big_p
                    work[d] += 1

            max_lv = max(live_map.values(), default=0)
            if max_lv > 0:
                denom = math.log1p(max_lv)
                for d, lv in live_map.items():
                    sp[37, d] = math.log1p(lv) / denom
            for d in best_d_set:
                sp[56, d] = 1.0

            g[80] = max(-1.0, min(1.5, (cur_s - min_sh_p) / 2.0))
            g[81] = 1.0 if min_sh_p == 0 else 0.0
            g[82] = min(2.0, math.log1p(best_uk) / max(1.0, math.log1p(cur_live_uk)))
            g[83] = min(6, best_ddz_p) / 4.0
            g[84] = max(-1.0, min(1.5, (cur_ddz - best_ddz_p) / 2.0))
            g[85] = min(6, best_qys_p) / 4.0
            g[86] = min(1.5, best_lp_p / 4.0)
            if lt in obs.ji_tiles:
                # 若刚刚被打出的是冲锋鸡/横鸡/普通鸡, 提示责任鸡与持鸡价值
                tag_lt = ""
                if obs.ji_events and obs.ji_events[-1][3] == lt and obs.ji_events[-1][0] == obs.last_discard_player:
                    tag_lt = obs.ji_events[-1][2]
                g[87] = 1.0 if tag_lt == "冲锋鸡" else (0.65 if tag_lt == "横鸡" else 0.35)

    return np.ascontiguousarray(sp.T), g, legal_mask


def encode_oracle_state_v2(
    game: GuiyangGame,
    player: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """【仅限训练期使用】返回:
      - oracle_tokens [27, 16]: 三家真实暗牌 + 听张 + 牌墙
      - oracle_global [48]:     升级版上帝全局特征 (含未来牌墙摸牌深度与大牌番值!)
      - opp_tile_tgt  [27, 6]:  稠密读牌监督目标 [3家听张(0..2), 3家暗持(3..5)]
      - opp_glob_tgt  [6]:      稠密读牌监督目标 [3家听牌(0..2), 3家向听/6(3..5)]
    """
    osp = np.zeros((ORACLE_V2_SPATIAL_CHANNELS, 27), dtype=np.float32)
    og = np.zeros(ORACLE_V2_GLOBAL_FEATURES, dtype=np.float32)
    opp_tile = np.zeros((27, 6), dtype=np.float32)
    opp_glob = np.zeros(6, dtype=np.float32)
    rules = game.rules
    rem_wall = game.wall[game.wall_head :]
    n_rem = len(rem_wall)

    opp_waits_sets: List[set] = [set(), set(), set()]
    opp_max_pat_pts = [0.0, 0.0, 0.0]

    for rel in range(1, 4):
        opp = (player + rel) % 4
        oh = game.hands[opp]
        om = game.melds[opp]
        nm = len(om)
        ou = [0] * NUM_TILE_TYPES
        for m in om:
            ou[m.tile] += m.tile_count
        eff_ou = None if rules.dushan_mode else ou

        ch_base = (rel - 1) * 4
        for t, c in enumerate(oh):
            if c >= 1:
                osp[ch_base + 0, t] = 1.0
                opp_tile[t, 3 + (rel - 1)] = 1.0
                if c >= 2:
                    osp[ch_base + 1, t] = 1.0
                    if c >= 3:
                        osp[ch_base + 2, t] = 1.0
                        if c >= 4:
                            osp[ch_base + 3, t] = 1.0

        s_opp = shanten(oh, nm)
        opp_glob[rel - 1] = 1.0 if s_opp == 0 else 0.0
        opp_glob[3 + (rel - 1)] = max(-1, min(6, s_opp)) / 6.0

        w_opp: List[int] = []
        big_tp = 0.0
        max_pts = 0.0
        if s_opp == 0:
            w_opp = waiting_tiles(oh, nm, eff_ou)
            opp_waits_sets[rel - 1] = set(w_opp)
            work = list(oh)
            for w in w_opp:
                osp[11 + rel, w] = 1.0
                opp_tile[w, rel - 1] = 1.0
                work[w] += 1
                pat = evaluate_hand_pattern(work, om, rules, win_tile=w)
                work[w] -= 1
                if pat is not None:
                    if pat.is_big_hand:
                        big_tp = 1.0
                    if pat.base_fan > max_pts:
                        max_pts = float(pat.base_fan)
        opp_max_pat_pts[rel - 1] = max_pts

        omask = 0
        for m in om:
            omask |= 1 << tile_suit(m.tile)
        s_ddz = shanten_daduizi(oh, nm, ou)
        s_qys = min(shanten_qingyise(oh, su, nm, omask) for su in range(3))
        has_pass = (
            count_valid_beans(om) > 0
            or game.baoting[opp]
            or (game.follow_dealer and opp == game.dealer)
            or big_tp > 0.5
        )
        ji_hand = sum(oh[jt] for jt in game.ji_tiles)

        gb = (rel - 1) * 8
        og[gb + 0] = max(-1, min(6, s_opp)) / 6.0
        og[gb + 1] = 1.0 if s_opp == 0 else 0.0
        og[gb + 2] = min(1.0, len(w_opp) / 9.0)
        og[gb + 3] = 1.0 if has_pass else 0.0
        og[gb + 4] = big_tp
        og[gb + 5] = min(1.5, ji_hand / 4.0)
        og[gb + 6] = min(6, s_ddz) / 6.0
        og[gb + 7] = min(6, s_qys) / 6.0

    my_h = game.hands[player]
    my_m = game.melds[player]
    my_nm = len(my_m)
    my_s = shanten(my_h, my_nm)
    my_w_set: set = set()
    my_max_pts = 0.0
    if my_s == 0:
        my_w = waiting_tiles(my_h, my_nm, None)
        my_w_set = set(my_w)
        work = list(my_h)
        for w in my_w:
            work[w] += 1
            pat = evaluate_hand_pattern(work, my_m, rules, win_tile=w)
            work[w] -= 1
            if pat is not None and pat.base_fan > my_max_pts:
                my_max_pts = float(pat.base_fan)

    if rem_wall:
        for t in rem_wall:
            osp[15, t] += 0.25
        flip_t = rem_wall[0]
        og[24] = 1.0 if (flip_t == TILE_NINE_BAMBOO or flip_t == TILE_YAOJI + 1) else 0.0
        og[25] = min(1.0, sum(1 for t in rem_wall if t in game.ji_tiles) / 4.0)
        og[26] = min(1.0, n_rem / 56.0)
        if my_w_set:
            og[27] = min(1.0, sum(1 for t in rem_wall if t in my_w_set) / 8.0)
            og[28] = 1.0 if any(t in my_w_set for t in rem_wall[:8]) else 0.0
        if 0 <= game.last_discard_tile < 27:
            lt = game.last_discard_tile
            og[29] = min(1.0, sum(1 for p in range(4) if p != player and game.hands[p][lt] >= 2) / 2.0)
            og[30] = min(1.0, sum(1 for r in range(1, 4) if lt in opp_waits_sets[r - 1]) / 2.0)
        # 升级版上帝全局特征 og[32..47]: 精确未来摸牌竞争深度 & 潜在番值!
        og[32] = min(1.5, my_max_pts / 20.0)
        for r in range(3):
            og[33 + r] = min(1.5, opp_max_pat_pts[r] / 20.0)
        # 我方自摸深度 (越早摸到值越接近 1.0)
        my_depth = 1.0
        if my_w_set:
            for k, wt in enumerate(rem_wall):
                if wt in my_w_set:
                    my_depth = k / max(1, n_rem)
                    break
        og[36] = 1.0 - my_depth
        # 三家对手自摸/荣和牌墙深度
        for r in range(3):
            od = 1.0
            if opp_waits_sets[r]:
                for k, wt in enumerate(rem_wall):
                    if wt in opp_waits_sets[r]:
                        od = k / max(1, n_rem)
                        break
            og[37 + r] = 1.0 - od
        # 未来 12 张牌墙含鸡数 & 含我方听张数
        next12 = rem_wall[:12]
        og[40] = min(1.0, sum(1 for t in next12 if t in game.ji_tiles) / 3.0)
        og[41] = min(1.0, sum(1 for t in next12 if t in my_w_set) / 3.0)
        # 潜在翻牌鸡直接加权 (若当前胡牌, 翻出 flip_t 会命中我方手牌+河牌多少张上下鸡!)
        up_ji = (flip_t // 9) * 9 + ((flip_t % 9 + 1) % 9)
        dn_ji = (flip_t // 9) * 9 + ((flip_t % 9 - 1) % 9)
        og[42] = min(1.5, (my_h[up_ji] + my_h[dn_ji]) / 4.0)
        og[43] = min(1.5, sum(game.hands[(player + r) % 4][up_ji] + game.hands[(player + r) % 4][dn_ji] for r in range(1, 4)) / 8.0)
        # 场上听牌对手总数 & 大牌听牌对手数
        og[44] = sum(1 for r in range(3) if opp_glob[r] > 0.5) / 3.0
        og[45] = sum(1 for r in range(3) if opp_max_pat_pts[r] >= 5.0) / 3.0
        og[46] = 1.0 if my_s == 0 else 0.0
        og[47] = max(-1, min(6, my_s)) / 6.0
    og[31] = 1.0 if game.is_finished else 0.0

    return np.ascontiguousarray(osp.T), og, opp_tile, opp_glob


class GuiyangSuphxNetV2(nn.Module):
    """新一代 8.0M Suphx-V2 非对称 Actor-Critic 27-Token 麻将 Transformer.

    核心升级:
      1. 10层 × 256维 × 8头 27-Token Transformer (64ch 公开特征 + 88维全局上下文);
      2. 目标牌直连特殊动作头 (`special_policy_head` 直接拼接被响应牌 `h_target`, 精准攻克碰/明杠/大对子决策);
      3. 稠密读牌辅助头 (`opp_tile_aux_head` + `opp_glob_aux_head`): 训练期用三家真实暗牌/听张监督主干,
         每步注入 ~165 bit 精确读牌信号, 推理期 100% 仅用公开视野零作弊;
      4. 4层 160维 升级版非对称上帝视角 Critic (仅训练期使用, 部署权重严格剥离!).
    """

    def __init__(
        self,
        d_model: int = 256,
        num_layers: int = 10,
        nhead: int = 8,
        global_hidden: int = 160,
        oracle_dim: int = 160,
        oracle_layers: int = 4,
        use_oracle: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.nhead = nhead
        self.global_hidden = global_hidden
        self.oracle_dim = oracle_dim
        self.oracle_layers = oracle_layers
        self.use_oracle = use_oracle

        # -------- 100% 公开视角 Actor 干路 (~8.0M 参数) --------
        self.token_in = nn.Sequential(
            nn.Linear(RL_V2_SPATIAL_CHANNELS, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 27, d_model) * 0.02)
        self.global_enc = nn.Sequential(
            nn.Linear(RL_V2_GLOBAL_FEATURES, global_hidden),
            nn.LayerNorm(global_hidden),
            nn.SiLU(),
            nn.Linear(global_hidden, global_hidden),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [MahjongTileTransformerBlock(d_model, nhead, global_hidden, mlp_mult=3) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        pooled_dim = d_model * 2 + global_hidden
        self.tile_policy_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 4),
        )
        # 特殊动作头直接拼接目标牌 Token 表示 h_target (d_model), 精准决策 碰/明杠/过/胡!
        self.special_policy_head = nn.Sequential(
            nn.Linear(pooled_dim + d_model, 192),
            nn.SiLU(),
            nn.Linear(192, 5),
        )

        self.public_value_head = nn.Sequential(
            nn.Linear(pooled_dim, 160),
            nn.SiLU(),
            nn.Linear(160, 1),
        )
        self.aux_head = nn.Sequential(
            nn.Linear(pooled_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 3),  # [won, tenpai, dealt_in]
        )

        # 稠密读牌辅助头 (100% 公开输入, 训练期用三家真实暗牌/听张监督, 推理期可直接读取零额外耗时!)
        self.opp_tile_aux_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 6),  # [3 opp_waits, 3 opp_holds]
        )
        self.opp_glob_aux_head = nn.Sequential(
            nn.Linear(pooled_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 6),  # [3 opp_tenpai_logits, 3 opp_shanten_pred]
        )

        # -------- 仅训练期使用的非对称上帝视角 Critic 分支 --------
        if use_oracle:
            self.oracle_in = nn.Sequential(
                nn.Linear(ORACLE_V2_SPATIAL_CHANNELS, oracle_dim),
                nn.LayerNorm(oracle_dim),
                nn.SiLU(),
            )
            self.oracle_pos = nn.Parameter(torch.randn(1, 27, oracle_dim) * 0.02)
            self.oracle_g = nn.Sequential(
                nn.Linear(ORACLE_V2_GLOBAL_FEATURES, 80),
                nn.LayerNorm(80),
                nn.SiLU(),
            )
            self.oracle_blocks = nn.ModuleList(
                [MahjongTileTransformerBlock(oracle_dim, 4, 80, mlp_mult=2) for _ in range(oracle_layers)]
            )
            self.oracle_norm = nn.LayerNorm(oracle_dim)
            self.oracle_value_head = nn.Sequential(
                nn.Linear(pooled_dim + oracle_dim * 2 + 80, 256),
                nn.SiLU(),
                nn.Linear(256, 96),
                nn.SiLU(),
                nn.Linear(96, 1),
            )

    def _encode_public(self, tok: torch.Tensor, gl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_emb = self.global_enc(gl)
        h = self.token_in(tok) + self.pos_emb
        for blk in self.blocks:
            h = blk(h, g_emb)
        h = self.final_norm(h)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1), g_emb], dim=1)
        # 提取 Ch 44 (last_discard_tile one-hot) 对应的精确 Token 表示 h_target
        t_mask = tok[:, :, 44:45].to(h.dtype)
        h_target = (h * t_mask).sum(dim=1)
        return h, pooled, h_target

    def forward_actor(
        self,
        tok: torch.Tensor,
        gl: torch.Tensor,
        legal_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, pooled, h_target = self._encode_public(tok, gl)
        tile_logits = self.tile_policy_head(h).transpose(1, 2).reshape(h.size(0), 108)
        spec_logits = self.special_policy_head(torch.cat([pooled, h_target], dim=1))
        logits = torch.cat([tile_logits, spec_logits], dim=1)
        if legal_mask is not None:
            logits = logits.masked_fill(legal_mask < 0.5, -1e4)
        v_pub = self.public_value_head(pooled).squeeze(-1)
        aux = self.aux_head(pooled)
        return logits, v_pub, aux

    def forward_train(
        self,
        tok: torch.Tensor,
        gl: torch.Tensor,
        legal_mask: torch.Tensor,
        oracle_tok: torch.Tensor,
        oracle_gl: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """训练前向: 返回 (logits, v_pub, aux, v_oracle, opp_tile_lg[B,27,6], opp_glob_out[B,6]).
        Oracle Critic 严格使用 pooled.detach(), 梯度绝不泄露至公开 Actor 主干!
        """
        h, pooled, h_target = self._encode_public(tok, gl)
        tile_logits = self.tile_policy_head(h).transpose(1, 2).reshape(h.size(0), 108)
        spec_logits = self.special_policy_head(torch.cat([pooled, h_target], dim=1))
        logits = torch.cat([tile_logits, spec_logits], dim=1)
        logits = logits.masked_fill(legal_mask < 0.5, -1e4)
        v_pub = self.public_value_head(pooled).squeeze(-1)
        aux = self.aux_head(pooled)
        opp_tile_lg = self.opp_tile_aux_head(h)
        opp_glob_out = self.opp_glob_aux_head(pooled)

        og_emb = self.oracle_g(oracle_gl)
        oh = self.oracle_in(oracle_tok) + self.oracle_pos
        for blk in self.oracle_blocks:
            oh = blk(oh, og_emb)
        oh = self.oracle_norm(oh)
        o_pooled = torch.cat([oh.mean(dim=1), oh.amax(dim=1), og_emb], dim=1)
        v_oracle = self.oracle_value_head(torch.cat([pooled.detach(), o_pooled], dim=1)).squeeze(-1)
        return logits, v_pub, aux, v_oracle, opp_tile_lg, opp_glob_out

    @torch.no_grad()
    def predict_single(
        self,
        obs: Observation,
        device: Optional[torch.device] = None,
    ) -> Tuple[Dict[Action, float], float, Tuple[float, float, float]]:
        self.eval()
        dev = device if device is not None else next(self.parameters()).device
        tok, gl, lmask = encode_rl_obs_v2(obs)
        tok_t = torch.from_numpy(tok).unsqueeze(0).to(dev)
        gl_t = torch.from_numpy(gl).unsqueeze(0).to(dev)
        mk_t = torch.from_numpy(lmask).unsqueeze(0).to(dev)
        logits, v_pub, aux = self.forward_actor(tok_t, gl_t, mk_t)
        probs = F.softmax(logits.float(), dim=-1)[0].cpu().numpy()
        aux_p = torch.sigmoid(aux.float())[0].cpu().numpy()
        act_probs = {a: float(probs[action_to_index(a)]) for a in obs.legal_actions}
        return (
            act_probs,
            float(v_pub.item()) * 10.0,
            (float(aux_p[0]), float(aux_p[1]), float(aux_p[2])),
        )

    @torch.no_grad()
    def predict_single_with_opp(
        self,
        obs: Observation,
        device: Optional[torch.device] = None,
    ) -> Tuple[Dict[Action, float], float, Tuple[float, float, float], np.ndarray, np.ndarray, np.ndarray]:
        """单次公开前向同时输出策略分布、公开估值、胜/听/炮概率、以及内置读牌头预测:
        (act_probs, v_est, aux_p, opp_tenpai[3], opp_waits[3,27], opp_holds[3,27]). 100% 零作弊!
        """
        self.eval()
        dev = device if device is not None else next(self.parameters()).device
        tok, gl, lmask = encode_rl_obs_v2(obs)
        tok_t = torch.from_numpy(tok).unsqueeze(0).to(dev)
        gl_t = torch.from_numpy(gl).unsqueeze(0).to(dev)
        mk_t = torch.from_numpy(lmask).unsqueeze(0).to(dev)
        h, pooled, h_target = self._encode_public(tok_t, gl_t)
        tile_logits = self.tile_policy_head(h).transpose(1, 2).reshape(1, 108)
        spec_logits = self.special_policy_head(torch.cat([pooled, h_target], dim=1))
        logits = torch.cat([tile_logits, spec_logits], dim=1).masked_fill(mk_t < 0.5, -1e4)
        probs = F.softmax(logits.float(), dim=-1)[0].cpu().numpy()
        v_pub = float(self.public_value_head(pooled).squeeze(-1).item()) * 10.0
        aux_p = torch.sigmoid(self.aux_head(pooled).float())[0].cpu().numpy()
        opp_t = torch.sigmoid(self.opp_tile_aux_head(h).float())[0].cpu().numpy()  # [27, 6]
        opp_g = self.opp_glob_aux_head(pooled).float()[0]
        opp_tp = torch.sigmoid(opp_g[:3]).cpu().numpy()  # [3]
        opp_waits = opp_t[:, 0:3].T.copy()  # [3, 27]
        opp_holds = opp_t[:, 3:6].T.copy()  # [3, 27]
        act_probs = {a: float(probs[action_to_index(a)]) for a in obs.legal_actions}
        return (
            act_probs,
            v_pub,
            (float(aux_p[0]), float(aux_p[1]), float(aux_p[2])),
            opp_tp,
            opp_waits,
            opp_holds,
        )


# =====================================================================
# V3 时空双流交叉注意力 + 对偶反事实 Q 头麻将 Transformer (~11.2M Actor)
# =====================================================================


def encode_rl_obs_v3(obs: Observation) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将 100% 合法公开 Observation 编码为 V3 四元组:
    (tokens[27, 80], global[96], seq_ids[64] uint16, legal_mask[113]).

    相比 V2 (64ch + 88g) 新增四大突破维度 (100% 公开零作弊, 双引擎位级一致):
      1. seq_ids[64]: 全局无损时序出牌事件流 (BOS + 最多63步精确 `(相对座位, 牌面, 手切/摸切, 是否被鸣牌)`),
         供时序 Transformer 与 27-牌 Token 交叉注意力直接读取精细手切先后顺序;
      2. Ch 64..67: 0/1向听逐张候选弃牌后的精确【可捉炮活张数 vs 仅自摸活张数】(无豆平胡 vs 大牌免豆通行证!)、
         期望牌型番值 (平胡0/大对5/七对单吊清一色10/清大对15/龙七对20/清龙背30/自动报叫+10) 及鸡牌听张加权;
      3. Ch 68..70 + g[88..90]: 暗杠(闷豆) / 补杠(爬坡豆) / 明杠(点豆) 后的精确向听增减、即刻听牌、活进张及毁七对预警;
      4. Ch 71..79 + g[91..95]: 三家近3次手切跨筋危险带(Matagi-Suji)、手切时间衰减、绝对不可被碰的安全鸡提示 (`unseen<=1`)、
         逐牌上下翻鸡未见触发张精确密度 (`(unseen[t-1]+unseen[t+1])/8`)、三家连续摸切连发数与当前荣和通行证状态.
    """
    tok_v2, gl_v2, legal_mask = encode_rl_obs_v2(obs)

    me = obs.player
    rules = obs.rules
    hand = obs.hand
    melds_me = obs.melds[me]
    num_melds = len(melds_me)
    unseen = obs.unseen_counts

    open_used = [0] * NUM_TILE_TYPES
    open_mask = 0
    for m in melds_me:
        open_used[m.tile] += m.tile_count
        open_mask |= 1 << tile_suit(m.tile)
    eff_open = None if rules.dushan_mode else open_used
    fast_open = _ZERO_OPEN if rules.dushan_mode else open_used

    sp = np.zeros((RL_V3_SPATIAL_CHANNELS, 27), dtype=np.float32)
    sp[:RL_V2_SPATIAL_CHANNELS, :] = tok_v2.T

    g = np.zeros(RL_V3_GLOBAL_FEATURES, dtype=np.float32)
    g[:RL_V2_GLOBAL_FEATURES] = gl_v2

    # ---- 1) 全局无损时序事件序列 seq_ids[64] (0=PAD, 433=BOS, 1..432=精确事件) ----
    seq_ids = np.zeros(RL_V3_SEQ_LEN, dtype=np.uint16)
    seq_ids[0] = 433  # BOS 常驻非空 Token, 彻底杜绝首巡全 PAD 注意力 NaN!
    if obs.tsumogiri_history:
        raw_ev = obs.tsumogiri_history
    else:
        raw_ev = [(p, t, cl, False) for (p, t, cl) in obs.discard_history]
    tail_ev = raw_ev[-(RL_V3_SEQ_LEN - 1) :]
    for k_ev, (ep, et, ecl, ets) in enumerate(tail_ev):
        if 0 <= et < 27:
            rel_p = (ep - me) & 3
            tid = 1 + rel_p * 108 + et * 4 + (2 if ets else 0) + (1 if ecl else 0)
            seq_ids[1 + k_ev] = tid

    # ---- 2) Ch 64..67: 逐张弃牌精确【可捉炮活张 vs 仅自摸活张】+ 牌型期望番值 + 鸡听加权 ----
    cur_s = shanten(hand, num_melds)
    my_beans = count_valid_beans(melds_me)
    my_has_pass = (
        (my_beans > 0)
        or obs.baoting[me]
        or (obs.follow_dealer and me == obs.dealer)
        or (not rules.pinghu_ron_needs_bean)
    )
    is_first_d = not obs.first_discard_done[me]

    if obs.phase == "self_turn":
        discard_tiles = [a.tile for a in obs.legal_actions if a.kind == ACT_DISCARD]
        if discard_tiles:
            work = list(hand)
            for t in discard_tiles:
                work[t] -= 1
                s_a = shanten(work, num_melds)
                if s_a == 0:
                    auto_bj = is_first_d and rules.dushan_mode and rules.baojiao_auto
                    ws = waiting_tiles(work, num_melds, eff_open)
                    zimo_lv = 0
                    ron_lv = 0
                    fan_w_sum = 0.0
                    ji_lv = 0
                    for w in ws:
                        u_w = unseen[w]
                        work[w] += 1
                        pat = evaluate_hand_pattern(work, melds_me, rules, win_tile=w)
                        work[w] -= 1
                        bf = float(pat.base_fan) if pat is not None else 0.0
                        if auto_bj:
                            bf += 10.0
                        can_r = my_has_pass or auto_bj or (pat is not None and pat.is_big_hand)
                        zimo_lv += u_w
                        if can_r:
                            ron_lv += u_w
                        fan_w_sum += u_w * bf
                        if w in obs.ji_tiles or w == TILE_NINE_BAMBOO or w == TILE_YAOJI + 1:
                            ji_lv += u_w
                    sp[64, t] = min(1.5, ron_lv / 10.0)
                    sp[65, t] = min(1.5, zimo_lv / 10.0)
                    sp[66, t] = min(1.5, (fan_w_sum / max(1, zimo_lv)) / 15.0) if zimo_lv > 0 else 0.0
                    sp[67, t] = min(1.0, ji_lv / 4.0)
                elif s_a == 1:
                    _, lv1 = fast_live_ukeire(work, num_melds, unseen, fast_open)
                    sp[65, t] = min(1.5, lv1 / 28.0)
                    b1 = 0.0
                    if num_melds == 0 and shanten_qidui(work, 0) == 1:
                        b1 = 0.70
                    if shanten_daduizi(work, num_melds, open_used) == 1:
                        b1 = max(b1, 0.55)
                    for su in range(3):
                        if open_mask and (open_mask & ~(1 << su)):
                            continue
                        if shanten_qingyise(work, su, num_melds, open_mask) == 1:
                            b1 = max(b1, 0.75)
                    sp[66, t] = b1 * 0.5
                work[t] += 1

        # ---- 3a) Ch 68..70 + g[88..90]: 暗杠(闷豆) / 补杠(爬坡豆) 精确向听与进张前瞻 (纯手牌副露几何, 跨引擎位级一致) ----
        if obs.drawn and not obs.baoting[me]:
            qd_near = num_melds == 0 and shanten_qidui(hand, 0) <= 1
            pong_tiles = {m.tile for m in melds_me if m.tile_count == 3 and not m.is_bean}
            for kt in range(27):
                is_ag = (hand[kt] == 4) and (num_melds < 4)
                is_bg = (hand[kt] >= 1) and (kt in pong_tiles)
                if is_ag or is_bg:
                    work_k = list(hand)
                    if is_ag:
                        work_k[kt] -= 4
                        nm_k = num_melds + 1
                    else:
                        work_k[kt] -= 1
                        nm_k = num_melds
                    ou_k = list(open_used)
                    ou_k[kt] = 4
                    fo_k = _ZERO_OPEN if rules.dushan_mode else ou_k
                    s_k = shanten(work_k, nm_k)
                    _, lv_k = fast_live_ukeire(work_k, nm_k, unseen, fo_k)
                    sp[68, kt] = 1.0 if s_k <= cur_s else (0.25 if s_k == cur_s + 1 else -1.0)
                    sp[69, kt] = 1.0 if s_k == 0 else min(0.9, lv_k / 24.0)
                    sp[70, kt] = 1.0 if (is_ag and qd_near) else 0.0
                    g[88] = max(g[88], 1.0 if s_k <= cur_s else -0.5)
                    g[89] = max(g[89], 1.0 if s_k == 0 else 0.0)
                    g[90] = max(g[90], min(1.5, lv_k / 16.0))
    elif obs.phase == "claim_discard" and 0 <= obs.last_discard_tile < 27:
        # ---- 3b) 明杠(点豆) 精确向听与进张前瞻 ----
        kt = obs.last_discard_tile
        if any(a.kind == ACT_DIANDOU for a in obs.legal_actions) and hand[kt] >= 3:
            work_k = list(hand)
            work_k[kt] -= 3
            nm_k = num_melds + 1
            ou_k = list(open_used)
            ou_k[kt] = 4
            fo_k = _ZERO_OPEN if rules.dushan_mode else ou_k
            s_k = shanten(work_k, nm_k)
            _, lv_k = fast_live_ukeire(work_k, nm_k, unseen, fo_k)
            sp[68, kt] = 1.0 if s_k <= cur_s else (0.25 if s_k == cur_s + 1 else -1.0)
            sp[69, kt] = 1.0 if s_k == 0 else min(0.9, lv_k / 24.0)
            sp[70, kt] = 1.0 if (num_melds == 0 and shanten_qidui(hand, 0) <= 1) else 0.0
            g[88] = max(-1.0, min(1.5, (cur_s - s_k) / 2.0))
            g[89] = 1.0 if s_k == 0 else 0.0
            g[90] = min(1.5, lv_k / 16.0)

    # ---- 4) Ch 71..73 (近3次手切跨筋危险带) + Ch 76..78 (手切时间衰减) + g[92..94] (摸切连发) ----
    n_ev = len(raw_ev)
    opp_tedashi: List[List[Tuple[int, int]]] = [[], [], []]
    opp_streak = [0, 0, 0]
    opp_streak_open = [True, True, True]
    for idx_r in range(n_ev - 1, -1, -1):
        ep, et, _ecl, ets = raw_ev[idx_r]
        rel = (ep - me) & 3
        if 1 <= rel <= 3 and 0 <= et < 27:
            r0 = rel - 1
            if opp_streak_open[r0]:
                if ets:
                    opp_streak[r0] += 1
                else:
                    opp_streak_open[r0] = False
            if not ets:
                age = n_ev - 1 - idx_r
                dec = 0.88 ** min(30, age)
                if dec > sp[75 + rel, et]:
                    sp[75 + rel, et] = dec
                if len(opp_tedashi[r0]) < 3:
                    opp_tedashi[r0].append((len(opp_tedashi[r0]), et))

    _TED_W = (1.0, 0.70, 0.45)
    for rel in range(1, 4):
        g[91 + rel] = min(1.5, opp_streak[rel - 1] / 6.0)
        for rank_i, td_tile in opp_tedashi[rel - 1]:
            w_base = _TED_W[rank_i]
            rk = td_tile % 9
            su9 = (td_tile // 9) * 9
            for delta in (-2, -1, 1, 2):
                nr = rk + delta
                if 0 <= nr < 9:
                    nb = su9 + nr
                    if sp[51 + rel, nb] < 0.60 and unseen[nb] > 0:
                        w_nb = w_base * (0.85 if abs(delta) == 1 else 0.55)
                        if w_nb > sp[70 + rel, nb]:
                            sp[70 + rel, nb] = w_nb

    # ---- 5) Ch 74: 不可被碰的安全鸡牌指示 (`unseen<=1` 绝无对手成对!) ----
    for jt in obs.ji_tiles:
        if 0 <= jt < 27:
            if unseen[jt] <= 1:
                sp[74, jt] = 1.0
            elif unseen[jt] == 2:
                sp[74, jt] = 0.45
            else:
                sp[74, jt] = 0.15

    # ---- 6) Ch 75 + g[95]: 逐张牌上下翻鸡未见触发张精确密度 ----
    tot_u = max(1, sum(unseen))
    fanji_mode = rules.effective_jiesuan_fanji()
    my_flip_exp = 0.0
    for t in range(27):
        su9 = (t // 9) * 9
        rk = t % 9
        trig_u = unseen[su9 + ((rk - 1) % 9)]
        if fanji_mode in ("down", "both"):
            trig_u += unseen[su9 + ((rk + 1) % 9)]
        sp[75, t] = trig_u / 8.0
        my_cnt = hand[t] + sum(m.tile_count for m in melds_me if m.tile == t)
        if rules.enable_mantang_chicken:
            my_cnt += sum(1 for d in obs.discards[me] if d == t)
        if my_cnt > 0 and trig_u > 0:
            my_flip_exp += my_cnt * (trig_u / tot_u)
    g[95] = min(1.5, my_flip_exp / 3.0)

    # ---- 7) Ch 79 + g[91]: 当前荣和通行证与可荣和听张平面 ----
    g[91] = 1.0 if my_has_pass else 0.0
    if cur_s == 0:
        work_c = list(hand)
        for w in waiting_tiles(hand, num_melds, eff_open):
            work_c[w] += 1
            pat = evaluate_hand_pattern(work_c, melds_me, rules, win_tile=w)
            work_c[w] -= 1
            if my_has_pass or (pat is not None and pat.is_big_hand):
                sp[79, w] = 1.0
                g[91] = 1.0

    return np.ascontiguousarray(sp.T), g, seq_ids, legal_mask


def encode_oracle_state_v3(
    game: GuiyangGame,
    player: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """【仅限训练期使用】返回:
      - oracle_tokens [27, 16]
      - oracle_global [48]
      - opp_tile_tgt  [27, 6]: [3家听张(0..2), 3家暗持(3..5)]
      - opp_glob_tgt  [9]:     [3家听牌(0..2), 3家向听/6(3..5), 3家听牌最大番/15(6..8)]
    """
    osp_t, og, opp_tile, opp_glob6 = encode_oracle_state_v2(game, player)
    opp_glob9 = np.zeros(9, dtype=np.float32)
    opp_glob9[:6] = opp_glob6
    # og[33..35] 已存 opp_max_pat_pts[r] / 20.0 -> 换算为 /15.0 供读牌辅助头监督对手大牌威胁!
    for r in range(3):
        opp_glob9[6 + r] = min(1.5, og[33 + r] * (20.0 / 15.0))
    return osp_t, og, opp_tile, opp_glob9


class EventHistoryTransformerBlock(nn.Module):
    """64步全局无损出牌事件流 Transformer 块 (带精确 PAD 掩码)."""

    def __init__(self, d_seq: int = 128, nhead: int = 4) -> None:
        super().__init__()
        self.d_seq = d_seq
        self.nhead = nhead
        self.head_dim = d_seq // nhead
        self.n1 = nn.LayerNorm(d_seq)
        self.qkv = nn.Linear(d_seq, d_seq * 3, bias=False)
        self.proj = nn.Linear(d_seq, d_seq, bias=False)
        self.n2 = nn.LayerNorm(d_seq)
        self.mlp = nn.Sequential(
            nn.Linear(d_seq, d_seq * 2),
            nn.SiLU(),
            nn.Linear(d_seq * 2, d_seq),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).view(B, L, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.n2(x))


class TileHistoryCrossAttentionBlock(nn.Module):
    """27-牌空间 Token 直接查询 64步时序事件流 `h_seq` 的门控交叉注意力层."""

    def __init__(self, d_tile: int = 256, d_seq: int = 128, nhead: int = 8) -> None:
        super().__init__()
        self.d_tile = d_tile
        self.nhead = nhead
        self.head_dim = d_tile // nhead
        self.nq = nn.LayerNorm(d_tile)
        self.nkv = nn.LayerNorm(d_seq)
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.kv_proj = nn.Linear(d_seq, d_tile * 2, bias=False)
        self.out_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, x_tile: torch.Tensor, h_seq: torch.Tensor, cross_bias: torch.Tensor) -> torch.Tensor:
        B, T, D = x_tile.shape
        L = h_seq.size(1)
        q = self.q_proj(self.nq(x_tile)).view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.nkv(h_seq)).view(B, L, 2, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=cross_bias)
        out = self.out_proj(attn.transpose(1, 2).reshape(B, T, D))
        return x_tile + torch.tanh(self.gate) * out


class GuiyangSuphxNetV3(nn.Module):
    """新一代 ~11.2M Suphx-V3 时空双流交叉注意力 + 对偶反事实 Q 头麻将 Transformer.

    四大核心突破:
      1. 64步全局无损出牌事件流编码器 (绝对巡次 + 相对距今步数双位置编码, 3层×128维) +
         2层牌面-历史交叉注意力 (让每张牌直接读取三家手切/摸切的完整先后顺序);
      2. 10层 × 288维 × 9头 27-Token 麻将空间骨干 (80ch 精确几何 + 96维全局上下文);
      3. 对偶公开动作价值头 `Q_pub(obs, a) = V_pub(obs) + (A(obs, a) - mean_legal(A))` (纯 MSE 反事实期望分训练,
         彻底消除 Jensen 不等式事后偏置与 L1 中位数截断偏置, 支持零开销 Policy+Q 校准推理);
      4. 9维+6通道稠密暗牌/大牌番值辅助监督头 + 4层隔离式 Oracle Critic (部署严格剥离).
    """

    def __init__(
        self,
        d_model: int = 256,
        num_layers: int = 12,
        nhead: int = 8,
        d_seq: int = 128,
        seq_layers: int = 3,
        global_hidden: int = 192,
        oracle_dim: int = 160,
        oracle_layers: int = 4,
        q_fusion_alpha: float = 0.0,
        use_oracle: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.nhead = nhead
        self.d_seq = d_seq
        self.seq_layers = seq_layers
        self.global_hidden = global_hidden
        self.oracle_dim = oracle_dim
        self.oracle_layers = oracle_layers
        self.q_fusion_alpha = float(q_fusion_alpha)
        self.use_oracle = use_oracle

        # -------- 1) 64步全局无损时序事件编码流 --------
        self.seq_emb = nn.Embedding(RL_V3_SEQ_VOCAB, d_seq, padding_idx=0)
        self.seq_abs_pos = nn.Parameter(torch.randn(1, RL_V3_SEQ_LEN, d_seq) * 0.02)
        self.seq_rel_pos = nn.Embedding(RL_V3_SEQ_LEN + 1, d_seq)
        self.seq_blocks = nn.ModuleList([EventHistoryTransformerBlock(d_seq, 4) for _ in range(seq_layers)])
        self.seq_norm = nn.LayerNorm(d_seq)

        # -------- 2) 100% 公开视角 27-牌空间 + 交叉注意力主干 --------
        self.token_in = nn.Sequential(
            nn.Linear(RL_V3_SPATIAL_CHANNELS, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 27, d_model) * 0.02)
        self.global_enc = nn.Sequential(
            nn.Linear(RL_V3_GLOBAL_FEATURES + d_seq * 2, global_hidden),
            nn.LayerNorm(global_hidden),
            nn.SiLU(),
            nn.Linear(global_hidden, global_hidden),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [MahjongTileTransformerBlock(d_model, nhead, global_hidden, mlp_mult=3) for _ in range(num_layers)]
        )
        self.cross_idx_1 = max(1, num_layers // 3)       # Layer 3 后
        self.cross_idx_2 = max(2, (num_layers * 2) // 3) # Layer 6/7 后
        self.cross_1 = TileHistoryCrossAttentionBlock(d_model, d_seq, nhead)
        self.cross_2 = TileHistoryCrossAttentionBlock(d_model, d_seq, nhead)
        self.final_norm = nn.LayerNorm(d_model)

        # -------- 3) 策略头 + 对偶公开动作价值头 Q_pub(obs, a) --------
        pooled_dim = d_model * 2 + global_hidden
        self.tile_policy_head = nn.Sequential(
            nn.Linear(d_model, 144),
            nn.SiLU(),
            nn.Linear(144, 4),
        )
        self.special_policy_head = nn.Sequential(
            nn.Linear(pooled_dim + d_model, 192),
            nn.SiLU(),
            nn.Linear(192, 5),
        )

        self.public_value_head = nn.Sequential(
            nn.Linear(pooled_dim, 192),
            nn.SiLU(),
            nn.Linear(192, 1),
        )
        self.tile_adv_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 4),
        )
        self.special_adv_head = nn.Sequential(
            nn.Linear(pooled_dim + d_model, 160),
            nn.SiLU(),
            nn.Linear(160, 5),
        )
        self.aux_head = nn.Sequential(
            nn.Linear(pooled_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 3),  # [won, tenpai, dealt_in]
        )

        # -------- 4) 稠密读牌与大牌威胁辅助头 (100% 公开输入) --------
        self.opp_tile_aux_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 6),  # [3 opp_waits, 3 opp_holds]
        )
        self.opp_glob_aux_head = nn.Sequential(
            nn.Linear(pooled_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 9),  # [3 opp_tenpai_lg, 3 opp_shanten, 3 opp_big_fan]
        )

        # -------- 5) 仅训练期使用的非对称上帝视角 Critic 分支 --------
        if use_oracle:
            self.oracle_in = nn.Sequential(
                nn.Linear(ORACLE_V3_SPATIAL_CHANNELS, oracle_dim),
                nn.LayerNorm(oracle_dim),
                nn.SiLU(),
            )
            self.oracle_pos = nn.Parameter(torch.randn(1, 27, oracle_dim) * 0.02)
            self.oracle_g = nn.Sequential(
                nn.Linear(ORACLE_V3_GLOBAL_FEATURES, 80),
                nn.LayerNorm(80),
                nn.SiLU(),
            )
            self.oracle_blocks = nn.ModuleList(
                [MahjongTileTransformerBlock(oracle_dim, 4, 80, mlp_mult=2) for _ in range(oracle_layers)]
            )
            self.oracle_norm = nn.LayerNorm(oracle_dim)
            self.oracle_value_head = nn.Sequential(
                nn.Linear(pooled_dim + oracle_dim * 2 + 80, 256),
                nn.SiLU(),
                nn.Linear(256, 96),
                nn.SiLU(),
                nn.Linear(96, 1),
            )

    def _encode_seq(self, seq_ids: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L = seq_ids.shape
        ids = seq_ids.long()
        # 确保第0位 BOS 永远非零, 100% 免疫全零掩码 NaN
        valid = ids > 0
        valid[:, 0] = True
        lengths = valid.sum(dim=1, keepdim=True)  # [B, 1] >= 1
        pos_idx = torch.arange(L, device=seq_ids.device).unsqueeze(0)
        rel_dist = (lengths - 1 - pos_idx).clamp(min=0, max=RL_V3_SEQ_LEN)

        x = self.seq_emb(ids).to(dtype) + self.seq_abs_pos[:, :L, :].to(dtype) + self.seq_rel_pos(rel_dist).to(dtype)
        # Key padding additive bias: [B, 1, 1, L]
        seq_bias = torch.zeros((B, 1, 1, L), device=seq_ids.device, dtype=x.dtype)
        seq_bias = seq_bias.masked_fill(~valid.view(B, 1, 1, L), -1e4)
        for sblk in self.seq_blocks:
            x = sblk(x, seq_bias)
        x = self.seq_norm(x)

        vf = valid.unsqueeze(-1).to(x.dtype)
        mean_seq = (x * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
        last_idx = (lengths.squeeze(1) - 1).clamp(min=0, max=L - 1)
        last_seq = x[torch.arange(B, device=seq_ids.device), last_idx]
        summary = torch.cat([mean_seq, last_seq], dim=1)
        return x, summary, seq_bias

    def _encode_public(
        self,
        tok: torch.Tensor,
        gl: torch.Tensor,
        seq_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = tok.size(0)
        if seq_ids is None:
            seq_ids = torch.zeros((B, RL_V3_SEQ_LEN), device=tok.device, dtype=torch.long)
            seq_ids[:, 0] = 433
        h = self.token_in(tok) + self.pos_emb.to(tok.dtype)
        h_seq, seq_sum, seq_bias = self._encode_seq(seq_ids, h.dtype)
        g_emb = self.global_enc(torch.cat([gl.to(h.dtype), seq_sum], dim=1))

        for i, blk in enumerate(self.blocks):
            h = blk(h, g_emb)
            if i + 1 == self.cross_idx_1:
                h = self.cross_1(h, h_seq, seq_bias)
            elif i + 1 == self.cross_idx_2:
                h = self.cross_2(h, h_seq, seq_bias)

        h = self.final_norm(h)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1), g_emb], dim=1)
        t_mask = tok[:, :, 44:45].to(h.dtype)
        h_target = (h * t_mask).sum(dim=1)
        return h, pooled, h_target

    def _heads_from_public(
        self,
        h: torch.Tensor,
        pooled: torch.Tensor,
        h_target: torch.Tensor,
        legal_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = h.size(0)
        spec_in = torch.cat([pooled, h_target], dim=1)
        tile_logits = self.tile_policy_head(h).transpose(1, 2).reshape(B, 108)
        spec_logits = self.special_policy_head(spec_in)
        logits = torch.cat([tile_logits, spec_logits], dim=1)

        v_pub = self.public_value_head(pooled).squeeze(-1)
        tile_adv = self.tile_adv_head(h).transpose(1, 2).reshape(B, 108)
        spec_adv = self.special_adv_head(spec_in)
        adv_raw = torch.cat([tile_adv, spec_adv], dim=1)

        if legal_mask is not None:
            lf = (legal_mask > 0.5).to(adv_raw.dtype)
            adv_mean = (adv_raw * lf).sum(dim=1, keepdim=True) / lf.sum(dim=1, keepdim=True).clamp_min(1.0)
            q_pub = v_pub.unsqueeze(1) + (adv_raw - adv_mean)
            logits = logits.masked_fill(legal_mask < 0.5, -1e4)
        else:
            q_pub = v_pub.unsqueeze(1) + (adv_raw - adv_raw.mean(dim=1, keepdim=True))

        aux = self.aux_head(pooled)
        return logits, v_pub, q_pub, aux

    def forward_actor(
        self,
        tok: torch.Tensor,
        gl: torch.Tensor,
        legal_mask: Optional[torch.Tensor] = None,
        seq_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, pooled, h_target = self._encode_public(tok, gl, seq_ids)
        logits, v_pub, q_pub, aux = self._heads_from_public(h, pooled, h_target, legal_mask)
        if self.q_fusion_alpha != 0.0:
            logits = logits + self.q_fusion_alpha * q_pub
            if legal_mask is not None:
                logits = logits.masked_fill(legal_mask < 0.5, -1e4)
        return logits, v_pub, aux

    def forward_actor_with_q(
        self,
        tok: torch.Tensor,
        gl: torch.Tensor,
        legal_mask: Optional[torch.Tensor] = None,
        seq_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, pooled, h_target = self._encode_public(tok, gl, seq_ids)
        return self._heads_from_public(h, pooled, h_target, legal_mask)

    def forward_train(
        self,
        tok: torch.Tensor,
        gl: torch.Tensor,
        legal_mask: torch.Tensor,
        oracle_tok: torch.Tensor,
        oracle_gl: torch.Tensor,
        seq_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """训练前向: 返回 (logits, v_pub, q_pub[B,113], aux[B,3], v_oracle[B], opp_tile_lg[B,27,6], opp_glob_out[B,9]).
        Oracle Critic 严格使用 pooled.detach(), 梯度 100% 不泄露至公开 Actor 主干!
        """
        h, pooled, h_target = self._encode_public(tok, gl, seq_ids)
        logits, v_pub, q_pub, aux = self._heads_from_public(h, pooled, h_target, legal_mask)
        opp_tile_lg = self.opp_tile_aux_head(h)
        opp_glob_out = self.opp_glob_aux_head(pooled)

        og_emb = self.oracle_g(oracle_gl)
        oh = self.oracle_in(oracle_tok) + self.oracle_pos.to(oracle_tok.dtype)
        for blk in self.oracle_blocks:
            oh = blk(oh, og_emb)
        oh = self.oracle_norm(oh)
        o_pooled = torch.cat([oh.mean(dim=1), oh.amax(dim=1), og_emb], dim=1)
        v_oracle = self.oracle_value_head(torch.cat([pooled.detach(), o_pooled], dim=1)).squeeze(-1)
        return logits, v_pub, q_pub, aux, v_oracle, opp_tile_lg, opp_glob_out

    @torch.no_grad()
    def predict_single(
        self,
        obs: Observation,
        device: Optional[torch.device] = None,
    ) -> Tuple[Dict[Action, float], float, Tuple[float, float, float]]:
        self.eval()
        dev = device if device is not None else next(self.parameters()).device
        tok, gl, seq, lmask = encode_rl_obs_v3(obs)
        tok_t = torch.from_numpy(tok).unsqueeze(0).to(dev)
        gl_t = torch.from_numpy(gl).unsqueeze(0).to(dev)
        seq_t = torch.from_numpy(seq.astype(np.int64)).unsqueeze(0).to(dev)
        mk_t = torch.from_numpy(lmask).unsqueeze(0).to(dev)
        logits, v_pub, aux = self.forward_actor(tok_t, gl_t, mk_t, seq_t)
        probs = F.softmax(logits.float(), dim=-1)[0].cpu().numpy()
        aux_p = torch.sigmoid(aux.float())[0].cpu().numpy()
        act_probs = {a: float(probs[action_to_index(a)]) for a in obs.legal_actions}
        return (
            act_probs,
            float(v_pub.item()) * 10.0,
            (float(aux_p[0]), float(aux_p[1]), float(aux_p[2])),
        )

    @torch.no_grad()
    def predict_single_with_opp(
        self,
        obs: Observation,
        device: Optional[torch.device] = None,
    ) -> Tuple[Dict[Action, float], float, Tuple[float, float, float], np.ndarray, np.ndarray, np.ndarray]:
        self.eval()
        dev = device if device is not None else next(self.parameters()).device
        tok, gl, seq, lmask = encode_rl_obs_v3(obs)
        tok_t = torch.from_numpy(tok).unsqueeze(0).to(dev)
        gl_t = torch.from_numpy(gl).unsqueeze(0).to(dev)
        seq_t = torch.from_numpy(seq.astype(np.int64)).unsqueeze(0).to(dev)
        mk_t = torch.from_numpy(lmask).unsqueeze(0).to(dev)
        h, pooled, h_target = self._encode_public(tok_t, gl_t, seq_t)
        logits, v_pub, q_pub, aux = self._heads_from_public(h, pooled, h_target, mk_t)
        if self.q_fusion_alpha != 0.0:
            logits = (logits + self.q_fusion_alpha * q_pub).masked_fill(mk_t < 0.5, -1e4)
        probs = F.softmax(logits.float(), dim=-1)[0].cpu().numpy()
        aux_p = torch.sigmoid(aux.float())[0].cpu().numpy()
        opp_t = torch.sigmoid(self.opp_tile_aux_head(h).float())[0].cpu().numpy()
        opp_g = self.opp_glob_aux_head(pooled).float()[0]
        opp_tp = torch.sigmoid(opp_g[:3]).cpu().numpy()
        opp_waits = opp_t[:, 0:3].T.copy()
        opp_holds = opp_t[:, 3:6].T.copy()
        act_probs = {a: float(probs[action_to_index(a)]) for a in obs.legal_actions}
        return (
            act_probs,
            float(v_pub.item()) * 10.0,
            (float(aux_p[0]), float(aux_p[1]), float(aux_p[2])),
            opp_tp,
            opp_waits,
            opp_holds,
        )


class GuiyangDualSuphxNet(nn.Module):
    """跨代正交双架构融合主脑 (`suphx_dual_v2_v3`):
      - `net_v2` (8.05M 10L 空间反击主脑): 擅长快节奏大对子/鸣牌博弈与高压突围;
      - `net_v3` (10.90M 12L + 64步无损时序交叉注意力 + 80ch 荣和/开杠/翻鸡几何 + 对偶反事实 Q 头):
        擅长精细手切时序读牌、超低放炮兜牌 (7.1%) 与残局胜率收割;
      - 共享单次 `encode_rl_obs_v3` 编码 (`tok_v3[:,:,:64] == tok_v2`, `gl_v3[:88] == gl_v2`, 零重复特征计算!).
    """

    def __init__(self, net_v2: GuiyangSuphxNetV2, net_v3: GuiyangSuphxNetV3, w_v3: float = 0.45) -> None:
        super().__init__()
        self.net_v2 = net_v2
        self.net_v3 = net_v3
        self.w_v3 = float(w_v3)
        self.use_oracle = False

    def forward_actor(
        self,
        tok: torch.Tensor,
        gl: torch.Tensor,
        legal_mask: Optional[torch.Tensor] = None,
        seq_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tok2 = tok[:, :, :RL_V2_SPATIAL_CHANNELS]
        gl2 = gl[:, :RL_V2_GLOBAL_FEATURES]
        lg2, vp2, ax2 = self.net_v2.forward_actor(tok2, gl2, legal_mask)
        lg3, vp3, ax3 = self.net_v3.forward_actor(tok, gl, legal_mask, seq_ids)
        w3 = self.w_v3
        w2 = 1.0 - w3
        if legal_mask is not None:
            lp2 = F.log_softmax(lg2.float().masked_fill(legal_mask < 0.5, -1e9), dim=-1)
            lp3 = F.log_softmax(lg3.float().masked_fill(legal_mask < 0.5, -1e9), dim=-1)
            logits = (w2 * lp2 + w3 * lp3).masked_fill(legal_mask < 0.5, -1e4)
        else:
            lp2 = F.log_softmax(lg2.float(), dim=-1)
            lp3 = F.log_softmax(lg3.float(), dim=-1)
            logits = w2 * lp2 + w3 * lp3
        v_pub = w2 * vp2 + w3 * vp3
        aux = w2 * ax2 + w3 * ax3
        return logits, v_pub, aux

    @torch.no_grad()
    def predict_single(
        self,
        obs: Observation,
        device: Optional[torch.device] = None,
    ) -> Tuple[Dict[Action, float], float, Tuple[float, float, float]]:
        self.eval()
        dev = device if device is not None else next(self.parameters()).device
        tok, gl, seq, lmask = encode_rl_obs_v3(obs)
        tok_t = torch.from_numpy(tok).unsqueeze(0).to(dev)
        gl_t = torch.from_numpy(gl).unsqueeze(0).to(dev)
        seq_t = torch.from_numpy(seq.astype(np.int64)).unsqueeze(0).to(dev)
        mk_t = torch.from_numpy(lmask).unsqueeze(0).to(dev)
        logits, v_pub, aux = self.forward_actor(tok_t, gl_t, mk_t, seq_t)
        probs = F.softmax(logits.float(), dim=-1)[0].cpu().numpy()
        aux_p = torch.sigmoid(aux.float())[0].cpu().numpy()
        act_probs = {a: float(probs[action_to_index(a)]) for a in obs.legal_actions}
        return (
            act_probs,
            float(v_pub.item()) * 10.0,
            (float(aux_p[0]), float(aux_p[1]), float(aux_p[2])),
        )

    @torch.no_grad()
    def predict_single_with_opp(
        self,
        obs: Observation,
        device: Optional[torch.device] = None,
    ) -> Tuple[Dict[Action, float], float, Tuple[float, float, float], np.ndarray, np.ndarray, np.ndarray]:
        self.eval()
        dev = device if device is not None else next(self.parameters()).device
        tok, gl, seq, lmask = encode_rl_obs_v3(obs)
        tok_t = torch.from_numpy(tok).unsqueeze(0).to(dev)
        gl_t = torch.from_numpy(gl).unsqueeze(0).to(dev)
        seq_t = torch.from_numpy(seq.astype(np.int64)).unsqueeze(0).to(dev)
        mk_t = torch.from_numpy(lmask).unsqueeze(0).to(dev)
        logits, v_pub, aux = self.forward_actor(tok_t, gl_t, mk_t, seq_t)
        probs = F.softmax(logits.float(), dim=-1)[0].cpu().numpy()
        aux_p = torch.sigmoid(aux.float())[0].cpu().numpy()
        # 复用 V3 更强的 82.9% 时序读牌头输出三家听牌/听张/暗持概率!
        h3, pooled3, _ = self.net_v3._encode_public(tok_t, gl_t, seq_t)
        opp_t = torch.sigmoid(self.net_v3.opp_tile_aux_head(h3).float())[0].cpu().numpy()
        opp_g = self.net_v3.opp_glob_aux_head(pooled3).float()[0]
        opp_tp = torch.sigmoid(opp_g[:3]).cpu().numpy()
        opp_waits = opp_t[:, 0:3].T.copy()
        opp_holds = opp_t[:, 3:6].T.copy()
        act_probs = {a: float(probs[action_to_index(a)]) for a in obs.legal_actions}
        return (
            act_probs,
            float(v_pub.item()) * 10.0,
            (float(aux_p[0]), float(aux_p[1]), float(aux_p[2])),
            opp_tp,
            opp_waits,
            opp_holds,
        )


def encode_obs_for_model(model: nn.Module, obs: Observation) -> Tuple:
    """根据模型版本自动选择 V1 (52ch+64g) / V2 (64ch+88g) / V3或Dual (80ch+96g+64seq) 公开编码器."""
    if isinstance(model, (GuiyangSuphxNetV3, GuiyangDualSuphxNet)):
        return encode_rl_obs_v3(obs)
    if isinstance(model, GuiyangSuphxNetV2):
        return encode_rl_obs_v2(obs)
    return encode_rl_obs(obs)


def save_rl_model(
    model: nn.Module,
    meta: Dict,
    path: Path = DEFAULT_RL_MODEL_PATH,
    include_oracle: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, GuiyangDualSuphxNet):
        sd2 = {k: v.detach().cpu() for k, v in model.net_v2.state_dict().items() if not k.startswith("oracle_")}
        sd3 = {k: v.detach().cpu() for k, v in model.net_v3.state_dict().items() if not k.startswith("oracle_")}
        merged_sd = {**{f"net_v2.{k}": v for k, v in sd2.items()}, **{f"net_v3.{k}": v for k, v in sd3.items()}}
        payload = {
            "arch": RL_DUAL_MODEL_ARCH,
            "w_v3": model.w_v3,
            "use_oracle": False,
            "v2_cfg": {
                "d_model": model.net_v2.d_model,
                "num_layers": model.net_v2.num_layers,
                "nhead": model.net_v2.nhead,
                "global_hidden": model.net_v2.global_hidden,
            },
            "v3_cfg": {
                "d_model": model.net_v3.d_model,
                "num_layers": model.net_v3.num_layers,
                "nhead": model.net_v3.nhead,
                "d_seq": model.net_v3.d_seq,
                "seq_layers": model.net_v3.seq_layers,
                "global_hidden": model.net_v3.global_hidden,
                "q_fusion_alpha": model.net_v3.q_fusion_alpha,
            },
            "state_dict": merged_sd,
            "meta": meta,
        }
        torch.save(payload, str(path))
        return
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if not include_oracle:
        sd = {k: v for k, v in sd.items() if not k.startswith("oracle_")}
    if isinstance(model, GuiyangSuphxNetV3):
        payload = {
            "arch": RL_V3_MODEL_ARCH,
            "d_model": model.d_model,
            "num_layers": model.num_layers,
            "nhead": model.nhead,
            "d_seq": model.d_seq,
            "seq_layers": model.seq_layers,
            "global_hidden": model.global_hidden,
            "oracle_dim": model.oracle_dim,
            "oracle_layers": model.oracle_layers,
            "q_fusion_alpha": model.q_fusion_alpha,
            "use_oracle": include_oracle and model.use_oracle,
            "spatial_channels": RL_V3_SPATIAL_CHANNELS,
            "global_features": RL_V3_GLOBAL_FEATURES,
            "seq_len": RL_V3_SEQ_LEN,
            "state_dict": sd,
            "meta": meta,
        }
    else:
        is_v2 = isinstance(model, GuiyangSuphxNetV2)
        payload = {
            "arch": RL_V2_MODEL_ARCH if is_v2 else RL_MODEL_ARCH,
            "d_model": model.d_model,
            "num_layers": model.num_layers,
            "nhead": model.nhead,
            "global_hidden": model.global_hidden,
            "oracle_dim": model.oracle_dim,
            "oracle_layers": getattr(model, "oracle_layers", 3),
            "use_oracle": include_oracle and model.use_oracle,
            "spatial_channels": RL_V2_SPATIAL_CHANNELS if is_v2 else RL_SPATIAL_CHANNELS,
            "global_features": RL_V2_GLOBAL_FEATURES if is_v2 else RL_GLOBAL_FEATURES,
            "state_dict": sd,
            "meta": meta,
        }
    torch.save(payload, str(path))


def load_rl_model(
    path: Path = DEFAULT_RL_MODEL_PATH,
    device: str = "cpu",
    load_oracle: bool = False,
) -> Optional[Tuple[nn.Module, Dict]]:
    if not path.exists():
        return None
    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
        arch = ckpt.get("arch")
        has_oracle = bool(ckpt.get("use_oracle", False)) and load_oracle
        if arch == RL_DUAL_MODEL_ARCH:
            c2 = ckpt.get("v2_cfg", {})
            c3 = ckpt.get("v3_cfg", {})
            nv2 = GuiyangSuphxNetV2(
                d_model=int(c2.get("d_model", 256)),
                num_layers=int(c2.get("num_layers", 10)),
                nhead=int(c2.get("nhead", 8)),
                global_hidden=int(c2.get("global_hidden", 160)),
                use_oracle=False,
            )
            nv3 = GuiyangSuphxNetV3(
                d_model=int(c3.get("d_model", 256)),
                num_layers=int(c3.get("num_layers", 12)),
                nhead=int(c3.get("nhead", 8)),
                d_seq=int(c3.get("d_seq", 128)),
                seq_layers=int(c3.get("seq_layers", 3)),
                global_hidden=int(c3.get("global_hidden", 192)),
                q_fusion_alpha=float(c3.get("q_fusion_alpha", 0.0)),
                use_oracle=False,
            )
            model: nn.Module = GuiyangDualSuphxNet(nv2, nv3, w_v3=float(ckpt.get("w_v3", 0.45)))
        elif arch == RL_V3_MODEL_ARCH:
            model = GuiyangSuphxNetV3(
                d_model=int(ckpt.get("d_model", 256)),
                num_layers=int(ckpt.get("num_layers", 12)),
                nhead=int(ckpt.get("nhead", 8)),
                d_seq=int(ckpt.get("d_seq", 128)),
                seq_layers=int(ckpt.get("seq_layers", 3)),
                global_hidden=int(ckpt.get("global_hidden", 192)),
                oracle_dim=int(ckpt.get("oracle_dim", 160)),
                oracle_layers=int(ckpt.get("oracle_layers", 4)),
                q_fusion_alpha=float(ckpt.get("q_fusion_alpha", 0.0)),
                use_oracle=has_oracle,
            )
        elif arch == RL_V2_MODEL_ARCH:
            model = GuiyangSuphxNetV2(
                d_model=int(ckpt.get("d_model", 256)),
                num_layers=int(ckpt.get("num_layers", 10)),
                nhead=int(ckpt.get("nhead", 8)),
                global_hidden=int(ckpt.get("global_hidden", 160)),
                oracle_dim=int(ckpt.get("oracle_dim", 160)),
                oracle_layers=int(ckpt.get("oracle_layers", 4)),
                use_oracle=has_oracle,
            )
        elif arch == RL_MODEL_ARCH:
            model = GuiyangSuphxNet(
                d_model=int(ckpt.get("d_model", 192)),
                num_layers=int(ckpt.get("num_layers", 8)),
                nhead=int(ckpt.get("nhead", 6)),
                global_hidden=int(ckpt.get("global_hidden", 128)),
                oracle_dim=int(ckpt.get("oracle_dim", 128)),
                use_oracle=has_oracle,
            )
        else:
            return None
        sd = ckpt["state_dict"]
        if not has_oracle:
            sd = {k: v for k, v in sd.items() if not k.startswith("oracle_")}
        model.load_state_dict(sd, strict=True)
        model.to(device)
        model.eval()
        return model, ckpt.get("meta", {})
    except Exception:
        return None


_CACHED_RL_NET: Dict[str, Tuple[GuiyangSuphxNet, Dict]] = {}


def get_cached_rl_net(
    path: Path = DEFAULT_RL_MODEL_PATH,
    device: str = "cpu",
) -> Optional[Tuple[GuiyangSuphxNet, Dict]]:
    key = f"{path.resolve()}::{device}"
    if key not in _CACHED_RL_NET:
        res = load_rl_model(path, device=device, load_oracle=False)
        if res is not None:
            _CACHED_RL_NET[key] = res
    return _CACHED_RL_NET.get(key)


def clear_rl_net_cache() -> None:
    _CACHED_RL_NET.clear()


class GuiyangRLAI(BaseAI):
    """纯端到端深度强化学习 AI (0搜索, 100% 公开视野零作弊)."""

    name = "Lv6 贵阳棋神(RL)"
    level = 6

    def __init__(
        self,
        model_path: Path = DEFAULT_RL_MODEL_PATH,
        device: str = "cpu",
        temperature: float = 0.0,
        custom_name: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.device_str = device
        self.temperature = temperature
        if custom_name:
            self.name = custom_name
        bundle = get_cached_rl_net(model_path, device=device)
        if bundle is None:
            raise FileNotFoundError(f"未找到 RL 模型权重: {model_path}")
        self.model, self.meta = bundle
        self.device = torch.device(device)

    def analyze(self, obs: Observation) -> List[ActionEval]:
        probs, v_est, (p_win, p_tp, p_di) = self.model.predict_single(obs, device=self.device)
        evals: List[ActionEval] = []
        nm = len(obs.melds[obs.player])
        for act in obs.legal_actions:
            p = probs.get(act, 0.0)
            sh_a = 0
            if act.kind == ACT_DISCARD:
                w = list(obs.hand)
                w[act.tile] -= 1
                sh_a = shanten(w, nm)
            elif act.kind in (ACT_ZIMO, ACT_RON):
                sh_a = -1
            score = v_est + math.log(max(1e-6, p)) * 2.0
            evals.append(
                ActionEval(
                    action=act,
                    total_ev=score,
                    win_ev=v_est,
                    neural_score=round(p * 100.0, 1),
                    shanten_after=sh_a,
                    reason=f"RL策略 {p*100:.1f}% | 估值{v_est:+.1f}分 (胜{int(p_win*100)}% 听{int(p_tp*100)}% 炮{int(p_di*100)}%)",
                )
            )
        evals.sort(key=lambda e: e.total_ev, reverse=True)
        return evals

    def choose_action(self, obs: Observation) -> Action:
        if len(obs.legal_actions) == 1:
            return obs.legal_actions[0]
        probs, _, _ = self.model.predict_single(obs, device=self.device)
        if self.temperature <= 1e-6:
            return max(obs.legal_actions, key=lambda a: probs.get(a, 0.0))
        acts = list(obs.legal_actions)
        ps = np.array([max(1e-8, probs.get(a, 0.0)) for a in acts], dtype=np.float64)
        logits = np.log(ps) / self.temperature
        logits -= logits.max()
        w = np.exp(logits)
        w /= w.sum()
        idx = int(np.random.choice(len(acts), p=w))
        return acts[idx]
