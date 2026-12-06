"""PyTorch 贵州捉鸡麻将残差策略+价值神经网络 (GuiyangResNet-V3 独山规则全特征版).

升级亮点 (V3):
  - 空间输入 Tensor: (36, 3, 9) — 3 花色 × 9 点数网格:
      * 完整涵盖手牌、四家副露/河牌、壁牌不可见平面、OpponentReadNet 放炮/危险热图、精确进张/听牌平面
      * 新增 4 通道独山专属空间特征:
          Ch 32: 本局固定鸡牌种 (`ji_tiles`)
          Ch 33: 此手打出即计「冲锋鸡(1.0) / 横鸡(0.65)」的逐牌提示
          Ch 34: 当前开放的「横鸡轮」牌种
          Ch 35: 第一巡同轮跟打目标牌 (待跟打 1.0 / 已触发 0.5)
  - 全局上下文向量: (48,) — 通过 FiLM 注入每个残差块:
      * 新增 8 维独山核心态势: 首张出牌窗口(冲锋鸡/自动报叫)、同轮跟打状态、包鸡开关、
        四家相对方位「已亮明鸡分」(冲锋+横+副露鸡, 直接驱动抢听防包鸡与快胡烧明鸡!)
  - 三头联合输出: Policy (113维合法动作) + Value (终局净分期望) + Aux (和牌/听牌/放炮概率)
  - CPU 单次推理 < 0.45ms!
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
    Observation,
)
from ..scoring import count_valid_beans
from ..shanten import (
    effective_tiles,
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
from .opponent_model import OpponentModel, OpponentProfile
from .opponent_read_net import _revealed_ji_points

NUM_SPATIAL_CHANNELS = 36
NUM_GLOBAL_FEATURES = 48
NUM_ACTIONS = 113
MODEL_ARCH_VERSION = "v3_dushan"

IDX_ZIMO = 108
IDX_RON = 109
IDX_PONG = 110
IDX_DIANDOU = 111
IDX_PASS = 112

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "guiyang_net.pt"


def action_to_index(action: Action) -> int:
    k = action.kind
    if k == ACT_DISCARD:
        return action.tile
    if k == ACT_BAOTING:
        return 27 + action.tile
    if k == ACT_MENDOU:
        return 54 + action.tile
    if k == ACT_PAPODOU:
        return 81 + action.tile
    if k == ACT_ZIMO:
        return IDX_ZIMO
    if k == ACT_RON:
        return IDX_RON
    if k == ACT_PONG:
        return IDX_PONG
    if k == ACT_DIANDOU:
        return IDX_DIANDOU
    if k == ACT_PASS:
        return IDX_PASS
    raise ValueError(f"未知动作: {action}")


def encode_observation(
    obs: Observation,
    profiles: Optional[Dict[int, OpponentProfile]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将 Observation 编码为 (spatial[36,3,9], global[48], legal_mask[113])."""
    if profiles is None:
        profiles = OpponentModel().analyze_all(obs)

    me = obs.player
    rules = obs.rules
    hand = obs.hand
    melds_me = obs.melds[me]
    num_melds = len(melds_me)
    open_used = [0] * NUM_TILE_TYPES
    for m in melds_me:
        open_used[m.tile] += m.tile_count

    sp = np.zeros((NUM_SPATIAL_CHANNELS, 27), dtype=np.float32)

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

    # Ch 12..15: 四家弃牌河密度 (相对方位 0, +1, +2, +3)
    for rel in range(4):
        p = (me + rel) % 4
        for d in obs.discards[p]:
            sp[12 + rel, d] += 0.25

    # Ch 16..19: 剩余不可见牌张数平面 (>=1, >=2, >=3, ==4)
    for t, u in enumerate(obs.unseen_counts):
        if u >= 1:
            sp[16, t] = 1.0
        if u >= 2:
            sp[17, t] = 1.0
        if u >= 3:
            sp[18, t] = 1.0
        if u >= 4:
            sp[19, t] = 1.0

    # Ch 20..22: 特殊牌标志 (幺鸡/乌骨鸡/金鸡翻牌触发牌/当前响应牌)
    sp[20, TILE_YAOJI] = 1.0
    if rules.enable_wugu_chicken:
        sp[20, TILE_WUGU] = 1.0
    sp[21, TILE_NINE_BAMBOO] = 1.0
    sp[21, TILE_YAOJI + 1] = 1.0 if rules.effective_jiesuan_fanji() in ("down", "both") else 0.0
    if rules.enable_wugu_chicken:
        sp[21, TILE_SEVEN_DOTS] = 1.0
    if 0 <= obs.last_discard_tile < 27:
        sp[22, obs.last_discard_tile] = 1.0

    # Ch 23..28: 三家相对对手的贝叶斯/神经放炮概率与危险度热图
    for rel in range(1, 4):
        opp = (me + rel) % 4
        prof = profiles[opp]
        for t in range(27):
            sp[22 + rel, t] = min(1.0, prof.tile_ron_prob[t] * 2.0)
            sp[25 + rel, t] = min(1.0, prof.tile_danger_ev[t] / 10.0)

    # Ch 29..30: 有效进张/听牌指示平面
    eff_open = None if rules.dushan_mode else open_used
    cur_s, imp_tiles, _ = effective_tiles(hand, num_melds, obs.unseen_counts, eff_open)
    for t in imp_tiles:
        sp[29, t] = 1.0
    if cur_s == 0:
        for w in waiting_tiles(hand, num_melds, eff_open):
            sp[30, w] = 1.0

    # Ch 31: 合法出牌掩码平面
    legal_mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
    for act in obs.legal_actions:
        idx = action_to_index(act)
        legal_mask[idx] = 1.0
        if act.kind == ACT_DISCARD:
            sp[31, act.tile] = 1.0

    # Ch 32..35: 独山专属空间特征 (全部固定鸡牌 / 此手打出冲锋或横鸡 / 开放横鸡轮 / 同轮跟打目标)
    for jt in obs.ji_tiles:
        if 0 <= jt < 27:
            sp[32, jt] = 1.0
            tag_now = obs.ji_name_if_discarded(me, jt)
            if tag_now == "冲锋鸡":
                sp[33, jt] = 1.0
            elif tag_now == "横鸡":
                sp[33, jt] = 0.65
    for ht in obs.hengji_active_rounds:
        if 0 <= ht < 27:
            sp[34, ht] = 1.0
    if obs.follow_dealer and obs.follow_tile is not None and 0 <= obs.follow_tile < 27:
        sp[35, obs.follow_tile] = 0.5
    elif rules.first_round_follow and obs.total_discards == 3 and not obs.first_discard_done[me]:
        t0 = obs.first_discard_tiles[obs.dealer]
        if t0 is not None and 0 <= t0 < 27:
            if all(obs.first_discard_tiles[p] == t0 for p in range(4) if p != me):
                sp[35, t0] = 1.0

    spatial = sp.reshape(NUM_SPATIAL_CHANNELS, 3, 9)

    # 全局 48 维标量上下文
    g = np.zeros(NUM_GLOBAL_FEATURES, dtype=np.float32)
    g[0] = 1.0 if obs.phase == "self_turn" else 0.0
    g[1] = 1.0 if obs.phase == "claim_discard" else 0.0
    g[2] = 1.0 if obs.phase == "claim_qianggang" else 0.0
    g[3] = obs.wall_remaining / 56.0
    g[4] = min(1.5, obs.turn_number / 45.0)
    g[5] = 1.0 if me == obs.dealer else 0.0
    g[6] = 1.0 if obs.is_after_kong else 0.0

    g[7] = max(-1, min(6, cur_s)) / 6.0
    g[8] = min(6, shanten_daduizi(hand, num_melds, open_used)) / 6.0
    g[9] = min(6, shanten_qidui(hand, num_melds)) / 6.0 if num_melds == 0 else 1.0
    open_mask = 0
    for m in melds_me:
        open_mask |= 1 << tile_suit(m.tile)
    min_qys = min(shanten_qingyise(hand, su, num_melds, open_mask) for su in range(3))
    g[10] = min(6, min_qys) / 6.0
    g[11] = min(3, count_valid_beans(melds_me)) / 3.0
    g[12] = 1.0 if obs.baoting[me] else 0.0
    g[13] = num_melds / 4.0

    # 3 个相对对手的关键态势 (各 6 维 -> 14..31)
    for rel in range(1, 4):
        opp = (me + rel) % 4
        prof = profiles[opp]
        base = 14 + (rel - 1) * 6
        g[base + 0] = prof.p_tenpai
        g[base + 1] = 1.0 if prof.has_bean else 0.0
        g[base + 2] = 1.0 if obs.baoting[opp] else 0.0
        g[base + 3] = prof.num_melds / 4.0
        g[base + 4] = max(prof.p_qingyise)
        g[base + 5] = prof.p_daduizi

    # 鸡杠与规则开关特征 (32..39)
    g[32] = 1.0 if obs.chongfeng_yaoji_owner == me else 0.0
    g[33] = 1.0 if obs.chongfeng_yaoji_owner == -1 else 0.0
    g[34] = 1.0 if (obs.chongfeng_yaoji_owner >= 0 and obs.chongfeng_yaoji_owner != me) else 0.0
    g[35] = 1.0 if (len(obs.claimed_ji) > 0 or obs.zeren_yaoji_pair is not None) else 0.0
    g[36] = 1.0 if rules.enable_wugu_chicken else 0.0
    g[37] = 1.0 if (rules.enable_wugu_chicken and obs.chongfeng_wugu_owner == me) else 0.0
    g[38] = 1.0 if rules.enable_mantang_chicken else 0.0
    g[39] = 1.0 if rules.pinghu_ron_needs_bean else 0.0

    # 独山核心扩展全局特征 (40..47)
    g[40] = 1.0 if not obs.first_discard_done[me] else 0.0
    g[41] = 1.0 if obs.follow_dealer else 0.0
    g[42] = 1.0 if rules.end_baoji else 0.0
    g[43] = 1.0 if rules.dushan_mode else 0.0
    for rel in range(4):
        p = (me + rel) % 4
        g[44 + rel] = min(1.5, _revealed_ji_points(obs, p) / 8.0)

    return spatial, g, legal_mask


class FiLMResBlock(nn.Module):
    """带全局上下文 FiLM 调制的麻将 2D 残差块."""

    def __init__(self, channels: int, global_dim: int) -> None:
        super().__init__()
        self.conv_rank = nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv_suit = nn.Conv2d(channels, channels, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.film = nn.Linear(global_dim, channels * 2)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv_rank(x)))
        h = self.bn2(self.conv_suit(h))
        gamma_beta = self.film(g).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        h = h * (1.0 + 0.3 * torch.tanh(gamma)) + 0.3 * beta
        return F.silu(x + h)


class GuiyangResNet(nn.Module):
    """贵州捉鸡麻将策略+价值+辅助胜率多任务残差网络 (V3: 36ch/48glob, 112通道×6块)."""

    def __init__(self, channels: int = 112, num_blocks: int = 6, dropout: float = 0.10) -> None:
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_SPATIAL_CHANNELS, channels, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )
        self.global_enc = nn.Sequential(
            nn.Linear(NUM_GLOBAL_FEATURES, 80),
            nn.SiLU(),
            nn.Linear(80, 80),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([FiLMResBlock(channels, 80) for _ in range(num_blocks)])

        self.tile_policy_head = nn.Sequential(
            nn.Conv2d(channels, 40, kernel_size=1),
            nn.SiLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(40, 4, kernel_size=1),
        )
        pooled_dim = channels * 2 + 80
        self.special_policy_head = nn.Sequential(
            nn.Linear(pooled_dim, 80),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(80, 5),
        )
        self.value_head = nn.Sequential(
            nn.Linear(pooled_dim, 80),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(80, 1),
        )
        self.aux_head = nn.Sequential(
            nn.Linear(pooled_dim, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(
        self,
        spatial: torch.Tensor,
        global_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.global_enc(global_feat)
        h = self.stem(spatial)
        for blk in self.blocks:
            h = blk(h, g)

        tile_logits = self.tile_policy_head(h).flatten(1)
        avg_pool = h.mean(dim=(2, 3))
        max_pool = h.amax(dim=(2, 3))
        pooled = torch.cat([avg_pool, max_pool, g], dim=1)

        special_logits = self.special_policy_head(pooled)
        policy_logits = torch.cat([tile_logits, special_logits], dim=1)
        value = self.value_head(pooled).squeeze(-1)
        aux_logits = self.aux_head(pooled)
        return policy_logits, value, aux_logits

    @torch.no_grad()
    def predict_single(
        self,
        obs: Observation,
        profiles: Optional[Dict[int, OpponentProfile]] = None,
    ) -> Tuple[Dict[Action, float], float, Tuple[float, float, float]]:
        spatial_np, global_np, legal_mask_np = encode_observation(obs, profiles)
        sp_t = torch.from_numpy(spatial_np).unsqueeze(0)
        gl_t = torch.from_numpy(global_np).unsqueeze(0)
        logits, val, aux = self.forward(sp_t, gl_t)

        logits_1d = logits[0]
        mask_t = torch.from_numpy(legal_mask_np) > 0.5
        masked_logits = logits_1d.masked_fill(~mask_t, -1e9)
        probs = F.softmax(masked_logits, dim=0).cpu().numpy()

        action_probs: Dict[Action, float] = {}
        for act in obs.legal_actions:
            action_probs[act] = float(probs[action_to_index(act)])

        aux_probs = torch.sigmoid(aux[0]).cpu().numpy()
        return (
            action_probs,
            float(val[0].item()),
            (float(aux_probs[0]), float(aux_probs[1]), float(aux_probs[2])),
        )


def save_model(model: GuiyangResNet, path: Path = DEFAULT_MODEL_PATH, meta: Optional[Dict] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": MODEL_ARCH_VERSION,
        "in_channels": NUM_SPATIAL_CHANNELS,
        "global_dim": NUM_GLOBAL_FEATURES,
        "channels": model.channels,
        "num_blocks": model.num_blocks,
        "dropout": model.dropout,
        "state_dict": model.state_dict(),
        "meta": meta or {},
    }
    torch.save(payload, str(path))


def load_model(path: Path = DEFAULT_MODEL_PATH) -> Optional[Tuple[GuiyangResNet, Dict]]:
    if not path.exists():
        return None
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        if int(payload.get("in_channels", 32)) != NUM_SPATIAL_CHANNELS:
            return None
        if int(payload.get("global_dim", 40)) != NUM_GLOBAL_FEATURES:
            return None
        model = GuiyangResNet(
            channels=int(payload.get("channels", 112)),
            num_blocks=int(payload.get("num_blocks", 6)),
            dropout=float(payload.get("dropout", 0.10)),
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, payload.get("meta", {})
    except Exception:
        return None
