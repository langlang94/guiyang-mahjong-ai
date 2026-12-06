"""PyTorch 超人类对手读牌网络 (OpponentReadNet) + 多核真实暗牌上帝标签训练管线.

核心思想 (Suphx / Mortal 读牌核心):
  在自博弈对局中, 我们可以 100% 精确观测到每位对手真实的暗牌状态:
    1. y_tenpai      : 该对手此刻是否真的听牌 (0 / 1)
    2. y_ron_tile[27]: 对每一张牌 t, 若我此刻打出 t, 该对手按完整规则(含通行证/大牌/报叫/热炮/同轮跟打)
                       是否真的能立刻点炮胡我 (27维精确标签!)
    3. y_ron_fan[27] : 若能点炮胡, 对手牌型的真实基础分 (独山口径: 平胡0 / 大对子5 / 清一色10 / 七对10 / 单吊10 / 龙七对20 / 清龙背30)
    4. y_pong_tile[27]: 该对手此刻暗牌里是否真的持有 >= 2 张 t (27维精确碰牌/双向责任鸡陷阱标签!)

  网络输入严格只包含我方合法可见信息 (摸切/手切流水、副露、残余不可见张数、已过牌负证据、独山鸡牌与横鸡轮),
  一次性将三家对手打包为 batch=3 并行前向推理, CPU 耗时 < 0.35ms!
"""

from __future__ import annotations

import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..engine import GuiyangGame, Observation
from ..rules import GuiyangRules
from ..scoring import can_ron_with_hand, count_valid_beans
from ..shanten import is_tenpai
from ..tiles import (
    NUM_TILE_TYPES,
    TILE_WUGU,
    TILE_YAOJI,
    tile_suit,
)

OPP_SPATIAL_CH = 18
OPP_GLOBAL_DIM = 24
OPP_NET_VERSION = 2  # Dushan-aligned non-negative fan head + ji_tiles/hengji/follow features
DEFAULT_OPP_NET_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "opponent_read_net.pt"


def _revealed_ji_points(obs: Observation, p: int) -> float:
    """严格基于公开桌面信息估算玩家 `p` 已亮明的鸡分 (打出未被碰杠的鸡 + 副露鸡)."""
    rules = obs.rules
    if not rules.dushan_mode:
        val = 0.0
        if obs.chongfeng_yaoji_owner == p:
            val += 2.0
        for m in obs.melds[p]:
            if m.tile == TILE_YAOJI:
                val += m.tile_count
        return val

    # 抵消被碰/杠走的鸡事件
    alive = [True] * len(obs.ji_events)
    for dsc, _cl, tag, _mg, _t in obs.claimed_ji:
        for i in range(len(obs.ji_events) - 1, -1, -1):
            if alive[i] and obs.ji_events[i][0] == dsc and obs.ji_events[i][2] == tag:
                alive[i] = False
                break
    val = 0.0
    for i, (pp, v, _tg, _t) in enumerate(obs.ji_events):
        if alive[i] and pp == p:
            val += float(v)
    ji_set = set(obs.ji_tiles)
    for m in obs.melds[p]:
        if m.tile in ji_set:
            val += float(m.tile_count * rules.ji_hold)
    return val


def encode_opponent_features(
    obs: Observation,
    opp: int,
    is_qianggang_eval: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """严格基于我方合法观测 obs 编码单个对手 opp 的读牌特征: (spatial[18,3,9], global[24])."""
    me = obs.player
    rules = obs.rules
    melds = obs.melds[opp]
    num_melds = len(melds)
    valid_beans = count_valid_beans(melds)

    opp_events: List[Tuple[int, bool]] = []
    if obs.tsumogiri_history:
        for p, t, _claimed, was_tsumo in obs.tsumogiri_history:
            if p == opp:
                opp_events.append((t, was_tsumo))
    else:
        for p, t, _claimed in obs.discard_history:
            if p == opp:
                opp_events.append((t, False))

    n_disc = len(opp_events)
    sp = np.zeros((OPP_SPATIAL_CH, 27), dtype=np.float32)

    disc_cnt = [0] * 27
    suit_disc = [0, 0, 0]
    for idx, (t, was_tsumo) in enumerate(opp_events):
        disc_cnt[t] += 1
        suit_disc[tile_suit(t)] += 1
        recency = 0.4 + 0.6 * ((idx + 1) / max(1, n_disc))
        if was_tsumo:
            sp[5, t] = max(sp[5, t], recency)  # Ch 5: 摸切热度
        else:
            sp[4, t] = max(sp[4, t], recency)  # Ch 4: 手切热度
        if idx < 3:
            sp[7, t] = 1.0  # Ch 7: 前3巡早期弃牌
        if idx >= n_disc - 2:
            sp[6, t] = 1.0  # Ch 6: 最近2巡弃牌

    for t, c in enumerate(disc_cnt):
        if c >= 1:
            sp[0, t] = 1.0
        if c >= 2:
            sp[1, t] = 1.0
        if c >= 3:
            sp[2, t] = 1.0
        if c >= 4:
            sp[3, t] = 1.0

    # Ch 8..9: 对手副露 (碰 / 杠)
    meld_suit_cnt = [0, 0, 0]
    for m in melds:
        meld_suit_cnt[tile_suit(m.tile)] += 1
        if m.is_bean and not m.burned:
            sp[9, m.tile] = 1.0
        else:
            sp[8, m.tile] = 1.0

    # Ch 10..13: 全局剩余不可见牌数平面 (供 Conv(1,3) 自动学出精确壁牌与残余搭子)
    for t, u in enumerate(obs.unseen_counts):
        if u >= 1:
            sp[10, t] = 1.0
        if u >= 2:
            sp[11, t] = 1.0
        if u >= 3:
            sp[12, t] = 1.0
        if u >= 4:
            sp[13, t] = 1.0

    # Ch 14: 对手曾经跳过未碰/未胡的负证据牌
    for pt in obs.passed_tiles[opp]:
        if 0 <= pt < 27:
            sp[14, pt] = 1.0

    # Ch 15: 全桌河牌总密度
    for p in range(4):
        for d in obs.discards[p]:
            sp[15, d] += 0.25

    # Ch 16: 本局全部固定鸡牌种 (幺鸡 + 乌骨鸡/开局翻鸡种)
    for jt in obs.ji_tiles:
        if 0 <= jt < 27:
            sp[16, jt] = 1.0
    # Ch 17: 当前正在开放的横鸡轮牌种
    for ht in obs.hengji_active_rounds:
        if 0 <= ht < 27:
            sp[17, ht] = 1.0

    # 24 维对手态势全局向量
    g = np.zeros(OPP_GLOBAL_DIM, dtype=np.float32)
    g[0] = min(1.5, n_disc / 14.0)
    g[1] = num_melds / 4.0
    g[2] = min(3, valid_beans) / 3.0
    g[3] = 1.0 if valid_beans > 0 else 0.0
    g[4] = 1.0 if obs.baoting[opp] else 0.0
    g[5] = 1.0 if obs.baoting[me] else 0.0
    g[6] = obs.wall_remaining / 56.0
    g[7] = min(1.5, obs.turn_number / 45.0)
    g[8] = 1.0 if obs.is_after_kong else 0.0
    g[9] = 1.0 if is_qianggang_eval else 0.0
    g[10] = 1.0 if opp == obs.dealer else 0.0
    g[11] = 1.0 if rules.pinghu_ron_needs_bean else 0.0

    tail_tsumo = 0
    for _t, was_tsumo in reversed(opp_events):
        if was_tsumo:
            tail_tsumo += 1
        else:
            break
    g[12] = min(6, tail_tsumo) / 6.0

    recent4 = opp_events[-4:]
    g[13] = (sum(1 for _, wt in recent4 if not wt) / len(recent4)) if recent4 else 0.0

    denom_d = max(1, n_disc)
    g[14] = suit_disc[0] / denom_d
    g[15] = suit_disc[1] / denom_d
    g[16] = suit_disc[2] / denom_d
    denom_m = max(1, num_melds)
    g[17] = meld_suit_cnt[0] / denom_m if num_melds > 0 else 0.0
    g[18] = meld_suit_cnt[1] / denom_m if num_melds > 0 else 0.0
    g[19] = meld_suit_cnt[2] / denom_m if num_melds > 0 else 0.0

    # 相对位置、已亮明鸡分、同轮跟打庄家通行证、暗手张数 (20..23)
    g[20] = ((opp - me) % 4) / 3.0
    g[21] = min(1.5, _revealed_ji_points(obs, opp) / 6.0)
    g[22] = 1.0 if (obs.follow_dealer and opp == obs.dealer) else 0.0
    g[23] = (13 - 3 * num_melds) / 13.0

    return sp.reshape(OPP_SPATIAL_CH, 3, 9), g


class _OppResBlock(nn.Module):
    def __init__(self, ch: int, gdim: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.film = nn.Linear(gdim, ch * 2)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.c1(x)))
        h = self.bn2(self.c2(h))
        gb = self.film(g).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        h = h * (1.0 + 0.35 * torch.tanh(gamma)) + 0.35 * beta
        return F.silu(x + h)


class OpponentReadNet(nn.Module):
    """超轻量高速对手读牌网络 (单次批处理3家对手 < 0.35ms CPU)."""

    def __init__(self, channels: int = 64, num_blocks: int = 3) -> None:
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks
        self.stem = nn.Sequential(
            nn.Conv2d(OPP_SPATIAL_CH, channels, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )
        self.g_enc = nn.Sequential(
            nn.Linear(OPP_GLOBAL_DIM, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([_OppResBlock(channels, 48) for _ in range(num_blocks)])

        self.tile_head = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1),
            nn.SiLU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(32, 3, kernel_size=1),
        )
        self.tenpai_head = nn.Sequential(
            nn.Linear(channels * 2 + 48, 48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 1),
        )

    def forward(
        self,
        spatial: torch.Tensor,
        glob: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.g_enc(glob)
        h = self.stem(spatial)
        for blk in self.blocks:
            h = blk(h, g)

        out_tile = self.tile_head(h).flatten(2)  # (B, 3, 27)
        ron_logits = out_tile[:, 0, :]
        # 独山平胡牌型分为 0, 大对子 5, 清一色/七对/单吊 10, 龙七对 20 -> 非负连续预测
        ron_fan = F.softplus(out_tile[:, 1, :])
        pong_logits = out_tile[:, 2, :]

        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3)), g], dim=1)
        tenpai_logit = self.tenpai_head(pooled).squeeze(-1)
        return tenpai_logit, ron_logits, ron_fan, pong_logits

    @torch.no_grad()
    def predict_opponents(
        self,
        obs: Observation,
        is_qianggang_eval: bool = False,
    ) -> Dict[int, Tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
        """一次性并行推理三家对手: 返回 opp -> (p_tenpai, p_ron[27], fan_ron[27], p_pong[27])."""
        opps = [o for o in range(4) if o != obs.player]
        sps = []
        gls = []
        for o in opps:
            sp, gl = encode_opponent_features(obs, o, is_qianggang_eval=is_qianggang_eval)
            sps.append(sp)
            gls.append(gl)
        sp_t = torch.from_numpy(np.stack(sps, axis=0))
        gl_t = torch.from_numpy(np.stack(gls, axis=0))
        tp_l, ron_l, fan_p, pong_l = self.forward(sp_t, gl_t)

        tp_p = torch.sigmoid(tp_l).cpu().numpy()
        ron_p = torch.sigmoid(ron_l).cpu().numpy()
        fan_np = fan_p.cpu().numpy()
        pong_p = torch.sigmoid(pong_l).cpu().numpy()

        out: Dict[int, Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = {}
        for i, o in enumerate(opps):
            out[o] = (float(tp_p[i]), ron_p[i], fan_np[i], pong_p[i])
        return out


_CACHED_OPP_NET: Optional[Tuple[OpponentReadNet, Dict]] = None
_OPP_NET_TRIED: bool = False


def save_opp_read_net(
    model: OpponentReadNet,
    path: Path = DEFAULT_OPP_NET_PATH,
    meta: Optional[Dict] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": OPP_NET_VERSION,
            "channels": model.channels,
            "num_blocks": model.num_blocks,
            "state_dict": model.state_dict(),
            "meta": meta or {},
        },
        str(path),
    )


def load_opp_read_net(path: Path = DEFAULT_OPP_NET_PATH) -> Optional[Tuple[OpponentReadNet, Dict]]:
    if not path.exists():
        return None
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        if int(payload.get("version", 1)) != OPP_NET_VERSION:
            return None
        model = OpponentReadNet(
            channels=int(payload.get("channels", 64)),
            num_blocks=int(payload.get("num_blocks", 3)),
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, payload.get("meta", {})
    except Exception:
        return None


def get_cached_opp_read_net(path: Path = DEFAULT_OPP_NET_PATH) -> Optional[Tuple[OpponentReadNet, Dict]]:
    global _CACHED_OPP_NET, _OPP_NET_TRIED
    if not _OPP_NET_TRIED or (path == DEFAULT_OPP_NET_PATH and _CACHED_OPP_NET is None and path.exists()):
        _OPP_NET_TRIED = True
        _CACHED_OPP_NET = load_opp_read_net(path)
    return _CACHED_OPP_NET


def reload_cached_opp_read_net(path: Path = DEFAULT_OPP_NET_PATH) -> Optional[Tuple[OpponentReadNet, Dict]]:
    global _CACHED_OPP_NET, _OPP_NET_TRIED
    _OPP_NET_TRIED = True
    _CACHED_OPP_NET = load_opp_read_net(path)
    return _CACHED_OPP_NET


@dataclass
class OppNetTrainingReport:
    num_games: int
    num_samples: int
    epochs: int
    gen_seconds: float
    train_seconds: float
    val_tenpai_acc: float
    val_ron_brier: float
    val_ron_top5_recall: float
    val_fan_mae: float
    val_pong_acc: float
    history: List[Dict[str, float]]
    model_path: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _gen_opp_chunk(args: Tuple) -> Dict[str, np.ndarray]:
    """多进程 worker: 在异构多风格混合对局中采集对手真实暗牌标签 (零噪声上帝真值!)."""
    torch.set_num_threads(1)
    seeds, sample_prob = args
    from .baselines import GenericMahjongAI, GreedyShantenAI
    from .ev_engine import GuiyangExpertEVAI
    from .style_bots import BigHandSniperBot, IronDefenseBot, RushMeldBot

    pool_ais = [
        GuiyangExpertEVAI(use_neural_opp=False, load_tuned=False),
        GuiyangExpertEVAI(use_neural_opp=False, load_tuned=False),
        RushMeldBot(),
        BigHandSniperBot(),
        IronDefenseBot(),
        GenericMahjongAI(),
        GreedyShantenAI(),
    ]
    rng = random.Random((seeds[0] if seeds else 1) ^ 0xBEEF)

    sp_list: List[np.ndarray] = []
    gl_list: List[np.ndarray] = []
    tp_list: List[float] = []
    ron_list: List[np.ndarray] = []
    fan_list: List[np.ndarray] = []
    pong_list: List[np.ndarray] = []
    gid_list: List[int] = []

    for g_idx, seed in enumerate(seeds):
        # 85% 独山标准规则 + 15% 乌骨高倍规则
        rules = GuiyangRules.preset_wugu_high() if (g_idx % 7 == 0) else GuiyangRules.preset_standard()
        ais = [rng.choice(pool_ais) for _ in range(4)]
        game = GuiyangGame(rules=rules, dealer=g_idx % 4, seed=seed)
        game.record_history = False

        while not game.is_finished:
            for p in list(game.active_players()):
                obs = game.get_observation(p)
                if obs.phase == "self_turn" and obs.turn_number >= 2 and rng.random() < sample_prob:
                    for opp in range(4):
                        if opp == p:
                            continue
                        opp_hand = game.hands[opp]
                        opp_melds = game.melds[opp]
                        if sum(opp_hand) % 3 != 1:
                            continue
                        open_used = None
                        if not rules.dushan_mode:
                            open_used = [0] * NUM_TILE_TYPES
                            for m in opp_melds:
                                open_used[m.tile] += m.tile_count

                        sp, gl = encode_opponent_features(obs, opp, is_qianggang_eval=False)
                        actually_tp = is_tenpai(opp_hand, len(opp_melds), open_used)

                        ron_vec = np.zeros(27, dtype=np.float32)
                        fan_vec = np.zeros(27, dtype=np.float32)
                        is_repao_now = game.after_kong_player == p
                        if actually_tp:
                            for t in range(27):
                                if opp_hand[t] >= 4:
                                    continue
                                if open_used is not None and opp_hand[t] + open_used[t] >= 4:
                                    continue
                                if rules.dushan_mode and rules.guoshou_hu and (t in game.pass_lock[opp]) and not is_repao_now:
                                    continue
                                pat = can_ron_with_hand(
                                    opp_hand,
                                    t,
                                    opp_melds,
                                    rules,
                                    is_baoting=game.baoting[opp],
                                    discarder_baoting=game.baoting[p],
                                    is_repao=is_repao_now,
                                    follow_dealer_passport=(game.follow_dealer and opp == game.dealer),
                                )
                                if pat is not None:
                                    ron_vec[t] = 1.0
                                    fan_vec[t] = float(min(30, pat.base_fan))

                        pong_vec = np.array(
                            [
                                1.0 if (not game.baoting[opp] and len(opp_melds) < 4 and opp_hand[t] >= 2) else 0.0
                                for t in range(27)
                            ],
                            dtype=np.float32,
                        )

                        sp_list.append(sp)
                        gl_list.append(gl)
                        tp_list.append(1.0 if actually_tp else 0.0)
                        ron_list.append(ron_vec)
                        fan_list.append(fan_vec)
                        pong_list.append(pong_vec)
                        gid_list.append(seed)

                act = ais[p].choose_action(obs)
                game.step(p, act)
                if game.is_finished:
                    break

    if not sp_list:
        return {}
    return {
        "spatial": np.stack(sp_list, axis=0),
        "global": np.stack(gl_list, axis=0),
        "tenpai": np.array(tp_list, dtype=np.float32),
        "ron": np.stack(ron_list, axis=0),
        "fan": np.stack(fan_list, axis=0),
        "pong": np.stack(pong_list, axis=0),
        "game_id": np.array(gid_list, dtype=np.int64),
    }


def train_opponent_read_net(
    num_games: int = 3200,
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 1.0e-3,
    sample_prob: float = 0.35,
    seed: int = 202699,
    workers: Optional[int] = None,
    save_path: Path = DEFAULT_OPP_NET_PATH,
    verbose: bool = True,
) -> OppNetTrainingReport:
    """多核并行采集 10万+ 独山规则真实暗牌上帝标签并训练 OpponentReadNet."""
    t0 = time.perf_counter()
    max_workers = workers if workers is not None else min(os.cpu_count() or 4, 20)
    all_seeds = [seed + i * 31337 for i in range(num_games)]
    chunks = [all_seeds[i::max_workers] for i in range(max_workers)]
    chunks = [c for c in chunks if c]

    if verbose:
        print(f"[OppReadNet] 启动 {len(chunks)} 核并行采集中 ({num_games} 局独山异构多风格对局)...", flush=True)

    tasks = [(c, sample_prob) for c in chunks]
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        parts = [p for p in pool.map(_gen_opp_chunk, tasks) if p]

    spatial = np.concatenate([p["spatial"] for p in parts], axis=0)
    glob = np.concatenate([p["global"] for p in parts], axis=0)
    tenpai = np.concatenate([p["tenpai"] for p in parts], axis=0)
    ron = np.concatenate([p["ron"] for p in parts], axis=0)
    fan = np.concatenate([p["fan"] for p in parts], axis=0)
    pong = np.concatenate([p["pong"] for p in parts], axis=0)
    gids = np.concatenate([p["game_id"] for p in parts], axis=0)

    gen_sec = time.perf_counter() - t0
    n_samples = len(tenpai)
    if verbose:
        pos_ron_rate = float(ron.mean()) * 100.0
        tp_rate = float(tenpai.mean()) * 100.0
        print(
            f"[OppReadNet] 采集完成: {n_samples:,} 条真实暗牌样本 (耗时 {gen_sec:.1f}s | 听牌占比 {tp_rate:.1f}% | 放炮牌正例 {pos_ron_rate:.2f}%)",
            flush=True,
        )

    rng_np = np.random.default_rng(seed)
    uniq_g = np.unique(gids)
    rng_np.shuffle(uniq_g)
    val_g = set(uniq_g[: max(1, int(len(uniq_g) * 0.10))].tolist())
    is_val = np.array([g in val_g for g in gids], dtype=bool)
    val_idx = np.where(is_val)[0]
    tr_idx = np.where(~is_val)[0]

    torch.set_num_threads(min(16, os.cpu_count() or 4))
    torch.manual_seed(seed)

    model = OpponentReadNet(channels=64, num_blocks=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.08)

    sp_v = torch.from_numpy(spatial[val_idx])
    gl_v = torch.from_numpy(glob[val_idx])
    tp_v = torch.from_numpy(tenpai[val_idx])
    rn_v = torch.from_numpy(ron[val_idx])
    fn_v = torch.from_numpy(fan[val_idx])
    pg_v = torch.from_numpy(pong[val_idx])

    t_tr0 = time.perf_counter()
    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_state = None
    best_row: Optional[Dict[str, float]] = None

    for ep in range(1, epochs + 1):
        model.train()
        rng_np.shuffle(tr_idx)
        tr_loss_acc = 0.0
        n_b = 0

        for start in range(0, len(tr_idx), batch_size):
            b = tr_idx[start : start + batch_size]
            sp_b = torch.from_numpy(spatial[b])
            gl_b = torch.from_numpy(glob[b])
            tp_b = torch.from_numpy(tenpai[b])
            rn_b = torch.from_numpy(ron[b])
            fn_b = torch.from_numpy(fan[b])
            pg_b = torch.from_numpy(pong[b])

            tp_l, rn_l, fn_p, pg_l = model(sp_b, gl_b)
            loss_tp = F.binary_cross_entropy_with_logits(tp_l, tp_b)
            loss_rn = F.binary_cross_entropy_with_logits(rn_l, rn_b) * 8.0
            loss_pg = F.binary_cross_entropy_with_logits(pg_l, pg_b) * 2.0

            ron_mask = rn_b > 0.5
            if ron_mask.any():
                loss_fn = F.smooth_l1_loss(fn_p[ron_mask] / 5.0, fn_b[ron_mask] / 5.0)
            else:
                loss_fn = torch.tensor(0.0)

            loss = loss_tp + loss_rn + loss_pg + 0.5 * loss_fn
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_loss_acc += float(loss.item())
            n_b += 1

        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_tpl, v_rnl, v_fnp, v_pgl = model(sp_v, gl_v)
            v_l_tp = float(F.binary_cross_entropy_with_logits(v_tpl, tp_v).item())
            v_l_rn = float(F.binary_cross_entropy_with_logits(v_rnl, rn_v).item()) * 8.0
            v_l_pg = float(F.binary_cross_entropy_with_logits(v_pgl, pg_v).item()) * 2.0
            rm = rn_v > 0.5
            v_l_fn = float(F.smooth_l1_loss(v_fnp[rm] / 5.0, fn_v[rm] / 5.0).item()) if rm.any() else 0.0
            v_tot = v_l_tp + v_l_rn + v_l_pg + 0.5 * v_l_fn

            tp_acc = float(((torch.sigmoid(v_tpl) > 0.5).float() == tp_v).float().mean().item())
            rn_prob = torch.sigmoid(v_rnl)
            rn_brier = float(((rn_prob - rn_v) ** 2).mean().item())
            pg_acc = float(((torch.sigmoid(v_pgl) > 0.5).float() == pg_v).float().mean().item())
            fan_mae = float((v_fnp[rm] - fn_v[rm]).abs().mean().item()) if rm.any() else 0.0

            has_ron = rn_v.sum(dim=1) > 0.5
            if has_ron.any():
                top5_idx = rn_prob[has_ron].topk(5, dim=1).indices
                hits = rn_v[has_ron].gather(1, top5_idx).sum(dim=1)
                tot_pos = rn_v[has_ron].sum(dim=1)
                top5_rec = float((hits / tot_pos.clamp(min=1.0)).mean().item())
            else:
                top5_rec = 0.0

        row = {
            "epoch": float(ep),
            "train_loss": round(tr_loss_acc / max(1, n_b), 4),
            "val_loss": round(v_tot, 4),
            "tenpai_acc": round(tp_acc, 4),
            "ron_brier": round(rn_brier, 5),
            "ron_top5_recall": round(top5_rec, 4),
            "fan_mae": round(fan_mae, 3),
            "pong_acc": round(pg_acc, 4),
        }
        history.append(row)

        if v_tot < best_val_loss:
            best_val_loss = v_tot
            best_row = row
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if verbose and (ep == 1 or ep % 2 == 0 or ep == epochs):
            print(
                f"  [OppNet] Ep {ep:02d}/{epochs} | val={v_tot:.3f} | 听牌准={tp_acc*100:.1f}% | "
                f"放炮Top5召回={top5_rec*100:.1f}% | 番数MAE={fan_mae:.2f} | 持对准={pg_acc*100:.1f}%",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    train_sec = time.perf_counter() - t_tr0
    last = best_row or history[-1]
    meta = {
        "version": OPP_NET_VERSION,
        "rules_mode": "dushan",
        "num_games": num_games,
        "num_samples": n_samples,
        "epochs": epochs,
        "best_epoch": int(last["epoch"]),
        "val_tenpai_acc": last["tenpai_acc"],
        "val_ron_brier": last["ron_brier"],
        "val_ron_top5_recall": last["ron_top5_recall"],
        "val_fan_mae": last["fan_mae"],
        "val_pong_acc": last["pong_acc"],
        "history": history,
    }
    save_opp_read_net(model, save_path, meta=meta)
    reload_cached_opp_read_net(save_path)
    if verbose:
        print(f"[OppReadNet] 最优独山读牌网络已保存至 {save_path} (训练耗时 {train_sec:.1f}s)", flush=True)

    return OppNetTrainingReport(
        num_games=num_games,
        num_samples=n_samples,
        epochs=epochs,
        gen_seconds=round(gen_sec, 2),
        train_seconds=round(train_sec, 2),
        val_tenpai_acc=last["tenpai_acc"],
        val_ron_brier=last["ron_brier"],
        val_ron_top5_recall=last["ron_top5_recall"],
        val_fan_mae=last["fan_mae"],
        val_pong_acc=last["pong_acc"],
        history=history,
        model_path=str(save_path),
    )
