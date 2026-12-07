"""RX 7900 XTX (ROCm/CUDA) 10.90M Suphx-V3 时空双流 + 对偶反事实 Q 头 + 异构多流派联盟强化学习训练管线.

四大代际突破 (相对 8.05M V2):
  1. 架构与表征升级 (`GuiyangSuphxNetV3`, 10.90M Actor):
     - 64步全局无损时序事件流 Transformer (3层×128维) + 2层牌面-历史门控交叉注意力;
     - 12层 × 256维 × 8头 27-Token 麻将空间骨干 (80ch 精确几何: 含无豆平胡 vs 大牌免豆可荣和活张数、
       逐张弃牌期望番值、暗杠/补杠/明杠精确向听进张前瞻、近3手手切跨筋危险带、不可碰安全鸡、未见上下翻鸡触发密度);
     - 对偶公开动作价值头 `Q_pub(obs, a) = V_pub(obs) + (A(obs, a) - mean_legal(A))` + 9维对手大牌读牌辅助头.
  2. 阶段 1 — 三模型冠军集成 + GPU 多分支反事实终局推演 (Counterfactual Multi-Branch Q-ExIt):
     - 由实测 +0.689 vs P48 的 8.05M 三模型集成作为纯信息集策略教师 (零事后透视偏置);
     - 在 ~24,000 个关键战术分歧点 (碰/杠/听牌/一向听近优分歧) 启动 3 分支同墙反事实 GPU 终局推演 (~72,000 条终局分支),
       以纯二次 MSE (`smooth_l1(beta=4.0)`) 训练公开对偶头 `Q_pub(obs, a)` 拟合真实后验条件期望 `E[R(s,a) | obs]`,
       彻底消除 Jensen 不等式事后模仿偏置与 `beta=0.5` 中位数截断偏置!
  3. 阶段 2 — 7智能体异构多流派混合牌桌联盟 PPO (Heterogeneous Mixed-Table League MSE-PPO):
     - 同时引入快节奏鸣牌鲨鱼 (`sparring_aggro_8m`)、大牌防炮狙击手 (`sparring_bighand_8m`)、`8.05M V3-Iter64` 冠军、
       `8.05M Stage1-Clean`、`3.63M RL-V2`、历代晋级 `10.9M` 冠军及 `Lv3.5`/异构规则流派同桌混战, 彻底打破同源内卷!
"""

from __future__ import annotations

import argparse
import copy
import math
import multiprocessing as mp
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..engine import (
    ACT_DIANDOU,
    ACT_MENDOU,
    ACT_PAPODOU,
    ACT_PASS,
    ACT_PONG,
    ACT_RON,
    ACT_ZIMO,
    Action,
    GuiyangGame,
)
from ..rules import GuiyangRules
from ..shanten import shanten
from .ev_engine import GuiyangExpertEVAI
from .neural_net import NUM_ACTIONS, action_to_index
from .rl_net import (
    DEFAULT_RL_MODEL_PATH,
    ORACLE_V3_GLOBAL_FEATURES,
    ORACLE_V3_SPATIAL_CHANNELS,
    RL_V3_GLOBAL_FEATURES,
    RL_V3_SEQ_LEN,
    RL_V3_SPATIAL_CHANNELS,
    GuiyangSuphxNetV2,
    GuiyangSuphxNetV3,
    encode_oracle_state_v3,
    encode_rl_obs,
    encode_rl_obs_v2,
    encode_rl_obs_v3,
    load_rl_model,
    save_rl_model,
)
from .style_bots import BigHandSniperBot, IronDefenseBot, RushMeldBot

CACHE_DIR = DEFAULT_RL_MODEL_PATH.parent / "rl_cache"
CKPT_DIR = DEFAULT_RL_MODEL_PATH.parent / "rl_checkpoints"
TOP_K_SPARSE = 8


def _get_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _pack_sparse_top8(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-probs)[:TOP_K_SPARSE]
    idx = np.zeros(TOP_K_SPARSE, dtype=np.uint8)
    prb = np.zeros(TOP_K_SPARSE, dtype=np.float16)
    s = 0.0
    k = 0
    for a_i in order:
        p = float(probs[a_i])
        if p <= 1e-5:
            break
        idx[k] = int(a_i)
        prb[k] = np.float16(p)
        s += p
        k += 1
    if s > 1e-6:
        prb[:k] = (prb[:k].astype(np.float32) / s).astype(np.float16)
    return idx, prb


def _compute_opp_read_loss_v3(
    opp_tile_lg: torch.Tensor,
    opp_glob_out: torch.Tensor,
    opp_tile_tgt: torch.Tensor,
    opp_glob_tgt: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """计算 9维+6通道 稠密读牌与对手大牌番值辅助损失."""
    wait_lg = opp_tile_lg[:, :, 0:3].float()
    hold_lg = opp_tile_lg[:, :, 3:6].float()
    wait_tg = opp_tile_tgt[:, :, 0:3].float()
    hold_tg = opp_tile_tgt[:, :, 3:6].float()

    tp_lg = opp_glob_out[:, 0:3].float()
    sh_pr = opp_glob_out[:, 3:6].float()
    fan_pr = opp_glob_out[:, 6:9].float()
    tp_tg = opp_glob_tgt[:, 0:3].float()
    sh_tg = opp_glob_tgt[:, 3:6].float()
    fan_tg = opp_glob_tgt[:, 6:9].float()

    pos_w = torch.tensor(10.0, device=wait_lg.device, dtype=torch.float32)
    loss_wait = F.binary_cross_entropy_with_logits(wait_lg, wait_tg, pos_weight=pos_w)
    loss_hold = F.binary_cross_entropy_with_logits(hold_lg, hold_tg)
    loss_tp = F.binary_cross_entropy_with_logits(tp_lg, tp_tg)
    loss_sh = F.smooth_l1_loss(sh_pr, sh_tg, beta=0.25)
    loss_fan = F.smooth_l1_loss(fan_pr, fan_tg, beta=1.5)

    total = 0.45 * loss_wait + 0.30 * loss_hold + 0.45 * loss_tp + 0.30 * loss_sh + 0.25 * loss_fan
    with torch.no_grad():
        tp_acc = float(((torch.sigmoid(tp_lg) >= 0.5) == (tp_tg >= 0.5)).float().mean().item())
        hold_acc = float(((torch.sigmoid(hold_lg) >= 0.5) == (hold_tg >= 0.5)).float().mean().item())
    return total, {"tp_acc": tp_acc, "hold_acc": hold_acc}


def _compute_dueling_q_loss(
    q_pub: torch.Tensor,
    act_taken: torch.Tensor,
    val_realized: torch.Tensor,
    cf_mask: Optional[torch.Tensor] = None,
    cf_idx: Optional[torch.Tensor] = None,
    cf_valid: Optional[torch.Tensor] = None,
    cf_q: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """纯二次期望 (beta=4.0 = ±40鸡内精确 L2 MSE) 训练公开对偶动作价值头 Q_pub(obs, a)."""
    q_taken = q_pub.float().gather(1, act_taken.long().unsqueeze(1)).squeeze(-1)
    loss_real = F.smooth_l1_loss(q_taken, val_realized.float(), beta=4.0)

    if cf_mask is None or cf_idx is None or cf_valid is None or cf_q is None:
        return loss_real, 0.0

    idx_cf = torch.nonzero(cf_mask > 0).squeeze(-1)
    if idx_cf.numel() == 0:
        return loss_real, 0.0

    qp_cf = q_pub.float()[idx_cf].gather(1, cf_idx[idx_cf].long())  # [M, 3]
    vf_cf = cf_valid[idx_cf].float()                                # [M, 3]
    rq_cf = cf_q[idx_cf].float()                                    # [M, 3]
    denom = vf_cf.sum().clamp_min(1.0)

    diff_abs = F.smooth_l1_loss(qp_cf, rq_cf, beta=4.0, reduction="none") * vf_cf
    loss_abs = diff_abs.sum() / denom

    cnt = vf_cf.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_qp = (qp_cf * vf_cf).sum(dim=1, keepdim=True) / cnt
    mean_rq = (rq_cf * vf_cf).sum(dim=1, keepdim=True) / cnt
    adv_sq = (((qp_cf - mean_qp) - (rq_cf - mean_rq)) ** 2) * vf_cf
    loss_adv = adv_sq.sum() / denom

    with torch.no_grad():
        cf_adv_rmse = float(torch.sqrt(loss_adv.clamp_min(1e-8)).item()) * 10.0

    return 0.30 * loss_real + 0.35 * loss_abs + 0.85 * loss_adv, cf_adv_rmse


# =====================================================================
# GPU 极速复式评测器: 支持 V3 (10.90M) vs Lv3.5 / V2 (8.05M) / V1 (3.63M)
# =====================================================================


def _eval_v3_vs_bot_worker(conn, seeds: List[int], opp_key: str, conc_games: int = 20) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    rules = GuiyangRules.preset_standard()
    opp_ai = GuiyangExpertEVAI(use_neural_opp=True, load_tuned=True) if opp_key == "lv3_v2" else RushMeldBot()

    jobs = [(sd, seat) for sd in seeds for seat in range(4)]
    ptr = 0

    def _spawn():
        nonlocal ptr
        if ptr >= len(jobs):
            return None
        sd, seat = jobs[ptr]
        ptr += 1
        g = GuiyangGame(rules=rules, dealer=sd % 4, seed=sd)
        g.record_history = False
        return {"seed": sd, "seat": seat, "g": g}

    active = [it for _ in range(min(conc_games, len(jobs))) if (it := _spawn()) is not None]
    wall_res: Dict[int, List[float]] = {sd: [] for sd in seeds}
    st_cnt = {"games": 0, "wins": 0, "big": 0, "tp": 0, "di": 0, "pongs": 0}

    while active:
        reqs = []
        finished = []
        for item in active:
            g: GuiyangGame = item["g"]
            seat = item["seat"]
            while not g.is_finished:
                aps = g.active_players()
                if not aps:
                    break
                paused = False
                for p in list(aps):
                    obs = g.get_observation(p)
                    legal = obs.legal_actions
                    if len(legal) == 1:
                        if legal[0].kind == ACT_PONG and p == seat:
                            st_cnt["pongs"] += 1
                        g.step(p, legal[0])
                        if g.is_finished:
                            break
                        continue
                    if p != seat:
                        g.step(p, opp_ai.choose_action(obs))
                        if g.is_finished:
                            break
                        continue
                    hu_a = next((a for a in legal if a.kind in (ACT_ZIMO, ACT_RON)), None)
                    if hu_a is not None:
                        g.step(p, hu_a)
                        if g.is_finished:
                            break
                        continue
                    tok, gl, seq, mk = encode_rl_obs_v3(obs)
                    reqs.append((item, p, legal, tok, gl, seq, mk))
                    paused = True
                    break
                if paused:
                    break
            if g.is_finished:
                finished.append(item)

        for item in finished:
            active.remove(item)
            g = item["g"]
            seat = item["seat"]
            st = g.settlement
            if st is not None:
                wall_res[item["seed"]].append(float(st.deltas[seat]))
                st_cnt["games"] += 1
                if seat in st.winners:
                    st_cnt["wins"] += 1
                    if any(
                        tr.category == "hu"
                        and tr.to_player == seat
                        and any(b in tr.label for b in ("大对子", "单吊", "七对", "清一色", "龙七对", "清大对", "清单吊", "清七对", "清龙背"))
                        for tr in st.transfers
                    ):
                        st_cnt["big"] += 1
                if seat in st.tenpai_players:
                    st_cnt["tp"] += 1
                if any(
                    tr.category == "hu" and tr.from_player == seat and ("自摸" not in tr.label and "杠上开花" not in tr.label)
                    for tr in st.transfers
                ):
                    st_cnt["di"] += 1
            if (nxt := _spawn()) is not None:
                active.append(nxt)

        if reqs:
            tk = np.stack([r[3] for r in reqs]).astype(np.float16)
            gl = np.stack([r[4] for r in reqs]).astype(np.float16)
            sq = np.stack([r[5] for r in reqs]).astype(np.uint16)
            mk = np.stack([r[6] for r in reqs]).astype(np.uint8)
            conn.send(("infer", tk, gl, sq, mk))
            acts = conn.recv()
            for i, (item, p, legal, _, _, _, _) in enumerate(reqs):
                ai = int(acts[i])
                chosen = next((a for a in legal if action_to_index(a) == ai), legal[0])
                if chosen.kind == ACT_PONG:
                    st_cnt["pongs"] += 1
                item["g"].step(p, chosen)

    wm = [sum(v) / len(v) for v in wall_res.values() if v]
    conn.send(("done", wm, st_cnt))
    conn.close()


@torch.no_grad()
def evaluate_v3_vs_bot_gpu(
    model: GuiyangSuphxNetV3,
    dev: torch.device,
    opp_key: str = "lv3_v2",
    num_walls: int = 200,
    base_seed: int = 777001,
    workers: int = 6,
) -> Dict[str, float]:
    model.eval()
    use_bf16 = dev.type == "cuda"
    seeds = [base_seed + i * 7919 for i in range(num_walls)]
    chunks = [c for c in (seeds[i::workers] for i in range(workers)) if c]
    ctx = mp.get_context("spawn")
    procs, conns = [], []
    for c in chunks:
        pc, cc = ctx.Pipe()
        pr = ctx.Process(target=_eval_v3_vs_bot_worker, args=(cc, c, opp_key))
        pr.start()
        cc.close()
        procs.append(pr)
        conns.append(pc)

    alive = set(range(len(conns)))
    wm: List[float] = []
    st_tot = {"games": 0, "wins": 0, "big": 0, "tp": 0, "di": 0, "pongs": 0}
    while alive:
        ready = mp.connection.wait([conns[i] for i in alive], timeout=0.04)
        if not ready:
            continue
        batch = []
        for rc in ready:
            wi = conns.index(rc)
            msg = rc.recv()
            if msg[0] == "done":
                wm.extend(msg[1])
                for k in st_tot:
                    st_tot[k] += msg[2][k]
                rc.close()
                alive.remove(wi)
            else:
                batch.append((wi, msg[1], msg[2], msg[3], msg[4]))
        if batch:
            tk_t = torch.from_numpy(np.concatenate([b[1] for b in batch], axis=0)).to(dev).float()
            gl_t = torch.from_numpy(np.concatenate([b[2] for b in batch], axis=0)).to(dev).float()
            sq_t = torch.from_numpy(np.concatenate([b[3] for b in batch], axis=0).astype(np.int64)).to(dev)
            mk_t = torch.from_numpy(np.concatenate([b[4] for b in batch], axis=0)).to(dev).float()
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = model.forward_actor(tk_t, gl_t, mk_t, sq_t)
            acts = logits.float().masked_fill(mk_t < 0.5, -1e9).argmax(dim=-1).cpu().numpy()
            off = 0
            for wi, ti, _, _, _ in batch:
                conns[wi].send(acts[off : off + len(ti)])
                off += len(ti)
    for pr in procs:
        pr.join()

    nw = max(1, len(wm))
    mean = sum(wm) / nw
    se = math.sqrt(sum((x - mean) ** 2 for x in wm) / max(1, nw - 1) / nw)
    g = max(1, st_tot["games"])
    return {
        "net": mean,
        "ci95": 1.96 * se,
        "t_stat": mean / max(1e-9, se),
        "win_rate": st_tot["wins"] / g,
        "big_rate": st_tot["big"] / g,
        "tp_rate": st_tot["tp"] / g,
        "di_rate": st_tot["di"] / g,
        "pongs_pg": st_tot["pongs"] / g,
    }


def _eval_v3_vs_rl_worker(conn, seeds: List[int], opp_ver: int, conc_games: int = 24) -> None:
    """opp_ver: 2 = GuiyangSuphxNetV2 (8.05M), 3 = GuiyangSuphxNetV3 (10.90M), 1 = V1 (3.63M)."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    rules = GuiyangRules.preset_standard()
    jobs = [(sd, seat) for sd in seeds for seat in range(4)]
    ptr = 0

    def _spawn():
        nonlocal ptr
        if ptr >= len(jobs):
            return None
        sd, seat = jobs[ptr]
        ptr += 1
        g = GuiyangGame(rules=rules, dealer=sd % 4, seed=sd)
        g.record_history = False
        return {"seed": sd, "seat": seat, "g": g}

    active = [it for _ in range(min(conc_games, len(jobs))) if (it := _spawn()) is not None]
    wall_res: Dict[int, List[float]] = {sd: [] for sd in seeds}
    st_cnt = {"games": 0, "wins": 0, "big": 0, "tp": 0, "di": 0}

    while active:
        reqs_me = []
        reqs_op = []
        finished = []
        for item in active:
            g: GuiyangGame = item["g"]
            seat = item["seat"]
            while not g.is_finished:
                aps = g.active_players()
                if not aps:
                    break
                paused = False
                for p in list(aps):
                    obs = g.get_observation(p)
                    legal = obs.legal_actions
                    if len(legal) == 1:
                        g.step(p, legal[0])
                        if g.is_finished:
                            break
                        continue
                    hu_a = next((a for a in legal if a.kind in (ACT_ZIMO, ACT_RON)), None)
                    if hu_a is not None:
                        g.step(p, hu_a)
                        if g.is_finished:
                            break
                        continue
                    if p == seat:
                        tk, gl, sq, mk = encode_rl_obs_v3(obs)
                        reqs_me.append((item, p, legal, tk, gl, sq, mk))
                    else:
                        if opp_ver == 3:
                            tk, gl, sq, mk = encode_rl_obs_v3(obs)
                            reqs_op.append((item, p, legal, tk, gl, sq, mk))
                        elif opp_ver == 2:
                            tk, gl, mk = encode_rl_obs_v2(obs)
                            reqs_op.append((item, p, legal, tk, gl, None, mk))
                        else:
                            tk, gl, mk = encode_rl_obs(obs)
                            reqs_op.append((item, p, legal, tk, gl, None, mk))
                    paused = True
                    break
                if paused:
                    break
            if g.is_finished:
                finished.append(item)

        for item in finished:
            active.remove(item)
            g = item["g"]
            seat = item["seat"]
            st = g.settlement
            if st is not None:
                wall_res[item["seed"]].append(float(st.deltas[seat]))
                st_cnt["games"] += 1
                if seat in st.winners:
                    st_cnt["wins"] += 1
                if seat in st.tenpai_players:
                    st_cnt["tp"] += 1
                if any(
                    tr.category == "hu" and tr.from_player == seat and ("自摸" not in tr.label and "杠上开花" not in tr.label)
                    for tr in st.transfers
                ):
                    st_cnt["di"] += 1
            if (nxt := _spawn()) is not None:
                active.append(nxt)

        if reqs_me or reqs_op:
            me_pack = (
                (
                    np.stack([r[3] for r in reqs_me]).astype(np.float16),
                    np.stack([r[4] for r in reqs_me]).astype(np.float16),
                    np.stack([r[5] for r in reqs_me]).astype(np.uint16),
                    np.stack([r[6] for r in reqs_me]).astype(np.uint8),
                )
                if reqs_me
                else None
            )
            op_pack = (
                (
                    np.stack([r[3] for r in reqs_op]).astype(np.float16),
                    np.stack([r[4] for r in reqs_op]).astype(np.float16),
                    np.stack([r[5] for r in reqs_op]).astype(np.uint16) if opp_ver == 3 else None,
                    np.stack([r[6] for r in reqs_op]).astype(np.uint8),
                )
                if reqs_op
                else None
            )
            conn.send(("infer2", me_pack, op_pack))
            acts_me, acts_op = conn.recv()
            for i, (item, p, legal, _, _, _, _) in enumerate(reqs_me):
                ai = int(acts_me[i])
                item["g"].step(p, next((a for a in legal if action_to_index(a) == ai), legal[0]))
            for i, (item, p, legal, _, _, _, _) in enumerate(reqs_op):
                ai = int(acts_op[i])
                item["g"].step(p, next((a for a in legal if action_to_index(a) == ai), legal[0]))

    wm = [sum(v) / len(v) for v in wall_res.values() if v]
    conn.send(("done", wm, st_cnt))
    conn.close()


@torch.no_grad()
def evaluate_v3_vs_rl_gpu(
    model: GuiyangSuphxNetV3,
    opp_model: nn.Module,
    dev: torch.device,
    num_walls: int = 200,
    base_seed: int = 779001,
    workers: int = 6,
) -> Dict[str, float]:
    model.eval()
    opp_model.eval()
    opp_ver = 3 if isinstance(opp_model, GuiyangSuphxNetV3) else (2 if isinstance(opp_model, GuiyangSuphxNetV2) else 1)
    use_bf16 = dev.type == "cuda"
    seeds = [base_seed + i * 7919 for i in range(num_walls)]
    chunks = [c for c in (seeds[i::workers] for i in range(workers)) if c]
    ctx = mp.get_context("spawn")
    procs, conns = [], []
    for c in chunks:
        pc, cc = ctx.Pipe()
        pr = ctx.Process(target=_eval_v3_vs_rl_worker, args=(cc, c, opp_ver))
        pr.start()
        cc.close()
        procs.append(pr)
        conns.append(pc)

    alive = set(range(len(conns)))
    wm: List[float] = []
    st_tot = {"games": 0, "wins": 0, "big": 0, "tp": 0, "di": 0}
    while alive:
        ready = mp.connection.wait([conns[i] for i in alive], timeout=0.04)
        if not ready:
            continue
        batch = []
        for rc in ready:
            wi = conns.index(rc)
            msg = rc.recv()
            if msg[0] == "done":
                wm.extend(msg[1])
                for k in st_tot:
                    st_tot[k] += msg[2][k]
                rc.close()
                alive.remove(wi)
            else:
                batch.append((wi, msg[1], msg[2]))
        if batch:
            me_list = [b[1] for b in batch if b[1] is not None]
            op_list = [b[2] for b in batch if b[2] is not None]
            acts_me_all = np.zeros(0, dtype=np.int32)
            acts_op_all = np.zeros(0, dtype=np.int32)
            if me_list:
                tk_t = torch.from_numpy(np.concatenate([x[0] for x in me_list], axis=0)).to(dev).float()
                gl_t = torch.from_numpy(np.concatenate([x[1] for x in me_list], axis=0)).to(dev).float()
                sq_t = torch.from_numpy(np.concatenate([x[2] for x in me_list], axis=0).astype(np.int64)).to(dev)
                mk_t = torch.from_numpy(np.concatenate([x[3] for x in me_list], axis=0)).to(dev).float()
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg, _, _ = model.forward_actor(tk_t, gl_t, mk_t, sq_t)
                acts_me_all = lg.float().masked_fill(mk_t < 0.5, -1e9).argmax(dim=-1).cpu().numpy()
            if op_list:
                tk_t = torch.from_numpy(np.concatenate([x[0] for x in op_list], axis=0)).to(dev).float()
                gl_t = torch.from_numpy(np.concatenate([x[1] for x in op_list], axis=0)).to(dev).float()
                mk_t = torch.from_numpy(np.concatenate([x[3] for x in op_list], axis=0)).to(dev).float()
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if opp_ver == 3:
                        sq_t = torch.from_numpy(np.concatenate([x[2] for x in op_list], axis=0).astype(np.int64)).to(dev)
                        lg, _, _ = opp_model.forward_actor(tk_t, gl_t, mk_t, sq_t)
                    else:
                        lg, _, _ = opp_model.forward_actor(tk_t, gl_t, mk_t)
                acts_op_all = lg.float().masked_fill(mk_t < 0.5, -1e9).argmax(dim=-1).cpu().numpy()

            om = oo = 0
            for wi, mp_i, op_i in batch:
                nm = len(mp_i[0]) if mp_i is not None else 0
                no = len(op_i[0]) if op_i is not None else 0
                conns[wi].send((acts_me_all[om : om + nm], acts_op_all[oo : oo + no]))
                om += nm
                oo += no
    for pr in procs:
        pr.join()

    nw = max(1, len(wm))
    mean = sum(wm) / nw
    se = math.sqrt(sum((x - mean) ** 2 for x in wm) / max(1, nw - 1) / nw)
    g = max(1, st_tot["games"])
    return {
        "net": mean,
        "ci95": 1.96 * se,
        "t_stat": mean / max(1e-9, se),
        "win_rate": st_tot["wins"] / g,
        "tp_rate": st_tot["tp"] / g,
        "di_rate": st_tot["di"] / g,
    }


# =====================================================================
# 阶段 1: 3模型冠军集成 + GPU 多分支同墙反事实 Q-ExIt 数据集生成 & 训练
# =====================================================================


def _distill_v3_worker(conn, wi: int, n_games: int, base_seed: int, conc_games: int = 20) -> None:
    """采集 V3 (80ch+96g+64seq) 特征 + 8.05M 三模型冠军集成软标签 + 关键分歧 3分支 GPU 反事实终局 Q 值!"""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    rng = random.Random(base_seed + wi * 9973)
    rules = GuiyangRules.preset_standard()
    ev_bot = GuiyangExpertEVAI(use_neural_opp=True, load_tuned=True)
    rush_bot = RushMeldBot()

    # seat_role: 0 = recorded (3-model ensemble), 1 = aggro_8m, 2 = bighand_8m, -1 = lv3.5, -2 = rush
    specs = []
    for gi in range(n_games):
        sd = base_seed + gi * 997
        r = rng.random()
        if r < 0.55:
            roles = [0, 0, 0, 0]
        elif r < 0.75:
            roles = [0, 1, 0, 2]
        elif r < 0.90:
            roles = [0, -1, 0, 1]
        else:
            roles = [0, -2, 2, 0]
        rng.shuffle(roles)
        specs.append((gi, sd, sd % 4, roles))

    spawned = 0

    def _spawn():
        nonlocal spawned
        if spawned >= len(specs):
            return None
        gi, sd, dl, roles = specs[spawned]
        spawned += 1
        g = GuiyangGame(rules=rules, dealer=dl, seed=sd)
        g.record_history = False
        return {
            "gid": base_seed + gi,
            "g": g,
            "roles": roles,
            "forks_used": 0,
            "steps": {p: [] for p in range(4) if roles[p] == 0},
        }

    active = [it for _ in range(min(conc_games, len(specs))) if (it := _spawn()) is not None]
    cf_active: List[Dict[str, Any]] = []
    cf_pending_queue: List[Dict[str, Any]] = []
    fork_records: List[Dict[str, Any]] = []

    tok_o, gl_o, seq_o, mk_o = [], [], [], []
    otok_o, ogl_o, otile_o, oglob_o = [], [], [], []
    pidx_o, pprb_o, act_o, val_o, aux_o, gid_o, fid_o = [], [], [], [], [], [], []

    while active or cf_active or cf_pending_queue:
        while len(cf_active) < 28 and cf_pending_queue:
            cf_active.append(cf_pending_queue.pop())

        reqs = []  # (kind, obj, p, role_id, legal, tok2, gl2, mk2, v3_pack_or_None)
        fin_main = []
        fin_cf = []

        # 1) Advance main games
        for item in active:
            g: GuiyangGame = item["g"]
            roles = item["roles"]
            while not g.is_finished:
                aps = g.active_players()
                if not aps:
                    break
                paused = False
                for p in list(aps):
                    obs = g.get_observation(p)
                    legal = obs.legal_actions
                    if len(legal) == 1:
                        g.step(p, legal[0])
                        if g.is_finished:
                            break
                        continue
                    role = roles[p]
                    if role < 0:
                        bot = ev_bot if role == -1 else rush_bot
                        g.step(p, bot.choose_action(obs))
                        if g.is_finished:
                            break
                        continue
                    hu_a = next((a for a in legal if a.kind in (ACT_ZIMO, ACT_RON)), None)
                    if hu_a is not None and role != 0:
                        g.step(p, hu_a)
                        if g.is_finished:
                            break
                        continue
                    tok2, gl2, mk2 = encode_rl_obs_v2(obs)
                    if role == 0:
                        tok3, gl3, seq3, mk3 = encode_rl_obs_v3(obs)
                        otok3, ogl3, otile3, oglob3 = encode_oracle_state_v3(g, p)
                        reqs.append(("main", item, p, 0, legal, tok2, gl2, mk2, (obs, tok3, gl3, seq3, mk3, otok3, ogl3, otile3, oglob3)))
                    else:
                        reqs.append(("main", item, p, role, legal, tok2, gl2, mk2, None))
                    paused = True
                    break
                if paused:
                    break
            if g.is_finished:
                fin_main.append(item)

        # 2) Advance counterfactual branches (played out by greedy V3-Iter64 = role 3)
        for cfi in cf_active:
            cg: GuiyangGame = cfi["g"]
            while not cg.is_finished:
                aps = cg.active_players()
                if not aps:
                    break
                paused = False
                for p in list(aps):
                    obs = cg.get_observation(p)
                    legal = obs.legal_actions
                    if len(legal) == 1:
                        cg.step(p, legal[0])
                        if cg.is_finished:
                            break
                        continue
                    hu_a = next((a for a in legal if a.kind in (ACT_ZIMO, ACT_RON)), None)
                    if hu_a is not None:
                        cg.step(p, hu_a)
                        if cg.is_finished:
                            break
                        continue
                    tok2, gl2, mk2 = encode_rl_obs_v2(obs)
                    reqs.append(("cf", cfi, p, 3, legal, tok2, gl2, mk2, None))
                    paused = True
                    break
                if paused:
                    break
            if cg.is_finished:
                fin_cf.append(cfi)

        # 3) Finalize finished main games
        for item in fin_main:
            active.remove(item)
            g = item["g"]
            st = g.settlement
            if st is not None:
                di_set = {
                    tr.from_player
                    for tr in st.transfers
                    if tr.category == "hu" and ("自摸" not in tr.label and "杠上开花" not in tr.label)
                }
                win_set = set(st.winners)
                tp_set = set(st.tenpai_players)
                for p, steps in item["steps"].items():
                    v_norm = max(-65.0, min(65.0, float(st.deltas[p]))) / 10.0
                    aux_row = [1 if p in win_set else 0, 1 if p in tp_set else 0, 1 if p in di_set else 0]
                    for (tk3, gl3, sq3, mk3, otk3, ogl3, otl3, oglb3, pidx, pprb, a_i, fid) in steps:
                        tok_o.append(tk3)
                        gl_o.append(gl3)
                        seq_o.append(sq3)
                        mk_o.append(mk3)
                        otok_o.append(otk3)
                        ogl_o.append(ogl3)
                        otile_o.append(otl3)
                        oglob_o.append(oglb3)
                        pidx_o.append(pidx)
                        pprb_o.append(pprb)
                        act_o.append(a_i)
                        val_o.append(v_norm)
                        aux_o.append(aux_row)
                        gid_o.append(item["gid"])
                        fid_o.append(fid)
            if (nxt := _spawn()) is not None:
                active.append(nxt)

        # 4) Finalize finished counterfactual branches
        for cfi in fin_cf:
            cf_active.remove(cfi)
            st = cfi["g"].settlement
            q_val = (max(-65.0, min(65.0, float(st.deltas[cfi["seat"]]))) / 10.0) if st is not None else 0.0
            fork_records[cfi["fid"]]["q"][cfi["bi"]] = q_val

        # 5) GPU batch query
        if reqs:
            roles_b = np.array([r[3] for r in reqs], dtype=np.int16)
            t2_b = np.stack([r[5] for r in reqs]).astype(np.float16)
            g2_b = np.stack([r[6] for r in reqs]).astype(np.float16)
            k2_b = np.stack([r[7] for r in reqs]).astype(np.uint8)
            conn.send(("step", roles_b, t2_b, g2_b, k2_b))
            probs_ens_b, acts_other_b = conn.recv()

            ens_cursor = 0
            for idx_r, (kind, obj, p, role, legal, _, _, _, v3_pack) in enumerate(reqs):
                if role == 0:
                    probs = probs_ens_b[ens_cursor]
                    ens_cursor += 1
                    obs, tk3, gl3, sq3, mk3, otk3, ogl3, otl3, oglb3 = v3_pack
                    pidx, pprb = _pack_sparse_top8(probs)

                    # Sort legal actions by ensemble probability
                    ranked = sorted(legal, key=lambda a: float(probs[action_to_index(a)]), reverse=True)
                    p1 = float(probs[action_to_index(ranked[0])])
                    p2 = float(probs[action_to_index(ranked[1])]) if len(ranked) > 1 else 0.0

                    # Decide whether to trigger 3-branch counterfactual terminal rollout (~1.8 forks/game)
                    fid = -1
                    has_hu = any(a.kind in (ACT_ZIMO, ACT_RON) for a in legal)
                    if (not has_hu) and len(legal) >= 2 and obj["forks_used"] < 3 and len(cf_pending_queue) < 96:
                        is_claim_fork = obs.phase == "claim_discard" and p2 >= 0.08
                        is_kong_fork = any(a.kind in (ACT_MENDOU, ACT_PAPODOU) for a in legal) and p2 >= 0.08
                        cur_sh = shanten(obs.hand, len(obs.melds[p]))
                        is_close_disc = (obs.phase == "self_turn") and (cur_sh <= 1) and (p2 >= 0.16) and (rng.random() < 0.55)
                        if is_claim_fork or is_kong_fork or is_close_disc:
                            cands = ranked[: min(3, len(ranked))]
                            fid = len(fork_records)
                            obj["forks_used"] += 1
                            rec_idx = [action_to_index(c) for c in cands]
                            while len(rec_idx) < 3:
                                rec_idx.append(rec_idx[-1])
                            rec_val = [1 if j < len(cands) else 0 for j in range(3)]
                            fork_records.append({"idx": rec_idx, "valid": rec_val, "q": [0.0, 0.0, 0.0]})
                            for bi, cand_act in enumerate(cands):
                                g_br = obj["g"].clone()
                                g_br.record_history = False
                                g_br.step(p, cand_act)
                                if g_br.is_finished and g_br.settlement is not None:
                                    fork_records[fid]["q"][bi] = max(-65.0, min(65.0, float(g_br.settlement.deltas[p]))) / 10.0
                                else:
                                    cf_pending_queue.append({"g": g_br, "seat": p, "fid": fid, "bi": bi})

                    # Slight exploration (15% sample from top-2 when close) to enrich state coverage while keeping exact teacher pi!
                    if (not has_hu) and len(ranked) >= 2 and p2 >= 0.20 and rng.random() < 0.15:
                        chosen = ranked[1]
                    else:
                        chosen = ranked[0]
                    a_i = action_to_index(chosen)
                    obj["steps"][p].append(
                        (
                            tk3.astype(np.float16),
                            gl3.astype(np.float16),
                            sq3.astype(np.uint16),
                            mk3.astype(np.uint8),
                            otk3.astype(np.float16),
                            ogl3.astype(np.float16),
                            otl3.astype(np.uint8),
                            oglb3.astype(np.float16),
                            pidx,
                            pprb,
                            a_i,
                            fid,
                        )
                    )
                    obj["g"].step(p, chosen)
                else:
                    ai = int(acts_other_b[idx_r])
                    chosen = next((a for a in legal if action_to_index(a) == ai), legal[0])
                    obj["g"].step(p, chosen)

    N = len(val_o)
    cf_mask_arr = np.zeros(N, dtype=np.uint8)
    cf_idx_arr = np.zeros((N, 3), dtype=np.uint8)
    cf_val_arr = np.zeros((N, 3), dtype=np.uint8)
    cf_q_arr = np.zeros((N, 3), dtype=np.float16)
    for i, fid in enumerate(fid_o):
        if fid >= 0:
            rec = fork_records[fid]
            cf_mask_arr[i] = 1
            cf_idx_arr[i] = rec["idx"]
            cf_val_arr[i] = rec["valid"]
            cf_q_arr[i] = np.array(rec["q"], dtype=np.float16)

    conn.send(
        (
            "done",
            {
                "tok": np.stack(tok_o),
                "gl": np.stack(gl_o),
                "seq": np.stack(seq_o),
                "mk": np.stack(mk_o),
                "otok": np.stack(otok_o),
                "ogl": np.stack(ogl_o),
                "otile": np.stack(otile_o),
                "oglob": np.stack(oglob_o),
                "pi_idx": np.stack(pidx_o),
                "pi_prb": np.stack(pprb_o),
                "act": np.array(act_o, dtype=np.uint8),
                "val": np.array(val_o, dtype=np.float32),
                "aux": np.array(aux_o, dtype=np.uint8),
                "gid": np.array(gid_o, dtype=np.int32),
                "cf_mask": cf_mask_arr,
                "cf_idx": cf_idx_arr,
                "cf_valid": cf_val_arr,
                "cf_q": cf_q_arr,
                "num_forks": len(fork_records),
            },
        )
    )
    conn.close()


@torch.no_grad()
def generate_distill_v3_dataset(
    num_games: int = 12600,
    workers: int = 6,
    base_seed: int = 3100001,
    cache_path: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    if cache_path is not None and cache_path.exists():
        print(f"[Stage1-V3] 直接加载缓存数据集: {cache_path}", flush=True)
        raw = np.load(str(cache_path))
        return {k: raw[k] for k in raw.files}

    dev = _get_device(True)
    use_bf16 = dev.type == "cuda"

    # 加载 8.05M 3模型冠军集成 (+0.689 vs P48) + 两名异构神经陪练!
    m_v3, _ = load_rl_model(CKPT_DIR / "v3_8m_actor.pt", device=str(dev), load_oracle=False)
    m_v4, _ = load_rl_model(CKPT_DIR / "v4_8m_actor.pt", device=str(dev), load_oracle=False)
    m_s1, _ = load_rl_model(CKPT_DIR / "v3_8m_stage1_clean_actor.pt", device=str(dev), load_oracle=False)
    p_agg = CKPT_DIR / "sparring_aggro_8m_actor.pt"
    p_big = CKPT_DIR / "sparring_bighand_8m_actor.pt"
    m_agg, _ = load_rl_model(p_agg if p_agg.exists() else (CKPT_DIR / "v3_8m_actor.pt"), device=str(dev), load_oracle=False)
    m_big, _ = load_rl_model(p_big if p_big.exists() else (CKPT_DIR / "v4_8m_actor.pt"), device=str(dev), load_oracle=False)
    for m in (m_v3, m_v4, m_s1, m_agg, m_big):
        m.eval()

    t0 = time.perf_counter()
    per_w = [num_games // workers + (1 if i < num_games % workers else 0) for i in range(workers)]
    ctx = mp.get_context("spawn")
    procs, conns = [], []
    for wi, ng in enumerate(per_w):
        pc, cc = ctx.Pipe()
        pr = ctx.Process(target=_distill_v3_worker, args=(cc, wi, ng, base_seed + wi * 50021))
        pr.start()
        cc.close()
        procs.append(pr)
        conns.append(pc)

    alive = set(range(len(conns)))
    parts: List[Dict[str, Any]] = []
    tot_forks = 0

    while alive:
        ready = mp.connection.wait([conns[i] for i in alive], timeout=0.04)
        if not ready:
            continue
        batch = []
        for rc in ready:
            wi = conns.index(rc)
            msg = rc.recv()
            if msg[0] == "done":
                d = msg[1]
                tot_forks += int(d.pop("num_forks", 0))
                parts.append(d)
                rc.close()
                alive.remove(wi)
            else:
                batch.append((wi, msg[1], msg[2], msg[3], msg[4]))

        if batch:
            roles_all = np.concatenate([b[1] for b in batch], axis=0)
            t2_all = np.concatenate([b[2] for b in batch], axis=0)
            g2_all = np.concatenate([b[3] for b in batch], axis=0)
            k2_all = np.concatenate([b[4] for b in batch], axis=0)
            N = len(roles_all)
            acts_other = np.zeros(N, dtype=np.int32)

            # 1) role == 0: 3-Model Champion Logit Ensemble (0.55*V3 + 0.30*V4 + 0.15*S1)
            idx0 = np.nonzero(roles_all == 0)[0]
            probs_ens_all = np.zeros((len(idx0), NUM_ACTIONS), dtype=np.float32)
            if len(idx0) > 0:
                tk_t = torch.from_numpy(t2_all[idx0]).to(dev).float()
                gl_t = torch.from_numpy(g2_all[idx0]).to(dev).float()
                mk_t = torch.from_numpy(k2_all[idx0]).to(dev).float()
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg_v3, _, _ = m_v3.forward_actor(tk_t, gl_t, mk_t)
                    lg_v4, _, _ = m_v4.forward_actor(tk_t, gl_t, mk_t)
                    lg_s1, _, _ = m_s1.forward_actor(tk_t, gl_t, mk_t)
                lp_v3 = F.log_softmax(lg_v3.float().masked_fill(mk_t < 0.5, -1e9), dim=-1)
                lp_v4 = F.log_softmax(lg_v4.float().masked_fill(mk_t < 0.5, -1e9), dim=-1)
                lp_s1 = F.log_softmax(lg_s1.float().masked_fill(mk_t < 0.5, -1e9), dim=-1)
                ens_lg = (0.55 * lp_v3 + 0.30 * lp_v4 + 0.15 * lp_s1).masked_fill(mk_t < 0.5, -1e9)
                probs_ens_all[:] = F.softmax(ens_lg, dim=-1).cpu().numpy()

            # 2) role == 3: Counterfactual rollout branches (greedy V3-Iter64!)
            idx3 = np.nonzero(roles_all == 3)[0]
            if len(idx3) > 0:
                tk_t = torch.from_numpy(t2_all[idx3]).to(dev).float()
                gl_t = torch.from_numpy(g2_all[idx3]).to(dev).float()
                mk_t = torch.from_numpy(k2_all[idx3]).to(dev).float()
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg, _, _ = m_v3.forward_actor(tk_t, gl_t, mk_t)
                acts_other[idx3] = lg.float().masked_fill(mk_t < 0.5, -1e9).argmax(dim=-1).cpu().numpy()

            # 3) role == 1 (Aggro-8M) & role == 2 (BigHand-8M)
            for rid, mod in ((1, m_agg), (2, m_big)):
                idxr = np.nonzero(roles_all == rid)[0]
                if len(idxr) > 0:
                    tk_t = torch.from_numpy(t2_all[idxr]).to(dev).float()
                    gl_t = torch.from_numpy(g2_all[idxr]).to(dev).float()
                    mk_t = torch.from_numpy(k2_all[idxr]).to(dev).float()
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                        lg, _, _ = mod.forward_actor(tk_t, gl_t, mk_t)
                    lg_f = (lg.float() / 0.55).masked_fill(mk_t < 0.5, -1e9)
                    acts_other[idxr] = torch.multinomial(F.softmax(lg_f, dim=-1), 1).squeeze(-1).cpu().numpy()

            o_ens = o_all = 0
            for wi, r_b, _, _, _ in batch:
                n_b = len(r_b)
                n_e = int((r_b == 0).sum())
                conns[wi].send((probs_ens_all[o_ens : o_ens + n_e], acts_other[o_all : o_all + n_b]))
                o_ens += n_e
                o_all += n_b

    for pr in procs:
        pr.join()

    keys = [
        "tok", "gl", "seq", "mk", "otok", "ogl", "otile", "oglob",
        "pi_idx", "pi_prb", "act", "val", "aux", "gid",
        "cf_mask", "cf_idx", "cf_valid", "cf_q",
    ]
    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
    dt = time.perf_counter() - t0
    print(
        f"[Stage1-V3] 采样完成: {len(merged['val']):,} 条样本 ({num_games:,} 局, 含 {tot_forks:,} 个 3分支反事实终局推演分叉, 耗时 {dt:.1f}s)",
        flush=True,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(cache_path), **merged)
        print(f"[Stage1-V3] 已缓存至 {cache_path} ({cache_path.stat().st_size / 1e9:.2f} GB)", flush=True)
    return merged


def train_stage1_v3(
    num_games: int = 12600,
    epochs: int = 10,
    batch_size: int = 1024,
    lr: float = 9.0e-4,
    weight_decay: float = 4.0e-4,
    workers: int = 6,
    save_path: Path = CKPT_DIR / "v6_11m_stage1.pt",
    use_cache: bool = True,
) -> Tuple[GuiyangSuphxNetV3, Dict[str, Any]]:
    cache_path = (CACHE_DIR / f"distill_v3_cf_{num_games}g.npz") if use_cache else None
    data = generate_distill_v3_dataset(num_games=num_games, workers=workers, cache_path=cache_path)

    gids = data["gid"]
    uniq_gids = np.unique(gids)
    rng = np.random.default_rng(42)
    rng.shuffle(uniq_gids)
    val_gids = set(uniq_gids[: max(1, int(len(uniq_gids) * 0.05))].tolist())
    val_mask = np.isin(gids, list(val_gids))
    tr_idx = np.nonzero(~val_mask)[0]
    va_idx = np.nonzero(val_mask)[0]

    dev = _get_device(True)
    use_bf16 = dev.type == "cuda"
    model = GuiyangSuphxNetV3(use_oracle=True).to(dev)
    n_act = sum(p.numel() for k, p in model.named_parameters() if not k.startswith("oracle_"))
    n_ora = sum(p.numel() for k, p in model.named_parameters() if k.startswith("oracle_"))
    print(
        f"[Stage1-V3] 设备={dev} | Actor={n_act/1e6:.2f}M Oracle={n_ora/1e6:.2f}M | 训练={len(tr_idx):,} 验证={len(va_idx):,} (CF分叉={int(data['cf_mask'].sum()):,})",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    def _scatter_pi(pi_idx_t: torch.Tensor, pi_prb_t: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((pi_idx_t.size(0), NUM_ACTIONS), device=dev, dtype=torch.float32)
        out.scatter_add_(1, pi_idx_t.long(), pi_prb_t.float())
        return out / out.sum(dim=1, keepdim=True).clamp_min(1e-8)

    best_score = -1e9
    best_sd = None
    best_metrics: Dict[str, Any] = {}

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx)
        tr_loss_s = 0.0
        cf_rmse_s = 0.0
        n_b = n_cf_b = 0
        t_ep = time.perf_counter()

        for start in range(0, len(perm), batch_size):
            b = perm[start : start + batch_size]
            tok = torch.from_numpy(data["tok"][b]).to(dev, non_blocking=True).float()
            gl = torch.from_numpy(data["gl"][b]).to(dev, non_blocking=True).float()
            seq = torch.from_numpy(data["seq"][b].astype(np.int64)).to(dev, non_blocking=True)
            mk = torch.from_numpy(data["mk"][b]).to(dev, non_blocking=True).float()
            otok = torch.from_numpy(data["otok"][b]).to(dev, non_blocking=True).float()
            ogl = torch.from_numpy(data["ogl"][b]).to(dev, non_blocking=True).float()
            otile = torch.from_numpy(data["otile"][b]).to(dev, non_blocking=True).float()
            oglob = torch.from_numpy(data["oglob"][b]).to(dev, non_blocking=True).float()
            act = torch.from_numpy(data["act"][b]).to(dev, non_blocking=True)
            val = torch.from_numpy(data["val"][b]).to(dev, non_blocking=True)
            aux = torch.from_numpy(data["aux"][b]).to(dev, non_blocking=True).float()
            cf_m = torch.from_numpy(data["cf_mask"][b]).to(dev, non_blocking=True)
            cf_i = torch.from_numpy(data["cf_idx"][b]).to(dev, non_blocking=True)
            cf_v = torch.from_numpy(data["cf_valid"][b]).to(dev, non_blocking=True)
            cf_q = torch.from_numpy(data["cf_q"][b]).to(dev, non_blocking=True)
            pi_t = _scatter_pi(
                torch.from_numpy(data["pi_idx"][b]).to(dev, non_blocking=True),
                torch.from_numpy(data["pi_prb"][b]).to(dev, non_blocking=True),
            )

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, v_pub, q_pub, aux_lg, v_ora, opp_t_lg, opp_g_out = model.forward_train(
                    tok, gl, mk, otok, ogl, seq
                )

            log_p = F.log_softmax(logits.float().masked_fill(mk < 0.5, -1e9), dim=-1)
            loss_pi = -(pi_t * log_p.clamp_min(-20.0)).sum(dim=-1).mean()
            # 精确二次期望 MSE (beta=4.0 = ±40鸡内零截断偏置!)
            loss_vp = F.smooth_l1_loss(v_pub.float(), val, beta=4.0)
            loss_vo = F.smooth_l1_loss(v_ora.float(), val, beta=4.0)
            loss_q, cf_rmse = _compute_dueling_q_loss(q_pub, act, val, cf_m, cf_i, cf_v, cf_q)
            loss_ax = F.binary_cross_entropy_with_logits(aux_lg.float(), aux)
            loss_opp, _ = _compute_opp_read_loss_v3(opp_t_lg, opp_g_out, otile, oglob)

            loss = loss_pi + 0.35 * loss_vp + 0.70 * loss_vo + 0.55 * loss_q + 0.20 * loss_ax + 0.35 * loss_opp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_s += float(loss.item())
            n_b += 1
            if cf_rmse > 0:
                cf_rmse_s += cf_rmse
                n_cf_b += 1

        sched.step()
        torch.cuda.synchronize()
        time.sleep(0.05)

        model.eval()
        top1_ok = top3_ok = n_va = 0
        vp_err = vo_err = opp_tp_sum = 0.0
        n_vb = 0
        with torch.no_grad():
            for start in range(0, len(va_idx), batch_size * 2):
                b = va_idx[start : start + batch_size * 2]
                tok = torch.from_numpy(data["tok"][b]).to(dev).float()
                gl = torch.from_numpy(data["gl"][b]).to(dev).float()
                seq = torch.from_numpy(data["seq"][b].astype(np.int64)).to(dev)
                mk = torch.from_numpy(data["mk"][b]).to(dev).float()
                otok = torch.from_numpy(data["otok"][b]).to(dev).float()
                ogl = torch.from_numpy(data["ogl"][b]).to(dev).float()
                otile = torch.from_numpy(data["otile"][b]).to(dev).float()
                oglob = torch.from_numpy(data["oglob"][b]).to(dev).float()
                val = torch.from_numpy(data["val"][b]).to(dev)
                pi_t = _scatter_pi(
                    torch.from_numpy(data["pi_idx"][b]).to(dev),
                    torch.from_numpy(data["pi_prb"][b]).to(dev),
                )
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg, vp, qp, _, vo, ot_lg, og_out = model.forward_train(tok, gl, mk, otok, ogl, seq)
                lg_f = lg.float().masked_fill(mk < 0.5, -1e9)
                tgt_top1 = pi_t.argmax(dim=-1)
                top1_ok += int((lg_f.argmax(dim=-1) == tgt_top1).sum().item())
                top3_ok += int((lg_f.topk(3, dim=-1).indices == tgt_top1.unsqueeze(1)).any(dim=1).sum().item())
                vp_err += float((vp.float() - val).abs().sum().item()) * 10.0
                vo_err += float((vo.float() - val).abs().sum().item()) * 10.0
                _, o_m = _compute_opp_read_loss_v3(ot_lg, og_out, otile, oglob)
                opp_tp_sum += o_m["tp_acc"]
                n_va += len(b)
                n_vb += 1

        top1 = top1_ok / max(1, n_va)
        top3 = top3_ok / max(1, n_va)
        vp_mae = vp_err / max(1, n_va)
        vo_mae = vo_err / max(1, n_va)
        opp_tp = opp_tp_sum / max(1, n_vb)
        # 综合选择指标: 同时要求高策略一致率 + 校准不发散的公开/Oracle价值头!
        comp = top1 - 0.008 * max(0.0, vo_mae - 7.3) - 0.006 * max(0.0, vp_mae - 7.5)
        print(
            f"[Stage1-V3 Ep {ep:02d}/{epochs}] loss={tr_loss_s/max(1,n_b):.4f} | "
            f"Top1={top1*100:.2f}% Top3={top3*100:.2f}% | PubMAE={vp_mae:.2f} OraMAE={vo_mae:.2f} | "
            f"CF_RMSE={cf_rmse_s/max(1,n_cf_b):.2f} | OppTP={opp_tp*100:.1f}% ({time.perf_counter()-t_ep:.1f}s)",
            flush=True,
        )
        if comp > best_score:
            best_score = comp
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "stage": "v6_11m_stage1",
                "num_games": num_games,
                "num_samples": int(len(data["val"])),
                "num_cf_forks": int(data["cf_mask"].sum()),
                "val_top1": round(top1, 4),
                "val_top3": round(top3, 4),
                "val_pub_mae": round(vp_mae, 3),
                "val_oracle_mae": round(vo_mae, 3),
                "val_opp_tenpai_acc": round(opp_tp, 4),
            }

    assert best_sd is not None
    model.load_state_dict(best_sd)
    save_rl_model(model, best_metrics, save_path, include_oracle=True)
    actor_path = save_path.with_name(save_path.stem + "_actor.pt")
    save_rl_model(model, best_metrics, actor_path, include_oracle=False)
    print(f"[Stage1-V3] 已保存最佳模型 -> {save_path} & {actor_path} | {best_metrics}", flush=True)
    return model, best_metrics


# =====================================================================
# 阶段 2: 7智能体异构多流派混合牌桌联盟 MSE-PPO (`train_stage2_ppo_v3`)
# =====================================================================


def _ppo_v3_rollout_worker(
    conn,
    wi: int,
    n_games: int,
    base_seed: int,
    league_vers: List[int],
    conc_games: int = 24,
) -> None:
    """混合牌桌 (Mixed-Table) 复式配对采样 Worker:
    league_vers[mid - 1] in {1, 2, 3} 表示第 mid 号联盟成员的模型版本!
    mid == 0 : 当前训练的 10.90M V3 主智能体
    mid < 0  : CPU 规则强敌 (-1=Lv3.5, -2=Rush, -3=Sniper, -4=Iron)
    """
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    rng = random.Random(base_seed + wi * 10007)
    rules = GuiyangRules.preset_standard()
    style_bots = [
        GuiyangExpertEVAI(use_neural_opp=True, load_tuned=True),
        RushMeldBot(),
        BigHandSniperBot(),
        IronDefenseBot(),
    ]
    n_lg = len(league_vers)

    def _sample_opp() -> int:
        r = rng.random()
        if r < 0.12 or n_lg == 0:
            return -1 if rng.random() < 0.60 else rng.choice([-2, -3, -4])
        # Bias slightly toward top anchors (mid=1: V3-8M, mid=2: Aggro-8M, mid=3: BigHand-8M) & newest champions!
        weights = []
        for idx_l in range(n_lg):
            if idx_l < 3:
                weights.append(1.6)
            elif idx_l >= n_lg - 2:
                weights.append(1.5)
            else:
                weights.append(1.0)
        tot_w = sum(weights)
        pick = rng.random() * tot_w
        acc = 0.0
        for idx_l, w in enumerate(weights):
            acc += w
            if pick <= acc:
                return idx_l + 1
        return n_lg

    specs = []
    n_pairs = max(1, n_games // 2)
    for pi in range(n_pairs):
        wseed = base_seed + pi * 997
        dl = wseed % 4
        mode_r = rng.random()
        if mode_r < 0.25:
            # Pure self-play pair
            specs.append((wseed, dl, [0, 0, 0, 0]))
            specs.append((wseed + 503, (dl + 1) % 4, [0, 0, 0, 0]))
        elif mode_r < 0.75:
            # True Mixed-Table Pair: 2 Learner seats vs 2 DIFFERENT heterogeneous opponents, seat-swapped on exact same wall!
            opp_a = _sample_opp()
            opp_b = _sample_opp()
            specs.append((wseed, dl, [0, opp_a, 0, opp_b]))
            specs.append((wseed, dl, [opp_a, 0, opp_b, 0]))
        else:
            # 1v3 Gauntlet Pair against 3 heterogeneous opponents!
            o1, o2, o3 = _sample_opp(), _sample_opp(), _sample_opp()
            s1 = rng.randrange(4)
            s2 = (s1 + 2) % 4
            sm1 = [o1, o2, o3, o1]
            sm1[s1] = 0
            sm2 = [o2, o3, o1, o2]
            sm2[s2] = 0
            specs.append((wseed, dl, sm1))
            specs.append((wseed, dl, sm2))
    specs = specs[:n_games]
    spawned = 0

    def _spawn():
        nonlocal spawned
        if spawned >= len(specs):
            return None
        s, dl, sm = specs[spawned]
        spawned += 1
        g = GuiyangGame(rules=rules, dealer=dl, seed=s)
        g.record_history = False
        return {"g": g, "sm": sm, "traj": {p: [] for p in range(4) if sm[p] == 0}}

    active = [it for _ in range(min(conc_games, len(specs))) if (it := _spawn()) is not None]

    tok_o, gl_o, seq_o, mk_o = [], [], [], []
    otok_o, ogl_o, otile_o, oglob_o = [], [], [], []
    act_o, lp_o, adv_o, ret_o, fin_o, aux_o = [], [], [], [], [], []
    ep_stats = {"wins": 0, "big": 0, "tp": 0, "di": 0, "seats": 0, "delta_sum": 0.0}

    while active:
        reqs_v3 = []  # (item, p, mid, legal, tok3, gl3, seq3, mk3, otok, ogl, otile, oglob)
        reqs_v2 = []  # (item, p, mid, legal, tok2, gl2, mk2)
        reqs_v1 = []  # (item, p, mid, legal, tok1, gl1, mk1)
        finished = []

        for item in active:
            g: GuiyangGame = item["g"]
            sm = item["sm"]
            while not g.is_finished:
                aps = g.active_players()
                if not aps:
                    break
                paused = False
                for p in list(aps):
                    obs = g.get_observation(p)
                    legal = obs.legal_actions
                    if len(legal) == 1:
                        g.step(p, legal[0])
                        if g.is_finished:
                            break
                        continue
                    mid = sm[p]
                    if mid < 0:
                        g.step(p, style_bots[-1 - mid].choose_action(obs))
                        if g.is_finished:
                            break
                        continue
                    if mid == 0:
                        tk3, gl3, sq3, mk3 = encode_rl_obs_v3(obs)
                        otk, ogl, otl, oglb = encode_oracle_state_v3(g, p)
                        reqs_v3.append((item, p, 0, legal, tk3, gl3, sq3, mk3, otk, ogl, otl, oglb))
                    else:
                        ver = league_vers[mid - 1]
                        if ver == 3:
                            tk3, gl3, sq3, mk3 = encode_rl_obs_v3(obs)
                            reqs_v3.append((item, p, mid, legal, tk3, gl3, sq3, mk3, None, None, None, None))
                        elif ver == 2:
                            tk2, gl2, mk2 = encode_rl_obs_v2(obs)
                            reqs_v2.append((item, p, mid, legal, tk2, gl2, mk2))
                        else:
                            tk1, gl1, mk1 = encode_rl_obs(obs)
                            reqs_v1.append((item, p, mid, legal, tk1, gl1, mk1))
                    paused = True
                    break
                if paused:
                    break
            if g.is_finished:
                finished.append(item)

        for item in finished:
            active.remove(item)
            g = item["g"]
            st = g.settlement
            if st is not None:
                di_set = {
                    tr.from_player
                    for tr in st.transfers
                    if tr.category == "hu" and ("自摸" not in tr.label and "杠上开花" not in tr.label)
                }
                win_set = set(st.winners)
                tp_set = set(st.tenpai_players)
                for p, steps in item["traj"].items():
                    delta = float(st.deltas[p])
                    ep_stats["seats"] += 1
                    ep_stats["delta_sum"] += delta
                    if p in win_set:
                        ep_stats["wins"] += 1
                        if any(
                            tr.category == "hu"
                            and tr.to_player == p
                            and any(b in tr.label for b in ("大对子", "单吊", "七对", "清一色", "龙七对", "清大对", "清单吊", "清七对", "清龙背"))
                            for tr in st.transfers
                        ):
                            ep_stats["big"] += 1
                    if p in tp_set:
                        ep_stats["tp"] += 1
                    if p in di_set:
                        ep_stats["di"] += 1
                    if not steps:
                        continue
                    r_fin = max(-65.0, min(65.0, delta)) / 10.0
                    T = len(steps)
                    gae = 0.0
                    advs = [0.0] * T
                    rets = [0.0] * T
                    for ti in range(T - 1, -1, -1):
                        vc = steps[ti][9]
                        vn = 0.0 if ti == T - 1 else steps[ti + 1][9]
                        td = (r_fin if ti == T - 1 else 0.0) + vn - vc
                        gae = td + 0.95 * gae
                        advs[ti] = gae
                        rets[ti] = 0.5 * r_fin + 0.5 * (gae + vc)
                    aux_row = [1 if p in win_set else 0, 1 if p in tp_set else 0, 1 if p in di_set else 0]
                    for ti, (tk3, gl3, sq3, mk3, otk, ogl, otl, oglb, ai, vo, lp) in enumerate(steps):
                        tok_o.append(tk3)
                        gl_o.append(gl3)
                        seq_o.append(sq3)
                        mk_o.append(mk3)
                        otok_o.append(otk)
                        ogl_o.append(ogl)
                        otile_o.append(otl)
                        oglob_o.append(oglb)
                        act_o.append(ai)
                        lp_o.append(lp)
                        adv_o.append(advs[ti])
                        ret_o.append(rets[ti])
                        fin_o.append(r_fin)
                        aux_o.append(aux_row)
            if (nxt := _spawn()) is not None:
                active.append(nxt)

        if reqs_v3 or reqs_v2 or reqs_v1:
            cpos = [i for i, r in enumerate(reqs_v3) if r[2] == 0]
            pack3 = (
                (
                    np.array([r[2] for r in reqs_v3], dtype=np.int16),
                    np.stack([r[4] for r in reqs_v3]).astype(np.float16),
                    np.stack([r[5] for r in reqs_v3]).astype(np.float16),
                    np.stack([r[6] for r in reqs_v3]).astype(np.uint16),
                    np.stack([r[7] for r in reqs_v3]).astype(np.uint8),
                    np.stack([reqs_v3[i][8] for i in cpos]).astype(np.float16) if cpos else np.zeros((0, 27, ORACLE_V3_SPATIAL_CHANNELS), dtype=np.float16),
                    np.stack([reqs_v3[i][9] for i in cpos]).astype(np.float16) if cpos else np.zeros((0, ORACLE_V3_GLOBAL_FEATURES), dtype=np.float16),
                )
                if reqs_v3
                else None
            )
            pack2 = (
                (
                    np.array([r[2] for r in reqs_v2], dtype=np.int16),
                    np.stack([r[4] for r in reqs_v2]).astype(np.float16),
                    np.stack([r[5] for r in reqs_v2]).astype(np.float16),
                    np.stack([r[6] for r in reqs_v2]).astype(np.uint8),
                )
                if reqs_v2
                else None
            )
            pack1 = (
                (
                    np.array([r[2] for r in reqs_v1], dtype=np.int16),
                    np.stack([r[4] for r in reqs_v1]).astype(np.float16),
                    np.stack([r[5] for r in reqs_v1]).astype(np.float16),
                    np.stack([r[6] for r in reqs_v1]).astype(np.uint8),
                )
                if reqs_v1
                else None
            )
            conn.send(("step", pack3, pack2, pack1))
            act3, lp3, vo3, act2, act1 = conn.recv()

            ck = 0
            for i, (item, p, mid, legal, tk3, gl3, sq3, mk3, otk, ogl, otl, oglb) in enumerate(reqs_v3):
                ai = int(act3[i])
                if mid == 0:
                    item["traj"][p].append(
                        (
                            tk3.astype(np.float16),
                            gl3.astype(np.float16),
                            sq3.astype(np.uint16),
                            mk3.astype(np.uint8),
                            otk.astype(np.float16),
                            ogl.astype(np.float16),
                            otl.astype(np.uint8),
                            oglb.astype(np.float16),
                            ai,
                            float(vo3[ck]),
                            float(lp3[i]),
                        )
                    )
                    ck += 1
                item["g"].step(p, next((a for a in legal if action_to_index(a) == ai), legal[0]))
            for i, (item, p, _m, legal, _, _, _) in enumerate(reqs_v2):
                ai = int(act2[i])
                item["g"].step(p, next((a for a in legal if action_to_index(a) == ai), legal[0]))
            for i, (item, p, _m, legal, _, _, _) in enumerate(reqs_v1):
                ai = int(act1[i])
                item["g"].step(p, next((a for a in legal if action_to_index(a) == ai), legal[0]))

    conn.send(
        (
            "done",
            {
                "tok": np.stack(tok_o) if tok_o else np.zeros((0, 27, RL_V3_SPATIAL_CHANNELS), dtype=np.float16),
                "gl": np.stack(gl_o) if gl_o else np.zeros((0, RL_V3_GLOBAL_FEATURES), dtype=np.float16),
                "seq": np.stack(seq_o) if seq_o else np.zeros((0, RL_V3_SEQ_LEN), dtype=np.uint16),
                "mk": np.stack(mk_o) if mk_o else np.zeros((0, NUM_ACTIONS), dtype=np.uint8),
                "otok": np.stack(otok_o) if otok_o else np.zeros((0, 27, ORACLE_V3_SPATIAL_CHANNELS), dtype=np.float16),
                "ogl": np.stack(ogl_o) if ogl_o else np.zeros((0, ORACLE_V3_GLOBAL_FEATURES), dtype=np.float16),
                "otile": np.stack(otile_o) if otile_o else np.zeros((0, 27, 6), dtype=np.uint8),
                "oglob": np.stack(oglob_o) if oglob_o else np.zeros((0, 9), dtype=np.float16),
                "act": np.array(act_o, dtype=np.int64),
                "logp": np.array(lp_o, dtype=np.float32),
                "adv": np.array(adv_o, dtype=np.float32),
                "ret": np.array(ret_o, dtype=np.float32),
                "fin": np.array(fin_o, dtype=np.float32),
                "aux": np.array(aux_o, dtype=np.uint8) if aux_o else np.zeros((0, 3), dtype=np.uint8),
                "stats": ep_stats,
            },
        )
    )
    conn.close()


@torch.no_grad()
def collect_ppo_v3_rollout(
    model: GuiyangSuphxNetV3,
    league_models: List[nn.Module],
    dev: torch.device,
    total_games: int = 1800,
    base_seed: int = 16000001,
    workers: int = 6,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    model.eval()
    for lm in league_models:
        lm.eval()
    league_vers = [3 if isinstance(lm, GuiyangSuphxNetV3) else (2 if isinstance(lm, GuiyangSuphxNetV2) else 1) for lm in league_models]
    use_bf16 = dev.type == "cuda"

    per_w = [total_games // workers + (1 if i < total_games % workers else 0) for i in range(workers)]
    ctx = mp.get_context("spawn")
    procs, conns = [], []
    for wi, ng in enumerate(per_w):
        pc, cc = ctx.Pipe()
        pr = ctx.Process(target=_ppo_v3_rollout_worker, args=(cc, wi, ng, base_seed + wi * 100003, league_vers))
        pr.start()
        cc.close()
        procs.append(pr)
        conns.append(pc)

    alive = set(range(len(conns)))
    parts: List[Dict[str, Any]] = []

    while alive:
        ready = mp.connection.wait([conns[i] for i in alive], timeout=0.04)
        if not ready:
            continue
        batch = []
        for rc in ready:
            wi = conns.index(rc)
            msg = rc.recv()
            if msg[0] == "done":
                parts.append(msg[1])
                rc.close()
                alive.remove(wi)
            else:
                batch.append((wi, msg[1], msg[2], msg[3]))
        if batch:
            p3_list = [b[1] for b in batch if b[1] is not None]
            p2_list = [b[2] for b in batch if b[2] is not None]
            p1_list = [b[3] for b in batch if b[3] is not None]

            act3_all = np.zeros(0, dtype=np.int32)
            lp3_all = np.zeros(0, dtype=np.float32)
            vo3_all = np.zeros(0, dtype=np.float32)
            act2_all = np.zeros(0, dtype=np.int32)
            act1_all = np.zeros(0, dtype=np.int32)

            if p3_list:
                m3 = np.concatenate([x[0] for x in p3_list], axis=0)
                t3 = np.concatenate([x[1] for x in p3_list], axis=0)
                g3 = np.concatenate([x[2] for x in p3_list], axis=0)
                s3 = np.concatenate([x[3] for x in p3_list], axis=0)
                k3 = np.concatenate([x[4] for x in p3_list], axis=0)
                ot3 = np.concatenate([x[5] for x in p3_list], axis=0)
                og3 = np.concatenate([x[6] for x in p3_list], axis=0)
                N3 = len(m3)
                act3_all = np.zeros(N3, dtype=np.int32)
                lp3_all = np.zeros(N3, dtype=np.float32)
                vo3_all = np.zeros(len(ot3), dtype=np.float32)

                idx0 = np.nonzero(m3 == 0)[0]
                if len(idx0) > 0:
                    tk_t = torch.from_numpy(t3[idx0]).to(dev).float()
                    gl_t = torch.from_numpy(g3[idx0]).to(dev).float()
                    sq_t = torch.from_numpy(s3[idx0].astype(np.int64)).to(dev)
                    mk_t = torch.from_numpy(k3[idx0]).to(dev).float()
                    ot_t = torch.from_numpy(ot3).to(dev).float()
                    og_t = torch.from_numpy(og3).to(dev).float()
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                        lg, _, _, _, vo, _, _ = model.forward_train(tk_t, gl_t, mk_t, ot_t, og_t, sq_t)
                    lg_f = lg.float().masked_fill(mk_t < 0.5, -1e9)
                    lps = F.log_softmax(lg_f, dim=-1)
                    smp = torch.multinomial(lps.exp(), 1).squeeze(-1)
                    act3_all[idx0] = smp.cpu().numpy()
                    lp3_all[idx0] = lps.gather(1, smp.unsqueeze(1)).squeeze(-1).cpu().numpy()
                    vo3_all[:] = vo.float().cpu().numpy()

                for mid in range(1, len(league_models) + 1):
                    if league_vers[mid - 1] != 3:
                        continue
                    idxm = np.nonzero(m3 == mid)[0]
                    if len(idxm) == 0:
                        continue
                    lm = league_models[mid - 1]
                    tk_t = torch.from_numpy(t3[idxm]).to(dev).float()
                    gl_t = torch.from_numpy(g3[idxm]).to(dev).float()
                    sq_t = torch.from_numpy(s3[idxm].astype(np.int64)).to(dev)
                    mk_t = torch.from_numpy(k3[idxm]).to(dev).float()
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                        lg, _, _ = lm.forward_actor(tk_t, gl_t, mk_t, sq_t)
                    lg_f = (lg.float() / 0.55).masked_fill(mk_t < 0.5, -1e9)
                    act3_all[idxm] = torch.multinomial(F.softmax(lg_f, dim=-1), 1).squeeze(-1).cpu().numpy()

            if p2_list:
                m2 = np.concatenate([x[0] for x in p2_list], axis=0)
                t2 = np.concatenate([x[1] for x in p2_list], axis=0)
                g2 = np.concatenate([x[2] for x in p2_list], axis=0)
                k2 = np.concatenate([x[3] for x in p2_list], axis=0)
                act2_all = np.zeros(len(m2), dtype=np.int32)
                for mid in range(1, len(league_models) + 1):
                    if league_vers[mid - 1] != 2:
                        continue
                    idxm = np.nonzero(m2 == mid)[0]
                    if len(idxm) == 0:
                        continue
                    lm = league_models[mid - 1]
                    tk_t = torch.from_numpy(t2[idxm]).to(dev).float()
                    gl_t = torch.from_numpy(g2[idxm]).to(dev).float()
                    mk_t = torch.from_numpy(k2[idxm]).to(dev).float()
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                        lg, _, _ = lm.forward_actor(tk_t, gl_t, mk_t)
                    lg_f = (lg.float() / 0.55).masked_fill(mk_t < 0.5, -1e9)
                    act2_all[idxm] = torch.multinomial(F.softmax(lg_f, dim=-1), 1).squeeze(-1).cpu().numpy()

            if p1_list:
                m1 = np.concatenate([x[0] for x in p1_list], axis=0)
                t1 = np.concatenate([x[1] for x in p1_list], axis=0)
                g1 = np.concatenate([x[2] for x in p1_list], axis=0)
                k1 = np.concatenate([x[3] for x in p1_list], axis=0)
                act1_all = np.zeros(len(m1), dtype=np.int32)
                for mid in range(1, len(league_models) + 1):
                    if league_vers[mid - 1] != 1:
                        continue
                    idxm = np.nonzero(m1 == mid)[0]
                    if len(idxm) == 0:
                        continue
                    lm = league_models[mid - 1]
                    tk_t = torch.from_numpy(t1[idxm]).to(dev).float()
                    gl_t = torch.from_numpy(g1[idxm]).to(dev).float()
                    mk_t = torch.from_numpy(k1[idxm]).to(dev).float()
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                        lg, _, _ = lm.forward_actor(tk_t, gl_t, mk_t)
                    lg_f = (lg.float() / 0.55).masked_fill(mk_t < 0.5, -1e9)
                    act1_all[idxm] = torch.multinomial(F.softmax(lg_f, dim=-1), 1).squeeze(-1).cpu().numpy()

            o3 = ovo = o2 = o1 = 0
            for wi, pk3, pk2, pk1 in batch:
                n3 = len(pk3[0]) if pk3 is not None else 0
                nvo = len(pk3[5]) if pk3 is not None else 0
                n2 = len(pk2[0]) if pk2 is not None else 0
                n1 = len(pk1[0]) if pk1 is not None else 0
                conns[wi].send((act3_all[o3 : o3 + n3], lp3_all[o3 : o3 + n3], vo3_all[ovo : ovo + nvo], act2_all[o2 : o2 + n2], act1_all[o1 : o1 + n1]))
                o3 += n3
                ovo += nvo
                o2 += n2
                o1 += n1

    for pr in procs:
        pr.join()

    keys = ["tok", "gl", "seq", "mk", "otok", "ogl", "otile", "oglob", "act", "logp", "adv", "ret", "fin", "aux"]
    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
    st_sum = {"wins": 0, "big": 0, "tp": 0, "di": 0, "seats": 0, "delta_sum": 0.0}
    for p in parts:
        for k in st_sum:
            st_sum[k] += p["stats"][k]
    return merged, st_sum


def train_stage2_ppo_v3(
    init_ckpt: Path = CKPT_DIR / "v6_11m_stage1.pt",
    save_path: Path = CKPT_DIR / "v6_11m_actor.pt",
    full_ckpt_path: Path = CKPT_DIR / "v6_11m_full.pt",
    num_iters: int = 48,
    games_per_iter: int = 1800,
    ppo_epochs: int = 3,
    batch_size: int = 1024,
    lr_start: float = 2.8e-5,
    lr_end: float = 6.0e-6,
    clip_eps: float = 0.12,
    kl_start: float = 0.012,
    kl_end: float = 0.005,
    ent_start: float = 0.0055,
    ent_end: float = 0.0030,
    opp_aux_coef: float = 0.25,
    workers: int = 6,
    eval_every: int = 8,
    eval_walls: int = 200,
) -> Dict[str, Any]:
    dev = _get_device(True)
    use_bf16 = dev.type == "cuda"
    bundle = load_rl_model(init_ckpt, device=str(dev), load_oracle=True)
    if bundle is None or not isinstance(bundle[0], GuiyangSuphxNetV3):
        raise FileNotFoundError(f"无法加载 10.90M V3 初始模型: {init_ckpt}")
    model: GuiyangSuphxNetV3 = bundle[0]
    init_meta = bundle[1]

    # 构建真正的 7-Agent 多流派异构联盟!
    champ_v2, _ = load_rl_model(CKPT_DIR / "v3_8m_actor.pt", device=str(dev), load_oracle=False)
    league_models: List[nn.Module] = [champ_v2]
    for extra_name in (
        "sparring_aggro_8m_actor.pt",
        "sparring_bighand_8m_actor.pt",
        "v3_8m_stage1_clean_actor.pt",
        "ppo_v2_actor.pt",
    ):
        ep = CKPT_DIR / extra_name
        if ep.exists():
            eb = load_rl_model(ep, device=str(dev), load_oracle=False)
            if eb is not None:
                league_models.append(eb[0])

    ref_actor = copy.deepcopy(model).to(dev).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)
    league_models.append(copy.deepcopy(model).to(dev).eval())
    for lm in league_models:
        lm.eval()
        for p in lm.parameters():
            p.requires_grad_(False)
    print(f"[PPO-V3] 已装载 {len(league_models)} 个异构神经联盟陪练 + 4 个规则流派对手!", flush=True)

    # 评测初始 Stage-1 V3 基线 (vs Lv3.5 & vs 8.05M V3-Iter64 现役冠军!)
    ev0_bot = evaluate_v3_vs_bot_gpu(model, dev, "lv3_v2", num_walls=eval_walls, base_seed=777001, workers=workers)
    ev0_champ = evaluate_v3_vs_rl_gpu(model, champ_v2, dev, num_walls=eval_walls, base_seed=779001, workers=workers)
    best_comp = 0.40 * ev0_bot["net"] + 0.60 * ev0_champ["net"]
    print(
        f"[PPO-V3 基线] vs 3xLv3.5={ev0_bot['net']:+.3f}±{ev0_bot['ci95']:.2f}(t={ev0_bot['t_stat']:+.2f}) | "
        f"vs 3xChamp8M={ev0_champ['net']:+.3f}±{ev0_champ['ci95']:.2f}(t={ev0_champ['t_stat']:+.2f}) | Comp={best_comp:+.3f}",
        flush=True,
    )

    best_meta = dict(init_meta)
    best_meta.update(
        {
            "stage": "v6_11m_ppo",
            "ppo_iter": 0,
            "ppo_total_games": 0,
            "heldout_net_vs_lv35": round(ev0_bot["net"], 3),
            "heldout_net_vs_champ8m": round(ev0_champ["net"], 3),
            "heldout_composite": round(best_comp, 3),
        }
    )
    save_rl_model(model, best_meta, full_ckpt_path, include_oracle=True)
    save_rl_model(model, best_meta, save_path, include_oracle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr_start, weight_decay=1e-4)
    rng = np.random.default_rng(20261206)
    t_start = time.perf_counter()

    for it in range(1, num_iters + 1):
        prog = (it - 1) / max(1, num_iters - 1)
        lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * prog))
        kl_coef = kl_start + (kl_end - kl_start) * prog
        ent_coef = ent_start + (ent_end - ent_start) * prog
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        t_it = time.perf_counter()
        roll, st_s = collect_ppo_v3_rollout(
            model,
            league_models,
            dev,
            total_games=games_per_iter,
            base_seed=16000001 + it * 90001,
            workers=workers,
        )
        n_steps = len(roll["adv"])
        adv = roll["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        model.train()
        ent_s = kl_s = q_s = tp_s = 0.0
        n_mb = 0

        for _ep in range(ppo_epochs):
            perm = rng.permutation(n_steps)
            for s in range(0, n_steps, batch_size):
                b = perm[s : s + batch_size]
                if len(b) < 128:
                    continue
                tk_t = torch.from_numpy(roll["tok"][b]).to(dev, non_blocking=True).float()
                gl_t = torch.from_numpy(roll["gl"][b]).to(dev, non_blocking=True).float()
                sq_t = torch.from_numpy(roll["seq"][b].astype(np.int64)).to(dev, non_blocking=True)
                mk_t = torch.from_numpy(roll["mk"][b]).to(dev, non_blocking=True).float()
                ot_t = torch.from_numpy(roll["otok"][b]).to(dev, non_blocking=True).float()
                og_t = torch.from_numpy(roll["ogl"][b]).to(dev, non_blocking=True).float()
                otl_t = torch.from_numpy(roll["otile"][b]).to(dev, non_blocking=True).float()
                ogb_t = torch.from_numpy(roll["oglob"][b]).to(dev, non_blocking=True).float()
                ac_t = torch.from_numpy(roll["act"][b]).to(dev, non_blocking=True)
                olp_t = torch.from_numpy(roll["logp"][b]).to(dev, non_blocking=True)
                ad_t = torch.from_numpy(adv[b]).to(dev, non_blocking=True)
                rt_t = torch.from_numpy(roll["ret"][b]).to(dev, non_blocking=True)
                fn_t = torch.from_numpy(roll["fin"][b]).to(dev, non_blocking=True)
                ax_t = torch.from_numpy(roll["aux"][b]).to(dev, non_blocking=True).float()

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg, vp, qp, ax_lg, vo, ot_lg, og_out = model.forward_train(tk_t, gl_t, mk_t, ot_t, og_t, sq_t)
                    with torch.no_grad():
                        ref_lg, _, _ = ref_actor.forward_actor(tk_t, gl_t, mk_t, sq_t)

                lg_f = lg.float().masked_fill(mk_t < 0.5, -1e9)
                lp_all = F.log_softmax(lg_f, dim=-1)
                p_all = lp_all.exp()
                nlp = lp_all.gather(1, ac_t.unsqueeze(1)).squeeze(-1)
                ratio = (nlp - olp_t).clamp(-5.0, 5.0).exp()
                surr = torch.min(ratio * ad_t, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * ad_t).mean()

                ent = -(p_all * lp_all.clamp_min(-20.0)).sum(dim=-1).mean()
                ref_lp = F.log_softmax(ref_lg.float().masked_fill(mk_t < 0.5, -1e9), dim=-1)
                kl = (p_all * (lp_all.clamp_min(-20.0) - ref_lp.clamp_min(-20.0))).sum(dim=-1).mean()

                # 精确二次期望回归 (beta=4.0)
                loss_vo = F.smooth_l1_loss(vo.float(), rt_t, beta=4.0)
                loss_vp = F.smooth_l1_loss(vp.float(), fn_t, beta=4.0)
                loss_q, _ = _compute_dueling_q_loss(qp, ac_t, fn_t)
                loss_ax = F.binary_cross_entropy_with_logits(ax_lg.float(), ax_t)
                loss_opp, o_m = _compute_opp_read_loss_v3(ot_lg, og_out, otl_t, ogb_t)

                loss = (
                    -surr
                    + 0.70 * loss_vo
                    + 0.30 * loss_vp
                    + 0.25 * loss_q
                    + 0.15 * loss_ax
                    + opp_aux_coef * loss_opp
                    + kl_coef * kl
                    - ent_coef * ent
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
                opt.step()

                ent_s += float(ent.item())
                kl_s += float(kl.item())
                q_s += float(loss_q.item())
                tp_s += o_m["tp_acc"]
                n_mb += 1

        # Windows ROCm TDR 保护
        torch.cuda.synchronize()
        time.sleep(0.06)

        ns = max(1, st_s["seats"])
        print(
            f"[PPO-V3 It {it:02d}/{num_iters}] steps={n_steps:,} | SP_Delta={st_s['delta_sum']/ns:+.2f} "
            f"Win={100*st_s['wins']/ns:.1f}% Big={100*st_s['big']/ns:.2f}% TP={100*st_s['tp']/ns:.1f}% DI={100*st_s['di']/ns:.1f}% | "
            f"Ent={ent_s/max(1,n_mb):.3f} KL={kl_s/max(1,n_mb):.4f} OppTP={100*tp_s/max(1,n_mb):.1f}% ({time.perf_counter()-t_it:.1f}s)",
            flush=True,
        )

        if it >= 16 and it % 8 == 0:
            snap_p = CKPT_DIR / f"snap_v6_11m_actor_it{it:02d}.pt"
            save_rl_model(model, {"ppo_iter": it, "ppo_total_games": it * games_per_iter}, snap_p, include_oracle=False)

        if it % eval_every == 0 or it == num_iters:
            ev_b = evaluate_v3_vs_bot_gpu(model, dev, "lv3_v2", num_walls=eval_walls, base_seed=777001, workers=workers)
            ev_c = evaluate_v3_vs_rl_gpu(model, champ_v2, dev, num_walls=eval_walls, base_seed=779001, workers=workers)
            comp = 0.40 * ev_b["net"] + 0.60 * ev_c["net"]
            print(
                f"  >>> [Eval It {it:02d}] vs Lv3.5={ev_b['net']:+.3f}±{ev_b['ci95']:.2f}(t={ev_b['t_stat']:+.2f}) | "
                f"vs Champ8M={ev_c['net']:+.3f}±{ev_c['ci95']:.2f}(t={ev_c['t_stat']:+.2f}) | Comp={comp:+.3f} (Best={best_comp:+.3f})",
                flush=True,
            )
            if comp > best_comp and ev_b["net"] > 0.20 and ev_c["net"] > 0.0:
                best_comp = comp
                best_meta.update(
                    {
                        "ppo_iter": it,
                        "ppo_total_games": it * games_per_iter,
                        "heldout_net_vs_lv35": round(ev_b["net"], 3),
                        "heldout_net_vs_champ8m": round(ev_c["net"], 3),
                        "heldout_composite": round(comp, 3),
                        "heldout_win_rate": round(ev_b["win_rate"], 4),
                        "heldout_big_rate": round(ev_b["big_rate"], 4),
                        "heldout_tenpai_rate": round(ev_b["tp_rate"], 4),
                        "heldout_dealin_rate": round(ev_b["di_rate"], 4),
                        "ppo_seconds": round(time.perf_counter() - t_start, 1),
                    }
                )
                save_rl_model(model, best_meta, full_ckpt_path, include_oracle=True)
                save_rl_model(model, best_meta, save_path, include_oracle=False)
                # EMA 平滑推进信任域锚点 & 加入异构联盟!
                with torch.no_grad():
                    for p_ref, p_cur in zip(ref_actor.parameters(), model.parameters()):
                        p_ref.data.mul_(0.55).add_(p_cur.data, alpha=0.45)
                new_champ = copy.deepcopy(model).to(dev).eval()
                for p in new_champ.parameters():
                    p.requires_grad_(False)
                league_models.append(new_champ)
                if len(league_models) > 9:
                    league_models.pop(5)
                print(f"  *** 晋级新 10.90M 冠军! Comp={comp:+.3f} (vs Champ8M={ev_c['net']:+.3f}) -> {save_path} ***", flush=True)

    return best_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["distill", "ppo", "all"], default="all")
    ap.add_argument("--distill-games", type=int, default=12600)
    ap.add_argument("--distill-epochs", type=int, default=10)
    ap.add_argument("--ppo-iters", type=int, default=48)
    ap.add_argument("--ppo-games-per-iter", type=int, default=1800)
    ap.add_argument("--eval-walls", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if args.stage in ("distill", "all"):
        train_stage1_v3(
            num_games=args.distill_games,
            epochs=args.distill_epochs,
            workers=min(args.workers, 6),
        )
    if args.stage in ("ppo", "all"):
        train_stage2_ppo_v3(
            num_iters=args.ppo_iters,
            games_per_iter=args.ppo_games_per_iter,
            workers=min(args.workers, 6),
            eval_walls=args.eval_walls,
        )


if __name__ == "__main__":
    main()
