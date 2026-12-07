"""RX 7900 XTX (ROCm/CUDA) 8.05M Suphx-V2 两阶段深度强化学习训练管线 (ExIt + Dense-Aux Oracle-PPO).

核心升级 (相对 V1 3.63M):
  1. 8.05M 10层×256维×8头 27-Token 麻将 Transformer (`GuiyangSuphxNetV2`, 64ch + 88g 公开特征 + 目标牌直连特殊头);
  2. Super-Teacher ExIt 阶段-1 蒸馏:
     - 用已验证的 3.63M RL-V2 (GPU 批量推理) + Lv3.5 精确解析 EV 集成作为超强教师,
       并在关键战术分歧 (碰/杠/听牌/EV与RL意见不一致) 上启动 16 世界 CRN PIMC 专家前瞻 (Expert Iteration) 精修软策略目标!
     - 同步采集三家真实暗牌/听张/向听稠密读牌监督标签 (`opp_tile[27,6]`, `opp_glob[6]`) + 48维升级版 Oracle Critic 标签!
  3. 阶段-2 大规模稳健版 Oracle-Critic + 稠密读牌辅助 PPO (160,000+ 局 / ~500 万决策步):
     - 配对复式同墙采样消除起手牌运方差;
     - 仅晋级冠军 PFSP 联盟池 (含永久陪练 3.63M RL-V2 冠军 + 历代 8.05M 晋级冠军) + 强异构对手;
     - 全程保持稠密读牌辅助监督 (每步 ~165 bit 精确读牌信号直灌 10 层 Transformer 骨干, 推理 100% 零作弊!);
     - 1,600 局双对手严格留出晋级门控 (800g vs 3×Lv3.5 + 800g vs 3×RL-V2冠军).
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

from ..engine import ACT_DIANDOU, ACT_MENDOU, ACT_PAPODOU, ACT_PONG, ACT_RON, ACT_ZIMO, Action, GuiyangGame
from ..rules import GuiyangRules
from .ev_engine import GuiyangExpertEVAI
from .neural_net import NUM_ACTIONS, action_to_index
from .pimc_search import PIMCSearcher
from .rl_net import (
    DEFAULT_RL_MODEL_PATH,
    ORACLE_V2_GLOBAL_FEATURES,
    ORACLE_V2_SPATIAL_CHANNELS,
    RL_V2_GLOBAL_FEATURES,
    RL_V2_SPATIAL_CHANNELS,
    GuiyangSuphxNetV2,
    encode_obs_for_model,
    encode_oracle_state_v2,
    encode_rl_obs,
    encode_rl_obs_v2,
    load_rl_model,
    save_rl_model,
)

CACHE_DIR = DEFAULT_RL_MODEL_PATH.parent / "rl_cache"
CKPT_DIR = DEFAULT_RL_MODEL_PATH.parent / "rl_checkpoints"
TOP_K_SPARSE = 8


def _get_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _compute_opp_read_loss(
    opp_tile_lg: torch.Tensor,
    opp_glob_out: torch.Tensor,
    opp_tile_tgt: torch.Tensor,
    opp_glob_tgt: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """计算稠密读牌辅助监督损失 (3家听张 + 3家暗持 + 3家听牌 + 3家向听).

    opp_tile_lg : [B, 27, 6] -> 0..2 = opp_waits logits, 3..5 = opp_holds logits
    opp_glob_out: [B, 6]     -> 0..2 = opp_tenpai logits, 3..5 = opp_shanten pred
    """
    wait_lg = opp_tile_lg[:, :, 0:3].float()
    hold_lg = opp_tile_lg[:, :, 3:6].float()
    wait_tg = opp_tile_tgt[:, :, 0:3].float()
    hold_tg = opp_tile_tgt[:, :, 3:6].float()

    tp_lg = opp_glob_out[:, 0:3].float()
    sh_pr = opp_glob_out[:, 3:6].float()
    tp_tg = opp_glob_tgt[:, 0:3].float()
    sh_tg = opp_glob_tgt[:, 3:6].float()

    # 听张极其稀疏 (~2-3% 正样本), 使用 pos_weight=10.0 迫使网络精准捕获点炮危张!
    pos_w = torch.tensor(10.0, device=wait_lg.device, dtype=torch.float32)
    loss_wait = F.binary_cross_entropy_with_logits(wait_lg, wait_tg, pos_weight=pos_w)
    loss_hold = F.binary_cross_entropy_with_logits(hold_lg, hold_tg)
    loss_tp = F.binary_cross_entropy_with_logits(tp_lg, tp_tg)
    loss_sh = F.smooth_l1_loss(sh_pr, sh_tg, beta=0.25)

    total = 0.45 * loss_wait + 0.30 * loss_hold + 0.45 * loss_tp + 0.35 * loss_sh
    with torch.no_grad():
        tp_acc = float(((torch.sigmoid(tp_lg) >= 0.5) == (tp_tg >= 0.5)).float().mean().item())
        hold_acc = float(((torch.sigmoid(hold_lg) >= 0.5) == (hold_tg >= 0.5)).float().mean().item())
    return total, {"tp_acc": tp_acc, "hold_acc": hold_acc}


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


# =====================================================================
# 阶段 1: Super-Teacher ExIt 数据生成 (GPU RL-V2 + Lv3.5 + 选择性 CRN PIMC!)
# =====================================================================


def _distill_v2_worker(
    conn,
    worker_id: int,
    n_games: int,
    base_seed: int,
    conc_games: int = 20,
) -> None:
    """CPU 环境进程: 并发推进对局, 由主进程 GPU 提供 RL-V2 教师先验,
    本地结合 Lv3.5 解析 EV 与选择性 16-世界 CRN PIMC 构造 ExIt 超强软标签!
    """
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    from .style_bots import BigHandSniperBot, IronDefenseBot, RushMeldBot

    rng = random.Random(base_seed ^ (worker_id * 2654435761))
    ev_ai = GuiyangExpertEVAI(use_neural_opp=True, load_tuned=True)
    leaf_ai = GuiyangExpertEVAI(use_neural_opp=False, load_tuned=True)
    searcher = PIMCSearcher(seed=base_seed + worker_id * 97, max_plies=20, parallel_workers=1)
    style_bots = [RushMeldBot(), BigHandSniperBot(), IronDefenseBot()]
    rules = GuiyangRules.preset_standard()

    # 排程:
    #   22% ExIt PIMC 精修对局 (对关键分歧启动 16 世界 CRN PIMC 前瞻!)
    #   33% RL-V2 + Lv3.5 强强集成对局
    #   25% RL-V2 vs 异构风格强敌 (防过拟合 & 强读牌多样性)
    #   20% RL-V2 纯镜像 (温和探索, 学会读顶级 RL 对手的手牌!)
    n_exit = max(1, int(round(n_games * 0.22)))
    n_ens = int(round(n_games * 0.33))
    n_style = int(round(n_games * 0.25))
    n_mir = max(0, n_games - n_exit - n_ens - n_style)
    # 将含 PIMC/EV 的较重对局前置, 纯镜像殿后, 彻底消除尾部空闲!
    schedule = (["exit"] * n_exit) + (["ens"] * n_ens) + (["style"] * n_style) + (["mir"] * n_mir)

    tok_out: List[np.ndarray] = []
    gl_out: List[np.ndarray] = []
    mk_out: List[np.ndarray] = []
    otok_out: List[np.ndarray] = []
    ogl_out: List[np.ndarray] = []
    otile_out: List[np.ndarray] = []
    oglob_out: List[np.ndarray] = []
    pi_idx_out: List[np.ndarray] = []
    pi_prb_out: List[np.ndarray] = []
    val_out: List[float] = []
    aux_out: List[List[int]] = []
    gid_out: List[int] = []

    spawned = 0
    pimc_calls = 0

    def _make_game() -> Optional[Dict[str, Any]]:
        nonlocal spawned
        if spawned >= len(schedule):
            return None
        gtype = schedule[spawned]
        gid = worker_id * 100000 + spawned
        s = base_seed + spawned * 1009 + worker_id * 31
        spawned += 1
        g = GuiyangGame(rules=rules, dealer=spawned % 4, seed=s)
        g.record_history = False

        # seat_role: "record" (采样并记录超强教师标签), "rl_opp" (GPU RL-V2), "ev_opp" (Lv3.5), "style_0/1/2"
        if gtype == "exit":
            roles = ["record", "record", "rl_opp", "ev_opp"]
            rng.shuffle(roles)
        elif gtype == "ens":
            roles = ["record", "record", "record", "ev_opp"]
            rng.shuffle(roles)
        elif gtype == "style":
            b1 = f"style_{rng.randrange(3)}"
            b2 = f"style_{rng.randrange(3)}"
            roles = ["record", "record", b1, b2]
            rng.shuffle(roles)
        else:
            roles = ["record", "record", "record", "record"]

        return {
            "gid": gid,
            "gtype": gtype,
            "game": g,
            "roles": roles,
            "buf": {p: [] for p in range(4) if roles[p] == "record"},
        }

    active: List[Dict[str, Any]] = []
    for _ in range(min(conc_games, len(schedule))):
        it = _make_game()
        if it is not None:
            active.append(it)

    while active:
        gpu_reqs = []  # (item, p, obs, is_record, tok_v1, gl_v1, mk_v1)
        finished = []

        for item in active:
            g: GuiyangGame = item["game"]
            roles: List[str] = item["roles"]
            while not g.is_finished:
                act_ps = g.active_players()
                if not act_ps:
                    break
                paused = False
                for p in list(act_ps):
                    obs = g.get_observation(p)
                    legal = obs.legal_actions
                    if len(legal) == 1:
                        g.step(p, legal[0])
                        if g.is_finished:
                            break
                        continue
                    role = roles[p]
                    if role == "ev_opp":
                        g.step(p, ev_ai.choose_action(obs))
                        if g.is_finished:
                            break
                    elif role.startswith("style_"):
                        bidx = int(role.split("_")[1])
                        g.step(p, style_bots[bidx].choose_action(obs))
                        if g.is_finished:
                            break
                    else:
                        # record 或 rl_opp 都需要 GPU 端 RL-V2 (V1特征) 推理!
                        t1, g1, m1 = encode_rl_obs(obs)
                        gpu_reqs.append((item, p, obs, role == "record", t1, g1, m1))
                        paused = True
                        break
                if paused:
                    break
            if g.is_finished:
                finished.append(item)

        if finished:
            for item in finished:
                active.remove(item)
                g = item["game"]
                st = g.settlement
                if st is not None:
                    dealt_in_set = {
                        tr.from_player
                        for tr in st.transfers
                        if tr.category == "hu" and ("自摸" not in tr.label and "杠上开花" not in tr.label)
                    }
                    winner_set = set(st.winners)
                    tenpai_set = set(st.tenpai_players)
                    gid = item["gid"]
                    for p, recs in item["buf"].items():
                        delta = max(-65.0, min(65.0, float(st.deltas[p]))) / 10.0
                        aux_row = [1 if p in winner_set else 0, 1 if p in tenpai_set else 0, 1 if p in dealt_in_set else 0]
                        for tok2, gl2, mk2, otok, ogl, otile, oglob, pidx, pprb in recs:
                            tok_out.append(tok2)
                            gl_out.append(gl2)
                            mk_out.append(mk2)
                            otok_out.append(otok)
                            ogl_out.append(ogl)
                            otile_out.append(otile)
                            oglob_out.append(oglob)
                            pi_idx_out.append(pidx)
                            pi_prb_out.append(pprb)
                            val_out.append(delta)
                            aux_out.append(aux_row)
                            gid_out.append(gid)
                nxt = _make_game()
                if nxt is not None:
                    active.append(nxt)

        if gpu_reqs:
            t1s = np.stack([r[4] for r in gpu_reqs], axis=0).astype(np.float16)
            g1s = np.stack([r[5] for r in gpu_reqs], axis=0).astype(np.float16)
            m1s = np.stack([r[6] for r in gpu_reqs], axis=0).astype(np.uint8)
            conn.send(("rl_infer", t1s, g1s, m1s))
            probs_batch = conn.recv()  # float32 [N, 113]

            for i, (item, p, obs, is_rec, _, _, mk1) in enumerate(gpu_reqs):
                rl_p = probs_batch[i].astype(np.float64)
                legal = obs.legal_actions
                if not is_rec:
                    # 陪练对手: 温和温度 T=0.55 增加状态覆盖面
                    l_idx = [action_to_index(a) for a in legal]
                    lp = np.array([max(1e-8, rl_p[k]) for k in l_idx], dtype=np.float64)
                    lg = np.log(lp) / 0.55
                    lg -= lg.max()
                    w = np.exp(lg)
                    w /= w.sum()
                    chosen = legal[int(rng.choices(range(len(legal)), weights=w.tolist(), k=1)[0])]
                    item["game"].step(p, chosen)
                    continue

                # ---- 记录 Super-Teacher ExIt 样本! ----
                # 1) 构造 100% 公开 V2 特征 + 仅训练期 Oracle 与稠密读牌目标
                tok2, gl2, mk2 = encode_rl_obs_v2(obs)
                otok, ogl, otile, oglob = encode_oracle_state_v2(item["game"], p)

                # 2) 组合超强教师分布:
                gtype = item["gtype"]
                if gtype == "mir":
                    # 纯镜像对局: 100% RL-V2 软分布 (保留高置信度大牌/防守分布)
                    final_p = rl_p.copy()
                else:
                    evals = ev_ai.analyze(obs)
                    profiles = ev_ai.last_profiles if ev_ai.last_profiles is not None else ev_ai.opp_model.analyze_all(obs)
                    ev_p = np.zeros(NUM_ACTIONS, dtype=np.float64)
                    max_e = evals[0].total_ev
                    for e in evals:
                        ev_p[action_to_index(e.action)] = math.exp(max(-12.0, (e.total_ev - max_e) / 1.35))
                    ev_s = ev_p.sum()
                    if ev_s > 0:
                        ev_p /= ev_s
                    else:
                        ev_p = rl_p.copy()

                    rl_top_a = max(legal, key=lambda a: rl_p[action_to_index(a)])
                    ev_top_a = evals[0].action

                    # ExIt 专家前瞻精修: 仅在 exit 局的关键战术分歧上启动 16 世界 CRN PIMC!
                    used_pimc = False
                    if (
                        gtype == "exit"
                        and ev_top_a.kind not in (ACT_ZIMO, ACT_RON)
                        and rl_top_a.kind not in (ACT_ZIMO, ACT_RON)
                        and (
                            obs.phase in ("claim_discard", "claim_qianggang")
                            or any(a.kind in (ACT_MENDOU, ACT_PAPODOU) for a in legal)
                            or (rl_top_a != ev_top_a and obs.wall_remaining <= 34)
                            or (len(evals) >= 2 and (evals[0].total_ev - evals[1].total_ev) < 1.5 and obs.wall_remaining <= 28)
                        )
                    ):
                        # 汇集 EV Top-3 与 RL Top-2 作为 PIMC 裁决候选集
                        cands: List[Action] = []
                        for a_c in [ev_top_a, rl_top_a] + [e.action for e in evals[:3]]:
                            if a_c not in cands:
                                cands.append(a_c)
                            if len(cands) >= 4:
                                break
                        if len(cands) >= 2:
                            rmap = searcher.evaluate_candidates(obs, cands, profiles, num_worlds=16, leaf_ai=leaf_ai)
                            valid_c = [a for a in cands if a in rmap and rmap[a].num_worlds >= 4]
                            if len(valid_c) >= 2:
                                pimc_calls += 1
                                pimc_p = np.zeros(NUM_ACTIONS, dtype=np.float64)
                                mr = max(rmap[a].mean_score for a in valid_c)
                                for a in valid_c:
                                    pimc_p[action_to_index(a)] = math.exp(max(-10.0, (rmap[a].mean_score - mr) / 2.2))
                                pimc_p /= max(1e-8, pimc_p.sum())
                                # 0.48 RL-V2 + 0.24 Lv3.5 + 0.28 CRN-PIMC 专家前瞻三柱融合目标!
                                final_p = 0.48 * rl_p + 0.24 * ev_p + 0.28 * pimc_p
                                used_pimc = True

                    if not used_pimc:
                        # 0.62 RL-V2 + 0.38 Lv3.5 强强集成软标签
                        final_p = 0.62 * rl_p + 0.38 * ev_p

                final_p *= mk2.astype(np.float64)
                fsum = final_p.sum()
                if fsum > 1e-8:
                    final_p /= fsum
                else:
                    final_p = mk2.astype(np.float64) / max(1.0, float(mk2.sum()))

                pidx, pprb = _pack_sparse_top8(final_p)
                item["buf"][p].append(
                    (
                        tok2.astype(np.float16),
                        gl2.astype(np.float16),
                        mk2.astype(np.uint8),
                        otok.astype(np.float16),
                        ogl.astype(np.float16),
                        otile.astype(np.uint8),
                        oglob.astype(np.float16),
                        pidx,
                        pprb,
                    )
                )

                # 执行动作: 88% 贪心走最优集成教师 + 12% 按软分布探索 (提升状态多样性!)
                if rng.random() < 0.88:
                    best_i = int(np.argmax(final_p))
                    chosen = next((a for a in legal if action_to_index(a) == best_i), legal[0])
                else:
                    l_idx = [action_to_index(a) for a in legal]
                    ws = [max(1e-6, float(final_p[k])) for k in l_idx]
                    chosen = legal[int(rng.choices(range(len(legal)), weights=ws, k=1)[0])]
                item["game"].step(p, chosen)

    payload = {
        "tok": np.stack(tok_out, axis=0),
        "gl": np.stack(gl_out, axis=0),
        "mk": np.stack(mk_out, axis=0),
        "otok": np.stack(otok_out, axis=0),
        "ogl": np.stack(ogl_out, axis=0),
        "otile": np.stack(otile_out, axis=0),
        "oglob": np.stack(oglob_out, axis=0),
        "pi_idx": np.stack(pi_idx_out, axis=0),
        "pi_prb": np.stack(pi_prb_out, axis=0),
        "val": np.array(val_out, dtype=np.float32),
        "aux": np.array(aux_out, dtype=np.uint8),
        "gid": np.array(gid_out, dtype=np.int32),
        "pimc_calls": pimc_calls,
    }
    conn.send(("done", payload))
    conn.close()


@torch.no_grad()
def generate_distill_v2_dataset(
    num_games: int = 12000,
    workers: int = 6,
    teacher_rl_path: Path = CKPT_DIR / "ppo_v2_actor.pt",
    cache_path: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    if cache_path is not None and cache_path.exists():
        print(f"[Stage1-V2] 加载缓存 ExIt 数据集: {cache_path}", flush=True)
        z = np.load(str(cache_path))
        return {k: z[k] for k in z.files}

    dev = _get_device(True)
    use_bf16 = dev.type == "cuda"
    if not teacher_rl_path.exists():
        teacher_rl_path = DEFAULT_RL_MODEL_PATH
    tb = load_rl_model(teacher_rl_path, device=str(dev), load_oracle=False)
    if tb is None:
        raise FileNotFoundError(f"无法加载 RL-V2 教师模型: {teacher_rl_path}")
    teacher_rl, _ = tb
    teacher_rl.eval()

    t0 = time.perf_counter()
    workers = min(workers, 6)
    per_w = [num_games // workers + (1 if i < num_games % workers else 0) for i in range(workers)]
    print(
        f"[Stage1-V2] 启动 {workers} 进程 + RX 7900 XTX GPU 教师服务生成 {num_games:,} 局 Super-Teacher ExIt 样本...",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    procs = []
    conns = []
    for wi, ng in enumerate(per_w):
        if ng <= 0:
            continue
        p_c, c_c = ctx.Pipe()
        proc = ctx.Process(target=_distill_v2_worker, args=(c_c, wi, ng, 3100001 + wi * 100003, 20))
        proc.start()
        c_c.close()
        procs.append(proc)
        conns.append(p_c)

    alive = set(range(len(conns)))
    parts: List[Dict[str, Any]] = []
    tot_pimc = 0

    while alive:
        ready = mp.connection.wait([conns[i] for i in alive], timeout=0.04)
        if not ready:
            continue
        reqs = []
        for rc in ready:
            wi = conns.index(rc)
            msg = rc.recv()
            if msg[0] == "done":
                d = msg[1]
                tot_pimc += int(d.pop("pimc_calls", 0))
                parts.append(d)
                rc.close()
                alive.remove(wi)
            else:
                reqs.append((wi, msg[1], msg[2], msg[3]))

        if reqs:
            t1_cat = np.concatenate([r[1] for r in reqs], axis=0)
            g1_cat = np.concatenate([r[2] for r in reqs], axis=0)
            m1_cat = np.concatenate([r[3] for r in reqs], axis=0)
            tok_t = torch.from_numpy(t1_cat).to(dev).float()
            gl_t = torch.from_numpy(g1_cat).to(dev).float()
            mk_t = torch.from_numpy(m1_cat).to(dev).float()
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = teacher_rl.forward_actor(tok_t, gl_t, mk_t)
            probs = F.softmax(logits.float().masked_fill(mk_t < 0.5, -1e9), dim=-1).cpu().numpy()
            off = 0
            for wi, t_i, _, _ in reqs:
                n_i = len(t_i)
                conns[wi].send(probs[off : off + n_i])
                off += n_i

    for p in procs:
        p.join()

    keys = ["tok", "gl", "mk", "otok", "ogl", "otile", "oglob", "pi_idx", "pi_prb", "val", "aux", "gid"]
    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
    dt = time.perf_counter() - t0
    print(
        f"[Stage1-V2] 采样完成: {len(merged['val']):,} 条决策样本 ({num_games:,} 局, 含 {tot_pimc:,} 次 CRN-PIMC 专家前瞻精修, 耗时 {dt:.1f}s)",
        flush=True,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(cache_path), **merged)
        print(f"[Stage1-V2] 已缓存至 {cache_path} ({cache_path.stat().st_size / 1e9:.2f} GB)", flush=True)
    return merged


def train_stage1_v2(
    num_games: int = 12000,
    epochs: int = 16,
    batch_size: int = 1024,
    lr: float = 1.0e-3,
    workers: int = 6,
    save_path: Path = CKPT_DIR / "v3_8m_stage1.pt",
    use_cache: bool = True,
) -> Tuple[GuiyangSuphxNetV2, Dict[str, Any]]:
    cache_path = (CACHE_DIR / f"distill_v2_{num_games}g.npz") if use_cache else None
    data = generate_distill_v2_dataset(num_games=num_games, workers=workers, cache_path=cache_path)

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
    print(
        f"[Stage1-V2] 设备={dev} (BF16={use_bf16}) | 训练={len(tr_idx):,} 验证={len(va_idx):,} (按局严格隔离)",
        flush=True,
    )

    model = GuiyangSuphxNetV2(use_oracle=True).to(dev)
    n_act = sum(p.numel() for k, p in model.named_parameters() if not k.startswith("oracle_"))
    n_ora = sum(p.numel() for k, p in model.named_parameters() if k.startswith("oracle_"))
    print(f"[Stage1-V2] 网络规模: Actor={n_act/1e6:.2f}M | OracleCritic={n_ora/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.04)

    def _scatter_pi(pi_idx_t: torch.Tensor, pi_prb_t: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((pi_idx_t.size(0), NUM_ACTIONS), device=dev, dtype=torch.float32)
        out.scatter_add_(1, pi_idx_t.long(), pi_prb_t.float())
        return out / out.sum(dim=1, keepdim=True).clamp_min(1e-8)

    best_top1 = -1.0
    best_sd = None
    best_metrics: Dict[str, Any] = {}
    t_train = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx)
        tr_loss_s = 0.0
        n_b = 0
        t_ep = time.perf_counter()

        for start in range(0, len(perm), batch_size):
            b = perm[start : start + batch_size]
            tok = torch.from_numpy(data["tok"][b]).to(dev, non_blocking=True).float()
            gl = torch.from_numpy(data["gl"][b]).to(dev, non_blocking=True).float()
            mk = torch.from_numpy(data["mk"][b]).to(dev, non_blocking=True).float()
            otok = torch.from_numpy(data["otok"][b]).to(dev, non_blocking=True).float()
            ogl = torch.from_numpy(data["ogl"][b]).to(dev, non_blocking=True).float()
            otile = torch.from_numpy(data["otile"][b]).to(dev, non_blocking=True).float()
            oglob = torch.from_numpy(data["oglob"][b]).to(dev, non_blocking=True).float()
            val = torch.from_numpy(data["val"][b]).to(dev, non_blocking=True)
            aux = torch.from_numpy(data["aux"][b]).to(dev, non_blocking=True).float()
            pi_t = _scatter_pi(
                torch.from_numpy(data["pi_idx"][b]).to(dev, non_blocking=True),
                torch.from_numpy(data["pi_prb"][b]).to(dev, non_blocking=True),
            )

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, v_pub, aux_lg, v_ora, opp_t_lg, opp_g_out = model.forward_train(tok, gl, mk, otok, ogl)

            log_p = F.log_softmax(logits.float(), dim=-1)
            loss_pi = -(pi_t * log_p).sum(dim=-1).mean()
            loss_vp = F.smooth_l1_loss(v_pub.float(), val, beta=0.5)
            loss_vo = F.smooth_l1_loss(v_ora.float(), val, beta=0.5)
            loss_ax = F.binary_cross_entropy_with_logits(aux_lg.float(), aux)
            loss_opp, _ = _compute_opp_read_loss(opp_t_lg, opp_g_out, otile, oglob)

            loss = loss_pi + 0.35 * loss_vp + 0.70 * loss_vo + 0.20 * loss_ax + 0.35 * loss_opp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_s += float(loss.item())
            n_b += 1

        sched.step()

        model.eval()
        top1_ok = top3_ok = n_va = 0
        vp_err = vo_err = 0.0
        opp_tp_sum = opp_hold_sum = 0.0
        n_va_b = 0
        with torch.no_grad():
            for start in range(0, len(va_idx), batch_size * 2):
                b = va_idx[start : start + batch_size * 2]
                tok = torch.from_numpy(data["tok"][b]).to(dev).float()
                gl = torch.from_numpy(data["gl"][b]).to(dev).float()
                mk = torch.from_numpy(data["mk"][b]).to(dev).float()
                otok = torch.from_numpy(data["otok"][b]).to(dev).float()
                ogl = torch.from_numpy(data["ogl"][b]).to(dev).float()
                otile = torch.from_numpy(data["otile"][b]).to(dev).float()
                oglob = torch.from_numpy(data["oglob"][b]).to(dev).float()
                val = torch.from_numpy(data["val"][b]).to(dev)
                target_best = torch.from_numpy(data["pi_idx"][b, 0].astype(np.int64)).to(dev)

                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits, v_pub, _, v_ora, opp_t_lg, opp_g_out = model.forward_train(tok, gl, mk, otok, ogl)
                top3 = torch.topk(logits.float(), k=3, dim=-1).indices
                top1_ok += int((top3[:, 0] == target_best).sum().item())
                top3_ok += int((top3 == target_best.unsqueeze(1)).any(dim=1).sum().item())
                vp_err += float((v_pub.float() - val).abs().sum().item()) * 10.0
                vo_err += float((v_ora.float() - val).abs().sum().item()) * 10.0
                _, omet = _compute_opp_read_loss(opp_t_lg, opp_g_out, otile, oglob)
                opp_tp_sum += omet["tp_acc"]
                opp_hold_sum += omet["hold_acc"]
                n_va += len(b)
                n_va_b += 1

        t1 = top1_ok / max(1, n_va)
        t3 = top3_ok / max(1, n_va)
        mae_pub = vp_err / max(1, n_va)
        mae_ora = vo_err / max(1, n_va)
        otp = opp_tp_sum / max(1, n_va_b)
        ohold = opp_hold_sum / max(1, n_va_b)

        if t1 > best_top1:
            best_top1 = t1
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "stage": "v3_8m_stage1_exit",
                "num_games": num_games,
                "num_samples": int(len(data["val"])),
                "val_top1": round(t1, 4),
                "val_top3": round(t3, 4),
                "val_pub_mae": round(mae_pub, 3),
                "val_oracle_mae": round(mae_ora, 3),
                "val_opp_tenpai_acc": round(otp, 4),
                "val_opp_hold_acc": round(ohold, 4),
                "train_seconds": round(time.perf_counter() - t_train, 1),
            }

        print(
            f"  [Ep {ep:02d}/{epochs}] loss={tr_loss_s/max(1,n_b):.4f} | "
            f"Top1={t1*100:.2f}% Top3={t3*100:.2f}% | "
            f"PubMAE={mae_pub:.2f} vs OracleMAE={mae_ora:.2f} | "
            f"OppTP={otp*100:.1f}% OppHold={ohold*100:.1f}% ({time.perf_counter()-t_ep:.1f}s)",
            flush=True,
        )

    assert best_sd is not None
    model.load_state_dict(best_sd)
    save_rl_model(model, best_metrics, path=save_path, include_oracle=True)
    save_rl_model(model, best_metrics, path=CKPT_DIR / "v3_8m_stage1_actor.pt", include_oracle=False)
    print(f"[Stage1-V2] 最优 8.05M ExIt 初始模型已保存至 {save_path} | {best_metrics}", flush=True)
    return model, best_metrics


# =====================================================================
# 跨架构极速 GPU 批量评估器 (支持 V2 8.05M vs 3× Lv3.5 与 V2 8.05M vs 3× V1/V2 冠军!)
# =====================================================================


def _eval_v2_vs_bot_worker(conn, seeds: List[int], opp_key: str) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    opp_ai = GuiyangExpertEVAI(use_neural_opp=(opp_key == "lv3_v2"), load_tuned=True)
    rules = GuiyangRules.preset_standard()
    jobs = [(s, seat) for s in seeds for seat in range(4)]
    ptr = 0
    active: List[Dict[str, Any]] = []
    results: Dict[int, List[float]] = {s: [] for s in seeds}
    wins = zimos = big_wins = tenpais = dealins = pongs = games_done = 0

    def _spawn():
        nonlocal ptr
        if ptr >= len(jobs):
            return None
        s, seat = jobs[ptr]
        ptr += 1
        g = GuiyangGame(rules=rules, dealer=s % 4, seed=s)
        g.record_history = False
        return {"seed": s, "seat": seat, "game": g, "pongs": 0}

    for _ in range(min(18, len(jobs))):
        it = _spawn()
        if it is not None:
            active.append(it)

    while active:
        reqs = []
        done_list = []
        for item in active:
            g = item["game"]
            seat = item["seat"]
            while not g.is_finished:
                act_ps = g.active_players()
                if not act_ps:
                    break
                need_gpu = False
                for p in list(act_ps):
                    obs = g.get_observation(p)
                    if len(obs.legal_actions) == 1:
                        g.step(p, obs.legal_actions[0])
                        if g.is_finished:
                            break
                        continue
                    if p != seat:
                        g.step(p, opp_ai.choose_action(obs))
                        if g.is_finished:
                            break
                    else:
                        tok, gl, mk = encode_rl_obs_v2(obs)
                        reqs.append((item, p, obs.legal_actions, tok, gl, mk))
                        need_gpu = True
                        break
                if need_gpu:
                    break
            if g.is_finished:
                done_list.append(item)

        for item in done_list:
            active.remove(item)
            g = item["game"]
            seat = item["seat"]
            st = g.settlement
            if st is not None:
                results[item["seed"]].append(float(st.deltas[seat]))
                games_done += 1
                pongs += item["pongs"]
                if seat in st.winners:
                    wins += 1
                    if any(tr.category == "hu" and tr.to_player == seat and ("自摸" in tr.label or "杠上开花" in tr.label) for tr in st.transfers):
                        zimos += 1
                    if any(tr.category == "hu" and tr.to_player == seat and any(b in tr.label for b in ("大对子", "单吊", "七对", "清一色", "龙七对", "清大对", "清单吊", "清七对", "清龙背")) for tr in st.transfers):
                        big_wins += 1
                if seat in st.tenpai_players:
                    tenpais += 1
                if any(tr.category == "hu" and tr.from_player == seat and "自摸" not in tr.label and "杠上开花" not in tr.label for tr in st.transfers):
                    dealins += 1
            nxt = _spawn()
            if nxt is not None:
                active.append(nxt)

        if reqs:
            conn.send(("infer", np.stack([r[3] for r in reqs]).astype(np.float16), np.stack([r[4] for r in reqs]).astype(np.float16), np.stack([r[5] for r in reqs]).astype(np.uint8)))
            idxs = conn.recv()
            for (item, p, legal, _, _, _), a_i in zip(reqs, idxs):
                act = next((a for a in legal if action_to_index(a) == int(a_i)), legal[0])
                if act.kind == "pong":
                    item["pongs"] += 1
                item["game"].step(p, act)

    wm = [sum(v) / len(v) for v in results.values() if v]
    conn.send(("done", {"wall_means": wm, "games": games_done, "wins": wins, "zimos": zimos, "big_wins": big_wins, "tenpais": tenpais, "dealins": dealins, "pongs": pongs}))
    conn.close()


@torch.no_grad()
def evaluate_v2_vs_bot_gpu(
    model: GuiyangSuphxNetV2,
    dev: torch.device,
    opp_key: str = "lv3_v2",
    n_walls: int = 200,
    base_seed: int = 777001,
    workers: int = 6,
) -> Dict[str, float]:
    t0 = time.perf_counter()
    model.eval()
    use_bf16 = dev.type == "cuda"
    seeds = [base_seed + i * 997 for i in range(n_walls)]
    chunks = [c for c in (seeds[i::workers] for i in range(workers)) if c]
    ctx = mp.get_context("spawn")
    procs, conns = [], []
    for c in chunks:
        pc, cc = ctx.Pipe()
        pr = ctx.Process(target=_eval_v2_vs_bot_worker, args=(cc, c, opp_key))
        pr.start()
        cc.close()
        procs.append(pr)
        conns.append(pc)

    alive = set(range(len(conns)))
    all_wm: List[float] = []
    tot = {"games": 0, "wins": 0, "zimos": 0, "big_wins": 0, "tenpais": 0, "dealins": 0, "pongs": 0}
    while alive:
        ready = mp.connection.wait([conns[i] for i in alive], timeout=0.05)
        if not ready:
            continue
        batch = []
        for rc in ready:
            wi = conns.index(rc)
            msg = rc.recv()
            if msg[0] == "done":
                d = msg[1]
                all_wm.extend(d["wall_means"])
                for k in tot:
                    tot[k] += d[k]
                rc.close()
                alive.remove(wi)
            else:
                batch.append((wi, msg[1], msg[2], msg[3]))
        if batch:
            tok_t = torch.from_numpy(np.concatenate([x[1] for x in batch], axis=0)).to(dev).float()
            gl_t = torch.from_numpy(np.concatenate([x[2] for x in batch], axis=0)).to(dev).float()
            mk_t = torch.from_numpy(np.concatenate([x[3] for x in batch], axis=0)).to(dev).float()
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = model.forward_actor(tok_t, gl_t, mk_t)
            acts = logits.float().argmax(dim=-1).cpu().numpy()
            off = 0
            for wi, ti, _, _ in batch:
                conns[wi].send(acts[off : off + len(ti)])
                off += len(ti)
    for pr in procs:
        pr.join()

    nw = max(1, len(all_wm))
    mean = sum(all_wm) / nw
    se = math.sqrt(sum((x - mean) ** 2 for x in all_wm) / max(1, nw - 1) / nw)
    g = max(1, tot["games"])
    return {
        "net": mean, "ci95": 1.96 * se, "t_stat": mean / se if se > 0 else 0.0,
        "win_rate": tot["wins"] / g, "zimo_rate": tot["zimos"] / g, "big_rate": tot["big_wins"] / g,
        "tenpai_rate": tot["tenpais"] / g, "dealin_rate": tot["dealins"] / g, "pongs_pg": tot["pongs"] / g,
        "games": tot["games"], "seconds": time.perf_counter() - t0,
    }


def _eval_v2_vs_any_rl_worker(conn, seeds: List[int], opp_is_v2: bool) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    rules = GuiyangRules.preset_standard()
    jobs = [(s, seat) for s in seeds for seat in range(4)]
    ptr = 0
    active: List[Dict[str, Any]] = []
    results: Dict[int, List[float]] = {s: [] for s in seeds}
    wins = zimos = big_wins = tenpais = dealins = pongs = games_done = 0

    def _spawn():
        nonlocal ptr
        if ptr >= len(jobs):
            return None
        s, seat = jobs[ptr]
        ptr += 1
        g = GuiyangGame(rules=rules, dealer=s % 4, seed=s)
        g.record_history = False
        return {"seed": s, "seat": seat, "game": g, "pongs": 0}

    for _ in range(min(24, len(jobs))):
        it = _spawn()
        if it is not None:
            active.append(it)

    while active:
        reqs_0, reqs_1 = [], []
        done_list = []
        for item in active:
            g = item["game"]
            seat = item["seat"]
            while not g.is_finished:
                act_ps = g.active_players()
                if not act_ps:
                    break
                need_gpu = False
                for p in list(act_ps):
                    obs = g.get_observation(p)
                    if len(obs.legal_actions) == 1:
                        g.step(p, obs.legal_actions[0])
                        if g.is_finished:
                            break
                        continue
                    if p == seat:
                        tok, gl, mk = encode_rl_obs_v2(obs)
                        reqs_0.append((item, p, obs.legal_actions, tok, gl, mk))
                    else:
                        tok, gl, mk = encode_rl_obs_v2(obs) if opp_is_v2 else encode_rl_obs(obs)
                        reqs_1.append((item, p, obs.legal_actions, tok, gl, mk))
                    need_gpu = True
                    break
                if need_gpu:
                    break
            if g.is_finished:
                done_list.append(item)

        for item in done_list:
            active.remove(item)
            g = item["game"]
            seat = item["seat"]
            st = g.settlement
            if st is not None:
                results[item["seed"]].append(float(st.deltas[seat]))
                games_done += 1
                pongs += item["pongs"]
                if seat in st.winners:
                    wins += 1
                    if any(tr.category == "hu" and tr.to_player == seat and ("自摸" in tr.label or "杠上开花" in tr.label) for tr in st.transfers):
                        zimos += 1
                    if any(tr.category == "hu" and tr.to_player == seat and any(b in tr.label for b in ("大对子", "单吊", "七对", "清一色", "龙七对", "清大对", "清单吊", "清七对", "清龙背")) for tr in st.transfers):
                        big_wins += 1
                if seat in st.tenpai_players:
                    tenpais += 1
                if any(tr.category == "hu" and tr.from_player == seat and "自摸" not in tr.label and "杠上开花" not in tr.label for tr in st.transfers):
                    dealins += 1
            nxt = _spawn()
            if nxt is not None:
                active.append(nxt)

        if reqs_0 or reqs_1:
            t0 = np.stack([r[3] for r in reqs_0]).astype(np.float16) if reqs_0 else np.zeros((0, 27, RL_V2_SPATIAL_CHANNELS), dtype=np.float16)
            g0 = np.stack([r[4] for r in reqs_0]).astype(np.float16) if reqs_0 else np.zeros((0, RL_V2_GLOBAL_FEATURES), dtype=np.float16)
            m0 = np.stack([r[5] for r in reqs_0]).astype(np.uint8) if reqs_0 else np.zeros((0, NUM_ACTIONS), dtype=np.uint8)
            c1 = RL_V2_SPATIAL_CHANNELS if opp_is_v2 else 52
            g1d = RL_V2_GLOBAL_FEATURES if opp_is_v2 else 64
            t1 = np.stack([r[3] for r in reqs_1]).astype(np.float16) if reqs_1 else np.zeros((0, 27, c1), dtype=np.float16)
            g1 = np.stack([r[4] for r in reqs_1]).astype(np.float16) if reqs_1 else np.zeros((0, g1d), dtype=np.float16)
            m1 = np.stack([r[5] for r in reqs_1]).astype(np.uint8) if reqs_1 else np.zeros((0, NUM_ACTIONS), dtype=np.uint8)
            conn.send(("infer", t0, g0, m0, t1, g1, m1))
            a0, a1 = conn.recv()
            for (item, p, legal, _, _, _), ai in zip(reqs_0, a0):
                act = next((a for a in legal if action_to_index(a) == int(ai)), legal[0])
                if act.kind == "pong":
                    item["pongs"] += 1
                item["game"].step(p, act)
            for (item, p, legal, _, _, _), ai in zip(reqs_1, a1):
                act = next((a for a in legal if action_to_index(a) == int(ai)), legal[0])
                item["game"].step(p, act)

    wm = [sum(v) / len(v) for v in results.values() if v]
    conn.send(("done", {"wall_means": wm, "games": games_done, "wins": wins, "zimos": zimos, "big_wins": big_wins, "tenpais": tenpais, "dealins": dealins, "pongs": pongs}))
    conn.close()


@torch.no_grad()
def evaluate_v2_vs_any_rl_gpu(
    model: GuiyangSuphxNetV2,
    opp_model: nn.Module,
    dev: torch.device,
    n_walls: int = 200,
    base_seed: int = 779001,
    workers: int = 6,
) -> Dict[str, float]:
    """跨代 GPU-vs-GPU 极速复式评测 (支持 8.05M V2 vs 3× 3.63M V1 冠军 或 3× 8.05M 历史锚点!)."""
    t0 = time.perf_counter()
    model.eval()
    opp_model.eval()
    opp_is_v2 = isinstance(opp_model, GuiyangSuphxNetV2)
    use_bf16 = dev.type == "cuda"
    seeds = [base_seed + i * 997 for i in range(n_walls)]
    chunks = [c for c in (seeds[i::workers] for i in range(workers)) if c]
    ctx = mp.get_context("spawn")
    procs, conns = [], []
    for c in chunks:
        pc, cc = ctx.Pipe()
        pr = ctx.Process(target=_eval_v2_vs_any_rl_worker, args=(cc, c, opp_is_v2))
        pr.start()
        cc.close()
        procs.append(pr)
        conns.append(pc)

    alive = set(range(len(conns)))
    all_wm: List[float] = []
    tot = {"games": 0, "wins": 0, "zimos": 0, "big_wins": 0, "tenpais": 0, "dealins": 0, "pongs": 0}
    while alive:
        ready = mp.connection.wait([conns[i] for i in alive], timeout=0.05)
        if not ready:
            continue
        batch = []
        for rc in ready:
            wi = conns.index(rc)
            msg = rc.recv()
            if msg[0] == "done":
                d = msg[1]
                all_wm.extend(d["wall_means"])
                for k in tot:
                    tot[k] += d[k]
                rc.close()
                alive.remove(wi)
            else:
                batch.append((wi, msg[1], msg[2], msg[3], msg[4], msg[5], msg[6]))
        if batch:
            t0_c = np.concatenate([x[1] for x in batch], axis=0)
            g0_c = np.concatenate([x[2] for x in batch], axis=0)
            m0_c = np.concatenate([x[3] for x in batch], axis=0)
            t1_c = np.concatenate([x[4] for x in batch], axis=0)
            g1_c = np.concatenate([x[5] for x in batch], axis=0)
            m1_c = np.concatenate([x[6] for x in batch], axis=0)
            a0 = np.zeros(len(t0_c), dtype=np.int64)
            a1 = np.zeros(len(t1_c), dtype=np.int64)
            if len(t0_c) > 0:
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg0, _, _ = model.forward_actor(torch.from_numpy(t0_c).to(dev).float(), torch.from_numpy(g0_c).to(dev).float(), torch.from_numpy(m0_c).to(dev).float())
                a0 = lg0.float().argmax(dim=-1).cpu().numpy()
            if len(t1_c) > 0:
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg1, _, _ = opp_model.forward_actor(torch.from_numpy(t1_c).to(dev).float(), torch.from_numpy(g1_c).to(dev).float(), torch.from_numpy(m1_c).to(dev).float())
                a1 = lg1.float().argmax(dim=-1).cpu().numpy()
            o0 = o1 = 0
            for wi, ti0, _, _, ti1, _, _ in batch:
                n0, n1 = len(ti0), len(ti1)
                conns[wi].send((a0[o0 : o0 + n0], a1[o1 : o1 + n1]))
                o0 += n0
                o1 += n1
    for pr in procs:
        pr.join()

    nw = max(1, len(all_wm))
    mean = sum(all_wm) / nw
    se = math.sqrt(sum((x - mean) ** 2 for x in all_wm) / max(1, nw - 1) / nw)
    g = max(1, tot["games"])
    return {
        "net": mean, "ci95": 1.96 * se, "t_stat": mean / se if se > 0 else 0.0,
        "win_rate": tot["wins"] / g, "zimo_rate": tot["zimos"] / g, "big_rate": tot["big_wins"] / g,
        "tenpai_rate": tot["tenpais"] / g, "dealin_rate": tot["dealins"] / g, "pongs_pg": tot["pongs"] / g,
        "games": tot["games"], "seconds": time.perf_counter() - t0,
    }


# =====================================================================
# 阶段 2: 8.05M 大规模稳健版 Oracle-Critic + 稠密读牌辅助 PPO
# =====================================================================


def _ppo_v2_rollout_worker(
    conn,
    worker_id: int,
    n_games: int,
    base_seed: int,
    league_is_v2: List[bool],
    conc_games: int = 28,
) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    from .style_bots import BigHandSniperBot, IronDefenseBot, RushMeldBot

    rng = random.Random(base_seed ^ (worker_id * 2654435761))
    lv35_ai = GuiyangExpertEVAI(use_neural_opp=True, load_tuned=True)
    style_bots = [lv35_ai, lv35_ai, lv35_ai, RushMeldBot(), BigHandSniperBot(), IronDefenseBot()]
    rules = GuiyangRules.preset_standard()
    n_league = len(league_is_v2)

    tok_out: List[np.ndarray] = []
    gl_out: List[np.ndarray] = []
    mk_out: List[np.ndarray] = []
    otok_out: List[np.ndarray] = []
    ogl_out: List[np.ndarray] = []
    otile_out: List[np.ndarray] = []
    oglob_out: List[np.ndarray] = []
    act_out: List[int] = []
    logp_out: List[float] = []
    vo_out: List[float] = []
    adv_out: List[float] = []
    ret_out: List[float] = []
    fin_out: List[float] = []
    aux_out: List[List[int]] = []

    ep_stats = {"wins": 0, "big": 0, "tp": 0, "di": 0, "seats": 0, "delta_sum": 0.0}

    # 配对复式同墙排程: 20% 强 Bot 配对 + 38% 晋级冠军联盟配对 + 42% 纯镜像
    n_bot_pairs = max(1, int(round(n_games * 0.20 / 2.0)))
    n_league_pairs = int(round(n_games * 0.38 / 2.0)) if n_league > 0 else 0
    n_mirror = max(0, n_games - 2 * n_bot_pairs - 2 * n_league_pairs)

    game_specs: List[Tuple[int, int, List[int]]] = []
    pidx = 0
    for _ in range(n_bot_pairs):
        pidx += 1
        s = base_seed + pidx * 1009 + worker_id * 17
        dl = pidx % 4
        b1 = -1 - rng.randrange(len(style_bots))
        b2 = -1 - rng.randrange(len(style_bots))
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        sm_a = [0, 0, 0, 0]
        sm_b = [0, 0, 0, 0]
        sm_a[perm[0]], sm_a[perm[1]], sm_a[perm[2]], sm_a[perm[3]] = 0, 0, b1, b2
        sm_b[perm[0]], sm_b[perm[1]], sm_b[perm[2]], sm_b[perm[3]] = b1, b2, 0, 0
        game_specs.append((s, dl, sm_a))
        game_specs.append((s, dl, sm_b))

    for _ in range(n_league_pairs):
        pidx += 1
        s = base_seed + pidx * 1009 + worker_id * 17
        dl = pidx % 4
        m1 = rng.randint(1, n_league)
        m2 = rng.randint(1, n_league)
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        sm_a = [0, 0, 0, 0]
        sm_b = [0, 0, 0, 0]
        sm_a[perm[0]], sm_a[perm[1]], sm_a[perm[2]], sm_a[perm[3]] = 0, 0, m1, m2
        sm_b[perm[0]], sm_b[perm[1]], sm_b[perm[2]], sm_b[perm[3]] = m1, m2, 0, 0
        game_specs.append((s, dl, sm_a))
        game_specs.append((s, dl, sm_b))

    for _ in range(n_mirror):
        pidx += 1
        s = base_seed + pidx * 1009 + worker_id * 17
        game_specs.append((s, pidx % 4, [0, 0, 0, 0]))

    spawned = 0

    def _make_game():
        nonlocal spawned
        if spawned >= len(game_specs):
            return None
        s, dl, sm = game_specs[spawned]
        spawned += 1
        g = GuiyangGame(rules=rules, dealer=dl, seed=s)
        g.record_history = False
        return {"game": g, "seat_mode": sm, "traj": {p: [] for p in range(4) if sm[p] == 0}}

    active = []
    for _ in range(min(conc_games, len(game_specs))):
        it = _make_game()
        if it is not None:
            active.append(it)

    while active:
        reqs_v2 = []  # (item, p, mid, legal, tok2, gl2, mk2, otok_or_None, ogl_or_None, otile_or_None, oglob_or_None)
        reqs_v1 = []  # (item, p, mid, legal, tok1, gl1, mk1)
        finished = []

        for item in active:
            g: GuiyangGame = item["game"]
            sm: List[int] = item["seat_mode"]
            while not g.is_finished:
                act_ps = g.active_players()
                if not act_ps:
                    break
                paused = False
                for p in list(act_ps):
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
                    elif mid == 0:
                        tok2, gl2, mk2 = encode_rl_obs_v2(obs)
                        otok, ogl, otile, oglob = encode_oracle_state_v2(g, p)
                        reqs_v2.append((item, p, 0, legal, tok2, gl2, mk2, otok, ogl, otile, oglob))
                        paused = True
                        break
                    else:
                        if league_is_v2[mid - 1]:
                            tok2, gl2, mk2 = encode_rl_obs_v2(obs)
                            reqs_v2.append((item, p, mid, legal, tok2, gl2, mk2, None, None, None, None))
                        else:
                            tok1, gl1, mk1 = encode_rl_obs(obs)
                            reqs_v1.append((item, p, mid, legal, tok1, gl1, mk1))
                        paused = True
                        break
                if paused:
                    break
            if g.is_finished:
                finished.append(item)

        if finished:
            for item in finished:
                active.remove(item)
                g = item["game"]
                st = g.settlement
                if st is not None:
                    dealt_in_set = {
                        tr.from_player
                        for tr in st.transfers
                        if tr.category == "hu" and ("自摸" not in tr.label and "杠上开花" not in tr.label)
                    }
                    winner_set = set(st.winners)
                    tenpai_set = set(st.tenpai_players)

                    for p, steps in item["traj"].items():
                        delta = float(st.deltas[p])
                        ep_stats["seats"] += 1
                        ep_stats["delta_sum"] += delta
                        if p in winner_set:
                            ep_stats["wins"] += 1
                            if any(
                                tr.category == "hu"
                                and tr.to_player == p
                                and any(b in tr.label for b in ("大对子", "单吊", "七对", "清一色", "龙七对", "清大对", "清单吊", "清七对", "清龙背"))
                                for tr in st.transfers
                            ):
                                ep_stats["big"] += 1
                        if p in tenpai_set:
                            ep_stats["tp"] += 1
                        if p in dealt_in_set:
                            ep_stats["di"] += 1

                        if not steps:
                            continue
                        r_final = max(-65.0, min(65.0, delta)) / 10.0
                        T = len(steps)
                        lam = 0.95
                        gae = 0.0
                        advs = [0.0] * T
                        rets = [0.0] * T
                        for t_i in range(T - 1, -1, -1):
                            v_cur = steps[t_i][9]
                            v_nxt = 0.0 if t_i == T - 1 else steps[t_i + 1][9]
                            rew = r_final if t_i == T - 1 else 0.0
                            td = rew + v_nxt - v_cur
                            gae = td + lam * gae
                            advs[t_i] = gae
                            rets[t_i] = 0.5 * r_final + 0.5 * (gae + v_cur)

                        aux_row = [1 if p in winner_set else 0, 1 if p in tenpai_set else 0, 1 if p in dealt_in_set else 0]
                        for t_i, (tok2, gl2, mk2, otok, ogl, otile, oglob, a_idx, lp, vo) in enumerate(steps):
                            tok_out.append(tok2)
                            gl_out.append(gl2)
                            mk_out.append(mk2)
                            otok_out.append(otok)
                            ogl_out.append(ogl)
                            otile_out.append(otile)
                            oglob_out.append(oglob)
                            act_out.append(a_idx)
                            logp_out.append(lp)
                            vo_out.append(vo)
                            adv_out.append(advs[t_i])
                            ret_out.append(rets[t_i])
                            fin_out.append(r_final)
                            aux_out.append(aux_row)

                nxt = _make_game()
                if nxt is not None:
                    active.append(nxt)

        if reqs_v2 or reqs_v1:
            m2 = np.array([r[2] for r in reqs_v2], dtype=np.int16) if reqs_v2 else np.zeros((0,), dtype=np.int16)
            t2 = np.stack([r[4] for r in reqs_v2]).astype(np.float16) if reqs_v2 else np.zeros((0, 27, RL_V2_SPATIAL_CHANNELS), dtype=np.float16)
            g2 = np.stack([r[5] for r in reqs_v2]).astype(np.float16) if reqs_v2 else np.zeros((0, RL_V2_GLOBAL_FEATURES), dtype=np.float16)
            k2 = np.stack([r[6] for r in reqs_v2]).astype(np.uint8) if reqs_v2 else np.zeros((0, NUM_ACTIONS), dtype=np.uint8)
            cur_pos = [i for i, r in enumerate(reqs_v2) if r[2] == 0]
            ot = np.stack([reqs_v2[i][7] for i in cur_pos]).astype(np.float16) if cur_pos else np.zeros((0, 27, ORACLE_V2_SPATIAL_CHANNELS), dtype=np.float16)
            og = np.stack([reqs_v2[i][8] for i in cur_pos]).astype(np.float16) if cur_pos else np.zeros((0, ORACLE_V2_GLOBAL_FEATURES), dtype=np.float16)

            m1 = np.array([r[2] for r in reqs_v1], dtype=np.int16) if reqs_v1 else np.zeros((0,), dtype=np.int16)
            t1 = np.stack([r[4] for r in reqs_v1]).astype(np.float16) if reqs_v1 else np.zeros((0, 27, 52), dtype=np.float16)
            g1 = np.stack([r[5] for r in reqs_v1]).astype(np.float16) if reqs_v1 else np.zeros((0, 64), dtype=np.float16)
            k1 = np.stack([r[6] for r in reqs_v1]).astype(np.uint8) if reqs_v1 else np.zeros((0, NUM_ACTIONS), dtype=np.uint8)

            conn.send(("step", m2, t2, g2, k2, ot, og, m1, t1, g1, k1))
            act2, logp2, vo2, act1 = conn.recv()

            ck = 0
            for i, (item, p, mid, legal, tok2, gl2, mk2, otok, ogl, otile, oglob) in enumerate(reqs_v2):
                a_idx = int(act2[i])
                if mid == 0:
                    item["traj"][p].append(
                        (
                            tok2.astype(np.float16),
                            gl2.astype(np.float16),
                            mk2.astype(np.uint8),
                            otok.astype(np.float16),
                            ogl.astype(np.float16),
                            otile.astype(np.uint8),
                            oglob.astype(np.float16),
                            a_idx,
                            float(logp2[i]),
                            float(vo2[ck]),
                        )
                    )
                    ck += 1
                act = next((a for a in legal if action_to_index(a) == a_idx), legal[0])
                item["game"].step(p, act)

            for i, (item, p, _mid, legal, _, _, _) in enumerate(reqs_v1):
                a_idx = int(act1[i])
                act = next((a for a in legal if action_to_index(a) == a_idx), legal[0])
                item["game"].step(p, act)

    payload = {
        "tok": np.stack(tok_out) if tok_out else np.zeros((0, 27, RL_V2_SPATIAL_CHANNELS), dtype=np.float16),
        "gl": np.stack(gl_out) if gl_out else np.zeros((0, RL_V2_GLOBAL_FEATURES), dtype=np.float16),
        "mk": np.stack(mk_out) if mk_out else np.zeros((0, NUM_ACTIONS), dtype=np.uint8),
        "otok": np.stack(otok_out) if otok_out else np.zeros((0, 27, ORACLE_V2_SPATIAL_CHANNELS), dtype=np.float16),
        "ogl": np.stack(ogl_out) if ogl_out else np.zeros((0, ORACLE_V2_GLOBAL_FEATURES), dtype=np.float16),
        "otile": np.stack(otile_out) if otile_out else np.zeros((0, 27, 6), dtype=np.uint8),
        "oglob": np.stack(oglob_out) if oglob_out else np.zeros((0, 6), dtype=np.float16),
        "act": np.array(act_out, dtype=np.int64),
        "logp": np.array(logp_out, dtype=np.float32),
        "vo": np.array(vo_out, dtype=np.float32),
        "adv": np.array(adv_out, dtype=np.float32),
        "ret": np.array(ret_out, dtype=np.float32),
        "fin": np.array(fin_out, dtype=np.float32),
        "aux": np.array(aux_out, dtype=np.uint8) if aux_out else np.zeros((0, 3), dtype=np.uint8),
        "stats": ep_stats,
    }
    conn.send(("done", payload))
    conn.close()


@torch.no_grad()
def collect_ppo_v2_rollout(
    model: GuiyangSuphxNetV2,
    league_models: List[nn.Module],
    dev: torch.device,
    total_games: int = 2000,
    base_seed: int = 6000001,
    workers: int = 6,
    conc_per_worker: int = 28,
    sample_temp: float = 1.0,
) -> Dict[str, Any]:
    model.eval()
    for lm in league_models:
        lm.eval()
    league_is_v2 = [isinstance(lm, GuiyangSuphxNetV2) for lm in league_models]
    use_bf16 = dev.type == "cuda"

    per_w = [total_games // workers + (1 if i < total_games % workers else 0) for i in range(workers)]
    ctx = mp.get_context("spawn")
    procs, conns = [], []
    for wi, ng in enumerate(per_w):
        if ng <= 0:
            continue
        pc, cc = ctx.Pipe()
        pr = ctx.Process(target=_ppo_v2_rollout_worker, args=(cc, wi, ng, base_seed + wi * 100003, league_is_v2, conc_per_worker))
        pr.start()
        cc.close()
        procs.append(pr)
        conns.append(pc)

    alive = set(range(len(conns)))
    collected: List[Dict[str, Any]] = []

    while alive:
        ready = mp.connection.wait([conns[i] for i in alive], timeout=0.04)
        if not ready:
            continue
        batch = []
        for rc in ready:
            wi = conns.index(rc)
            msg = rc.recv()
            if msg[0] == "done":
                collected.append(msg[1])
                rc.close()
                alive.remove(wi)
            else:
                batch.append((wi,) + msg[1:])

        if not batch:
            continue

        m2_all = np.concatenate([r[1] for r in batch], axis=0)
        t2_all = np.concatenate([r[2] for r in batch], axis=0)
        g2_all = np.concatenate([r[3] for r in batch], axis=0)
        k2_all = np.concatenate([r[4] for r in batch], axis=0)
        ot_cur = np.concatenate([r[5] for r in batch], axis=0)
        og_cur = np.concatenate([r[6] for r in batch], axis=0)
        m1_all = np.concatenate([r[7] for r in batch], axis=0)
        t1_all = np.concatenate([r[8] for r in batch], axis=0)
        g1_all = np.concatenate([r[9] for r in batch], axis=0)
        k1_all = np.concatenate([r[10] for r in batch], axis=0)

        act2 = np.zeros(len(m2_all), dtype=np.int64)
        lp2 = np.zeros(len(m2_all), dtype=np.float32)
        vo2 = np.zeros(len(ot_cur), dtype=np.float32)
        act1 = np.zeros(len(m1_all), dtype=np.int64)

        # 1) 最新 8.05M 策略 mid == 0
        idx0 = np.nonzero(m2_all == 0)[0]
        if len(idx0) > 0:
            tok_t = torch.from_numpy(t2_all[idx0]).to(dev).float()
            gl_t = torch.from_numpy(g2_all[idx0]).to(dev).float()
            mk_t = torch.from_numpy(k2_all[idx0]).to(dev).float()
            ot_t = torch.from_numpy(ot_cur).to(dev).float()
            og_t = torch.from_numpy(og_cur).to(dev).float()
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _, v_ora, _, _ = model.forward_train(tok_t, gl_t, mk_t, ot_t, og_t)
            lg_f = (logits.float() / max(0.05, sample_temp)).masked_fill(mk_t < 0.5, -1e9)
            lps = F.log_softmax(lg_f, dim=-1)
            sampled = torch.multinomial(lps.exp(), num_samples=1).squeeze(-1)
            act2[idx0] = sampled.cpu().numpy()
            lp2[idx0] = lps.gather(1, sampled.unsqueeze(1)).squeeze(-1).cpu().numpy()
            vo2[:] = v_ora.float().cpu().numpy()

        # 2) V2 历史联盟对手 (mid >= 1 且 is_v2)
        for mid in range(1, len(league_models) + 1):
            if league_is_v2[mid - 1]:
                idxm = np.nonzero(m2_all == mid)[0]
                if len(idxm) == 0:
                    continue
                lm = league_models[mid - 1]
                tok_t = torch.from_numpy(t2_all[idxm]).to(dev).float()
                gl_t = torch.from_numpy(g2_all[idxm]).to(dev).float()
                mk_t = torch.from_numpy(k2_all[idxm]).to(dev).float()
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg, _, _ = lm.forward_actor(tok_t, gl_t, mk_t)
                lg_f = (lg.float() / 0.5).masked_fill(mk_t < 0.5, -1e9)
                act2[idxm] = torch.multinomial(F.softmax(lg_f, dim=-1), num_samples=1).squeeze(-1).cpu().numpy()
            else:
                idxm = np.nonzero(m1_all == mid)[0]
                if len(idxm) == 0:
                    continue
                lm = league_models[mid - 1]
                tok_t = torch.from_numpy(t1_all[idxm]).to(dev).float()
                gl_t = torch.from_numpy(g1_all[idxm]).to(dev).float()
                mk_t = torch.from_numpy(k1_all[idxm]).to(dev).float()
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg, _, _ = lm.forward_actor(tok_t, gl_t, mk_t)
                lg_f = (lg.float() / 0.5).masked_fill(mk_t < 0.5, -1e9)
                act1[idxm] = torch.multinomial(F.softmax(lg_f, dim=-1), num_samples=1).squeeze(-1).cpu().numpy()

        o2 = ovo = o1 = 0
        for r in batch:
            wi = r[0]
            n2, nvo, n1 = len(r[1]), len(r[5]), len(r[7])
            conns[wi].send((act2[o2 : o2 + n2], lp2[o2 : o2 + n2], vo2[ovo : ovo + nvo], act1[o1 : o1 + n1]))
            o2 += n2
            ovo += nvo
            o1 += n1

    for pr in procs:
        pr.join()

    keys = ["tok", "gl", "mk", "otok", "ogl", "otile", "oglob", "act", "logp", "vo", "adv", "ret", "fin", "aux"]
    merged: Dict[str, Any] = {k: np.concatenate([c[k] for c in collected], axis=0) for k in keys}
    st_sum = {"wins": 0, "big": 0, "tp": 0, "di": 0, "seats": 0, "delta_sum": 0.0}
    for c in collected:
        for k in st_sum:
            st_sum[k] += c["stats"][k]
    merged["stats"] = st_sum
    return merged


def train_stage2_ppo_v2(
    init_ckpt: Path = CKPT_DIR / "v3_8m_stage1.pt",
    save_path: Path = CKPT_DIR / "v3_8m_actor.pt",
    full_ckpt_path: Path = CKPT_DIR / "v3_8m_full.pt",
    anchor_v1_path: Path = CKPT_DIR / "ppo_v2_actor.pt",
    num_iters: int = 72,
    games_per_iter: int = 1800,
    ppo_epochs: int = 3,
    batch_size: int = 1024,
    lr_start: float = 3.2e-5,
    lr_end: float = 6.0e-6,
    clip_eps: float = 0.12,
    kl_start: float = 0.014,
    kl_end: float = 0.004,
    ent_start: float = 0.0055,
    ent_end: float = 0.0012,
    opp_aux_coef: float = 0.22,
    workers: int = 6,
    eval_every: int = 8,
    eval_walls: int = 200,
    seed_offset: int = 0,
) -> Dict[str, Any]:
    dev = _get_device(True)
    use_bf16 = dev.type == "cuda"
    bundle = load_rl_model(init_ckpt, device=str(dev), load_oracle=True)
    if bundle is None or not isinstance(bundle[0], GuiyangSuphxNetV2):
        raise FileNotFoundError(f"无法加载 8.05M V2 初始模型: {init_ckpt}")
    model: GuiyangSuphxNetV2 = bundle[0]
    init_meta = bundle[1]
    assert model.use_oracle, "Stage2 PPO 需要带 Oracle Critic 的模型"

    # 加载上一代 3.63M 冠军作为永久标杆 & 联盟陪练!
    if not anchor_v1_path.exists():
        anchor_v1_path = DEFAULT_RL_MODEL_PATH
    v1_b = load_rl_model(anchor_v1_path, device=str(dev), load_oracle=False)
    anchor_champ: nn.Module = v1_b[0] if v1_b is not None else copy.deepcopy(model).to(dev)
    anchor_champ.eval()
    for p in anchor_champ.parameters():
        p.requires_grad_(False)

    ref_actor = copy.deepcopy(model).to(dev)
    ref_actor.eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    # 仅晋级冠军 PFSP 联盟: [标杆冠军, 3.63M经典冠军(若不同), 8.05M初始锚点, ...历代晋级冠军]
    league_models: List[nn.Module] = [anchor_champ]
    v1_classic = CKPT_DIR / "ppo_v2_actor.pt"
    if v1_classic.exists() and v1_classic.resolve() != anchor_v1_path.resolve():
        c_b = load_rl_model(v1_classic, device=str(dev), load_oracle=False)
        if c_b is not None:
            cm = c_b[0]
            cm.eval()
            for p in cm.parameters():
                p.requires_grad_(False)
            league_models.append(cm)
    s1_classic = CKPT_DIR / "v3_8m_stage1_clean_actor.pt"
    if s1_classic.exists() and s1_classic.resolve() != init_ckpt.resolve() and s1_classic.resolve() != anchor_v1_path.resolve():
        s_b = load_rl_model(s1_classic, device=str(dev), load_oracle=False)
        if s_b is not None:
            sm = s_b[0]
            sm.eval()
            for p in sm.parameters():
                p.requires_grad_(False)
            league_models.append(sm)
    if init_ckpt.resolve() != anchor_v1_path.resolve():
        league_models.append(copy.deepcopy(ref_actor))

    actor_params = [p for k, p in model.named_parameters() if not k.startswith("oracle_")]
    oracle_params = [p for k, p in model.named_parameters() if k.startswith("oracle_")]
    opt = torch.optim.AdamW(
        [
            {"params": actor_params, "lr": lr_start, "lr_mult": 1.0},
            {"params": oracle_params, "lr": lr_start * 3.0, "lr_mult": 3.0},
        ],
        weight_decay=5e-5,
    )

    print(
        f"\n[Stage2 PPO-V3 8.05M] 初始化完毕 (设备={dev}, league={len(league_models)}, workers={workers})\n"
        f"  双对手严格留出验收: {eval_walls*4}g vs 3×Lv3.5 (seed=777001) + {eval_walls*4}g vs 3×3.63M冠军 (seed=779001)",
        flush=True,
    )
    ev0_lv = evaluate_v2_vs_bot_gpu(model, dev, opp_key="lv3_v2", n_walls=eval_walls, base_seed=777001, workers=workers)
    ev0_an = evaluate_v2_vs_any_rl_gpu(model, anchor_champ, dev, n_walls=eval_walls, base_seed=779001, workers=workers)
    best_comp = 0.40 * ev0_lv["net"] + 0.60 * ev0_an["net"]
    best_lv35 = ev0_lv["net"]
    print(
        f"  [Iter 00 BASELINE ({ev0_lv['games']+ev0_an['games']}g)] "
        f"vs Lv3.5={ev0_lv['net']:+.3f}±{ev0_lv['ci95']:.2f}(t={ev0_lv['t_stat']:+.2f}) | "
        f"vs 3.63M={ev0_an['net']:+.3f}±{ev0_an['ci95']:.2f}(t={ev0_an['t_stat']:+.2f}) | "
        f"Comp={best_comp:+.3f} | Win={ev0_lv['win_rate']*100:.1f}% Big={ev0_lv['big_rate']*100:.2f}% "
        f"TP={ev0_lv['tenpai_rate']*100:.1f}% DI={ev0_lv['dealin_rate']*100:.1f}% Pongs={ev0_lv['pongs_pg']:.2f}",
        flush=True,
    )

    best_meta = {
        **init_meta,
        "stage": "v3_8m_ppo",
        "ppo_iter": int(init_meta.get("ppo_iter", 0)),
        "ppo_total_games": int(init_meta.get("ppo_total_games", 0)),
        "heldout_net_vs_lv35": round(ev0_lv["net"], 3),
        "heldout_net_vs_rlv2": round(ev0_an["net"], 3),
        "heldout_composite": round(best_comp, 3),
        "heldout_win_rate": round(ev0_lv["win_rate"], 4),
        "heldout_big_rate": round(ev0_lv["big_rate"], 4),
        "heldout_tenpai_rate": round(ev0_lv["tenpai_rate"], 4),
        "heldout_dealin_rate": round(ev0_lv["dealin_rate"], 4),
    }
    save_rl_model(model, best_meta, path=save_path, include_oracle=False)
    save_rl_model(model, best_meta, path=full_ckpt_path, include_oracle=True)

    rng = np.random.default_rng(202612 + seed_offset)
    t_total = time.perf_counter()
    prev_games = int(init_meta.get("ppo_total_games", 0))

    for it in range(1, num_iters + 1):
        frac = (it - 1) / max(1, num_iters - 1)
        lr_cur = lr_start + (lr_end - lr_start) * frac
        kl_coef = kl_start + (kl_end - kl_start) * frac
        ent_coef = ent_start + (ent_end - ent_start) * frac
        for pg in opt.param_groups:
            pg["lr"] = lr_cur * pg.get("lr_mult", 1.0)

        t_roll = time.perf_counter()
        roll = collect_ppo_v2_rollout(
            model,
            league_models,
            dev=dev,
            total_games=games_per_iter,
            base_seed=7000001 + seed_offset * 1000003 + it * 99991,
            workers=workers,
            conc_per_worker=28,
            sample_temp=1.0,
        )
        dt_roll = time.perf_counter() - t_roll

        N = len(roll["act"])
        adv = roll["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        t_upd = time.perf_counter()
        model.train()
        vo_loss_s = kl_s = ent_s = clip_s = otp_s = 0.0
        n_steps = 0

        for _ in range(ppo_epochs):
            perm = rng.permutation(N)
            for start in range(0, N, batch_size):
                b = perm[start : start + batch_size]
                if len(b) < 32:
                    continue
                tok = torch.from_numpy(roll["tok"][b]).to(dev, non_blocking=True).float()
                gl = torch.from_numpy(roll["gl"][b]).to(dev, non_blocking=True).float()
                mk = torch.from_numpy(roll["mk"][b]).to(dev, non_blocking=True).float()
                otok = torch.from_numpy(roll["otok"][b]).to(dev, non_blocking=True).float()
                ogl = torch.from_numpy(roll["ogl"][b]).to(dev, non_blocking=True).float()
                otile = torch.from_numpy(roll["otile"][b]).to(dev, non_blocking=True).float()
                oglob = torch.from_numpy(roll["oglob"][b]).to(dev, non_blocking=True).float()
                act = torch.from_numpy(roll["act"][b]).to(dev, non_blocking=True)
                old_lp = torch.from_numpy(roll["logp"][b]).to(dev, non_blocking=True)
                old_vo = torch.from_numpy(roll["vo"][b]).to(dev, non_blocking=True)
                adv_t = torch.from_numpy(adv[b]).to(dev, non_blocking=True)
                ret_t = torch.from_numpy(roll["ret"][b]).to(dev, non_blocking=True)
                fin_t = torch.from_numpy(roll["fin"][b]).to(dev, non_blocking=True)
                aux_t = torch.from_numpy(roll["aux"][b]).to(dev, non_blocking=True).float()

                with torch.no_grad(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    ref_lg, _, _ = ref_actor.forward_actor(tok, gl, mk)
                ref_lp_all = F.log_softmax(ref_lg.float().masked_fill(mk < 0.5, -1e9), dim=-1)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits, v_pub, aux_lg, v_ora, opp_t_lg, opp_g_out = model.forward_train(tok, gl, mk, otok, ogl)

                lg_f = logits.float().masked_fill(mk < 0.5, -1e9)
                lp_all = F.log_softmax(lg_f, dim=-1)
                p_all = lp_all.exp()
                new_lp = lp_all.gather(1, act.unsqueeze(1)).squeeze(-1)

                ratio = (new_lp - old_lp).clamp(-10.0, 10.0).exp()
                surr1 = ratio * adv_t
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                loss_pi = -torch.min(surr1, surr2).mean()

                kl = (p_all * (lp_all - ref_lp_all) * mk).sum(dim=-1).mean()
                ent = -(p_all * lp_all * mk).sum(dim=-1).mean()

                v_ora_f = v_ora.float()
                v_ora_clip = old_vo + (v_ora_f - old_vo).clamp(-0.35, 0.35)
                loss_vo = torch.maximum(
                    F.smooth_l1_loss(v_ora_f, ret_t, beta=0.5, reduction="none"),
                    F.smooth_l1_loss(v_ora_clip, ret_t, beta=0.5, reduction="none"),
                ).mean()
                loss_vp = F.smooth_l1_loss(v_pub.float(), fin_t, beta=0.5)
                loss_ax = F.binary_cross_entropy_with_logits(aux_lg.float(), aux_t)
                loss_opp, omet = _compute_opp_read_loss(opp_t_lg, opp_g_out, otile, oglob)

                loss = (
                    loss_pi
                    + kl_coef * kl
                    - ent_coef * ent
                    + 0.60 * loss_vo
                    + 0.25 * loss_vp
                    + 0.15 * loss_ax
                    + opp_aux_coef * loss_opp
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
                opt.step()

                vo_loss_s += float(loss_vo.item())
                kl_s += float(kl.item())
                ent_s += float(ent.item())
                clip_s += float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
                otp_s += omet["tp_acc"]
                n_steps += 1

        dt_upd = time.perf_counter() - t_upd
        if dev.type == "cuda":
            torch.cuda.synchronize()
            time.sleep(0.05)  # 给 Windows ROCm 驱动短暂呼吸窗口, 防止长训触发 TDR!
        st = roll["stats"]
        ns = max(1, st["seats"])
        print(
            f"[PPO-V3 {it:02d}/{num_iters}] {games_per_iter}g ({N:,} tr, r={dt_roll:.1f}s u={dt_upd:.1f}s) | "
            f"rollNet={st['delta_sum']/ns:+.2f} Win={100*st['wins']/ns:.1f}% Big={100*st['big']/ns:.2f}% "
            f"TP={100*st['tp']/ns:.1f}% DI={100*st['di']/ns:.1f}% | "
            f"KL={kl_s/max(1,n_steps):.3f} Ent={ent_s/max(1,n_steps):.3f} Clip={100*clip_s/max(1,n_steps):.1f}% "
            f"VoL={vo_loss_s/max(1,n_steps):.3f} OppTP={100*otp_s/max(1,n_steps):.1f}%",
            flush=True,
        )

        if it % eval_every == 0 or it == num_iters:
            ev_lv = evaluate_v2_vs_bot_gpu(model, dev, opp_key="lv3_v2", n_walls=eval_walls, base_seed=777001, workers=workers)
            ev_an = evaluate_v2_vs_any_rl_gpu(model, anchor_champ, dev, n_walls=eval_walls, base_seed=779001, workers=workers)
            comp = 0.40 * ev_lv["net"] + 0.60 * ev_an["net"]
            improved = (comp > best_comp) and (ev_lv["net"] >= max(0.20, best_lv35 - 0.30))
            flag = "★ NEW 8.05M CHAMPION PROMOTED!" if improved else "(kept prev best)"
            print(
                f"  >>> [EVAL Iter {it:02d} ({ev_lv['games']+ev_an['games']}g)] "
                f"vs Lv3.5={ev_lv['net']:+.3f}±{ev_lv['ci95']:.2f}(t={ev_lv['t_stat']:+.2f}) | "
                f"vs Anchor={ev_an['net']:+.3f}±{ev_an['ci95']:.2f}(t={ev_an['t_stat']:+.2f}) | "
                f"Comp={comp:+.3f} (best={best_comp:+.3f}) | "
                f"Win={ev_lv['win_rate']*100:.1f}% Big={ev_lv['big_rate']*100:.2f}% "
                f"TP={ev_lv['tenpai_rate']*100:.1f}% DI={ev_lv['dealin_rate']*100:.1f}% "
                f"Pongs={ev_lv['pongs_pg']:.2f} | {flag}",
                flush=True,
            )
            # 保存每个验收节点快照供 SWA Model Soup 筛选
            snap_meta = {
                **init_meta,
                "stage": "v4_8m_ppo_snap",
                "ppo_iter": int(init_meta.get("ppo_iter", 0)) + it,
                "ppo_total_games": prev_games + it * games_per_iter,
                "heldout_net_vs_lv35": round(ev_lv["net"], 3),
                "heldout_net_vs_anchor": round(ev_an["net"], 3),
                "heldout_composite": round(comp, 3),
            }
            save_rl_model(model, snap_meta, path=CKPT_DIR / f"snap_{save_path.stem}_it{it:02d}.pt", include_oracle=False)
            if improved:
                best_comp = comp
                best_lv35 = max(best_lv35, ev_lv["net"])
                best_meta = {
                    **init_meta,
                    "stage": "v3_8m_ppo",
                    "ppo_iter": int(init_meta.get("ppo_iter", 0)) + it,
                    "ppo_total_games": prev_games + it * games_per_iter,
                    "heldout_net_vs_lv35": round(ev_lv["net"], 3),
                    "heldout_net_vs_rlv2": round(ev_an["net"], 3),
                    "heldout_composite": round(comp, 3),
                    "heldout_ci95": round(ev_lv["ci95"], 3),
                    "heldout_win_rate": round(ev_lv["win_rate"], 4),
                    "heldout_big_rate": round(ev_lv["big_rate"], 4),
                    "heldout_tenpai_rate": round(ev_lv["tenpai_rate"], 4),
                    "heldout_dealin_rate": round(ev_lv["dealin_rate"], 4),
                    "heldout_pongs_pg": round(ev_lv["pongs_pg"], 3),
                    "ppo_seconds": round(time.perf_counter() - t_total, 1),
                }
                save_rl_model(model, best_meta, path=save_path, include_oracle=False)
                save_rl_model(model, best_meta, path=full_ckpt_path, include_oracle=True)

                snap = copy.deepcopy(model).to(dev)
                snap.eval()
                for p in snap.parameters():
                    p.requires_grad_(False)
                league_models.append(snap)
                if len(league_models) > 8:
                    league_models.pop(3)  # 保留早期锚点池, 滚动保留最新 5 个晋级冠军!
                with torch.no_grad():
                    for p_ref, p_new in zip(ref_actor.parameters(), model.parameters()):
                        p_ref.data.mul_(0.5).add_(p_new.data, alpha=0.5)

    print(
        f"\n[Stage2 PPO-V3 完成] 总耗时 {(time.perf_counter()-t_total)/60:.1f} min | "
        f"最佳综合留出分={best_comp:+.3f} (vs Lv3.5={best_lv35:+.3f}) | 已保存至 {save_path}",
        flush=True,
    )
    return best_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="RX 7900 XTX 8.05M Suphx-V2 ExIt + Dense-Aux Oracle-PPO")
    parser.add_argument("--stage", choices=["distill", "ppo", "all"], default="all")
    parser.add_argument("--distill-games", type=int, default=12000)
    parser.add_argument("--distill-epochs", type=int, default=16)
    parser.add_argument("--ppo-iters", type=int, default=72)
    parser.add_argument("--ppo-games-per-iter", type=int, default=1800)
    parser.add_argument("--eval-walls", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lr-start", type=float, default=3.2e-5)
    parser.add_argument("--lr-end", type=float, default=6.0e-6)
    parser.add_argument("--kl-start", type=float, default=0.014)
    parser.add_argument("--kl-end", type=float, default=0.004)
    parser.add_argument("--ent-start", type=float, default=0.0055)
    parser.add_argument("--ent-end", type=float, default=0.0012)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--init-ckpt", type=str, default=str(CKPT_DIR / "v3_8m_stage1.pt"))
    parser.add_argument("--anchor-ckpt", type=str, default=str(CKPT_DIR / "ppo_v2_actor.pt"))
    parser.add_argument("--save-path", type=str, default=str(CKPT_DIR / "v3_8m_actor.pt"))
    parser.add_argument("--full-ckpt-path", type=str, default=str(CKPT_DIR / "v3_8m_full.pt"))
    args = parser.parse_args()

    if args.stage in ("distill", "all"):
        train_stage1_v2(
            num_games=args.distill_games,
            epochs=args.distill_epochs,
            workers=args.workers,
        )
    if args.stage in ("ppo", "all"):
        train_stage2_ppo_v2(
            init_ckpt=Path(args.init_ckpt),
            save_path=Path(args.save_path),
            full_ckpt_path=Path(args.full_ckpt_path),
            anchor_v1_path=Path(args.anchor_ckpt),
            num_iters=args.ppo_iters,
            games_per_iter=args.ppo_games_per_iter,
            lr_start=args.lr_start,
            lr_end=args.lr_end,
            kl_start=args.kl_start,
            kl_end=args.kl_end,
            ent_start=args.ent_start,
            ent_end=args.ent_end,
            workers=min(args.workers, 6),
            eval_every=args.eval_every,
            eval_walls=args.eval_walls,
            seed_offset=args.seed_offset,
        )


if __name__ == "__main__":
    main()
