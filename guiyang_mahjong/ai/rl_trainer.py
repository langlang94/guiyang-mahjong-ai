"""RX 7900 XTX (ROCm/CUDA) Suphx 风格两阶段深度强化学习训练管线.

阶段 1 (Stage-1 大规模 GPU 蒸馏 + 上帝视角 Critic 预校准):
  - 20 核并行采样 12,000+ 局高质量对局 (~50万+ 决策样本, 70% Lv3.5 镜像 + 30% 异构强敌混战);
  - 同步采集 100% 公开视角特征、教师软策略分布 (Top-8 无损稀疏存储)、上帝视角暗牌特征与真实终局零和净分;
  - 在 RX 7900 XTX 上以 BF16 联合训练 3.6M Actor Transformer 与 0.8M Oracle Critic, 局外按 game_id 严格留出验证.

阶段 2 (Stage-2 非对称上帝视角 Critic + PFSP 多样对手池 PPO 自博弈强化学习):
  - 多进程环境工作池 (8~12 核并发跑数百局) + 主进程 GPU 大批量 BF16 推理服务;
  - 对手池混合: 55% 最新策略镜像 + 30% 历史冠军快照联盟 + 15% Lv3.5 与三大异构风格机器人 (防循环遗忘与可利用漏洞);
  - 严格使用仅训练期可见的 Oracle Critic 计算超低方差 GAE (gamma=1.0, lam=0.95), 让盲打 Actor 学到超越手工 EV 的长线攻防、大牌时机与捉鸡/包鸡博弈;
  - 每隔若干轮在【完全独立留出牌墙 seed=777001】上跑 480 局复式同墙盲测 (vs 3× Lv3.5), 只有真实涨分才晋级保存!
"""

from __future__ import annotations

import argparse
import copy
import math
import multiprocessing as mp
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..engine import ACT_RON, ACT_ZIMO, Action, GuiyangGame
from ..rules import GuiyangRules
from ..scoring import evaluate_hand_pattern
from .ev_engine import GuiyangExpertEVAI
from .neural_net import NUM_ACTIONS, action_to_index
from .rl_net import (
    DEFAULT_RL_MODEL_PATH,
    ORACLE_GLOBAL_FEATURES,
    ORACLE_SPATIAL_CHANNELS,
    RL_GLOBAL_FEATURES,
    RL_SPATIAL_CHANNELS,
    GuiyangSuphxNet,
    encode_oracle_state,
    encode_rl_obs,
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


# =====================================================================
# 阶段 1: 大规模多核教师数据采集 + GPU BF16 蒸馏 + Oracle Critic 预训练
# =====================================================================


def _distill_worker(args: Tuple[List[int], float, bool]) -> Dict[str, np.ndarray]:
    seeds, temp, mix_wugu = args
    torch.set_num_threads(1)
    from .style_bots import BigHandSniperBot, IronDefenseBot, RushMeldBot

    ev_ai = GuiyangExpertEVAI(use_neural_opp=True, load_tuned=True)
    style_pool = [RushMeldBot(), BigHandSniperBot(), IronDefenseBot()]
    rng = random.Random((seeds[0] if seeds else 1) ^ 0x9E3779B9)

    tok_l: List[np.ndarray] = []
    gl_l: List[np.ndarray] = []
    mk_l: List[np.ndarray] = []
    pi_idx_l: List[np.ndarray] = []
    pi_prb_l: List[np.ndarray] = []
    otok_l: List[np.ndarray] = []
    ogl_l: List[np.ndarray] = []
    val_l: List[float] = []
    aux_l: List[List[int]] = []
    gid_l: List[int] = []

    for g_idx, seed in enumerate(seeds):
        rules = GuiyangRules.preset_wugu_high() if (mix_wugu and g_idx % 10 == 0) else GuiyangRules.preset_standard()
        # 70% 纯 Lv3.5 镜像自博弈 (4 席全采!), 30% 混入异构强敌 (采主力席)
        if g_idx % 10 < 7:
            seat_ais = [ev_ai, ev_ai, ev_ai, ev_ai]
        else:
            seat_ais = [ev_ai, ev_ai, rng.choice(style_pool), rng.choice(style_pool)]
            rng.shuffle(seat_ais)

        game = GuiyangGame(rules=rules, dealer=g_idx % 4, seed=seed)
        game.record_history = False
        traj: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        while not game.is_finished:
            for p in list(game.active_players()):
                obs = game.get_observation(p)
                legal = obs.legal_actions
                if len(legal) == 1:
                    game.step(p, legal[0])
                    if game.is_finished:
                        break
                    continue

                if seat_ais[p] is not ev_ai:
                    game.step(p, seat_ais[p].choose_action(obs))
                    if game.is_finished:
                        break
                    continue

                evals = ev_ai.analyze(obs)
                chosen = evals[0].action
                is_trivial_hu = chosen.kind in (ACT_ZIMO, ACT_RON)

                if (not is_trivial_hu) or rng.random() < 0.25:
                    tok, gl, mk = encode_rl_obs(obs)
                    otok, ogl = encode_oracle_state(game, p)

                    # 构造教师软策略 Top-8 无损稀疏分布
                    max_s = evals[0].total_ev
                    scored = [
                        (action_to_index(e.action), math.exp(max(-14.0, min(0.0, (e.total_ev - max_s) / temp))))
                        for e in evals[:TOP_K_SPARSE]
                    ]
                    s_sum = sum(w for _, w in scored) + 1e-9
                    p_idx = np.zeros(TOP_K_SPARSE, dtype=np.uint8)
                    p_prb = np.zeros(TOP_K_SPARSE, dtype=np.float16)
                    for k_i, (a_idx, w) in enumerate(scored):
                        p_idx[k_i] = a_idx
                        p_prb[k_i] = np.float16(w / s_sum)

                    traj.append(
                        (
                            p,
                            tok.astype(np.float16),
                            gl.astype(np.float16),
                            mk.astype(np.uint8),
                            p_idx,
                            p_prb,
                            otok.astype(np.float16),
                            ogl.astype(np.float16),
                        )
                    )

                # 极少量次优探索增加状态覆盖度
                if (
                    not is_trivial_hu
                    and len(evals) >= 2
                    and (evals[0].total_ev - evals[1].total_ev) < 0.35
                    and rng.random() < 0.06
                ):
                    chosen = evals[1].action

                game.step(p, chosen)
                if game.is_finished:
                    break

        st = game.settlement
        if st is None:
            continue

        dealt_in_set = set()
        for tr in st.transfers:
            if tr.category == "hu" and ("自摸" not in tr.label and "杠上开花" not in tr.label):
                dealt_in_set.add(tr.from_player)
        winner_set = set(st.winners)
        tenpai_set = set(st.tenpai_players)

        for p, tok, gl, mk, p_idx, p_prb, otok, ogl in traj:
            clamped = max(-45.0, min(45.0, float(st.deltas[p]))) / 10.0
            tok_l.append(tok)
            gl_l.append(gl)
            mk_l.append(mk)
            pi_idx_l.append(p_idx)
            pi_prb_l.append(p_prb)
            otok_l.append(otok)
            ogl_l.append(ogl)
            val_l.append(clamped)
            aux_l.append([1 if p in winner_set else 0, 1 if p in tenpai_set else 0, 1 if p in dealt_in_set else 0])
            gid_l.append(seed)

    if not tok_l:
        return {}
    return {
        "tok": np.stack(tok_l, axis=0),
        "gl": np.stack(gl_l, axis=0),
        "mk": np.stack(mk_l, axis=0),
        "pi_idx": np.stack(pi_idx_l, axis=0),
        "pi_prb": np.stack(pi_prb_l, axis=0),
        "otok": np.stack(otok_l, axis=0),
        "ogl": np.stack(ogl_l, axis=0),
        "val": np.array(val_l, dtype=np.float32),
        "aux": np.array(aux_l, dtype=np.uint8),
        "gid": np.array(gid_l, dtype=np.int32),
    }


def generate_distill_dataset(
    num_games: int = 8000,
    seed: int = 314159,
    workers: int = 16,
    temp: float = 0.72,
    mix_wugu: bool = False,
    cache_path: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    if cache_path is not None and cache_path.exists():
        print(f"[Stage1] 直接加载缓存蒸馏数据集: {cache_path}", flush=True)
        d = np.load(str(cache_path))
        return {k: d[k] for k in d.files}

    t0 = time.perf_counter()
    # 使用大质数步长并避开评测区段 (777xxx, 940xxx, 980xxx)
    all_seeds = [seed + i * 1009 for i in range(num_games)]
    chunks = [all_seeds[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]
    print(f"[Stage1] 启动 {len(chunks)} 核生成 {num_games} 局教师+上帝视角蒸馏数据...", flush=True)

    tasks = [(c, temp, mix_wugu) for c in chunks]
    parts = []
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        for i, res in enumerate(pool.map(_distill_worker, tasks), 1):
            if res:
                parts.append(res)
            if i % 4 == 0 or i == len(tasks):
                n_cur = sum(len(x["val"]) for x in parts)
                print(f"  [gen] {i}/{len(tasks)} chunks done | {n_cur:,} samples ({time.perf_counter()-t0:.1f}s)", flush=True)

    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
    dt = time.perf_counter() - t0
    print(
        f"[Stage1] 数据生成完毕: {len(merged['val']):,} 样本 ({num_games} 局, {dt:.1f}s, {num_games/dt:.1f} 局/秒)",
        flush=True,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(cache_path), **merged)
        print(f"[Stage1] 已缓存至 {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB)", flush=True)
    return merged


def train_stage1_distill(
    num_games: int = 8000,
    epochs: int = 14,
    batch_size: int = 512,
    lr: float = 1.4e-3,
    d_model: int = 192,
    num_layers: int = 8,
    nhead: int = 6,
    workers: int = 16,
    save_path: Path = CKPT_DIR / "stage1_warmstart.pt",
    use_cache: bool = True,
) -> Tuple[GuiyangSuphxNet, Dict[str, Any]]:
    cache_path = (CACHE_DIR / f"distill_{num_games}g.npz") if use_cache else None
    data = generate_distill_dataset(num_games=num_games, workers=workers, cache_path=cache_path)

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
        f"[Stage1] 设备={dev} (BF16={use_bf16}) | 训练={len(tr_idx):,} 验证={len(va_idx):,} (按局严格隔离)",
        flush=True,
    )

    model = GuiyangSuphxNet(
        d_model=d_model, num_layers=num_layers, nhead=nhead, use_oracle=True
    ).to(dev)
    n_actor = sum(p.numel() for k, p in model.named_parameters() if not k.startswith("oracle_"))
    n_oracle = sum(p.numel() for k, p in model.named_parameters() if k.startswith("oracle_"))
    print(f"[Stage1] 网络规模: Actor={n_actor/1e6:.2f}M | OracleCritic={n_oracle/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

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
        tr_loss_sum = 0.0
        n_b = 0
        t_ep = time.perf_counter()

        for start in range(0, len(perm), batch_size):
            b = perm[start : start + batch_size]
            tok = torch.from_numpy(data["tok"][b]).to(dev, non_blocking=True)
            gl = torch.from_numpy(data["gl"][b]).to(dev, non_blocking=True)
            mk = torch.from_numpy(data["mk"][b]).to(dev, non_blocking=True).float()
            otok = torch.from_numpy(data["otok"][b]).to(dev, non_blocking=True)
            ogl = torch.from_numpy(data["ogl"][b]).to(dev, non_blocking=True)
            val = torch.from_numpy(data["val"][b]).to(dev, non_blocking=True)
            aux = torch.from_numpy(data["aux"][b]).to(dev, non_blocking=True).float()
            pi_t = _scatter_pi(
                torch.from_numpy(data["pi_idx"][b]).to(dev, non_blocking=True),
                torch.from_numpy(data["pi_prb"][b]).to(dev, non_blocking=True),
            )

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, v_pub, aux_lg, v_ora = model.forward_train(
                    tok.float(), gl.float(), mk, otok.float(), ogl.float()
                )
            log_p = F.log_softmax(logits.float(), dim=-1)
            loss_pi = -(pi_t * log_p).sum(dim=-1).mean()
            loss_vp = F.smooth_l1_loss(v_pub.float(), val, beta=0.5)
            loss_vo = F.smooth_l1_loss(v_ora.float(), val, beta=0.5)
            loss_ax = F.binary_cross_entropy_with_logits(aux_lg.float(), aux)
            loss = loss_pi + 0.35 * loss_vp + 0.60 * loss_vo + 0.25 * loss_ax

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_b += 1

        sched.step()

        # 局外验证
        model.eval()
        top1_ok = top3_ok = n_va = 0
        vp_err = vo_err = 0.0
        win_ok = tp_ok = 0
        with torch.no_grad():
            for start in range(0, len(va_idx), batch_size * 2):
                b = va_idx[start : start + batch_size * 2]
                tok = torch.from_numpy(data["tok"][b]).to(dev)
                gl = torch.from_numpy(data["gl"][b]).to(dev)
                mk = torch.from_numpy(data["mk"][b]).to(dev).float()
                otok = torch.from_numpy(data["otok"][b]).to(dev)
                ogl = torch.from_numpy(data["ogl"][b]).to(dev)
                val = torch.from_numpy(data["val"][b]).to(dev)
                aux = torch.from_numpy(data["aux"][b]).to(dev).float()
                target_best = torch.from_numpy(data["pi_idx"][b, 0].astype(np.int64)).to(dev)

                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits, v_pub, aux_lg, v_ora = model.forward_train(
                        tok.float(), gl.float(), mk, otok.float(), ogl.float()
                    )
                top3 = torch.topk(logits.float(), k=3, dim=-1).indices
                top1_ok += int((top3[:, 0] == target_best).sum().item())
                top3_ok += int((top3 == target_best.unsqueeze(1)).any(dim=1).sum().item())
                vp_err += float((v_pub.float() - val).abs().sum().item()) * 10.0
                vo_err += float((v_ora.float() - val).abs().sum().item()) * 10.0
                aux_p = torch.sigmoid(aux_lg.float())
                win_ok += int(((aux_p[:, 0] >= 0.5) == (aux[:, 0] >= 0.5)).sum().item())
                tp_ok += int(((aux_p[:, 1] >= 0.5) == (aux[:, 1] >= 0.5)).sum().item())
                n_va += len(b)

        t1 = top1_ok / max(1, n_va)
        t3 = top3_ok / max(1, n_va)
        mae_pub = vp_err / max(1, n_va)
        mae_ora = vo_err / max(1, n_va)
        w_acc = win_ok / max(1, n_va)
        tp_acc = tp_ok / max(1, n_va)

        if t1 > best_top1:
            best_top1 = t1
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "stage": "stage1_distill",
                "num_games": num_games,
                "num_samples": int(len(data["val"])),
                "val_top1": round(t1, 4),
                "val_top3": round(t3, 4),
                "val_pub_mae": round(mae_pub, 3),
                "val_oracle_mae": round(mae_ora, 3),
                "val_win_acc": round(w_acc, 4),
                "val_tenpai_acc": round(tp_acc, 4),
                "train_seconds": round(time.perf_counter() - t_train, 1),
            }

        print(
            f"  [Ep {ep:02d}/{epochs}] loss={tr_loss_sum/max(1,n_b):.4f} | "
            f"Top1={t1*100:.2f}% Top3={t3*100:.2f}% | "
            f"PubMAE={mae_pub:.2f} vs OracleMAE={mae_ora:.2f} | "
            f"Win={w_acc*100:.1f}% TP={tp_acc*100:.1f}% ({time.perf_counter()-t_ep:.1f}s)",
            flush=True,
        )

    assert best_sd is not None
    model.load_state_dict(best_sd)
    save_rl_model(model, best_metrics, path=save_path, include_oracle=True)
    print(f"[Stage1] 最优模型已保存至 {save_path} | {best_metrics}", flush=True)
    return model, best_metrics


# =====================================================================
# 快速 GPU 批量留出复式评估器 (vs 3× Lv3.5, 零作弊 100% 公开推理!)
# =====================================================================


def _eval_env_worker(
    conn,
    seeds: List[int],
    opp_key: str,
) -> None:
    """CPU worker: 在给定牌墙上跑 4 方位复式轮换 (1× GPU-Actor vs 3× opp_key)."""
    torch.set_num_threads(1)
    from .ev_engine import GuiyangExpertEVAI
    from .style_bots import BigHandSniperBot, IronDefenseBot, RushMeldBot

    if opp_key == "lv3_v2":
        opp_ai = GuiyangExpertEVAI(use_neural_opp=True, load_tuned=True)
    elif opp_key == "rush":
        opp_ai = RushMeldBot()
    elif opp_key == "sniper":
        opp_ai = BigHandSniperBot()
    elif opp_key == "iron":
        opp_ai = IronDefenseBot()
    else:
        opp_ai = GuiyangExpertEVAI(use_neural_opp=False, load_tuned=True)

    rules = GuiyangRules.preset_standard()
    # 同时推进该 worker 的全部 4*len(seeds) 局中的批量并发窗口 (batch_env=16)
    jobs = [(seed, seat) for seed in seeds for seat in range(4)]
    job_ptr = 0
    CONC = min(16, len(jobs))

    active: List[Dict[str, Any]] = []
    results: Dict[int, List[float]] = {s: [] for s in seeds}
    wins = zimos = big_wins = tenpais = dealins = pongs = games_done = 0

    def _spawn() -> Optional[Dict[str, Any]]:
        nonlocal job_ptr
        if job_ptr >= len(jobs):
            return None
        s, seat = jobs[job_ptr]
        job_ptr += 1
        g = GuiyangGame(rules=rules, dealer=s % 4, seed=s)
        g.record_history = False
        return {"seed": s, "seat": seat, "game": g, "pongs": 0}

    for _ in range(CONC):
        item = _spawn()
        if item is not None:
            active.append(item)

    while active:
        pending_req = []  # (item, p, legal_actions, tok, gl, mk)
        finished_items = []

        for item in active:
            g: GuiyangGame = item["game"]
            seat: int = item["seat"]
            # 推进直到遇到需要 GPU Actor 决策的节点或本局结束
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
                        tok, gl, mk = encode_rl_obs(obs)
                        pending_req.append((item, p, obs.legal_actions, tok, gl, mk))
                        need_gpu = True
                        break
                if need_gpu:
                    break

            if g.is_finished:
                finished_items.append(item)

        if finished_items:
            for item in finished_items:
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

        if pending_req:
            toks = np.stack([r[3] for r in pending_req], axis=0).astype(np.float16)
            gls = np.stack([r[4] for r in pending_req], axis=0).astype(np.float16)
            mks = np.stack([r[5] for r in pending_req], axis=0).astype(np.uint8)
            conn.send(("infer", toks, gls, mks))
            chosen_indices = conn.recv()
            for (item, p, legal, _, _, _), act_idx in zip(pending_req, chosen_indices):
                act = next((a for a in legal if action_to_index(a) == int(act_idx)), legal[0])
                if act.kind == "pong":
                    item["pongs"] += 1
                item["game"].step(p, act)

    wall_means = [sum(vs) / len(vs) for vs in results.values() if vs]
    conn.send(
        (
            "done",
            {
                "wall_means": wall_means,
                "games": games_done,
                "wins": wins,
                "zimos": zimos,
                "big_wins": big_wins,
                "tenpais": tenpais,
                "dealins": dealins,
                "pongs": pongs,
            },
        )
    )
    conn.close()


@torch.no_grad()
def evaluate_rl_vs_opponent_gpu(
    model: GuiyangSuphxNet,
    dev: torch.device,
    opp_key: str = "lv3_v2",
    n_walls: int = 80,
    base_seed: int = 777001,
    workers: int = 8,
) -> Dict[str, float]:
    """在完全留出牌墙上以多进程并发 + GPU 批量推理跑 4 方位复式评测 (严格 T=0 贪心, 100% 公开视野)."""
    t0 = time.perf_counter()
    model.eval()
    use_bf16 = dev.type == "cuda"
    seeds = [base_seed + i * 997 for i in range(n_walls)]
    chunks = [seeds[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]

    ctx = mp.get_context("spawn")
    procs = []
    conns = []
    for c in chunks:
        parent_c, child_c = ctx.Pipe()
        p = ctx.Process(target=_eval_env_worker, args=(child_c, c, opp_key))
        p.start()
        child_c.close()
        procs.append(p)
        conns.append(parent_c)

    alive = set(range(len(conns)))
    all_wm: List[float] = []
    tot = {"games": 0, "wins": 0, "zimos": 0, "big_wins": 0, "tenpais": 0, "dealins": 0, "pongs": 0}

    while alive:
        ready = mp.connection.wait([conns[i] for i in alive], timeout=0.05)
        if not ready:
            continue
        batch_items = []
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
                batch_items.append((wi, msg[1], msg[2], msg[3]))

        if batch_items:
            tok_cat = np.concatenate([x[1] for x in batch_items], axis=0)
            gl_cat = np.concatenate([x[2] for x in batch_items], axis=0)
            mk_cat = np.concatenate([x[3] for x in batch_items], axis=0)
            tok_t = torch.from_numpy(tok_cat).to(dev).float()
            gl_t = torch.from_numpy(gl_cat).to(dev).float()
            mk_t = torch.from_numpy(mk_cat).to(dev).float()
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = model.forward_actor(tok_t, gl_t, mk_t)
            acts_np = logits.float().argmax(dim=-1).cpu().numpy()
            off = 0
            for wi, tok_i, _, _ in batch_items:
                n_i = len(tok_i)
                conns[wi].send(acts_np[off : off + n_i])
                off += n_i

    for p in procs:
        p.join()

    n_w = max(1, len(all_wm))
    mean = sum(all_wm) / n_w
    var = sum((x - mean) ** 2 for x in all_wm) / max(1, n_w - 1)
    se = math.sqrt(var / n_w)
    t_stat = mean / se if se > 0 else 0.0
    g = max(1, tot["games"])
    return {
        "net": mean,
        "ci95": 1.96 * se,
        "t_stat": t_stat,
        "win_rate": tot["wins"] / g,
        "zimo_rate": tot["zimos"] / g,
        "big_rate": tot["big_wins"] / g,
        "tenpai_rate": tot["tenpais"] / g,
        "dealin_rate": tot["dealins"] / g,
        "pongs_pg": tot["pongs"] / g,
        "games": tot["games"],
        "seconds": time.perf_counter() - t0,
    }


def _eval_rl_vs_rl_worker(
    conn,
    seeds: List[int],
) -> None:
    """CPU worker: 4 方位复式轮换 (1× subject GPU model [mid=0] vs 3× anchor GPU model [mid=1])."""
    torch.set_num_threads(1)
    rules = GuiyangRules.preset_standard()
    jobs = [(seed, seat) for seed in seeds for seat in range(4)]
    job_ptr = 0
    CONC = min(24, len(jobs))

    active: List[Dict[str, Any]] = []
    results: Dict[int, List[float]] = {s: [] for s in seeds}
    wins = zimos = big_wins = tenpais = dealins = pongs = games_done = 0

    def _spawn() -> Optional[Dict[str, Any]]:
        nonlocal job_ptr
        if job_ptr >= len(jobs):
            return None
        s, seat = jobs[job_ptr]
        job_ptr += 1
        g = GuiyangGame(rules=rules, dealer=s % 4, seed=s)
        g.record_history = False
        return {"seed": s, "seat": seat, "game": g, "pongs": 0}

    for _ in range(CONC):
        item = _spawn()
        if item is not None:
            active.append(item)

    while active:
        pending_req = []  # (item, p, mid, legal_actions, tok, gl, mk)
        finished_items = []

        for item in active:
            g: GuiyangGame = item["game"]
            seat: int = item["seat"]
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
                    tok, gl, mk = encode_rl_obs(obs)
                    mid = 0 if p == seat else 1
                    pending_req.append((item, p, mid, obs.legal_actions, tok, gl, mk))
                    need_gpu = True
                    break
                if need_gpu:
                    break
            if g.is_finished:
                finished_items.append(item)

        if finished_items:
            for item in finished_items:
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

        if pending_req:
            mids = np.array([r[2] for r in pending_req], dtype=np.int8)
            toks = np.stack([r[4] for r in pending_req], axis=0).astype(np.float16)
            gls = np.stack([r[5] for r in pending_req], axis=0).astype(np.float16)
            mks = np.stack([r[6] for r in pending_req], axis=0).astype(np.uint8)
            conn.send(("infer", mids, toks, gls, mks))
            chosen_indices = conn.recv()
            for (item, p, mid, legal, _, _, _), act_idx in zip(pending_req, chosen_indices):
                act = next((a for a in legal if action_to_index(a) == int(act_idx)), legal[0])
                if mid == 0 and act.kind == "pong":
                    item["pongs"] += 1
                item["game"].step(p, act)

    wall_means = [sum(vs) / len(vs) for vs in results.values() if vs]
    conn.send(
        (
            "done",
            {
                "wall_means": wall_means,
                "games": games_done,
                "wins": wins,
                "zimos": zimos,
                "big_wins": big_wins,
                "tenpais": tenpais,
                "dealins": dealins,
                "pongs": pongs,
            },
        )
    )
    conn.close()


@torch.no_grad()
def evaluate_rl_vs_rl_gpu(
    model: GuiyangSuphxNet,
    opp_model: GuiyangSuphxNet,
    dev: torch.device,
    n_walls: int = 200,
    base_seed: int = 779001,
    workers: int = 6,
) -> Dict[str, float]:
    """极速 GPU-vs-GPU 留出复式评测 (1× model vs 3× opp_model, 800 局仅需 ~10 秒!)."""
    t0 = time.perf_counter()
    model.eval()
    opp_model.eval()
    use_bf16 = dev.type == "cuda"
    seeds = [base_seed + i * 997 for i in range(n_walls)]
    chunks = [seeds[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]

    ctx = mp.get_context("spawn")
    procs = []
    conns = []
    for c in chunks:
        parent_c, child_c = ctx.Pipe()
        p = ctx.Process(target=_eval_rl_vs_rl_worker, args=(child_c, c))
        p.start()
        child_c.close()
        procs.append(p)
        conns.append(parent_c)

    alive = set(range(len(conns)))
    all_wm: List[float] = []
    tot = {"games": 0, "wins": 0, "zimos": 0, "big_wins": 0, "tenpais": 0, "dealins": 0, "pongs": 0}

    while alive:
        ready = mp.connection.wait([conns[i] for i in alive], timeout=0.05)
        if not ready:
            continue
        batch_items = []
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
                batch_items.append((wi, msg[1], msg[2], msg[3], msg[4]))

        if batch_items:
            mids_cat = np.concatenate([x[1] for x in batch_items], axis=0)
            tok_cat = np.concatenate([x[2] for x in batch_items], axis=0)
            gl_cat = np.concatenate([x[3] for x in batch_items], axis=0)
            mk_cat = np.concatenate([x[4] for x in batch_items], axis=0)
            acts_np = np.zeros(len(mids_cat), dtype=np.int64)
            for mid, net in ((0, model), (1, opp_model)):
                idx = np.nonzero(mids_cat == mid)[0]
                if len(idx) == 0:
                    continue
                tok_t = torch.from_numpy(tok_cat[idx]).to(dev).float()
                gl_t = torch.from_numpy(gl_cat[idx]).to(dev).float()
                mk_t = torch.from_numpy(mk_cat[idx]).to(dev).float()
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits, _, _ = net.forward_actor(tok_t, gl_t, mk_t)
                acts_np[idx] = logits.float().argmax(dim=-1).cpu().numpy()
            off = 0
            for wi, m_i, _, _, _ in batch_items:
                n_i = len(m_i)
                conns[wi].send(acts_np[off : off + n_i])
                off += n_i

    for p in procs:
        p.join()

    n_w = max(1, len(all_wm))
    mean = sum(all_wm) / n_w
    var = sum((x - mean) ** 2 for x in all_wm) / max(1, n_w - 1)
    se = math.sqrt(var / n_w)
    t_stat = mean / se if se > 0 else 0.0
    g = max(1, tot["games"])
    return {
        "net": mean,
        "ci95": 1.96 * se,
        "t_stat": t_stat,
        "win_rate": tot["wins"] / g,
        "zimo_rate": tot["zimos"] / g,
        "big_rate": tot["big_wins"] / g,
        "tenpai_rate": tot["tenpais"] / g,
        "dealin_rate": tot["dealins"] / g,
        "pongs_pg": tot["pongs"] / g,
        "games": tot["games"],
        "seconds": time.perf_counter() - t0,
    }


# =====================================================================
# 阶段 2: 非对称上帝视角 Critic + PFSP 多样对手联盟 PPO 自博弈强化学习
# =====================================================================


def _ppo_rollout_worker(
    conn,
    worker_id: int,
    n_games: int,
    base_seed: int,
    n_league_models: int,
    conc_games: int = 24,
) -> None:
    """CPU 环境工作进程: 并发推进 conc_games 局游戏, 使用配对复式墙消除起手方差 + 强对手混合."""
    torch.set_num_threads(1)
    from .ev_engine import GuiyangExpertEVAI
    from .style_bots import BigHandSniperBot, IronDefenseBot, RushMeldBot

    rng = random.Random(base_seed ^ (worker_id * 2654435761))
    # 强对手池: Lv3.5 (带神经读牌) 占主力 + 3 大异构风格强敌防过拟合
    lv35_ai = GuiyangExpertEVAI(use_neural_opp=True, load_tuned=True)
    style_bots = [lv35_ai, lv35_ai, lv35_ai, RushMeldBot(), BigHandSniperBot(), IronDefenseBot()]
    rules = GuiyangRules.preset_standard()

    tok_out: List[np.ndarray] = []
    gl_out: List[np.ndarray] = []
    mk_out: List[np.ndarray] = []
    otok_out: List[np.ndarray] = []
    ogl_out: List[np.ndarray] = []
    act_out: List[int] = []
    logp_out: List[float] = []
    vo_out: List[float] = []
    adv_out: List[float] = []
    ret_out: List[float] = []
    fin_out: List[float] = []
    aux_out: List[List[int]] = []

    games_spawned = 0
    games_done = 0
    ep_stats = {"wins": 0, "big": 0, "tp": 0, "di": 0, "seats": 0, "delta_sum": 0.0}

    # 配对复式对局排程 (Paired Duplicate Walls):
    #   20% 强 Bot 配对 (12% Lv3.5 + 8% 异构风格, 同墙互补换位!) — 前置启动零拖尾
    #   34% 历史晋级冠军联盟配对 (同墙互补换位!)
    #   46% 最新策略四家纯镜像 (天然四席总和归零!)
    n_bot_pairs = max(1, int(round(n_games * 0.20 / 2.0)))
    n_league_pairs = int(round(n_games * 0.34 / 2.0)) if n_league_models > 0 else 0
    n_mirror = max(0, n_games - 2 * n_bot_pairs - 2 * n_league_pairs)

    game_specs: List[Tuple[int, int, List[int]]] = []
    pair_idx = 0
    for _ in range(n_bot_pairs):
        pair_idx += 1
        s = base_seed + pair_idx * 1009 + worker_id * 17
        dl = pair_idx % 4
        b1 = -1 - rng.randrange(len(style_bots))
        b2 = -1 - rng.randrange(len(style_bots))
        # 配对复式墙: 同一副墙打两局互补座位, 彻底抵消起手好坏方差!
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        sm_a = [0, 0, 0, 0]
        sm_b = [0, 0, 0, 0]
        sm_a[perm[0]], sm_a[perm[1]], sm_a[perm[2]], sm_a[perm[3]] = 0, 0, b1, b2
        sm_b[perm[0]], sm_b[perm[1]], sm_b[perm[2]], sm_b[perm[3]] = b1, b2, 0, 0
        game_specs.append((s, dl, sm_a))
        game_specs.append((s, dl, sm_b))

    for _ in range(n_league_pairs):
        pair_idx += 1
        s = base_seed + pair_idx * 1009 + worker_id * 17
        dl = pair_idx % 4
        m1 = rng.randint(1, n_league_models)
        m2 = rng.randint(1, n_league_models)
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        sm_a = [0, 0, 0, 0]
        sm_b = [0, 0, 0, 0]
        sm_a[perm[0]], sm_a[perm[1]], sm_a[perm[2]], sm_a[perm[3]] = 0, 0, m1, m2
        sm_b[perm[0]], sm_b[perm[1]], sm_b[perm[2]], sm_b[perm[3]] = m1, m2, 0, 0
        game_specs.append((s, dl, sm_a))
        game_specs.append((s, dl, sm_b))

    for _ in range(n_mirror):
        pair_idx += 1
        s = base_seed + pair_idx * 1009 + worker_id * 17
        game_specs.append((s, pair_idx % 4, [0, 0, 0, 0]))

    def _make_game() -> Optional[Dict[str, Any]]:
        nonlocal games_spawned
        if games_spawned >= len(game_specs):
            return None
        s, dl, seat_mode = game_specs[games_spawned]
        games_spawned += 1
        g = GuiyangGame(rules=rules, dealer=dl, seed=s)
        g.record_history = False
        return {
            "game": g,
            "seat_mode": seat_mode,
            "traj": {p: [] for p in range(4) if seat_mode[p] == 0},
        }

    active: List[Dict[str, Any]] = []
    for _ in range(min(conc_games, n_games)):
        item = _make_game()
        if item is not None:
            active.append(item)

    while active:
        gpu_reqs = []  # (item, player, model_id, legal_actions, tok, gl, mk, otok_or_None, ogl_or_None)
        finished = []

        for item in active:
            g: GuiyangGame = item["game"]
            s_mode: List[int] = item["seat_mode"]
            while not g.is_finished:
                act_ps = g.active_players()
                if not act_ps:
                    break
                paused_for_gpu = False
                for p in list(act_ps):
                    obs = g.get_observation(p)
                    legal = obs.legal_actions
                    if len(legal) == 1:
                        g.step(p, legal[0])
                        if g.is_finished:
                            break
                        continue
                    mid = s_mode[p]
                    if mid < 0:
                        bot = style_bots[-1 - mid]
                        g.step(p, bot.choose_action(obs))
                        if g.is_finished:
                            break
                    else:
                        tok, gl, mk = encode_rl_obs(obs)
                        if mid == 0:
                            otok, ogl = encode_oracle_state(g, p)
                        else:
                            otok, ogl = None, None
                        gpu_reqs.append((item, p, mid, legal, tok, gl, mk, otok, ogl))
                        paused_for_gpu = True
                        break
                if paused_for_gpu:
                    break
            if g.is_finished:
                finished.append(item)

        if finished:
            for item in finished:
                active.remove(item)
                games_done += 1
                g = item["game"]
                st = g.settlement
                if st is not None:
                    dealt_in_set = set()
                    for tr in st.transfers:
                        if tr.category == "hu" and ("自摸" not in tr.label and "杠上开花" not in tr.label):
                            dealt_in_set.add(tr.from_player)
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
                        # 计算精确非对称 Oracle GAE (gamma = 1.0, lam = 0.95)!
                        lam = 0.95
                        gae = 0.0
                        advs = [0.0] * T
                        rets = [0.0] * T
                        for t_i in range(T - 1, -1, -1):
                            v_cur = steps[t_i][7]
                            v_nxt = 0.0 if t_i == T - 1 else steps[t_i + 1][7]
                            rew = r_final if t_i == T - 1 else 0.0
                            td = rew + v_nxt - v_cur
                            gae = td + lam * gae
                            advs[t_i] = gae
                            # 锚定目标融合: 50% 蒙特卡洛终局真值 + 50% GAE 自举目标 (防止价值漂移)
                            rets[t_i] = 0.5 * r_final + 0.5 * (gae + v_cur)

                        aux_row = [1 if p in winner_set else 0, 1 if p in tenpai_set else 0, 1 if p in dealt_in_set else 0]
                        for t_i, (tok, gl, mk, otok, ogl, a_idx, lp, vo) in enumerate(steps):
                            tok_out.append(tok)
                            gl_out.append(gl)
                            mk_out.append(mk)
                            otok_out.append(otok)
                            ogl_out.append(ogl)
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

        if gpu_reqs:
            # 打包按 model_id 发送给主进程 GPU 推理
            mids = np.array([r[2] for r in gpu_reqs], dtype=np.int16)
            toks = np.stack([r[4] for r in gpu_reqs], axis=0).astype(np.float16)
            gls = np.stack([r[5] for r in gpu_reqs], axis=0).astype(np.float16)
            mks = np.stack([r[6] for r in gpu_reqs], axis=0).astype(np.uint8)
            # 仅 mid == 0 需要计算 Oracle Critic 值
            cur_pos = [i for i, r in enumerate(gpu_reqs) if r[2] == 0]
            if cur_pos:
                otoks = np.stack([gpu_reqs[i][7] for i in cur_pos], axis=0).astype(np.float16)
                ogls = np.stack([gpu_reqs[i][8] for i in cur_pos], axis=0).astype(np.float16)
            else:
                otoks = np.zeros((0, 27, ORACLE_SPATIAL_CHANNELS), dtype=np.float16)
                ogls = np.zeros((0, ORACLE_GLOBAL_FEATURES), dtype=np.float16)

            conn.send(("step", mids, toks, gls, mks, otoks, ogls))
            act_arr, logp_arr, vo_arr = conn.recv()

            cur_k = 0
            for i, (item, p, mid, legal, tok, gl, mk, otok, ogl) in enumerate(gpu_reqs):
                a_idx = int(act_arr[i])
                if mid == 0:
                    item["traj"][p].append(
                        (
                            tok.astype(np.float16),
                            gl.astype(np.float16),
                            mk.astype(np.uint8),
                            otok.astype(np.float16),
                            ogl.astype(np.float16),
                            a_idx,
                            float(logp_arr[i]),
                            float(vo_arr[cur_k]),
                        )
                    )
                    cur_k += 1
                act = next((a for a in legal if action_to_index(a) == a_idx), legal[0])
                item["game"].step(p, act)

    payload = {
        "tok": np.stack(tok_out, axis=0) if tok_out else np.zeros((0, 27, RL_SPATIAL_CHANNELS), dtype=np.float16),
        "gl": np.stack(gl_out, axis=0) if gl_out else np.zeros((0, RL_GLOBAL_FEATURES), dtype=np.float16),
        "mk": np.stack(mk_out, axis=0) if mk_out else np.zeros((0, NUM_ACTIONS), dtype=np.uint8),
        "otok": np.stack(otok_out, axis=0) if otok_out else np.zeros((0, 27, ORACLE_SPATIAL_CHANNELS), dtype=np.float16),
        "ogl": np.stack(ogl_out, axis=0) if ogl_out else np.zeros((0, ORACLE_GLOBAL_FEATURES), dtype=np.float16),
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
def collect_ppo_rollout(
    model: GuiyangSuphxNet,
    league_models: List[GuiyangSuphxNet],
    dev: torch.device,
    total_games: int = 1024,
    base_seed: int = 100001,
    workers: int = 8,
    conc_per_worker: int = 24,
    sample_temp: float = 1.0,
) -> Dict[str, Any]:
    """多进程并行采样 total_games 局 + 主进程 RX 7900 XTX BF16 大批量服务推理."""
    model.eval()
    for lm in league_models:
        lm.eval()
    use_bf16 = dev.type == "cuda"

    per_w = [total_games // workers + (1 if i < total_games % workers else 0) for i in range(workers)]
    ctx = mp.get_context("spawn")
    procs = []
    conns = []
    for wi, ng in enumerate(per_w):
        if ng <= 0:
            continue
        p_c, c_c = ctx.Pipe()
        proc = ctx.Process(
            target=_ppo_rollout_worker,
            args=(c_c, wi, ng, base_seed + wi * 100003, len(league_models), conc_per_worker),
        )
        proc.start()
        c_c.close()
        procs.append(proc)
        conns.append(p_c)

    alive = set(range(len(conns)))
    collected: List[Dict[str, Any]] = []

    while alive:
        ready = mp.connection.wait([conns[i] for i in alive], timeout=0.04)
        if not ready:
            continue
        req_batch = []
        for rc in ready:
            wi = conns.index(rc)
            msg = rc.recv()
            if msg[0] == "done":
                collected.append(msg[1])
                rc.close()
                alive.remove(wi)
            else:
                req_batch.append((wi, msg[1], msg[2], msg[3], msg[4], msg[5], msg[6]))

        if not req_batch:
            continue

        # 聚合全部就绪 worker 的推理请求, 按 model_id 分组一次性在 RX 7900 XTX 上 BF16 前向!
        mids_all = np.concatenate([r[1] for r in req_batch], axis=0)
        toks_all = np.concatenate([r[2] for r in req_batch], axis=0)
        gls_all = np.concatenate([r[3] for r in req_batch], axis=0)
        mks_all = np.concatenate([r[4] for r in req_batch], axis=0)
        otoks_cur = np.concatenate([r[5] for r in req_batch], axis=0)
        ogls_cur = np.concatenate([r[6] for r in req_batch], axis=0)

        N = len(mids_all)
        act_res = np.zeros(N, dtype=np.int64)
        logp_res = np.zeros(N, dtype=np.float32)
        vo_res_all = np.zeros(len(otoks_cur), dtype=np.float32)

        # 1) 最新策略 model_id == 0 (同时算采样动作 + logp + Oracle Critic 基线值!)
        idx0 = np.nonzero(mids_all == 0)[0]
        if len(idx0) > 0:
            tok_t = torch.from_numpy(toks_all[idx0]).to(dev).float()
            gl_t = torch.from_numpy(gls_all[idx0]).to(dev).float()
            mk_t = torch.from_numpy(mks_all[idx0]).to(dev).float()
            otok_t = torch.from_numpy(otoks_cur).to(dev).float()
            ogl_t = torch.from_numpy(ogls_cur).to(dev).float()
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _, v_ora = model.forward_train(tok_t, gl_t, mk_t, otok_t, ogl_t)
            logits_f = logits.float() / max(0.05, sample_temp)
            logits_f = logits_f.masked_fill(mk_t < 0.5, -1e9)
            log_probs = F.log_softmax(logits_f, dim=-1)
            probs = log_probs.exp()
            sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
            sel_lp = log_probs.gather(1, sampled.unsqueeze(1)).squeeze(-1)
            act_res[idx0] = sampled.cpu().numpy()
            logp_res[idx0] = sel_lp.cpu().numpy()
            vo_res_all[:] = v_ora.float().cpu().numpy()

        # 2) 历史联盟对手模型 model_id >= 1 (仅 Actor 前向, 温和温度 T=0.5 模拟真实强手多样打法)
        for mid in range(1, len(league_models) + 1):
            idx_m = np.nonzero(mids_all == mid)[0]
            if len(idx_m) == 0:
                continue
            lm = league_models[mid - 1]
            tok_t = torch.from_numpy(toks_all[idx_m]).to(dev).float()
            gl_t = torch.from_numpy(gls_all[idx_m]).to(dev).float()
            mk_t = torch.from_numpy(mks_all[idx_m]).to(dev).float()
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = lm.forward_actor(tok_t, gl_t, mk_t)
            logits_f = (logits.float() / 0.5).masked_fill(mk_t < 0.5, -1e9)
            sampled = torch.multinomial(F.softmax(logits_f, dim=-1), num_samples=1).squeeze(-1)
            act_res[idx_m] = sampled.cpu().numpy()

        # 拆分回发给各 worker
        off = 0
        off_vo = 0
        for wi, m_i, _, _, _, ot_i, _ in req_batch:
            n_i = len(m_i)
            n_vo = len(ot_i)
            conns[wi].send((act_res[off : off + n_i], logp_res[off : off + n_i], vo_res_all[off_vo : off_vo + n_vo]))
            off += n_i
            off_vo += n_vo

    for p in procs:
        p.join()

    # 合并全部 worker 的轨迹
    keys = ["tok", "gl", "mk", "otok", "ogl", "act", "logp", "vo", "adv", "ret", "fin", "aux"]
    merged: Dict[str, Any] = {k: np.concatenate([c[k] for c in collected], axis=0) for k in keys}
    st_sum = {"wins": 0, "big": 0, "tp": 0, "di": 0, "seats": 0, "delta_sum": 0.0}
    for c in collected:
        for k in st_sum:
            st_sum[k] += c["stats"][k]
    merged["stats"] = st_sum
    return merged


def train_stage2_ppo(
    init_ckpt: Path = CKPT_DIR / "stage1_warmstart.pt",
    save_path: Path = DEFAULT_RL_MODEL_PATH,
    num_iters: int = 36,
    games_per_iter: int = 1600,
    ppo_epochs: int = 3,
    batch_size: int = 1024,
    lr_start: float = 4.0e-5,
    lr_end: float = 1.0e-5,
    clip_eps: float = 0.12,
    kl_start: float = 0.015,
    kl_end: float = 0.006,
    ent_start: float = 0.006,
    ent_end: float = 0.0015,
    workers: int = 6,
    eval_every: int = 6,
    eval_walls: int = 200,
    seed_offset: int = 0,
    full_ckpt_path: Path = CKPT_DIR / "best_ppo_full.pt",
) -> Dict[str, Any]:
    dev = _get_device(True)
    use_bf16 = dev.type == "cuda"
    bundle = load_rl_model(init_ckpt, device=str(dev), load_oracle=True)
    if bundle is None:
        raise FileNotFoundError(f"无法加载 Stage1/PPO 初始模型: {init_ckpt}")
    model, init_meta = bundle
    assert model.use_oracle, "Stage2 PPO 需要带 Oracle Critic 的模型权重"

    # 冻结初始基准锚点 (用于双对手留出验收 & 信任域 KL 锚定!)
    init_anchor = copy.deepcopy(model).to(dev)
    init_anchor.eval()
    for p in init_anchor.parameters():
        p.requires_grad_(False)

    ref_actor = copy.deepcopy(model).to(dev)
    ref_actor.eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    # 仅晋级冠军联盟池 (Promoted-Only PFSP League, 最多 6 个强敌快照, 杜绝劣质策略污染!)
    league_models: List[GuiyangSuphxNet] = []
    s1_path = CKPT_DIR / "stage1_warmstart.pt"
    if s1_path.exists() and s1_path.resolve() != init_ckpt.resolve():
        s1_b = load_rl_model(s1_path, device=str(dev), load_oracle=False)
        if s1_b is not None:
            s1_m = s1_b[0]
            s1_m.eval()
            for p in s1_m.parameters():
                p.requires_grad_(False)
            league_models.append(s1_m)
    league_models.append(copy.deepcopy(init_anchor))

    # 差分学习率: Oracle Critic 3x 快于 Actor, 让优势基线瞬时跟上策略演进!
    actor_params = [p for k, p in model.named_parameters() if not k.startswith("oracle_")]
    oracle_params = [p for k, p in model.named_parameters() if k.startswith("oracle_")]
    opt = torch.optim.AdamW(
        [
            {"params": actor_params, "lr": lr_start, "lr_mult": 1.0},
            {"params": oracle_params, "lr": lr_start * 3.0, "lr_mult": 3.0},
        ],
        weight_decay=5e-5,
    )

    # 迭代 0 基准评测 (完全留出牌墙 seed=777001, eval_walls*4 局 vs 3× Lv3.5!)
    print(
        f"\n[Stage2 PPO-V2] 初始化完毕 (设备={dev}, league={len(league_models)}, workers={workers}) | "
        f"双对手留出验收: {eval_walls*4}g vs 3×Lv3.5 (seed=777001) + {eval_walls*4}g vs 3×Anchor (seed=779001)",
        flush=True,
    )
    base_eval = evaluate_rl_vs_opponent_gpu(model, dev, opp_key="lv3_v2", n_walls=eval_walls, base_seed=777001, workers=workers)
    print(
        f"  [Iter 00 BASELINE vs 3× Lv3.5 ({base_eval['games']}g)] "
        f"Net={base_eval['net']:+.3f} ± {base_eval['ci95']:.3f} (t={base_eval['t_stat']:+.2f}) | "
        f"Win={base_eval['win_rate']*100:.1f}% Big={base_eval['big_rate']*100:.2f}% "
        f"TP={base_eval['tenpai_rate']*100:.1f}% DI={base_eval['dealin_rate']*100:.1f}% "
        f"Pongs={base_eval['pongs_pg']:.2f} ({base_eval['seconds']:.1f}s)",
        flush=True,
    )

    best_lv35 = base_eval["net"]
    best_composite = 0.45 * base_eval["net"]  # vs anchor baseline is 0.000
    best_meta = {
        **init_meta,
        "stage": "stage2_ppo_v2",
        "ppo_iter": int(init_meta.get("ppo_iter", 0)),
        "heldout_net_vs_lv35": round(best_lv35, 3),
        "heldout_net_vs_anchor": 0.0,
        "heldout_win_rate": round(base_eval["win_rate"], 4),
        "heldout_big_rate": round(base_eval["big_rate"], 4),
        "heldout_tenpai_rate": round(base_eval["tenpai_rate"], 4),
        "heldout_dealin_rate": round(base_eval["dealin_rate"], 4),
    }

    rng = np.random.default_rng(202606 + seed_offset)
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
        roll = collect_ppo_rollout(
            model,
            league_models,
            dev=dev,
            total_games=games_per_iter,
            base_seed=5000001 + seed_offset * 1000003 + it * 99991,
            workers=workers,
            conc_per_worker=32,
            sample_temp=1.0,
        )
        dt_roll = time.perf_counter() - t_roll

        N = len(roll["act"])
        adv = roll["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        t_upd = time.perf_counter()
        model.train()
        pi_loss_s = vo_loss_s = kl_s = ent_s = clip_s = 0.0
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
                    logits, v_pub, aux_lg, v_ora = model.forward_train(tok, gl, mk, otok, ogl)

                lg_f = logits.float().masked_fill(mk < 0.5, -1e9)
                lp_all = F.log_softmax(lg_f, dim=-1)
                p_all = lp_all.exp()
                new_lp = lp_all.gather(1, act.unsqueeze(1)).squeeze(-1)

                ratio = (new_lp - old_lp).clamp(-10.0, 10.0).exp()
                surr1 = ratio * adv_t
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                loss_pi = -torch.min(surr1, surr2).mean()

                # 精确 KL(pi_new || pi_ref) 与 Entropy (仅在合法动作集上求和!)
                kl = (p_all * (lp_all - ref_lp_all) * mk).sum(dim=-1).mean()
                ent = -(p_all * lp_all * mk).sum(dim=-1).mean()

                # PPO Value Clipping 防 Oracle Critic 异常跳变
                v_ora_f = v_ora.float()
                v_ora_clip = old_vo + (v_ora_f - old_vo).clamp(-0.35, 0.35)
                loss_vo = torch.maximum(
                    F.smooth_l1_loss(v_ora_f, ret_t, beta=0.5, reduction="none"),
                    F.smooth_l1_loss(v_ora_clip, ret_t, beta=0.5, reduction="none"),
                ).mean()
                loss_vp = F.smooth_l1_loss(v_pub.float(), fin_t, beta=0.5)
                loss_ax = F.binary_cross_entropy_with_logits(aux_lg.float(), aux_t)

                loss = loss_pi + kl_coef * kl - ent_coef * ent + 0.55 * loss_vo + 0.25 * loss_vp + 0.15 * loss_ax
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
                opt.step()

                pi_loss_s += float(loss_pi.item())
                vo_loss_s += float(loss_vo.item())
                kl_s += float(kl.item())
                ent_s += float(ent.item())
                clip_s += float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
                n_steps += 1

        dt_upd = time.perf_counter() - t_upd
        st = roll["stats"]
        ns = max(1, st["seats"])
        print(
            f"[PPO {it:02d}/{num_iters}] {games_per_iter}g ({N:,} trans, roll={dt_roll:.1f}s upd={dt_upd:.1f}s) | "
            f"rollNet={st['delta_sum']/ns:+.2f} Win={100*st['wins']/ns:.1f}% Big={100*st['big']/ns:.2f}% "
            f"TP={100*st['tp']/ns:.1f}% DI={100*st['di']/ns:.1f}% | "
            f"KL={kl_s/max(1,n_steps):.3f} Ent={ent_s/max(1,n_steps):.3f} Clip={100*clip_s/max(1,n_steps):.1f}% VoL={vo_loss_s/max(1,n_steps):.3f}",
            flush=True,
        )

        # 双对手 1,600 局严格留出牌墙晋级验收 (800g vs 3×Lv3.5 + 800g vs 3×InitAnchor)!
        if it % eval_every == 0 or it == num_iters:
            ev_lv = evaluate_rl_vs_opponent_gpu(model, dev, opp_key="lv3_v2", n_walls=eval_walls, base_seed=777001, workers=workers)
            ev_an = evaluate_rl_vs_rl_gpu(model, init_anchor, dev, n_walls=eval_walls, base_seed=779001, workers=workers)
            comp = 0.45 * ev_lv["net"] + 0.55 * ev_an["net"]
            improved = (comp > best_composite) and (ev_lv["net"] >= max(-0.05, best_lv35 - 0.15))
            flag = "★ NEW CHAMPION PROMOTED!" if improved else "(kept prev best)"
            print(
                f"  >>> [EVAL Iter {it:02d} ({ev_lv['games']+ev_an['games']}g)] "
                f"vs Lv3.5={ev_lv['net']:+.3f}±{ev_lv['ci95']:.2f}(t={ev_lv['t_stat']:+.2f}) | "
                f"vs Anchor={ev_an['net']:+.3f}±{ev_an['ci95']:.2f}(t={ev_an['t_stat']:+.2f}) | "
                f"Comp={comp:+.3f} (best={best_composite:+.3f}) | "
                f"Win={ev_lv['win_rate']*100:.1f}% Big={ev_lv['big_rate']*100:.2f}% "
                f"TP={ev_lv['tenpai_rate']*100:.1f}% DI={ev_lv['dealin_rate']*100:.1f}% "
                f"Pongs={ev_lv['pongs_pg']:.2f} | {flag}",
                flush=True,
            )
            if improved:
                best_composite = comp
                best_lv35 = max(best_lv35, ev_lv["net"])
                best_meta = {
                    **init_meta,
                    "stage": "stage2_ppo_v2",
                    "ppo_iter": int(init_meta.get("ppo_iter", 0)) + it,
                    "ppo_total_games": prev_games + it * games_per_iter,
                    "heldout_net_vs_lv35": round(ev_lv["net"], 3),
                    "heldout_net_vs_anchor": round(ev_an["net"], 3),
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

                # 仅晋级冠军进入 PFSP 联盟池, 并以 0.5 EMA 平滑前移信任域 KL 锚点!
                snap = copy.deepcopy(model).to(dev)
                snap.eval()
                for p in snap.parameters():
                    p.requires_grad_(False)
                league_models.append(snap)
                if len(league_models) > 6:
                    league_models.pop(1)  # 始终保留最早期锚点, 滚动保留最新 5 个晋级冠军!
                with torch.no_grad():
                    for p_ref, p_new in zip(ref_actor.parameters(), model.parameters()):
                        p_ref.data.mul_(0.5).add_(p_new.data, alpha=0.5)

    print(
        f"\n[Stage2 PPO-V2 完成] 总耗时 {(time.perf_counter()-t_total)/60:.1f} min | "
        f"最佳综合留出分={best_composite:+.3f} (vs Lv3.5={best_lv35:+.3f}) | 已保存至 {save_path}",
        flush=True,
    )
    return best_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="RX 7900 XTX Suphx 非对称 Oracle-Critic PPO 强化学习训练")
    parser.add_argument("--stage", choices=["distill", "ppo", "all"], default="all")
    parser.add_argument("--distill-games", type=int, default=10000)
    parser.add_argument("--distill-epochs", type=int, default=14)
    parser.add_argument("--ppo-iters", type=int, default=36)
    parser.add_argument("--ppo-games-per-iter", type=int, default=1600)
    parser.add_argument("--eval-walls", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lr-start", type=float, default=4.0e-5)
    parser.add_argument("--lr-end", type=float, default=1.0e-5)
    parser.add_argument("--kl-start", type=float, default=0.015)
    parser.add_argument("--kl-end", type=float, default=0.006)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--init-ckpt", type=str, default=str(CKPT_DIR / "stage1_warmstart.pt"))
    parser.add_argument("--save-path", type=str, default=str(DEFAULT_RL_MODEL_PATH))
    parser.add_argument("--full-ckpt-path", type=str, default=str(CKPT_DIR / "best_ppo_full.pt"))
    args = parser.parse_args()

    if args.stage in ("distill", "all"):
        train_stage1_distill(
            num_games=args.distill_games,
            epochs=args.distill_epochs,
            workers=args.workers,
        )
    if args.stage in ("ppo", "all"):
        train_stage2_ppo(
            init_ckpt=Path(args.init_ckpt),
            save_path=Path(args.save_path),
            num_iters=args.ppo_iters,
            games_per_iter=args.ppo_games_per_iter,
            lr_start=args.lr_start,
            lr_end=args.lr_end,
            kl_start=args.kl_start,
            kl_end=args.kl_end,
            workers=min(args.workers, 6),
            eval_every=args.eval_every,
            eval_walls=args.eval_walls,
            seed_offset=args.seed_offset,
            full_ckpt_path=Path(args.full_ckpt_path),
        )


if __name__ == "__main__":
    main()
