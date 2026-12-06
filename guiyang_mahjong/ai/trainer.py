"""24核并行自博弈数据生成 + PyTorch GuiyangResNet 多任务蒸馏与优势加权强化训练管线.

训练范式 (Suphx / AlphaZero Expert Iteration + AWR 优势加权自博弈):
  1. 多进程自博弈采样: 用 Lv3 贵阳专家 EV + 关键局面 PIMC 前瞻搜索进行四家自博弈,
     同时覆盖标准贵阳捉鸡与乌骨鸡规则变体
  2. 软策略目标 (Soft Target): 基于候选动作的 EV/PIMC 差值构造温度缩放 softmax 分布,
     并按真实局终零和得分做 AWR 优势加权 (赢分对局强化, 放炮/烧鸡对局弱化)
  3. 多任务联合优化:
     Loss = w_pi * KL(pi_target || pi_pred)
          + w_v  * SmoothL1(V_pred, final_net_score)
          + w_ax * BCE(aux_pred, [won, finished_tenpai, dealt_in])
"""

from __future__ import annotations

import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..engine import ACT_RON, ACT_ZIMO, GuiyangGame
from ..rules import GuiyangRules
from ..tiles import COPIES_PER_TILE, NUM_TILE_TYPES
from .ev_engine import GuiyangExpertEVAI
from .neural_net import (
    DEFAULT_MODEL_PATH,
    NUM_ACTIONS,
    NUM_GLOBAL_FEATURES,
    NUM_SPATIAL_CHANNELS,
    GuiyangResNet,
    action_to_index,
    encode_observation,
    save_model,
)
from .pimc_search import PIMCSearcher


@dataclass
class TrainingReport:
    num_games: int
    num_samples: int
    epochs: int
    gen_seconds: float
    train_seconds: float
    val_policy_top1: float
    val_policy_top3: float
    val_value_mae: float
    val_win_acc: float
    val_tenpai_acc: float
    history: List[Dict[str, float]]
    model_path: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _generate_chunk(args: Tuple) -> Dict[str, np.ndarray]:
    """多进程 worker: 使用 V2 调优专家 + OpponentReadNet + 截断 PIMC 教师在异构强敌混战中生成高质量样本."""
    seeds, use_pimc_prob, pimc_worlds, mix_wugu = args
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    from .style_bots import BigHandSniperBot, IronDefenseBot, RushMeldBot

    ev_ai = GuiyangExpertEVAI(use_neural_opp=True, load_tuned=True)
    leaf_ai = GuiyangExpertEVAI(use_neural_opp=False, load_tuned=True)
    style_pool = [ev_ai, ev_ai, RushMeldBot(), BigHandSniperBot(), IronDefenseBot()]
    searcher = PIMCSearcher(seed=seeds[0] if seeds else 42, max_plies=22, parallel_workers=1)
    rng = random.Random((seeds[0] if seeds else 1) ^ 0x5A5A5A)

    sp_list: List[np.ndarray] = []
    gl_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []
    pi_list: List[np.ndarray] = []
    val_list: List[float] = []
    aux_list: List[List[float]] = []
    weight_list: List[float] = []
    game_id_list: List[int] = []

    for g_idx, seed in enumerate(seeds):
        if mix_wugu and (g_idx % 7 == 0):
            rules = GuiyangRules.preset_wugu_high()
        else:
            rules = GuiyangRules.preset_standard()

        # 65% 纯高水平镜像自博弈, 35% 混入异构强敌 (速攻/清一色狙击/铁血防守) 防止策略窄化!
        if g_idx % 3 == 0:
            seat_ais = [ev_ai, rng.choice(style_pool), rng.choice(style_pool), rng.choice(style_pool)]
        else:
            seat_ais = [ev_ai, ev_ai, ev_ai, ev_ai]

        game = GuiyangGame(rules=rules, dealer=g_idx % 4, seed=seed)
        traj: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        while not game.is_finished:
            for p in list(game.active_players()):
                obs = game.get_observation(p)
                legal = obs.legal_actions
                if len(legal) == 1:
                    game.step(p, legal[0])
                    if game.is_finished:
                        break
                    continue

                # 仅采集由主力 V2 专家控制的座位作为高质量教师样本!
                if seat_ais[p] is not ev_ai:
                    game.step(p, seat_ais[p].choose_action(obs))
                    if game.is_finished:
                        break
                    continue

                evals = ev_ai.analyze(obs)
                is_trivial_hu = evals[0].action.kind in (ACT_ZIMO, ACT_RON)

                profiles = ev_ai.last_profiles if ev_ai.last_profiles is not None else ev_ai.opp_model.analyze_all(obs)
                scores_map = {e.action: e.total_ev for e in evals}
                if (
                    not is_trivial_hu
                    and pimc_worlds > 0
                    and len(evals) >= 2
                    and (evals[0].total_ev - evals[1].total_ev) < 2.4
                    and rng.random() < use_pimc_prob
                ):
                    top_cands = [e.action for e in evals[: min(3, len(evals))]]
                    res_map = searcher.evaluate_candidates(
                        obs, top_cands, profiles, num_worlds=pimc_worlds, leaf_ai=leaf_ai
                    )
                    valid_acts = [a for a, r in res_map.items() if r.num_worlds > 0]
                    if len(valid_acts) >= 2:
                        mean_r = sum(res_map[a].mean_score for a in valid_acts) / len(valid_acts)
                        mean_ev_c = sum(scores_map[a] for a in valid_acts) / len(valid_acts)
                        for a in valid_acts:
                            ev_rel = scores_map[a] - mean_ev_c
                            r_rel = (res_map[a].mean_score - mean_r) * 0.75
                            scores_map[a] = mean_ev_c + 0.62 * ev_rel + 0.38 * r_rel

                ranked = sorted(evals, key=lambda e: scores_map[e.action], reverse=True)
                chosen = ranked[0].action

                if (not is_trivial_hu) or rng.random() < 0.2:
                    sp, gl, lmask = encode_observation(obs, profiles)

                    pi = np.zeros(NUM_ACTIONS, dtype=np.float32)
                    max_s = max(scores_map[a] for a in legal)
                    temp = 0.80
                    exps = []
                    idxs = []
                    for a in legal:
                        idx = action_to_index(a)
                        idxs.append(idx)
                        exps.append(math.exp(max(-12.0, min(0.0, (scores_map[a] - max_s) / temp))))
                    s_exp = sum(exps) + 1e-9
                    for idx, ex in zip(idxs, exps):
                        pi[idx] = ex / s_exp

                    traj.append((p, sp, gl, lmask, pi))

                if (
                    not is_trivial_hu
                    and len(ranked) >= 2
                    and (scores_map[ranked[0].action] - scores_map[ranked[1].action]) < 0.45
                    and rng.random() < 0.08
                ):
                    chosen = ranked[1].action

                game.step(p, chosen)
                if game.is_finished:
                    break

        st = game.settlement
        if st is None:
            continue

        # 统计四家真实胜负/听牌/放炮标签 (杠上开花也属于自摸, 非放炮!)
        dealt_in_set = set()
        for tr in st.transfers:
            if tr.category == "hu" and ("自摸" not in tr.label and "杠上开花" not in tr.label):
                dealt_in_set.add(tr.from_player)
        winner_set = set(st.winners)
        tenpai_set = set(st.tenpai_players)

        for p, sp, gl, lmask, pi in traj:
            delta = float(st.deltas[p])
            # 截断极端长尾分用于稳定回归 (适配独山 -45..+45 尺度)
            clamped_delta = max(-45.0, min(45.0, delta))
            # AWR 优势权重: 赢分/保叫轨迹权重高 (最高 1.65), 放炮/包鸡大输轨迹略降权 (最低 0.55)
            w = math.exp(max(-0.6, min(0.5, delta / 26.0)))

            sp_list.append(sp)
            gl_list.append(gl)
            mask_list.append(lmask)
            pi_list.append(pi)
            val_list.append(clamped_delta)
            aux_list.append([
                1.0 if p in winner_set else 0.0,
                1.0 if p in tenpai_set else 0.0,
                1.0 if p in dealt_in_set else 0.0,
            ])
            weight_list.append(w)
            game_id_list.append(seed)

    if not sp_list:
        return {}

    return {
        "spatial": np.stack(sp_list, axis=0),
        "global": np.stack(gl_list, axis=0),
        "mask": np.stack(mask_list, axis=0),
        "pi": np.stack(pi_list, axis=0),
        "val": np.array(val_list, dtype=np.float32),
        "aux": np.array(aux_list, dtype=np.float32),
        "weight": np.array(weight_list, dtype=np.float32),
        "game_id": np.array(game_id_list, dtype=np.int64),
    }


def train_guiyang_net(
    num_games: int = 800,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1.8e-3,
    use_pimc_prob: float = 0.25,
    pimc_worlds: int = 10,
    seed: int = 202612,
    workers: Optional[int] = None,
    save_path: Path = DEFAULT_MODEL_PATH,
    verbose: bool = True,
) -> TrainingReport:
    """运行端到端 24 核并行自博弈数据生成与 PyTorch GuiyangResNet 训练."""
    t0 = time.perf_counter()
    max_workers = workers if workers is not None else min(os.cpu_count() or 4, 16)
    all_seeds = [seed + i * 104729 for i in range(num_games)]
    chunks = [all_seeds[i::max_workers] for i in range(max_workers)]
    chunks = [c for c in chunks if c]

    if verbose:
        print(f"[Trainer] 启动 {len(chunks)} 核并行自博弈, 计划生成 {num_games} 局高质量对局数据...", flush=True)

    tasks = [(c, use_pimc_prob, pimc_worlds, True) for c in chunks]
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        parts = [p for p in pool.map(_generate_chunk, tasks) if p]

    spatial = np.concatenate([p["spatial"] for p in parts], axis=0)
    glob = np.concatenate([p["global"] for p in parts], axis=0)
    mask = np.concatenate([p["mask"] for p in parts], axis=0)
    pi = np.concatenate([p["pi"] for p in parts], axis=0)
    val = np.concatenate([p["val"] for p in parts], axis=0)
    aux = np.concatenate([p["aux"] for p in parts], axis=0)
    weight = np.concatenate([p["weight"] for p in parts], axis=0)
    game_ids = np.concatenate([p["game_id"] for p in parts], axis=0)

    gen_sec = time.perf_counter() - t0
    n_samples = len(val)
    if verbose:
        print(f"[Trainer] 采集完成: {n_samples:,} 条决策样本 (耗时 {gen_sec:.1f}s), 开始训练 GuiyangResNet...", flush=True)

    # 严格按对局 ID 划分 90% 训练 / 10% 验证, 杜绝同局数据泄漏!
    rng_np = np.random.default_rng(seed)
    uniq_games = np.unique(game_ids)
    rng_np.shuffle(uniq_games)
    n_val_games = max(1, int(len(uniq_games) * 0.10))
    val_game_set = set(uniq_games[:n_val_games].tolist())
    is_val = np.array([gid in val_game_set for gid in game_ids], dtype=bool)
    val_idx = np.where(is_val)[0]
    tr_idx = np.where(~is_val)[0]

    # 使用多核 CPU 线程加速 PyTorch 矩阵计算
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    torch.manual_seed(seed)

    model = GuiyangResNet(channels=112, num_blocks=6, dropout=0.10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.06)

    t_train0 = time.perf_counter()
    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_state = None
    best_row: Optional[Dict[str, float]] = None

    sp_val_t = torch.from_numpy(spatial[val_idx])
    gl_val_t = torch.from_numpy(glob[val_idx])
    mk_val_t = torch.from_numpy(mask[val_idx]) > 0.5
    pi_val_t = torch.from_numpy(pi[val_idx])
    vl_val_t = torch.from_numpy(val[val_idx])
    ax_val_t = torch.from_numpy(aux[val_idx])

    for ep in range(1, epochs + 1):
        model.train()
        rng_np.shuffle(tr_idx)
        tr_loss_sum = 0.0
        n_batches = 0

        for start in range(0, len(tr_idx), batch_size):
            b_idx = tr_idx[start : start + batch_size]
            sp_b = torch.from_numpy(spatial[b_idx])
            gl_b = torch.from_numpy(glob[b_idx])
            mk_b = torch.from_numpy(mask[b_idx]) > 0.5
            pi_b = torch.from_numpy(pi[b_idx])
            vl_b = torch.from_numpy(val[b_idx])
            ax_b = torch.from_numpy(aux[b_idx])
            w_b = torch.from_numpy(weight[b_idx])

            logits, v_pred, aux_logits = model(sp_b, gl_b)
            masked_logits = logits.masked_fill(~mk_b, -1e9)
            log_probs = F.log_softmax(masked_logits, dim=1)

            # AWR 加权软交叉熵损失 (对合法动作上的软分布 KL 散度)
            ce_per_sample = -(pi_b * log_probs.clamp(min=-20.0)).sum(dim=1)
            loss_pi = (ce_per_sample * w_b).mean()
            # 价值回归 (Huber Loss, 缩放到 ~1 尺度)
            loss_v = F.smooth_l1_loss(v_pred / 10.0, vl_b / 10.0)
            # 辅助多任务二分类损失 (胜率 / 听牌率 / 放炮率)
            loss_aux = F.binary_cross_entropy_with_logits(aux_logits, ax_b)

            loss = loss_pi + 0.65 * loss_v + 0.35 * loss_aux
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()

        # 验证评估
        model.eval()
        with torch.no_grad():
            v_logits, v_val, v_aux = model(sp_val_t, gl_val_t)
            v_masked = v_logits.masked_fill(~mk_val_t, -1e9)
            v_logp = F.log_softmax(v_masked, dim=1)
            val_loss_pi = float((-(pi_val_t * v_logp.clamp(min=-20.0)).sum(dim=1)).mean().item())
            val_loss_v = float(F.smooth_l1_loss(v_val / 10.0, vl_val_t / 10.0).item())
            val_loss_aux = float(F.binary_cross_entropy_with_logits(v_aux, ax_val_t).item())
            val_total = val_loss_pi + 0.65 * val_loss_v + 0.35 * val_loss_aux

            pred_top1 = v_masked.argmax(dim=1)
            target_top1 = pi_val_t.argmax(dim=1)
            top1_acc = float((pred_top1 == target_top1).float().mean().item())
            top3_idx = v_masked.topk(min(3, NUM_ACTIONS), dim=1).indices
            top3_acc = float((top3_idx == target_top1.unsqueeze(1)).any(dim=1).float().mean().item())
            val_mae = float((v_val - vl_val_t).abs().mean().item())
            aux_preds = (torch.sigmoid(v_aux) > 0.5).float()
            win_acc = float((aux_preds[:, 0] == ax_val_t[:, 0]).float().mean().item())
            tp_acc = float((aux_preds[:, 1] == ax_val_t[:, 1]).float().mean().item())

        row = {
            "epoch": float(ep),
            "train_loss": round(tr_loss_sum / max(1, n_batches), 4),
            "val_loss": round(val_total, 4),
            "val_top1": round(top1_acc, 4),
            "val_top3": round(top3_acc, 4),
            "val_mae": round(val_mae, 3),
            "win_acc": round(win_acc, 4),
            "tenpai_acc": round(tp_acc, 4),
        }
        history.append(row)

        if val_total < best_val_loss:
            best_val_loss = val_total
            best_row = row
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if verbose and (ep == 1 or ep % 2 == 0 or ep == epochs):
            print(
                f"  Epoch {ep:02d}/{epochs} | tr_loss={row['train_loss']:.3f} | "
                f"val_loss={row['val_loss']:.3f} | top1={top1_acc*100:.1f}% | "
                f"top3={top3_acc*100:.1f}% | V_MAE={val_mae:.2f}分 | 胜/听预测={win_acc*100:.1f}%/{tp_acc*100:.1f}%",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    train_sec = time.perf_counter() - t_train0

    last = best_row or history[-1]
    meta = {
        "arch": "GuiyangResNet-V3 Dushan (36ch/48glob, 112ch×6ResBlocks)",
        "rules_mode": "dushan",
        "num_games": num_games,
        "num_samples": n_samples,
        "epochs": epochs,
        "best_epoch": int(last["epoch"]),
        "val_policy_top1": last["val_top1"],
        "val_policy_top3": last["val_top3"],
        "val_value_mae": last["val_mae"],
        "val_win_acc": last["win_acc"],
        "val_tenpai_acc": last["tenpai_acc"],
        "history": history,
    }
    save_model(model, save_path, meta=meta)
    if verbose:
        print(f"[Trainer] 最优模型已保存至 {save_path} (训练耗时 {train_sec:.1f}s)")

    return TrainingReport(
        num_games=num_games,
        num_samples=n_samples,
        epochs=epochs,
        gen_seconds=round(gen_sec, 2),
        train_seconds=round(train_sec, 2),
        val_policy_top1=last["val_top1"],
        val_policy_top3=last["val_top3"],
        val_value_mae=last["val_mae"],
        val_win_acc=last["win_acc"],
        val_tenpai_acc=last["tenpai_acc"],
        history=history,
        model_path=str(save_path),
    )
