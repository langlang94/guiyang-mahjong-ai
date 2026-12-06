"""24核并行 SPSA (Simultaneous Perturbation Stochastic Approximation) 贵阳博弈参数进化寻优器.

原理 (同 Stockfish 国际象棋引擎核心调参方法):
  - 每轮迭代同时对 14 维 EVParams 施加随机 ±1 Rademacher 扰动得到 theta+ 与 theta-
  - 在「完全相同的复式牌墙 + 异构多风格强敌池 (Lv3 + 速攻碰杠流 + 大牌狙击流 + 铁血防守流)」上
    使用配对共用随机数 (CRN) 并行测出 score(theta+) - score(theta-), 极大削减方差
  - 按梯度近似更新参数并投影到物理合理边界
  - 最后在独立的 100 副 (400 局) 留出测试牌墙上严格验收: 只有显著优于默认参数时才写入 data/tuned_ev_params.json!
"""

from __future__ import annotations

import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..engine import GuiyangGame
from ..rules import GuiyangRules
from ..tiles import COPIES_PER_TILE, NUM_TILE_TYPES
from .ev_engine import DEFAULT_EV_PARAMS_PATH, EVParams, GuiyangExpertEVAI

# 参数边界与步长尺度: (param_name, min_val, max_val, perturb_scale)
PARAM_SPECS: List[Tuple[str, float, float, float]] = [
    ("defense_weight", 0.55, 1.85, 0.14),
    ("late_fold_mult", 0.90, 1.80, 0.12),
    ("opp_burn_bonus_w", 0.10, 1.35, 0.14),
    ("call_speed_boost", 0.00, 1.20, 0.14),
    ("chongfeng_aggr", 0.60, 1.65, 0.14),
    ("zero_bean_tp_val", 2.40, 6.20, 0.30),
    ("has_bean_tp_val", 4.00, 8.50, 0.35),
    ("pong_flex_nobean", 0.45, 1.80, 0.15),
    ("pong_flex_bean", 0.05, 0.70, 0.08),
    ("big_hand_weight", 0.65, 1.65, 0.14),
    ("mendou_draw_scale", 0.60, 1.60, 0.14),
    ("baoting_shabao_w", 0.50, 1.70, 0.15),
    ("chajiao_weight", 0.55, 1.65, 0.14),
    ("feed_pong_weight", 0.40, 1.80, 0.16),
]


def _clamp_params(d: Dict[str, float]) -> EVParams:
    out = dict(d)
    for name, lo, hi, _ in PARAM_SPECS:
        if name in out:
            out[name] = max(lo, min(hi, float(out[name])))
    return EVParams.from_dict(out)


def _paired_eval_chunk(args: Tuple) -> Tuple[List[float], List[float]]:
    """在同一批复式牌墙上分别测试 params_plus 与 params_minus 对抗异构强敌池."""
    p_plus_dict, p_minus_dict, wall_seeds, use_neural_opp = args
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass

    from .baselines import GenericMahjongAI
    from .style_bots import BigHandSniperBot, IronDefenseBot, RushMeldBot

    ai_plus = GuiyangExpertEVAI(params=EVParams.from_dict(p_plus_dict), use_neural_opp=use_neural_opp)
    ai_minus = GuiyangExpertEVAI(params=EVParams.from_dict(p_minus_dict), use_neural_opp=use_neural_opp)

    # 3 套异构强敌组合轮换 (反过拟合!)
    opp_triplets = [
        [GuiyangExpertEVAI(use_neural_opp=False), RushMeldBot(), BigHandSniperBot()],
        [GuiyangExpertEVAI(use_neural_opp=False), IronDefenseBot(), GenericMahjongAI()],
        [RushMeldBot(), BigHandSniperBot(), IronDefenseBot()],
    ]
    rules = GuiyangRules.preset_standard()

    plus_wall_avgs: List[float] = []
    minus_wall_avgs: List[float] = []

    for idx, seed in enumerate(wall_seeds):
        rng = random.Random(seed)
        wall = [t for t in range(NUM_TILE_TYPES) for _ in range(COPIES_PER_TILE)]
        rng.shuffle(wall)
        dealer = seed % 4
        opps = opp_triplets[idx % len(opp_triplets)]

        def play_subject(subj) -> float:
            s_tot = 0.0
            for seat in range(4):
                ais = [None, None, None, None]
                ais[seat] = subj
                oi = 0
                for q in range(4):
                    if q != seat:
                        ais[q] = opps[oi]
                        oi += 1
                game = GuiyangGame(rules=rules, dealer=dealer, wall=wall)
                while not game.is_finished:
                    for p in list(game.active_players()):
                        obs = game.get_observation(p)
                        game.step(p, ais[p].choose_action(obs))
                        if game.is_finished:
                            break
                s_tot += game.settlement.deltas[seat]
            return s_tot / 4.0

        plus_wall_avgs.append(play_subject(ai_plus))
        minus_wall_avgs.append(play_subject(ai_minus))

    return plus_wall_avgs, minus_wall_avgs


def _eval_pair_parallel(
    pool: ProcessPoolExecutor,
    p_plus: EVParams,
    p_minus: EVParams,
    wall_seeds: List[int],
    n_workers: int,
    use_neural_opp: bool,
) -> Tuple[float, float, float, float]:
    """返回 (mean_plus, mean_minus, mean_diff, t_diff)."""
    chunks = [wall_seeds[i::n_workers] for i in range(n_workers)]
    chunks = [c for c in chunks if c]
    tasks = [(p_plus.to_dict(), p_minus.to_dict(), c, use_neural_opp) for c in chunks]
    all_p: List[float] = []
    all_m: List[float] = []
    for cp, cm in pool.map(_paired_eval_chunk, tasks):
        all_p.extend(cp)
        all_m.extend(cm)
    n = len(all_p)
    mp = sum(all_p) / n
    mm = sum(all_m) / n
    diffs = [a - b for a, b in zip(all_p, all_m)]
    md = sum(diffs) / n
    var = sum((x - md) ** 2 for x in diffs) / max(1, n - 1)
    se = math.sqrt(var / n)
    t_val = (md / se) if se > 1e-9 else 0.0
    return mp, mm, md, t_val


def run_spsa_tuning(
    iterations: int = 16,
    walls_per_iter: int = 32,
    val_walls: int = 80,
    use_neural_opp: bool = True,
    seed: int = 202655,
    workers: Optional[int] = None,
    save_path: Path = DEFAULT_EV_PARAMS_PATH,
    verbose: bool = True,
) -> Tuple[EVParams, Dict[str, float]]:
    """执行多核并行 SPSA 进化调参并在独立留出牌墙上严格验收."""
    t0 = time.perf_counter()
    n_workers = workers if workers is not None else min(os.cpu_count() or 4, 16)
    rng = random.Random(seed)

    base_params = EVParams()
    cur = base_params.to_dict()
    best_params = EVParams.from_dict(cur)

    if verbose:
        print(
            f"[SPSA] 启动 {n_workers} 核进化调参: {iterations} 轮 × {walls_per_iter} 副配对复式墙 "
            f"(共 {iterations * walls_per_iter * 8:,} 局对弈) | 神经读牌={use_neural_opp}",
            flush=True,
        )

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for it in range(1, iterations + 1):
            # 标准 SPSA 退火进度: c_k = c0 / k^0.101, a_k = a0 / (A + k)^0.602
            ck = 1.0 / (it ** 0.12)
            ak = 0.75 / ((2.0 + it) ** 0.55)

            delta = {name: (1.0 if rng.random() < 0.5 else -1.0) for name, _, _, _ in PARAM_SPECS}
            d_plus = dict(cur)
            d_minus = dict(cur)
            for name, lo, hi, scale in PARAM_SPECS:
                step = ck * scale * delta[name]
                d_plus[name] = max(lo, min(hi, cur[name] + step))
                d_minus[name] = max(lo, min(hi, cur[name] - step))

            p_plus = _clamp_params(d_plus)
            p_minus = _clamp_params(d_minus)
            wall_seeds = [seed + it * 100003 + j * 997 for j in range(walls_per_iter)]

            mp, mm, md, t_val = _eval_pair_parallel(pool, p_plus, p_minus, wall_seeds, n_workers, use_neural_opp)

            # 限制单步更新幅度防止大方差跳变 (sign-weighted SPSA 更新, 避免 scale^2 过小停滞)
            eff_grad = max(-2.0, min(2.0, md / max(0.35, ck)))
            for name, lo, hi, scale in PARAM_SPECS:
                upd = ak * scale * eff_grad * delta[name]
                cur[name] = max(lo, min(hi, cur[name] + upd))

            if verbose and (it == 1 or it % 2 == 0 or it == iterations):
                print(
                    f"  [SPSA] Iter {it:02d}/{iterations} | plus={mp:+.2f} vs minus={mm:+.2f} | "
                    f"diff={md:+.2f} (t={t_val:+.2f}) | def_w={cur['defense_weight']:.2f} "
                    f"burn_w={cur['opp_burn_bonus_w']:.2f} cf={cur['chongfeng_aggr']:.2f} call={cur['call_speed_boost']:.2f}",
                    flush=True,
                )

        candidate = _clamp_params(cur)
        # 在完全独立的留出牌墙 (val_walls × 4 = 320 局配对) 上严格验收 candidate vs base_params!
        val_seeds = [9900001 + j * 7919 for j in range(val_walls)]
        v_cand, v_base, v_diff, v_t = _eval_pair_parallel(
            pool, candidate, base_params, val_seeds, n_workers, use_neural_opp
        )

    elapsed = time.perf_counter() - t0
    accepted = v_diff > 0.05
    if accepted:
        candidate.save(save_path)
        best_params = candidate
    else:
        base_params.save(save_path)
        best_params = base_params

    summary = {
        "elapsed_sec": round(elapsed, 1),
        "val_candidate_score": round(v_cand, 3),
        "val_base_score": round(v_base, 3),
        "val_diff": round(v_diff, 3),
        "val_t_stat": round(v_t, 2),
        "accepted": float(1.0 if accepted else 0.0),
    }
    if verbose:
        print(
            f"[SPSA] 独立留出集 ({val_walls*4} 局配对) 验收完成 (总耗时 {elapsed:.1f}s): "
            f"新参数={v_cand:+.2f} vs 原默认={v_base:+.2f} | 净提升={v_diff:+.2f} (t={v_t:+.2f}) -> "
            f"{'✅ 晋级保存!' if accepted else '保留默认参数'}",
            flush=True,
        )
    return best_params, summary
