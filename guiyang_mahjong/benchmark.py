"""24核并行复式发牌 (Duplicate-Wall) 贵阳麻将 AI 公平评测系统.

采用桥牌/竞技麻将标准的复式发牌 (Duplicate Deal):
  每副随机洗好的 108 张牌墙都会进行 4 次座位轮换 (测试 AI 分别坐 东/南/西/北 4 个位置),
  彻底消除起手牌运与庄家位置方差, 以均值 + 标准误 (SE) + 95%置信区间 + 配对 t 统计量
  严格科学地量化各代 AI 的真实实力差距!
"""

from __future__ import annotations

import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from .ai.base import BaseAI
from .ai.baselines import GenericMahjongAI, GreedyShantenAI
from .ai.ev_engine import GuiyangExpertEVAI
from .engine import GuiyangGame
from .rules import GuiyangRules
from .tiles import COPIES_PER_TILE, NUM_TILE_TYPES


def build_ai_by_key(key: str, **kwargs: Any) -> BaseAI:
    """根据字符串标识实例化对应 AI (便于多进程 worker 与前端 API 调用)."""
    k = key.lower().strip()
    if k in ("lv1", "greedy"):
        return GreedyShantenAI()
    if k in ("lv2", "generic"):
        return GenericMahjongAI()
    if k in ("lv3", "ev", "expert"):
        # 纯解析经典 Lv3 (不加载神经读牌和SPSA参数, 保持严谨历史基线!)
        return GuiyangExpertEVAI(use_neural_opp=False, load_tuned=False)
    if k in ("lv3_v2", "ev_v2"):
        cfg = dict(use_neural_opp=True, load_tuned=True)
        cfg.update(kwargs)
        return GuiyangExpertEVAI(**cfg)
    if k in ("rush", "rush_meld"):
        from .ai.style_bots import RushMeldBot
        return RushMeldBot()
    if k in ("sniper", "bighand"):
        from .ai.style_bots import BigHandSniperBot
        return BigHandSniperBot()
    if k in ("iron", "defense"):
        from .ai.style_bots import IronDefenseBot
        return IronDefenseBot()
    if k in ("lv4", "master", "pro", "pimc", "hybrid"):
        from .ai.master_ai import GuiyangMasterAI
        return GuiyangMasterAI(rollout_budget=24, top_k=4, use_neural=True, use_neural_opp=True, load_tuned=True, **kwargs)
    if k in ("lv4_fast", "master_fast"):
        from .ai.master_ai import GuiyangMasterAI
        return GuiyangMasterAI(rollout_budget=18, top_k=3, use_neural=True, use_neural_opp=True, load_tuned=True, **kwargs)
    if k in ("lv4_ultra", "master_ultra"):
        from .ai.master_ai import GuiyangMasterAI
        return GuiyangMasterAI(rollout_budget=48, top_k=5, use_neural=True, use_neural_opp=True, load_tuned=True, parallel_workers=4, **kwargs)
    if k in ("lv5", "grandmaster", "qisheng"):
        from .ai.master_ai import GuiyangMasterAI
        cfg = dict(
            rollout_budget=64,
            top_k=5,
            use_neural=True,
            use_neural_opp=True,
            load_tuned=True,
            max_plies=24,
            parallel_workers=6,
            neural_weight=0.45,
            pimc_margin=2.8,
            custom_name="Lv5 贵阳棋圣(终极)",
        )
        cfg.update(kwargs)
        return GuiyangMasterAI(**cfg)
    if k in ("lv5_fast", "qisheng_fast"):
        # 专为16核并行复式评测优化的 Lv5 (单进程截断30世界+全套V3双神经+SPSA调优)
        from .ai.master_ai import GuiyangMasterAI
        cfg = dict(
            rollout_budget=30,
            top_k=4,
            use_neural=True,
            use_neural_opp=True,
            load_tuned=True,
            max_plies=24,
            parallel_workers=1,
            neural_weight=0.45,
            pimc_margin=2.6,
            custom_name="Lv5 贵阳棋圣",
        )
        cfg.update(kwargs)
        return GuiyangMasterAI(**cfg)
    if k in ("neural", "net"):
        from .ai.master_ai import GuiyangMasterAI
        return GuiyangMasterAI(rollout_budget=0, use_neural=True, use_neural_opp=True, load_tuned=True, **kwargs)
    if k in ("lv6", "qishen", "lv6_fast", "qishen_fast", "rl", "lv6_rl", "suphx"):
        # 纯端到端 0 搜索 18.95M Dual-V7 跨架构双脑强化学习 Transformer (实测 2,400 局双向对 P48 +0.742, t=+3.83, CPU ~49.5ms!)
        from .ai.rl_net import GuiyangRLAI
        cfg = dict(device="cpu", temperature=0.0, custom_name="Lv6 贵阳棋神(18.95M Dual-V7)")
        cfg.update(kwargs)
        return GuiyangRLAI(**cfg)
    if k in ("lv7", "neural_pimc", "neural_search"):
        from .ai.neural_pimc import GuiyangNeuralSearchAI
        cfg = dict(
            rollout_budget=28,
            top_k=3,
            max_plies=14,
            device="cpu",
            custom_name="Lv7 贵阳棋神(纯神经前瞻)",
        )
        cfg.update(kwargs)
        return GuiyangNeuralSearchAI(**cfg)
    if k in ("lv6_hybrid", "rl_ev_pimc"):
        from .ai.master_ai import GuiyangMasterAI
        cfg = dict(
            rollout_budget=32,
            top_k=4,
            use_neural=True,
            use_rl_net=True,
            use_neural_opp=True,
            load_tuned=True,
            max_plies=24,
            parallel_workers=1,
            rl_weight=0.95,
            pimc_margin=2.6,
            custom_name="Lv6-Hybrid 贵阳棋神(RL+EV+前瞻)",
        )
        cfg.update(kwargs)
        return GuiyangMasterAI(**cfg)
    if k in ("rl_search", "rl_pimc"):
        from .ai.master_ai import GuiyangRLSearchAI
        cfg = dict(
            rollout_budget=32,
            top_k=4,
            max_plies=24,
            parallel_workers=1,
            custom_name="Lv6-Search 贵阳棋神(RL+经典前瞻)",
        )
        cfg.update(kwargs)
        return GuiyangRLSearchAI(**cfg)
    raise ValueError(f"未知的 AI 类型: {key!r}")


@dataclass
class BenchmarkStats:
    subject_name: str
    opponent_name: str
    num_walls: int
    total_games: int
    elapsed_sec: float
    avg_net_score: float
    se_net_score: float
    ci95_low: float
    ci95_high: float
    t_stat: float
    win_rate: float
    opp_avg_win_rate: float
    zimo_rate: float
    deal_in_rate: float
    tenpai_rate: float
    burn_rate: float
    avg_hu_income: float
    avg_bean_income: float
    avg_chicken_income: float
    avg_chajiao_income: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def format_report(self) -> str:
        return (
            f"=== {self.subject_name} vs 3×{self.opponent_name} "
            f"({self.num_walls}副复式墙 = {self.total_games}局, 耗时 {self.elapsed_sec:.1f}s) ===\n"
            f"  场均净胜分 : {self.avg_net_score:+.2f} ± {1.96 * self.se_net_score:.2f} (95% CI [{self.ci95_low:+.2f}, {self.ci95_high:+.2f}], t={self.t_stat:+.2f})\n"
            f"  和牌率     : {self.win_rate * 100:.1f}% (对手平均 {self.opp_avg_win_rate * 100:.1f}%) | 自摸率: {self.zimo_rate * 100:.1f}%\n"
            f"  听牌率     : {self.tenpai_rate * 100:.1f}% | 烧鸡烧豆率: {self.burn_rate * 100:.1f}% | 放炮率: {self.deal_in_rate * 100:.1f}%\n"
            f"  分项场均   : 胡牌 {self.avg_hu_income:+.2f} | 豆分 {self.avg_bean_income:+.2f} | "
            f"鸡分 {self.avg_chicken_income:+.2f} | 查叫 {self.avg_chajiao_income:+.2f}"
        )


def _eval_wall_chunk(args: Tuple) -> Dict[str, Any]:
    """多进程 worker: 对一批复式牌墙完成 4 方位轮换对局."""
    subject_key, opp_key, rules_dict, wall_seeds, subject_kwargs, opp_kwargs = args
    # 防止多进程下 PyTorch OpenMP 线程互相抢占 CPU
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    rules = GuiyangRules.from_dict(rules_dict)
    subject_ai = build_ai_by_key(subject_key, **(subject_kwargs or {}))
    opp_ai = build_ai_by_key(opp_key, **(opp_kwargs or {}))

    wall_avg_scores: List[float] = []
    total_games = 0
    wins = 0
    opp_wins = 0
    zimos = 0
    dealins = 0
    tenpais = 0
    burns = 0
    cat_sum = {"hu": 0.0, "bean": 0.0, "chicken": 0.0, "chajiao": 0.0}

    for seed in wall_seeds:
        rng = random.Random(seed)
        wall = [t for t in range(NUM_TILE_TYPES) for _ in range(COPIES_PER_TILE)]
        rng.shuffle(wall)
        dealer = seed % 4
        wall_sum = 0.0

        for seat in range(4):
            ais = [opp_ai, opp_ai, opp_ai, opp_ai]
            ais[seat] = subject_ai
            game = GuiyangGame(rules=rules, dealer=dealer, wall=wall)
            while not game.is_finished:
                for p in list(game.active_players()):
                    obs = game.get_observation(p)
                    game.step(p, ais[p].choose_action(obs))
                    if game.is_finished:
                        break
            st = game.settlement
            assert st is not None
            total_games += 1
            wall_sum += st.deltas[seat]

            if seat in st.winners:
                wins += 1
            if seat in st.tenpai_players:
                tenpais += 1
            if seat in st.burned_players:
                burns += 1

            for q in range(4):
                if q != seat and q in st.winners:
                    opp_wins += 1

            dealt_in = False
            got_zimo = False
            for tr in st.transfers:
                cat = tr.category if tr.category in cat_sum else "chicken"
                is_zimo_lbl = ("自摸" in tr.label) or ("杠上开花" in tr.label)
                if tr.to_player == seat:
                    cat_sum[cat] += tr.points
                    if tr.category == "hu" and is_zimo_lbl:
                        got_zimo = True
                elif tr.from_player == seat:
                    cat_sum[cat] -= tr.points
                    if tr.category == "hu" and not is_zimo_lbl:
                        dealt_in = True
            if dealt_in:
                dealins += 1
            if got_zimo:
                zimos += 1

        wall_avg_scores.append(wall_sum / 4.0)

    return {
        "subject_name": subject_ai.name,
        "opponent_name": opp_ai.name,
        "wall_avg_scores": wall_avg_scores,
        "total_games": total_games,
        "wins": wins,
        "opp_wins": opp_wins,
        "zimos": zimos,
        "dealins": dealins,
        "tenpais": tenpais,
        "burns": burns,
        "cat_sum": cat_sum,
    }


def run_duplicate_benchmark(
    subject_key: str,
    opponent_key: str,
    num_walls: int = 50,
    rules: Optional[GuiyangRules] = None,
    seed: int = 202612,
    workers: Optional[int] = None,
    subject_kwargs: Optional[Dict[str, Any]] = None,
    opp_kwargs: Optional[Dict[str, Any]] = None,
) -> BenchmarkStats:
    """运行多核并行复式发牌评测 (num_walls × 4 局)."""
    t0 = time.perf_counter()
    rules = rules or GuiyangRules.preset_standard()
    rules_dict = rules.to_dict()
    wall_seeds = [seed + i * 7919 for i in range(num_walls)]

    _TORCH_KEYS = {"lv3_v2", "ev_v2", "lv4", "lv4_fast", "lv4_ultra", "master", "master_fast", "master_ultra", "pro", "pimc", "hybrid", "lv5", "lv5_fast", "grandmaster", "qisheng", "qisheng_fast", "neural", "net", "rl", "lv6_rl", "suphx", "lv6", "qishen", "lv6_fast", "qishen_fast", "lv6_hybrid", "rl_ev_pimc", "rl_search", "rl_pimc", "lv7", "neural_pimc", "neural_search"}
    uses_torch = (subject_key.lower().strip() in _TORCH_KEYS) or (opponent_key.lower().strip() in _TORCH_KEYS)
    default_cap = 4 if (os.name == "nt" and uses_torch) else 16
    max_workers = workers if workers is not None else min(os.cpu_count() or 4, default_cap, max(1, num_walls))

    if max_workers <= 1 or num_walls <= 4:
        chunks_res = [
            _eval_wall_chunk((subject_key, opponent_key, rules_dict, wall_seeds, subject_kwargs, opp_kwargs))
        ]
    else:
        chunks = [wall_seeds[i::max_workers] for i in range(max_workers)]
        chunks = [c for c in chunks if c]
        tasks = [
            (subject_key, opponent_key, rules_dict, c, subject_kwargs, opp_kwargs)
            for c in chunks
        ]
        with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            chunks_res = list(pool.map(_eval_wall_chunk, tasks))

    subject_name = chunks_res[0]["subject_name"]
    opp_name = chunks_res[0]["opponent_name"]
    wall_avgs: List[float] = []
    total_games = 0
    wins = opp_wins = zimos = dealins = tenpais = burns = 0
    cat_sum = {"hu": 0.0, "bean": 0.0, "chicken": 0.0, "chajiao": 0.0}

    for r in chunks_res:
        wall_avgs.extend(r["wall_avg_scores"])
        total_games += r["total_games"]
        wins += r["wins"]
        opp_wins += r["opp_wins"]
        zimos += r["zimos"]
        dealins += r["dealins"]
        tenpais += r["tenpais"]
        burns += r["burns"]
        for k in cat_sum:
            cat_sum[k] += r["cat_sum"][k]

    n_w = len(wall_avgs)
    mean_net = sum(wall_avgs) / n_w
    if n_w > 1:
        var = sum((x - mean_net) ** 2 for x in wall_avgs) / (n_w - 1)
        se = math.sqrt(var / n_w)
    else:
        se = 0.0
    t_stat = (mean_net / se) if se > 1e-9 else 0.0
    elapsed = time.perf_counter() - t0

    return BenchmarkStats(
        subject_name=subject_name,
        opponent_name=opp_name,
        num_walls=n_w,
        total_games=total_games,
        elapsed_sec=elapsed,
        avg_net_score=mean_net,
        se_net_score=se,
        ci95_low=mean_net - 1.96 * se,
        ci95_high=mean_net + 1.96 * se,
        t_stat=t_stat,
        win_rate=wins / total_games,
        opp_avg_win_rate=opp_wins / (total_games * 3),
        zimo_rate=zimos / total_games,
        deal_in_rate=dealins / total_games,
        tenpai_rate=tenpais / total_games,
        burn_rate=burns / total_games,
        avg_hu_income=cat_sum["hu"] / total_games,
        avg_bean_income=cat_sum["bean"] / total_games,
        avg_chicken_income=cat_sum["chicken"] / total_games,
        avg_chajiao_income=cat_sum["chajiao"] / total_games,
    )
