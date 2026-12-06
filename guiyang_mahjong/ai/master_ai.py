"""Lv4 贵阳神算终极混合 AI (GuiyangMasterAI):
  精确多步向听DP + 贵阳专属鸡豆/通行证/报听/查叫EV + 贝叶斯对手读牌防炮
  + PyTorch 残差策略/价值神经网络 (GuiyangResNet)
  + 贝叶斯加权信息集蒙特卡洛前瞻搜索 (CRN PIMC Rollout)

五层融合策略:
  1. 先由 Lv3 专家 EV 与贝叶斯对手模型给出所有合法动作的精确解析 EV 拆解;
  2. 若已加载 PyTorch GuiyangResNet, 计算策略先验概率与全局期望净胜分/和牌/听牌/放炮概率;
  3. 仅在关键分歧或高风险局面 (听牌/1向听/杠/碰/报听/前二EV接近/残局高危) 启动配对 CRN 贝叶斯蒙特卡洛前瞻推演,
     避免在显而易见的局面浪费算力;
  4. 采用逆方差贝叶斯收缩 (Inverse-Variance Shrinkage) 精确融合解析 EV、神经网络先验与 PIMC 终局仿真分,
     既吸收蒙特卡洛前瞻对多人交互/翻牌鸡/查叫的深度洞见, 又彻底杜绝采样噪声导致的失误!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..engine import (
    ACT_BAOTING,
    ACT_DIANDOU,
    ACT_MENDOU,
    ACT_PAPODOU,
    ACT_PASS,
    ACT_PONG,
    ACT_RON,
    ACT_ZIMO,
    Action,
    Observation,
)
from .base import ActionEval, BaseAI
from .ev_engine import GuiyangExpertEVAI
from .neural_net import DEFAULT_MODEL_PATH, GuiyangResNet, load_model
from .opponent_model import OpponentProfile
from .pimc_search import PIMCSearcher, RolloutResult

# 进程级模型缓存, 避免重复加载磁盘权重
_CACHED_NET: Optional[Tuple[GuiyangResNet, Dict]] = None
_NET_LOAD_ATTEMPTED: bool = False


def get_cached_neural_net(path: Path = DEFAULT_MODEL_PATH) -> Optional[Tuple[GuiyangResNet, Dict]]:
    global _CACHED_NET, _NET_LOAD_ATTEMPTED
    if not _NET_LOAD_ATTEMPTED or (path == DEFAULT_MODEL_PATH and _CACHED_NET is None and path.exists()):
        _NET_LOAD_ATTEMPTED = True
        _CACHED_NET = load_model(path)
    return _CACHED_NET


def reload_cached_neural_net(path: Path = DEFAULT_MODEL_PATH) -> Optional[Tuple[GuiyangResNet, Dict]]:
    global _CACHED_NET, _NET_LOAD_ATTEMPTED
    _NET_LOAD_ATTEMPTED = True
    _CACHED_NET = load_model(path)
    return _CACHED_NET


@dataclass
class FullAnalysis:
    evals: List[ActionEval]
    opponents: Dict[int, OpponentProfile]
    tile_danger: List[float]
    neural_value: Optional[float]
    neural_aux: Optional[Tuple[float, float, float]]  # (p_win, p_tenpai, p_dealin)
    pimc_triggered: bool
    pimc_worlds: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "actions": [e.to_dict() for e in self.evals],
            "opponents": {str(k): v.to_dict() for k, v in self.opponents.items()},
            "tile_danger": [round(x, 3) for x in self.tile_danger],
            "neural_value": round(self.neural_value, 2) if self.neural_value is not None else None,
            "neural_aux": {
                "p_win": round(self.neural_aux[0], 3),
                "p_tenpai": round(self.neural_aux[1], 3),
                "p_dealin": round(self.neural_aux[2], 3),
            }
            if self.neural_aux is not None
            else None,
            "pimc_triggered": self.pimc_triggered,
            "pimc_worlds": self.pimc_worlds,
        }


class GuiyangMasterAI(BaseAI):
    """Lv4 贵阳神算 / Lv5 贵阳棋圣 (V2 终极混合架构)."""

    name = "Lv4 贵阳神算(混合)"
    level = 4

    def __init__(
        self,
        rollout_budget: int = 24,
        top_k: int = 4,
        use_neural: bool = True,
        use_neural_opp: bool = True,
        load_tuned: bool = True,
        max_plies: int = 24,
        parallel_workers: int = 1,
        neural_weight: float = 0.55,
        pimc_margin: float = 2.4,
        seed: Optional[int] = None,
        model_path: Path = DEFAULT_MODEL_PATH,
        custom_name: Optional[str] = None,
    ) -> None:
        self.ev_ai = GuiyangExpertEVAI(use_neural_opp=use_neural_opp, load_tuned=load_tuned)
        self.leaf_ai = GuiyangExpertEVAI(use_neural_opp=False, load_tuned=load_tuned)
        self.searcher = PIMCSearcher(seed=seed, max_plies=max_plies, parallel_workers=parallel_workers)
        self.rollout_budget = rollout_budget
        self.top_k = top_k
        self.use_neural = use_neural
        self.neural_weight = neural_weight
        self.pimc_margin = pimc_margin
        self.model_path = model_path
        if custom_name:
            self.name = custom_name
            if "Lv5" in custom_name:
                self.level = 5
        elif rollout_budget >= 48 and parallel_workers > 1:
            self.name = "Lv5 贵阳棋圣(终极)"
            self.level = 5
        elif rollout_budget >= 40:
            self.name = "Lv4+ 贵阳神算·宗师"
        elif rollout_budget == 0 and use_neural:
            self.name = "Lv3.5 贵阳EV+神经"

    def _should_run_pimc(self, obs: Observation, evals: List[ActionEval]) -> bool:
        if self.rollout_budget <= 0 or len(evals) <= 1:
            return False
        # 显而易见的必胡无需推演
        if evals[0].action.kind in (ACT_ZIMO, ACT_RON):
            return False

        gap = evals[0].total_ev - evals[1].total_ev
        scale = 1.35 if obs.rules.dushan_mode else 1.0
        # 1. 关键特殊博弈 (碰 / 明杠 / 暗杠 / 补杠 / 报听): 信噪比极高, 果断启动前瞻!
        if obs.phase in ("claim_discard", "claim_qianggang") and gap < 3.6 * scale:
            return True
        if any(e.action.kind in (ACT_MENDOU, ACT_PAPODOU, ACT_BAOTING) for e in evals[:3]) and gap < 3.6 * scale:
            return True

        # 2. 早期开局 (余牌 > 38 且 >= 2 向听): 解析EV+神经网络信噪比远优于高方差50巡随机推演
        min_sh = min(e.shanten_after for e in evals[:3])
        if obs.wall_remaining > 38 and min_sh >= 2:
            return False

        # 3. 听牌 / 一向听 攻防推折点 & 中残局高危博弈: 启动配对 CRN 蒙特卡洛前瞻!
        if min_sh <= 1 and gap < self.pimc_margin * scale:
            return True
        if obs.wall_remaining <= 28 and gap < 1.35 * scale:
            return True
        if any(e.danger_ev <= -0.9 * scale for e in evals[:3]) and gap < 2.2 * scale:
            return True
        return False

    def full_analysis(self, obs: Observation, force_pimc: bool = False) -> FullAnalysis:
        """执行完整的五层融合分析, 返回带全部可解释指标的 FullAnalysis."""
        evals = self.ev_ai.analyze(obs)
        profiles = self.ev_ai.last_profiles if self.ev_ai.last_profiles is not None else self.ev_ai.opp_model.analyze_all(obs)
        tile_danger = self.ev_ai.opp_model.combined_tile_danger(profiles)

        # 第 4 层: PyTorch 策略与价值神经网络融合
        neural_val: Optional[float] = None
        neural_aux: Optional[Tuple[float, float, float]] = None
        net_bundle = get_cached_neural_net(self.model_path) if self.use_neural else None
        if net_bundle is not None and len(obs.legal_actions) > 1:
            net, _ = net_bundle
            try:
                action_probs, neural_val, neural_aux = net.predict_single(obs, profiles)
                # 将神经网络对数先验转化为温和的期望分修正 (以均值为中心, 保持绝对 EV 尺度稳定)
                n_act = max(1, len(evals))
                uniform_p = 1.0 / n_act
                for ev in evals:
                    p_net = max(1e-4, action_probs.get(ev.action, uniform_p))
                    # 相对均匀先验的对数似然比, 截断在 [-2.2, +2.2]
                    bonus = max(-2.2, min(2.2, math.log(p_net / uniform_p) * 0.42)) * self.neural_weight
                    ev.neural_score = round(p_net * 100.0, 1)  # 百分比置信度供 UI 展示
                    if ev.action.kind not in (ACT_ZIMO, ACT_RON):
                        ev.total_ev += bonus
                evals.sort(key=lambda e: e.total_ev, reverse=True)
            except Exception:
                neural_val = None
                neural_aux = None

        # 第 5 层: 贝叶斯加权 CRN 信息集蒙特卡洛前瞻搜索
        pimc_triggered = False
        actual_worlds = 0
        if (force_pimc and self.rollout_budget > 0 and len(evals) > 1) or self._should_run_pimc(obs, evals):
            pimc_triggered = True
            # 筛选 Top-K 具有竞争力的候选动作 (差距超过 6.0 分的明显劣手不浪费推演)
            best_ev = evals[0].total_ev
            cands = [evals[0].action]
            for e in evals[1 : self.top_k]:
                if best_ev - e.total_ev <= 6.0 or e.action.kind in (ACT_PONG, ACT_DIANDOU, ACT_MENDOU, ACT_PAPODOU, ACT_BAOTING, ACT_PASS):
                    cands.append(e.action)

            if len(cands) >= 2:
                actual_worlds = self.rollout_budget
                rollout_map: Dict[Action, RolloutResult] = self.searcher.evaluate_candidates(
                    obs, cands, profiles, num_worlds=actual_worlds, leaf_ai=self.leaf_ai
                )
                # 计算候选集上的均值中心, 仅用「相对差值」做逆方差贝叶斯融合 (彻底消除绝对基准漂移!)
                valid_r = [rollout_map[a] for a in cands if a in rollout_map and rollout_map[a].num_worlds >= 4]
                if len(valid_r) >= 2:
                    mean_r = sum(r.mean_score for r in valid_r) / len(valid_r)
                    cand_ev_map = {e.action: e.total_ev for e in evals if e.action in rollout_map}
                    mean_ev_cands = sum(cand_ev_map.values()) / len(cand_ev_map)

                    for e in evals:
                        r = rollout_map.get(e.action)
                        if r is None or r.num_worlds < 4:
                            continue
                        e.rollout_ev = r.mean_score
                        # 逆方差贝叶斯权重: SE 越小 (CRN 越一致), PIMC 权重越高 (范围 0.14 .. 0.48)
                        prior_sigma = 3.8 if obs.rules.dushan_mode else 2.6
                        prior_var = prior_sigma * prior_sigma
                        obs_var = max(0.8, r.se_score * r.se_score)
                        w_pimc = min(0.48, max(0.14, prior_var / (prior_var + obs_var * 2.0)))

                        ev_rel = e.total_ev - mean_ev_cands
                        r_rel = (r.mean_score - mean_r) * 0.75
                        fused_rel = (1.0 - w_pimc) * ev_rel + w_pimc * r_rel
                        e.total_ev = mean_ev_cands + fused_rel
                        e.extra["rollout_win_rate"] = round(r.win_rate, 3)
                        e.extra["rollout_tenpai_rate"] = round(r.tenpai_rate, 3)
                        e.extra["rollout_dealin_rate"] = round(r.deal_in_rate, 3)
                        if e.reason:
                            e.reason += f" | 推演{r.mean_score:+.1f}分(胜{int(r.win_rate*100)}%)"

                    evals.sort(key=lambda e: e.total_ev, reverse=True)

        return FullAnalysis(
            evals=evals,
            opponents=profiles,
            tile_danger=tile_danger,
            neural_value=neural_val,
            neural_aux=neural_aux,
            pimc_triggered=pimc_triggered,
            pimc_worlds=actual_worlds,
        )

    def analyze(self, obs: Observation) -> List[ActionEval]:
        return self.full_analysis(obs).evals
