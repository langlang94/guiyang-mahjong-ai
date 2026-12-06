"""AI 抽象基类与统一决策评估数据结构."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..engine import Action, Observation


@dataclass
class ActionEval:
    """单个候选动作的完整博弈期望拆解 (所有数值均以底分/番为单位)."""
    action: Action
    total_ev: float
    win_ev: float = 0.0             # 和牌/查叫进攻期望
    chicken_bean_ev: float = 0.0    # 鸡豆净期望 (含冲锋/责任/烧鸡风险)
    danger_ev: float = 0.0          # 放炮/抢杠/热炮风险期望 (通常 <= 0)
    rollout_ev: Optional[float] = None
    neural_score: Optional[float] = None
    shanten_after: int = 99
    live_ukeire: int = 0
    reason: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action.to_dict(),
            "total_ev": round(self.total_ev, 3),
            "win_ev": round(self.win_ev, 3),
            "chicken_bean_ev": round(self.chicken_bean_ev, 3),
            "danger_ev": round(self.danger_ev, 3),
            "rollout_ev": round(self.rollout_ev, 3) if self.rollout_ev is not None else None,
            "neural_score": round(self.neural_score, 3) if self.neural_score is not None else None,
            "shanten_after": self.shanten_after,
            "live_ukeire": self.live_ukeire,
            "reason": self.reason,
        }


class BaseAI(ABC):
    name: str = "BaseAI"
    level: int = 0

    @abstractmethod
    def analyze(self, obs: Observation) -> List[ActionEval]:
        """对当前所有合法动作进行打分, 按 total_ev 从高到低排序返回."""

    def choose_action(self, obs: Observation) -> Action:
        if len(obs.legal_actions) == 1:
            return obs.legal_actions[0]
        evals = self.analyze(obs)
        return evals[0].action
