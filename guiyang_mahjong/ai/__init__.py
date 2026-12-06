"""贵阳麻将 AI 模块导出 (V2 终极双神经+SPSA+截断并行PIMC 架构)."""

from .base import ActionEval, BaseAI
from .baselines import GenericMahjongAI, GreedyShantenAI
from .ev_engine import EVParams, GuiyangExpertEVAI
from .master_ai import FullAnalysis, GuiyangMasterAI
from .neural_net import GuiyangResNet
from .opponent_model import OpponentModel, OpponentProfile
from .opponent_read_net import OpponentReadNet
from .pimc_search import PIMCSearcher
from .spsa_tuner import run_spsa_tuning
from .style_bots import BigHandSniperBot, IronDefenseBot, RushMeldBot

__all__ = [
    "ActionEval",
    "BaseAI",
    "GreedyShantenAI",
    "GenericMahjongAI",
    "OpponentModel",
    "OpponentProfile",
    "OpponentReadNet",
    "EVParams",
    "GuiyangExpertEVAI",
    "PIMCSearcher",
    "GuiyangResNet",
    "FullAnalysis",
    "GuiyangMasterAI",
    "RushMeldBot",
    "BigHandSniperBot",
    "IronDefenseBot",
    "run_spsa_tuning",
]
