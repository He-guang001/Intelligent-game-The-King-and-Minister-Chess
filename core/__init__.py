# Making core a Python package
"""
core 包 - 国王与大臣棋 AlphaZero 核心模块
"""

# 允许从core包直接导入
from .config import AlphaZeroConfig
from .king_ministers_game import KingMinistersGame
from .alpha_zero_net import KingMinistersNet
from .encoder_alpha_zero import AlphaZeroEncoder
from .mcts_alpha_zero import AlphaZeroMCTS

__version__ = "1.0.0"
__all__ = [
    "AlphaZeroConfig",
    "KingMinistersGame",
    "KingMinistersNet",
    "AlphaZeroEncoder",
    "AlphaZeroMCTS"
]