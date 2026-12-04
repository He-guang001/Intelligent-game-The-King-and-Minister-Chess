import torch
import numpy as np

# 复制必要的枚举定义
from enum import Enum


class PieceType(Enum):
    EMPTY = 0
    BLACK_KING = 1
    WHITE_MINISTER = 2


class BoardEncoder:
    """将棋盘状态编码为神经网络输入"""

    def __init__(self):
        self.board_width = 5
        self.board_height = 9

    def encode_state(self, game):
        """
        编码棋盘状态为张量
        通道0: 国王位置
        通道1: 大臣位置
        通道2: 当前玩家（国王=1，大臣=-1）
        通道3: 回合阶段（添子=1，移子=0）
        通道4: 被吃大臣计数归一化
        """
        # 创建5通道的特征图
        state_tensor = torch.zeros(5, self.board_height, self.board_width)

        # 编码棋子位置
        for i in range(self.board_width):
            for j in range(self.board_height):
                # 跳过无效位置
                if (i, j) in getattr(game, 'invalid_points', []):
                    continue

                piece = game.board[i][j]
                if piece == PieceType.BLACK_KING:
                    state_tensor[0, j, i] = 1
                elif piece == PieceType.WHITE_MINISTER:
                    state_tensor[1, j, i] = 1

        # 当前玩家编码
        if game.current_player == PieceType.BLACK_KING:
            state_tensor[2, :, :] = 1
        else:
            state_tensor[2, :, :] = -1

        # 游戏阶段编码
        if game.white_pieces_placed < 24:
            state_tensor[3, :, :] = 1

        # 被吃大臣计数（归一化到0-1）
        state_tensor[4, :, :] = game.white_pieces_eaten / 11.0

        return state_tensor.unsqueeze(0)  # 添加batch维度

    def encode_action(self, action):
        """
        将动作编码为张量
        """
        action_size = self.board_width * self.board_height

        if action[0] == 'place':
            i, j = action[1], action[2]
            action_vec = torch.zeros(action_size * 2)
            idx = j * self.board_width + i
            action_vec[idx] = 1
            return action_vec
        else:  # move
            from_i, from_j, to_i, to_j = action[1], action[2], action[3], action[4]
            action_vec = torch.zeros(action_size * 2)
            from_idx = from_j * self.board_width + from_i
            to_idx = to_j * self.board_width + to_i
            action_vec[action_size + from_idx] = 1
            action_vec[action_size + to_idx] = 1
            return action_vec