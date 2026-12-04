import os
import sys

import numpy as np
import torch
from collections import deque
import multiprocessing as mp
from functools import partial




class SelfPlayCollector:
    """自我对弈数据收集器"""

    def __init__(self, config):
        self.config = config
        self.buffer = deque(maxlen=10000)

    def collect_self_play_data(self, model, encoder, num_games=2):
        """收集自我对弈数据"""
        # from core.king_ministers_game import KingMinistersGame
        # from core.mcts_alpha_zero import AlphaZeroMCTS
        from core.king_ministers_game import KingMinistersGame
        from core.mcts_alpha_zero import AlphaZeroMCTS

        print(f"开始收集 {num_games} 局自我对弈数据...")

        model.eval()
        mcts = AlphaZeroMCTS(model, encoder, self.config)

        all_samples = []

        for game_idx in range(num_games):
            game = KingMinistersGame()
            game_samples = []

            move_count = 0

            while True:
                # 检查游戏是否结束
                game_over, winner = game.is_game_over()
                if game_over or move_count >= self.config.MAX_MOVES_PER_GAME:
                    break

                # 使用MCTS选择动作
                action_probs, _ = mcts.search(game)

                # 选择动作（带温度）
                actions = list(action_probs.keys())
                probs = list(action_probs.values())

                if move_count < self.config.TEMPERATURE_THRESHOLD:
                    # 使用带温度的采样
                    action_idx = np.random.choice(len(actions), p=probs)
                    action = actions[action_idx]
                    # action = np.random.choice(actions, p=probs)
                else:
                    # 选择概率最高的动作
                    action = actions[np.argmax(probs)]

                # 保存训练样本
                game_samples.append({
                    'state': game.copy(),
                    'action': action,
                    'player': 1 if game.current_player.value == 1 else -1
                })

                # 执行动作
                game.make_move(action)
                move_count += 1

            # 为样本分配价值
            game_over, winner = game.is_game_over()

            if game_over:
                if winner:
                    result = 1 if winner.value == 1 else -1
                else:
                    result = 0
            else:
                # 未结束的游戏，使用最终位置评估
                result = 0

            # 处理样本
            for sample in game_samples:
                sample['value'] = result * sample['player']
                all_samples.append({
                    'state': sample['state'],
                    'action': sample['action'],
                    'value': sample['value']
                })

            print(f"游戏 {game_idx + 1}/{num_games} 完成, "
                  f"结果: {result}, 样本: {len(game_samples)}")

        # 添加到缓冲区
        self.buffer.extend(all_samples)

        print(f"数据收集完成，总样本数: {len(all_samples)}")

        return all_samples