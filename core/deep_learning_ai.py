import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DeepLearningAI:
    """基于深度学习的AI玩家"""

    def __init__(self, model_path=None):
        # 检查设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"深度学习AI使用设备: {self.device}")

        # 导入神经网络
        from core.neural_network import KingMinisterNet
        self.model = KingMinisterNet().to(self.device)

        # 导入编码器
        from core.board_encoder import BoardEncoder
        self.encoder = BoardEncoder()

        # 加载训练好的模型
        if model_path:
            self.load_model(model_path)

        self.model.eval()  # 设置为评估模式

    def load_model(self, path):
        """加载训练好的模型"""
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"深度学习AI模型已从 {path} 加载")
        except Exception as e:
            print(f"加载模型失败: {e}")
            print("将使用随机初始化的模型")

    def get_move(self, game):
        """获取最佳移动"""
        try:
            # 编码当前状态
            state = self.encoder.encode_state(game).to(self.device)

            # 获取神经网络预测
            with torch.no_grad():
                policy_pred, value_pred = self.model(state)

            # 获取所有合法动作
            legal_actions = game.get_all_legal_actions()

            if not legal_actions:
                print("AI: 没有合法动作")
                return None

            # 为每个合法动作评分
            action_scores = []
            for action in legal_actions:
                action_vec = self.encoder.encode_action(action).to(self.device)

                # 计算动作与预测策略的相似度（使用余弦相似度）
                score = F.cosine_similarity(
                    policy_pred.view(1, -1),
                    action_vec.view(1, -1)
                ).item()
                action_scores.append((action, score))

            # 选择评分最高的动作
            best_action, best_score = max(action_scores, key=lambda x: x[1])

            print(f"深度学习AI选择动作: {best_action}, 分数: {best_score:.3f}")
            print(f"局面评估值: {value_pred.item():.3f}")

            return best_action

        except Exception as e:
            print(f"深度学习AI决策错误: {e}")
            import traceback
            traceback.print_exc()
            return None

    def integrate_with_game(self, game):
        """将AI集成到游戏系统中"""
        print("深度学习AI正在思考...")

        action = self.get_move(game)

        if action:
            if action[0] == 'place':
                i, j = action[1], action[2]
                return game.place_piece(i, j)
            else:
                from_i, from_j, to_i, to_j = action[1], action[2], action[3], action[4]
                game.make_move(from_i, from_j, to_i, to_j)
                return True

        return False