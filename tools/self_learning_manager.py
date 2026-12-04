import os
import sys
import pickle
import torch
import copy

# 添加项目根目录到路径，以便导入 Main 和 core
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.board_encoder import BoardEncoder
from core.neural_network import KingMinisterNet
from core.chess_trainer import ChessTrainer
from core.mcts_data_collector import MCTSDataCollector
from Main import Game, GameMode, GameState

class SelfLearningManager:
    """自我学习管理器：管理人类经验启动与AI自我迭代"""
    
    def __init__(self, 
                 human_data_path=os.path.join(ROOT_DIR, 'datasets', 'human_expert_data.pkl'),
                 ai_data_path=os.path.join(ROOT_DIR, 'datasets', 'self_play_v1.pkl'),
                 model_path=os.path.join(ROOT_DIR, 'models', 'self_learning_model.pth')):
        self.human_data_path = human_data_path
        self.ai_data_path = ai_data_path
        self.model_path = model_path
        self.trainer = ChessTrainer()
        self.encoder = BoardEncoder()

    def phase_1_init_from_human(self, epochs=20):
        """阶段1：从人类数据中学习种子模型"""
        if not os.path.exists(self.human_data_path):
            print(f"找不到人类数据文件: {self.human_data_path}")
            print("请先运行 pvp_data_collector.py 录入对弈样本。")
            return False

        print("\n" + "="*50)
        print("阶段 1: 从人类专家数据中学习...")
        print("="*50)
        
        # 加载数据
        with open(self.human_data_path, 'rb') as f:
            data = pickle.load(f)
        
        print(f"已加载 {len(data)} 个专家样本。")
        
        # 训练并保存为种子模型
        self.trainer.train(data, self.model_path, epochs=epochs)
        print(f"种子模型已保存为: {self.model_path}")
        return True

    def phase_2_generate_ai_data(self, num_games=10, mcts_iterations=100):
        """阶段2：AI使用当前知识进行自我对弈产生新数据"""
        print("\n" + "="*50)
        print("阶段 2: AI 自我对弈进化 (并行模式)...")
        print("="*50)
        
        # 使用并行收集加速自我对弈
        collector = MCTSDataCollector()
        
        print(f"正在生成 {num_games} 局自我对弈数据...")
        # 传入模型路径以激活 AlphaZero 加速
        collector.collect_parallel(
            num_games=num_games, 
            mcts_iterations=mcts_iterations,
            model_path=self.model_path if os.path.exists(self.model_path) else None
        )
        collector.save_data(self.ai_data_path)
        
        print(f"AI 样本生成完成，总计: {len(collector.buffer)}")
        return True

    def phase_3_reinforcement_training(self, epochs=10):
        """阶段3：结合人类和AI数据进行强化训练"""
        print("\n" + "="*50)
        print("阶段 3: 知识融合与强化训练...")
        print("="*50)
        
        # 合并所有数据
        all_data = []
        
        # 加载人类数据 (权重可以更高)
        if os.path.exists(self.human_data_path):
            with open(self.human_data_path, 'rb') as f:
                all_data.extend(pickle.load(f))
        
        # 加载AI自我对弈数据
        if os.path.exists(self.ai_data_path):
            with open(self.ai_data_path, 'rb') as f:
                all_data.extend(pickle.load(f))
                
        print(f"训练数据集大小: {len(all_data)} (人类 + AI)")
        
        # 继续在当前模型基础上微调
        self.trainer.train(all_data, self.model_path, epochs=epochs)
        print(f"强化后的模型已保存为: {self.model_path}")

def run_workflow():
    manager = SelfLearningManager()
    
    # 检查人类数据是否存在
    if not os.path.exists(manager.human_data_path):
        print("【提示】未检测到人类数据，请通过 pvp_data_collector.py 至少完成一局对弈。")
        return

    # 1. 启动种子训练
    manager.phase_1_init_from_human(epochs=20)
    
    # 2. 模拟迭代循环（演示 1 次）
    print("\n>>> 开始第一轮自我进化迭代...")
    manager.phase_2_generate_ai_data(num_games=5, mcts_iterations=100)
    manager.phase_3_reinforcement_training(epochs=10)
    
    print("\n" + "#"*50)
    print("自我学习演示循环完成！")
    print(f"当前最强模型: {manager.model_path}")
    print("#"*50)

if __name__ == "__main__":
    run_workflow()
