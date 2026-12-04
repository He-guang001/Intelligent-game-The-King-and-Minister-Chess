import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import os
import sys
import json
from datetime import datetime

# 添加项目根目录到路径，以便导入 Main 和 core
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# 创建 reports 文件夹（如果不存在）
REPORTS_DIR = os.path.join(ROOT_DIR, 'reports')
os.makedirs(REPORTS_DIR, exist_ok=True)

def collect_training_data(num_games, num_processes=None):
    """使用多进程并行 MCTS 收集高质量训练数据"""
    print("=" * 60)
    print("步骤1: 收集训练数据 (并行模式加速中...)")
    print("=" * 60)
    
    from core.mcts_data_collector import MCTSDataCollector
    from Main import Game
    
    # 创建数据收集器 (调大缓冲区以存储更多并行样本)
    collector = MCTSDataCollector(buffer_size=10000)
    
    # 路径配置
    DATA_PATH = os.path.join(ROOT_DIR, 'datasets', 'mcts_self_play_data.pkl')
    
    # 加载现有数据
    collector.load_data(DATA_PATH)
    
    # 使用并行收集方法 - 替代传统的串行 collect_from_mcts
    collector.collect_parallel(
        num_games=num_games, 
        mcts_iterations=200,   # 并行模式下，适当降低单局迭代量以追求数据广度
        num_processes=num_processes
    )
    
    # 保存数据
    collector.save_data(DATA_PATH)
    print(f"\n✓ 数据收集完成! 总样本数: {len(collector.buffer)}")
    
    return collector


def train_model(collector, epochs, batch_size, save_path=None):
    """训练神经网络模型"""
    if save_path is None:
        save_path = os.path.join(ROOT_DIR, 'models', 'king_minister_neural_net.pth')
        
    print("\n" + "=" * 60)
    print("步骤2: 训练神经网络")
    print("=" * 60)
    
    from core.chess_trainer import ChessTrainer
    
    # 创建训练器
    trainer = ChessTrainer()
    
    # 准备数据集
    print("\n准备训练数据集...")
    
    print(f"数据量: {len(collector.buffer)}")
    print(f"批次大小: {batch_size}")
    print(f"训练轮次: {epochs}")
    
    # 训练模型
    print("\n开始训练...\n")
    train_losses, val_losses, learning_rates = trainer.train(
        collector, 
        save_path=save_path, 
        epochs=epochs, 
        batch_size=batch_size
    )
    
    return trainer, train_losses, val_losses, learning_rates


def visualize_training(train_losses, val_losses, learning_rates=None, save_path=None):
    """可视化训练结果"""
    if save_path is None:
        save_path = os.path.join(ROOT_DIR, 'outputs', 'training_curves.png')
        
    print("\n" + "=" * 60)
    print("步骤3: 可视化训练结果")
    print("=" * 60)
    
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文支持
    plt.rcParams['axes.unicode_minus'] = False
    
    # 根据是否有学习率数据调整布局
    if learning_rates is not None and len(learning_rates) == len(train_losses):
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 训练和验证损失
    axes[0].plot(train_losses, label='训练损失', linewidth=2, color='#2E86DE')
    axes[0].plot(val_losses, label='验证损失', linewidth=2, color='#EE5A6F')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('损失', fontsize=12)
    axes[0].set_title('训练和验证损失曲线', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # 过拟合监测
    overfitting = [tl - vl for tl, vl in zip(train_losses, val_losses)]
    axes[1].plot(overfitting, linewidth=2, color='#F79F1F')
    axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('损失差距', fontsize=12)
    axes[1].set_title('过拟合监测', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # 最终损失对比
    final_metrics = ['训练损失', '验证损失']
    final_values = [train_losses[-1], val_losses[-1]]
    colors = ['#2E86DE', '#EE5A6F']
    bars = axes[2].bar(final_metrics, final_values, color=colors, alpha=0.7, edgecolor='black')
    axes[2].set_ylabel('损失值', fontsize=12)
    axes[2].set_title('最终损失对比', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 学习率曲线（如果有学习率数据）
    if learning_rates is not None and len(learning_rates) == len(train_losses):
        axes[3].plot(learning_rates, linewidth=2, color='#4CAF50')
        axes[3].set_xlabel('Epoch', fontsize=12)
        axes[3].set_ylabel('学习率', fontsize=12)
        axes[3].set_title('学习率变化曲线', fontsize=14, fontweight='bold')
        axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close() # 释放内存
    print(f"训练曲线已保存为 '{save_path}'")
    
    # 显示统计信息
    print(f"\n训练统计:")
    print(f"  最终训练损失: {train_losses[-1]:.4f}")
    print(f"  最终验证损失: {val_losses[-1]:.4f}")
    print(f"  最小验证损失: {min(val_losses):.4f} (Epoch {val_losses.index(min(val_losses)) + 1})")
    if learning_rates is not None and len(learning_rates) > 0:
        print(f"  初始学习率: {learning_rates[0]:.6f}")
        print(f"  最终学习率: {learning_rates[-1]:.6f}")


def evaluate_model(model_path=None):
    """评估训练好的模型并返回评估结果"""
    if model_path is None:
        model_path = os.path.join(ROOT_DIR, 'models', 'king_minister_neural_net.pth')
        
    print("\n" + "=" * 60)
    print("步骤4: 模型评估")
    print("=" * 60)
    
    from core.deep_learning_ai import DeepLearningAI
    from Main import Game, GameState
    
    if not os.path.exists(model_path):
        print(f"模型文件 {model_path} 不存在!")
        return None
    
    # 加载模型
    print(f"\n加载模型: {model_path}")
    ai = DeepLearningAI(model_path)
    
    # 创建测试游戏
    game = Game()
    game.reset_game()
    
    print("\n测试AI决策能力...")
    test_count = 5
    success_count = 0
    
    for i in range(test_count):
        game.reset_game()
        # 测试几步
        for step in range(3):
            if game.state == GameState.GAME_OVER:
                break
            
            action = ai.get_move(game)
            if action:
                success_count += 1
                print(f"  测试 {i+1}-{step+1}: AI成功选择动作 {action}")
            else:
                print(f"  测试 {i+1}-{step+1}: AI未能选择动作")
    
    total_tests = test_count * 3
    success_rate = success_count / total_tests if total_tests > 0 else 0
    
    print(f"\nAI决策成功率: {success_count}/{total_tests} ({success_rate:.2%})")
    print("模型评估完成!")
    
    # 返回评估结果
    return {
        "模型路径": model_path,
        "测试次数": test_count,
        "每次测试步数": 3,
        "总测试步数": total_tests,
        "成功次数": success_count,
        "成功率": success_rate
    }


def save_training_results(results: dict, save_path: str = None) -> str:
    """保存训练结果到reports文件夹
    
    Args:
        results: 包含训练结果的字典
        save_path: 可选的保存路径，默认为reports文件夹下的时间戳命名文件
        
    Returns:
        保存的文件路径
    """
    if save_path is None:
        # 生成时间戳文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(REPORTS_DIR, f"training_results_{timestamp}.json")
    
    # 保存为JSON格式
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n训练结果已保存到: {save_path}")
    return save_path


def main():
    """主函数"""
    import multiprocessing
    # Windows 环境下运行多进程必须调用此函数，否则会产生递归进程
    multiprocessing.freeze_support()
    
    print("国王与大臣棋 - 深度学习快速训练流程 (并行加速版)")
    print("=" * 60)
    print("使用多进程并行的 MCTS 自我对弈数据进行训练")
    print("=" * 60)
    
    # 检查 CUDA
    print(f"\nPyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
    
    # 配置参数
    NUM_GAMES = 50      # 收集局数 (并行模式下可以尝试更多)
    EPOCHS = 20         # 训练轮次
    NUM_PROCESSES = None # 并行进程数，None 为自动分配
    BATCH_SIZE=32
    
    MODEL_PATH = os.path.join(ROOT_DIR, 'models', 'king_minister_neural_net.pth')
    
    print(f"\n训练并行配置:")
    print(f"  收集局数: {NUM_GAMES}")
    print(f"  并行进程数: {multiprocessing.cpu_count() if NUM_PROCESSES is None else NUM_PROCESSES}")
    print(f"  训练轮次: {EPOCHS}")
    print(f"  模型路径: {MODEL_PATH}")
    
    try:
        # 步骤1: 并行收集数据 (大幅提速)
        collector = collect_training_data(num_games=NUM_GAMES, num_processes=NUM_PROCESSES)
        
        # 步骤2: 训练模型 (此时利用 GPU)
        trainer, train_losses, val_losses, learning_rates = train_model(
            collector, 
            epochs=EPOCHS, 
            batch_size=BATCH_SIZE,
            save_path=MODEL_PATH
        )
        
        # 步骤3: 可视化训练结果
        visualize_training(train_losses, val_losses, learning_rates=learning_rates)
        
        # 步骤4: 评估模型 (测试决策准确度)
        evaluation_results = evaluate_model(MODEL_PATH)
        
        # 收集所有训练结果
        results = {
            "时间戳": datetime.now().isoformat(),
            "训练配置": {
                "收集局数": NUM_GAMES,
                "并行进程数": NUM_PROCESSES or multiprocessing.cpu_count(),
                "训练轮次": EPOCHS,
                "批次大小": BATCH_SIZE,
                "模型路径": MODEL_PATH
            },
            "训练结果": {
                "训练损失": train_losses,
                "验证损失": val_losses,
                "最终训练损失": train_losses[-1],
                "最终验证损失": val_losses[-1],
                "最小验证损失": min(val_losses),
                "最小验证损失轮次": val_losses.index(min(val_losses)) + 1,
                "学习率": learning_rates,
                "初始学习率": learning_rates[0],
                "最终学习率": learning_rates[-1]
            },
            "评估结果": evaluation_results,
            "CUDA可用": torch.cuda.is_available(),
            "GPU信息": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        }
        
        # 保存训练结果
        save_training_results(results)
        
        print("\n" + "=" * 60)
        print("✓✓✓ 训练与验证全部完成! ✓✓✓")
        print("=" * 60)
        print(f"\n模型已保存至: {MODEL_PATH}")
        print(f"运行 Main.py 并切换到深度学习模式即可体验加速后的成果。")
        
    except Exception as e:
        print(f"\n训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
