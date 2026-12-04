#!/usr/bin/env python3
"""
国王与大臣棋 AlphaZero 训练脚本
"""

import os
import sys
import argparse


def setup_environment():
    """设置环境"""
    # 添加项目根目录到Python路径
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    print(f"项目根目录: {project_root}")

    # 检查依赖
    try:
        import torch
        import numpy as np
        print(f"PyTorch版本: {torch.__version__}")
        print(f"NumPy版本: {np.__version__}")

        if torch.cuda.is_available():
            print(f"CUDA可用，GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("使用CPU训练")

    except ImportError as e:
        print(f"依赖缺失: {e}")
        print("请安装: pip install torch numpy")
        sys.exit(1)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='国王与大臣棋 AlphaZero 训练')
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'test', 'evaluate'],
                        help='运行模式: train(训练), test(测试), evaluate(评估)')
    parser.add_argument('--iterations', type=int, default=50,
                        help='训练迭代次数')
    parser.add_argument('--games', type=int, default=10,
                        help='每轮自我对弈游戏数')
    parser.add_argument('--resume', action='store_true',
                        help='从最新检查点恢复训练')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda'],
                        help='训练设备')

    args = parser.parse_args()

    # 设置环境
    setup_environment()

    if args.mode == 'train':
        from ..training.train_alpha_zero import AlphaZeroTrainingLoop
        from ..core.config import AlphaZeroConfig

        # 配置设备
        if args.device != 'auto':
            import torch
            if args.device == 'cuda' and not torch.cuda.is_available():
                print("警告: CUDA不可用，使用CPU")
                args.device = 'cpu'

        # 修改配置
        if args.iterations != 50:
            AlphaZeroConfig.NUM_ITERATIONS = args.iterations

        if args.games != 10:
            AlphaZeroConfig.NUM_SELF_PLAY_GAMES = args.games

        # 创建训练循环
        train_loop = AlphaZeroTrainingLoop(AlphaZeroConfig)

        # 如果恢复训练，加载检查点
        if args.resume:
            train_loop.load_latest_checkpoint()

        # 运行训练
        train_loop.run()

    elif args.mode == 'test':
        # 测试模式
        print("测试模式 - 验证游戏逻辑")
        from ..core.king_ministers_game import KingMinistersGame

        game = KingMinistersGame()
        print("游戏初始化成功")
        print(f"棋盘大小: {game.board_width}x{game.board_height}")
        print(f"当前玩家: {game.current_player}")
        print(f"游戏阶段: {game.game_phase}")

        # 测试几个动作
        moves = game.get_valid_moves()
        print(f"合法动作数: {len(moves)}")

        if moves:
            # 执行一个动作
            action = moves[0]
            print(f"执行动作: {action}")
            game.make_move(action)
            print("动作执行成功")

    elif args.mode == 'evaluate':
        # 评估模式
        print("评估模式 - 测试AI性能")
        # 这里可以添加与现有AI的对战测试


if __name__ == "__main__":
    main()