import os
import pickle
import torch
import numpy as np
from datetime import datetime


class AlphaZeroTrainingLoop:
    """AlphaZero训练循环"""

    def __init__(self, config):
        self.config = config

        # 创建目录
        self.create_directories()

        # 初始化组件
        self.init_components()

        # 训练状态
        self.iteration = 0
        self.best_loss = float('inf')

    def create_directories(self):
        """创建必要的目录"""
        os.makedirs(self.config.MODEL_DIR, exist_ok=True)
        os.makedirs(self.config.DATA_DIR, exist_ok=True)
        os.makedirs(self.config.LOG_DIR, exist_ok=True)

        # 创建子目录
        os.makedirs(os.path.join(self.config.MODEL_DIR, 'checkpoints'), exist_ok=True)
        os.makedirs(os.path.join(self.config.DATA_DIR, 'self_play'), exist_ok=True)

    def init_components(self):
        """初始化组件"""
        from core.alpha_zero_net import KingMinistersNet
        from core.encoder_alpha_zero import AlphaZeroEncoder
        from core.alpha_zero_trainer import AlphaZeroTrainer
        from self_play.alpha_zero_collector import SelfPlayCollector

        # 编码器
        self.encoder = AlphaZeroEncoder(self.config)

        # 神经网络
        self.model = KingMinistersNet(self.config)

        # 训练器
        self.trainer = AlphaZeroTrainer(self.model, self.encoder, self.config)

        # 数据收集器
        self.collector = SelfPlayCollector(self.config)

        # 加载检查点（如果存在）
        self.load_latest_checkpoint()

    def load_latest_checkpoint(self):
        """加载最新检查点"""
        checkpoint_dir = os.path.join(self.config.MODEL_DIR, 'checkpoints')

        if not os.path.exists(checkpoint_dir):
            return

        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]

        if checkpoints:
            # 按迭代次数排序
            checkpoints.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
            latest_checkpoint = os.path.join(checkpoint_dir, checkpoints[-1])

            self.load_checkpoint(latest_checkpoint)
            print(f"从迭代 {self.iteration} 恢复训练")

    def load_checkpoint(self, path):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.config.DEVICE, weights_only=False)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if 'iteration' in checkpoint:
            self.iteration = checkpoint['iteration']

        print(f"检查点已从 {path} 加载")

    def save_checkpoint(self):
        """保存检查点"""
        # 创建可序列化的配置字典
        config_dict = {}
        for key, value in self.config.__dict__.items():
            if not key.startswith('__'):
                try:
                    # 尝试转换为可序列化的格式
                    if isinstance(value, torch.device):
                        config_dict[key] = str(value)
                    elif hasattr(value, '__dict__'):
                        # 复杂对象跳过
                        continue
                    else:
                        config_dict[key] = value
                except:
                    continue

        checkpoint = {
            'iteration': self.iteration,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.trainer.optimizer.state_dict(),
            'config': config_dict,
            'timestamp': datetime.now().isoformat()
        }

        checkpoint_path = os.path.join(
            self.config.MODEL_DIR,
            'checkpoints',
            f'iteration_{self.iteration}.pth'
        )

        # 使用权重参数，避免安全警告
        torch.save(checkpoint, checkpoint_path, pickle_protocol=pickle.HIGHEST_PROTOCOL)
        print(f"检查点已保存到: {checkpoint_path}")

    def save_best_model(self, loss):
        """保存最佳模型"""
        if loss < self.best_loss:
            self.best_loss = loss

            best_model_path = os.path.join(
                self.config.MODEL_DIR,
                'best_model.pth'
            )

            # 只保存模型状态，不保存配置
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'loss': loss,
                'iteration': self.iteration,
                'saved_at': datetime.now().isoformat()
            }, best_model_path, pickle_protocol=pickle.HIGHEST_PROTOCOL)

            print(f"新的最佳模型已保存 (损失: {loss:.4f})")

    def run_iteration(self):
        """运行一次训练迭代"""
        print(f"\n{'=' * 60}")
        print(f"开始训练迭代 {self.iteration + 1}")
        print(f"{'=' * 60}")

        # 1. 自我对弈生成数据
        print("\n1. 自我对弈生成数据...")

        # 每轮收集少量游戏
        games_per_iteration = max(10, self.config.NUM_SELF_PLAY_GAMES // 100)

        self_play_data = self.collector.collect_self_play_data(
            self.model,
            self.encoder,
            # num_games=games_per_iteration
            num_games=2
        )

        # 2. 保存数据
        data_path = os.path.join(
            self.config.DATA_DIR,
            'self_play',
            f'iteration_{self.iteration}.pkl'
        )

        with open(data_path, 'wb') as f:
            pickle.dump(self_play_data, f)

        print(f"生成了 {len(self_play_data)} 个训练样本")

        # 3. 加载历史数据（最近几轮）
        train_data = []
        start_iter = max(0, self.iteration - 3)  # 使用最近3轮的数据

        for i in range(start_iter, self.iteration + 1):
            data_file = os.path.join(
                self.config.DATA_DIR,
                'self_play',
                f'iteration_{i}.pkl'
            )

            if os.path.exists(data_file):
                with open(data_file, 'rb') as f:
                    train_data.extend(pickle.load(f))

        if not train_data:
            print("警告: 没有训练数据!")
            return float('inf')

        print(f"总训练数据: {len(train_data)} 个样本")

        # 4. 分割训练集和验证集
        split_idx = int(len(train_data) * 0.8)
        train_split = train_data[:split_idx]
        val_split = train_data[split_idx:]

        # 5. 训练神经网络
        print("\n2. 训练神经网络...")

        train_losses, val_losses = self.trainer.train(
            train_split,
            val_split,
            epochs=self.config.NUM_EPOCHS_PER_ITERATION
        )

        # 6. 评估模型
        print("\n3. 评估模型...")
        avg_val_loss = np.mean(val_losses) if val_losses else float('inf')

        # 保存最佳模型
        self.save_best_model(avg_val_loss)

        # 7. 保存检查点
        self.save_checkpoint()

        # 8. 记录日志
        self.log_iteration(train_losses, val_losses, avg_val_loss)

        self.iteration += 1

        return avg_val_loss

    def log_iteration(self, train_losses, val_losses, avg_val_loss):
        """记录迭代日志"""
        log_entry = {
            'iteration': self.iteration,
            'timestamp': datetime.now().isoformat(),
            'train_losses': train_losses,
            'val_losses': val_losses,
            'avg_val_loss': avg_val_loss,
            'best_loss': self.best_loss
        }

        log_path = os.path.join(
            self.config.LOG_DIR,
            f'training_log.pkl'
        )

        # 加载现有日志或创建新日志
        if os.path.exists(log_path):
            with open(log_path, 'rb') as f:
                logs = pickle.load(f)
        else:
            logs = []

        logs.append(log_entry)

        with open(log_path, 'wb') as f:
            pickle.dump(logs, f)

        # 文本日志
        txt_log_path = os.path.join(
            self.config.LOG_DIR,
            f'training_log.txt'
        )

        with open(txt_log_path, 'a') as f:
            f.write(f"\n{'=' * 60}\n")
            f.write(f"迭代 {self.iteration} - {datetime.now()}\n")
            f.write(f"训练损失: {train_losses[-1]:.4f}\n")
            f.write(f"验证损失: {val_losses[-1]:.4f}\n")
            f.write(f"平均验证损失: {avg_val_loss:.4f}\n")
            f.write(f"最佳损失: {self.best_loss:.4f}\n")

    def run(self, num_iterations=None):
        """运行完整训练"""
        if num_iterations is None:
            num_iterations = self.config.NUM_ITERATIONS

        print(f"\n{'=' * 60}")
        print(f"开始AlphaZero训练 - 国王与大臣棋")
        print(f"总迭代次数: {num_iterations}")
        print(f"设备: {self.config.DEVICE}")
        print(f"{'=' * 60}")

        try:
            for i in range(num_iterations):
                loss = self.run_iteration()

                # 检查是否收敛
                if loss < 0.05:
                    print(f"模型已收敛 (损失: {loss:.4f})")
                    break

                # 每5轮显示进度
                if (self.iteration) % 5 == 0:
                    print(f"\n进度: {self.iteration}/{num_iterations} 迭代")

        except KeyboardInterrupt:
            print("\n训练被用户中断")
            # 保存当前状态
            self.save_checkpoint()
        except Exception as e:
            print(f"\n训练出错: {e}")
            import traceback
            traceback.print_exc()

        print(f"\n训练完成!")
        print(f"最佳模型已保存到: {os.path.join(self.config.MODEL_DIR, 'best_model.pth')}")


def main():
    """主函数"""
    from core.config import AlphaZeroConfig

    # 创建训练循环
    train_loop = AlphaZeroTrainingLoop(AlphaZeroConfig)

    # 运行训练
    train_loop.run()


if __name__ == "__main__":
    main()