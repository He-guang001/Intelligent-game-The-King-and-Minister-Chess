import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np


import os

class ChessTrainer:
    """棋局神经网络训练器"""

    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        print(f"使用设备: {device}")
        self.device = torch.device(device)

        from core.neural_network import KingMinisterNet
        self.model = KingMinisterNet().to(self.device)

        # 损失函数
        self.policy_loss_fn = nn.BCEWithLogitsLoss()  # 改为BCE，因为动作是one-hot
        self.value_loss_fn = nn.MSELoss()

        # 优化器
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-4)

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=20, gamma=0.5)

    def prepare_dataset(self, raw_data, train_ratio=0.8):
        """准备训练和验证数据集 (支持 DataCollector 对象或原始列表)"""
        # 支持从 DataCollector 或 直接从列表加载
        if hasattr(raw_data, 'buffer'):
            buffer = raw_data.buffer
        else:
            buffer = raw_data

        if len(buffer) == 0:
            raise ValueError("提供的训练数据为空")

        # 转换数据格式
        states = []
        actions = []
        values = []

        for sample in buffer:
            # 兼容带有额外字段（如 'player'）的样本
            s = sample['state']
            a = sample['action']
            v = sample['value']

            if isinstance(s, torch.Tensor):
                states.append(s.detach().cpu().numpy())
            else:
                states.append(s)

            if isinstance(a, torch.Tensor):
                actions.append(a.detach().cpu().numpy())
            else:
                actions.append(a)

            values.append(v)

        states = np.array(states)
        actions = np.array(actions)
        values = np.array(values).reshape(-1, 1)

        # 转换为PyTorch张量
        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.FloatTensor(actions)
        values_tensor = torch.FloatTensor(values)

        # 分割训练集和验证集
        dataset_size = len(states_tensor)
        train_size = int(train_ratio * dataset_size)

        train_dataset = TensorDataset(
            states_tensor[:train_size],
            actions_tensor[:train_size],
            values_tensor[:train_size]
        )

        val_dataset = TensorDataset(
            states_tensor[train_size:],
            actions_tensor[train_size:],
            values_tensor[train_size:]
        )

        return train_dataset, val_dataset

    def train(self, data_source, save_path=None, epochs=50, batch_size=32):
        """
        训练神经网络
        Args:
            data_source: 可以是 DataLoader, 也可以是原始列表数据
            save_path: 可选的保存路径
            epochs: 训练轮次
            batch_size: 如果 data_source 是列表，则使用此 batch_size
        """
        # 自动处理数据源类型 (Lazy Loading 模式)
        if isinstance(data_source, list) or hasattr(data_source, 'buffer'):
            train_ds, val_ds = self.prepare_dataset(data_source)
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        else:
            # 假设已经是 DataLoader (兼容旧用法)
            train_loader = data_source
            # 此模式下 val_loader 可能是 None，需要处理
            val_loader = None

        train_losses = []
        val_losses = []

        for epoch in range(epochs):
            self.model.train()
            total_train_loss = 0.0

            for states, actions, values in train_loader:
                states = states.to(self.device)
                actions = actions.to(self.device)
                values = values.to(self.device)

                policy_pred, value_pred = self.model(states)
                policy_loss = self.policy_loss_fn(policy_pred, actions)
                value_loss = self.value_loss_fn(value_pred, values)
                loss = policy_loss + value_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_train_loss += loss.item()

            # 计算平均训练损失
            avg_train_loss = total_train_loss / len(train_loader)
            train_losses.append(avg_train_loss)

            # 验证阶段
            avg_val_loss = 0.0
            if val_loader:
                self.model.eval()
                total_val_loss = 0.0
                with torch.no_grad():
                    for states, actions, values in val_loader:
                        states = states.to(self.device)
                        actions = actions.to(self.device)
                        values = values.to(self.device)
                        p_pred, v_pred = self.model(states)
                        total_val_loss += (self.policy_loss_fn(p_pred, actions) + self.value_loss_fn(v_pred, values)).item()
                avg_val_loss = total_val_loss / len(val_loader)
                val_losses.append(avg_val_loss)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f'Epoch [{epoch + 1}/{epochs}] 训练损失: {avg_train_loss:.4f} 验证损失: {avg_val_loss:.4f}')

            self.scheduler.step()

        if save_path:
            self.save_model(save_path)

        return train_losses, val_losses

    def save_model(self, path='models/king_minister_net.pth'):
        """保存训练好的模型"""
        # 确保目录存在
        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
            
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"模型已保存到 {path}")

    def load_model(self, path='models/king_minister_net.pth'):
        """加载模型"""
        if not os.path.exists(path):
            print(f"警告: 找不到模型文件 {path}")
            return False
            
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"模型已从 {path} 加载")
        return True