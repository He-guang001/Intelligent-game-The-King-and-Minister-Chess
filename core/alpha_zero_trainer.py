import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np


class KingMinistersDataset(Dataset):
    """国王与大臣棋数据集"""

    def __init__(self, samples, encoder, config):
        self.samples = samples
        self.encoder = encoder
        self.config = config

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 编码状态
        state_tensor = self.encoder.encode_game(sample['state'])

        # 编码动作
        action_tensor = self.encoder.encode_action(
            sample['action'],
            sample['state']
        )

        # 价值
        value_tensor = torch.FloatTensor([sample['value']])

        return state_tensor.squeeze(0), action_tensor, value_tensor


class AlphaZeroTrainer:
    """AlphaZero训练器"""

    def __init__(self, model, encoder, config):
        self.model = model
        self.encoder = encoder
        self.config = config
        self.device = torch.device(config.DEVICE)

        # 移动到设备
        self.model.to(self.device)

        # 损失函数
        self.policy_loss_fn = nn.CrossEntropyLoss()
        self.value_loss_fn = nn.MSELoss()

        # 优化器
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=10,
            gamma=0.5
        )

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0

        for states, policy_targets, value_targets in train_loader:
            # 移动到设备
            states = states.to(self.device)
            policy_targets = policy_targets.to(self.device)
            value_targets = value_targets.to(self.device)

            # 前向传播
            policy_pred, value_pred = self.model(states)

            # 计算损失
            policy_loss = self.policy_loss_fn(policy_pred, policy_targets)
            value_loss = self.value_loss_fn(value_pred, value_targets)
            loss = policy_loss + value_loss

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # 记录损失
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()

        # 计算平均损失
        avg_loss = total_loss / len(train_loader)
        avg_policy_loss = total_policy_loss / len(train_loader)
        avg_value_loss = total_value_loss / len(train_loader)

        return avg_loss, avg_policy_loss, avg_value_loss

    def train(self, train_samples, val_samples, epochs, batch_size=None):
        """完整训练"""
        if batch_size is None:
            batch_size = self.config.BATCH_SIZE

        # 创建数据集
        train_dataset = KingMinistersDataset(
            train_samples, self.encoder, self.config
        )
        val_dataset = KingMinistersDataset(
            val_samples, self.encoder, self.config
        )

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )

        train_losses = []
        val_losses = []

        for epoch in range(epochs):
            # 训练
            train_loss, policy_loss, value_loss = self.train_epoch(train_loader)
            train_losses.append(train_loss)

            # 验证
            val_loss = self.validate(val_loader)
            val_losses.append(val_loss)

            # 更新学习率
            self.scheduler.step()

            # 打印进度
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1}/{epochs}:")
                print(f"  Train Loss: {train_loss:.4f} "
                      f"(Policy: {policy_loss:.4f}, Value: {value_loss:.4f})")
                print(f"  Val Loss: {val_loss:.4f}")
                print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")

        return train_losses, val_losses

    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for states, policy_targets, value_targets in val_loader:
                states = states.to(self.device)
                policy_targets = policy_targets.to(self.device)
                value_targets = value_targets.to(self.device)

                policy_pred, value_pred = self.model(states)
                policy_loss = self.policy_loss_fn(policy_pred, policy_targets)
                value_loss = self.value_loss_fn(value_pred, value_targets)
                loss = policy_loss + value_loss

                total_loss += loss.item()

        return total_loss / len(val_loader)