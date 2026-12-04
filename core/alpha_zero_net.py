
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, filters):
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(filters)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x += residual
        x = F.relu(x)
        return x


class KingMinistersNet(nn.Module):
    """国王与大臣棋的AlphaZero网络 - 与保存的模型架构匹配"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        # 使用config中的参数（保持与保存模型一致）
        NUM_INPUT_PLANES = config.NUM_INPUT_PLANES  # 8
        NUM_FILTERS = config.NUM_FILTERS  # 128
        NUM_RES_BLOCKS = config.NUM_RES_BLOCKS  # 5
        BOARD_WIDTH = config.BOARD_WIDTH  # 5
        BOARD_HEIGHT = config.BOARD_HEIGHT  # 9

        # print("创建网络架构:")
        # print(f"  输入通道: {NUM_INPUT_PLANES}")
        # print(f"  过滤器数: {NUM_FILTERS}")
        # print(f"  残差块数: {NUM_RES_BLOCKS}")
        # print(f"  棋盘尺寸: {BOARD_WIDTH}x{BOARD_HEIGHT}")

        # 输入层
        self.input_conv = nn.Conv2d(
            NUM_INPUT_PLANES,
            NUM_FILTERS,
            3, padding=1
        )
        self.input_bn = nn.BatchNorm2d(NUM_FILTERS)

        # 残差塔（5个残差块）
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(NUM_FILTERS)
            for _ in range(NUM_RES_BLOCKS)
        ])

        # 策略头 - 使用3个独立的输出层（与保存模型一致）
        self.policy_conv = nn.Conv2d(NUM_FILTERS, 2, 1)
        self.policy_bn = nn.BatchNorm2d(2)

        # 三个独立的策略输出头（放置、移动起点、移动终点）
        policy_features_size = 2 * BOARD_WIDTH * BOARD_HEIGHT  # 2 * 5 * 9 = 90
        output_size = BOARD_WIDTH * BOARD_HEIGHT  # 45个位置

        self.policy_fc_place = nn.Linear(policy_features_size, output_size)
        self.policy_fc_move_from = nn.Linear(policy_features_size, output_size)
        self.policy_fc_move_to = nn.Linear(policy_features_size, output_size)

        # 价值头
        self.value_conv = nn.Conv2d(NUM_FILTERS, 1, 1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(BOARD_WIDTH * BOARD_HEIGHT, 128)
        self.value_fc2 = nn.Linear(128, 1)

        self.dropout = nn.Dropout(0.3)

        # print("✓ 网络架构创建完成")

    def forward(self, x):
        # 检查输入维度，调试用
        # print(f"网络输入形状: {x.shape}")

        # 输入层
        x = F.relu(self.input_bn(self.input_conv(x)))

        # 残差塔
        for block in self.residual_blocks:
            x = block(x)

        # 策略头
        policy_features = F.relu(self.policy_bn(self.policy_conv(x)))
        policy_features = policy_features.view(policy_features.size(0), -1)

        # 三个独立的策略输出
        policy_place = self.policy_fc_place(policy_features)
        policy_move_from = self.policy_fc_move_from(policy_features)
        policy_move_to = self.policy_fc_move_to(policy_features)

        # 合并策略输出
        policy = torch.cat([policy_place, policy_move_from, policy_move_to], dim=1)

        # 价值头
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = self.dropout(value)
        value = torch.tanh(self.value_fc2(value))

        return policy, value


