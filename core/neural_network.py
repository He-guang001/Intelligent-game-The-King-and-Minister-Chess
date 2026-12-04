import torch
import torch.nn as nn
import torch.nn.functional as F


class KingMinisterNet(nn.Module):
    """国王与大臣棋神经网络"""

    def __init__(self, board_width=5, board_height=9):
        super(KingMinisterNet, self).__init__()

        self.board_width = board_width
        self.board_height = board_height

        # 输入：5个通道的9x5棋盘（注意：PyTorch是通道优先）
        self.conv1 = nn.Conv2d(5, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 策略头（动作概率）
        self.policy_fc1 = nn.Linear(256, 256)
        self.policy_fc2 = nn.Linear(256, board_width * board_height * 2)

        # 价值头（局面评估）
        self.value_fc1 = nn.Linear(256, 128)
        self.value_fc2 = nn.Linear(128, 1)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # 卷积层
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # 全局平均池化
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)

        # 策略头
        policy = F.relu(self.policy_fc1(x))
        policy = self.dropout(policy)
        policy = self.policy_fc2(policy)

        # 价值头
        value = F.relu(self.value_fc1(x))
        value = self.dropout(value)
        value = torch.tanh(self.value_fc2(value))

        return policy, value