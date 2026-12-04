
import torch
import numpy as np


class AlphaZeroEncoder:
    """AlphaZero风格的棋盘编码器"""

    def __init__(self, config):
        self.config = config
        self.board_width = config.BOARD_WIDTH  # 5
        self.board_height = config.BOARD_HEIGHT  # 9

        # 计算各个部分的大小
        self.place_size = self.board_width * self.board_height  # 45
        self.move_from_size = self.board_width * self.board_height  # 45
        self.move_to_size = self.board_width * self.board_height  # 45
        self.total_size = self.place_size + self.move_from_size + self.move_to_size  # 135

    def encode_state(self, game):
        """编码游戏状态为神经网络输入"""
        return self.encode_game(game)

    def encode_game(self, game):
        """编码游戏状态为神经网络输入"""
        # 创建8个特征平面，与网络配置一致
        # 形状: (通道数, 高度, 宽度) = (8, 9, 5)
        features = np.zeros((8, self.board_height, self.board_width), dtype=np.float32)

        # 获取棋盘数据 - 转换为numpy数组以便处理
        board_array = np.array(game.board)

        # 检查棋盘形状并进行适配
        # 网络期望形状: (9, 5) 即 (高度, 宽度)
        # 如果棋盘是 (5, 9)，需要转置为 (9, 5)
        if board_array.shape == (5, 9):
            # 转置棋盘: 从 (5, 9) 变为 (9, 5)
            board_array = board_array.T
        elif board_array.shape != (self.board_height, self.board_width):
            # 尝试重塑，如果失败则抛出错误
            try:
                board_array = board_array.reshape(self.board_height, self.board_width)
            except:
                raise ValueError(f"无法适配棋盘形状: {board_array.shape} 到 ({self.board_height}, {self.board_width})")

        # 平面0: 国王位置 (所有国王位置)
        # 平面1: 大臣位置 (所有大臣位置)
        for i in range(self.board_height):  # i: 0-8 (高度)
            for j in range(self.board_width):  # j: 0-4 (宽度)
                piece = board_array[i, j]
                if piece == 1:  # 国王
                    features[0, i, j] = 1
                elif piece == 2:  # 大臣
                    features[1, i, j] = 1

        # 平面2: 当前玩家是国王 (1=国王, 0=大臣)
        current_player = game.current_player

        # 安全地获取当前玩家值
        if hasattr(current_player, 'value'):
            # 如果是枚举类型，使用.value属性
            current_player_value = current_player.value
        else:
            # 如果不是枚举类型，直接使用
            current_player_value = current_player

        # 转换为整数确保比较安全
        try:
            current_player_value = int(current_player_value)
        except (ValueError, TypeError):
            # 如果无法转换为整数，默认为1（国王）
            current_player_value = 1

        # 判断当前玩家是否是国王
        # 假设1=国王，2=大臣
        is_king = (current_player_value == 1)

        if is_king:
            features[2, :, :] = 1

        # 平面3: 游戏阶段 (1=放置阶段, 0=移动阶段)
        if hasattr(game, 'game_phase'):
            if game.game_phase == "placement":
                features[3, :, :] = 1
        # 如果game没有game_phase属性，可以检查是否有其他属性表示阶段
        elif hasattr(game, 'phase'):
            if game.phase == "placement":
                features[3, :, :] = 1

        # 平面4-7: 空平面 (可用于其他特征)
        # 确保有8个通道
        # features[4, :, :] = 0  # 已注释，因为默认就是0
        # features[5, :, :] = 0
        # features[6, :, :] = 0
        # features[7, :, :] = 0

        # 转换为tensor，添加batch维度
        features_tensor = torch.FloatTensor(features).unsqueeze(0)

        # 调试输出
        # print(f"编码器输出形状: {features_tensor.shape}")  # 应该是 [1, 8, 9, 5]

        return features_tensor

    def encode_action(self, action, game):
        """编码动作为神经网络输出格式"""
        if action[0] == 'place':
            _, i, j = action
            # 放置动作编码
            place_idx = j * self.board_width + i  # j: 行, i: 列
            move_from_idx = 0
            move_to_idx = 0
        else:  # 'move'
            _, from_i, from_j, to_i, to_j = action
            place_idx = 0
            move_from_idx = from_j * self.board_width + from_i
            move_to_idx = to_j * self.board_width + to_i

        # 创建动作向量
        action_vec = torch.zeros(self.total_size)

        if place_idx > 0:
            action_vec[place_idx] = 1.0

        if move_from_idx > 0:
            action_vec[self.place_size + move_from_idx] = 1.0

        if move_to_idx > 0:
            action_vec[2 * self.place_size + move_to_idx] = 1.0

        return action_vec

    def decode_action(self, action_vec, game):
        """解码神经网络输出为动作"""
        place_part = action_vec[:self.place_size]
        move_from_part = action_vec[self.place_size:self.place_size + self.move_from_size]
        move_to_part = action_vec[self.place_size + self.move_from_size:]

        place_max = torch.max(place_part).item()
        move_from_max = torch.max(move_from_part).item()
        move_to_max = torch.max(move_to_part).item()

        # 决定动作类型
        if place_max >= max(move_from_max, move_to_max):
            # 放置动作
            place_idx = torch.argmax(place_part).item()
            i = place_idx % self.board_width
            j = place_idx // self.board_width
            return ('place', i, j)
        else:
            # 移动动作
            from_idx = torch.argmax(move_from_part).item()
            to_idx = torch.argmax(move_to_part).item()

            from_i = from_idx % self.board_width
            from_j = from_idx // self.board_width
            to_i = to_idx % self.board_width
            to_j = to_idx // self.board_width

            return ('move', from_i, from_j, to_i, to_j)

