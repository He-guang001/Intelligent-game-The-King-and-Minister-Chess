import os

import pygame
import sys
import math
import random
from enum import Enum
import time
import numpy as np
from collections import defaultdict
import torch
from pygame import freetype

from core.config import AlphaZeroConfig
from core.alpha_zero_net import KingMinistersNet
from core.encoder_alpha_zero import AlphaZeroEncoder
from core.mcts_alpha_zero import AlphaZeroMCTS
ALPHAZERO_AVAILABLE = True
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (0, 0, 255)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
GRAY = (128, 128, 128)

# 添加缺失的颜色
LIGHT_GRAY = (200, 200, 200)     # 浅灰色，用于侧边栏背景
ORANGE = (255, 165, 0)           # 橙色，用于悔棋按钮
LIGHT_BLUE = (173, 216, 230)     # 浅蓝色，用于AI模式按钮
LIGHT_GREEN = (144, 238, 144)    # 浅绿色，用于开启状态
LIGHT_RED = (255, 182, 193)      # 浅红色，用于关闭状态


# 获取基础目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# 屏蔽子进程中不必要的打印
import multiprocessing

# 初始化 Pygame 相关变量 (延迟初始化)
screen = None
font = None
big_font = None
small_font = None


def init_gui():
    """简化版字体初始化"""
    global screen, font, big_font, small_font

    pygame.init()

    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.RESIZABLE)
    pygame.display.set_caption("king and Ministers Chess")
    screen.fill(WHITE)
    # 使用freetype模块
    font_obj = None
    font_paths = [
        "C:/Windows/Fonts/simhei.ttf",  # 黑体
        "C:/Windows/Fonts/Deng.ttf",  # 等线
        "C:/Windows/Fonts/simsun.ttc",  # 宋体
        "C:/Windows/Fonts/msyh.ttc",  # 微软雅黑
    ]

    for path in font_paths:
        try:
            if os.path.exists(path):
                font_obj = freetype.Font(path)
                font_obj.size = 24  # 必须设置字体大小！
                print(f"FreeType加载字体成功: {path}, 大小={font_obj.size}")

                # 测试渲染
                test_surf, test_rect = font_obj.render("测试中文", (0, 0, 0))
                if test_surf.get_width() > 0:
                    print(f"字体渲染测试通过，宽度={test_surf.get_width()}")
                    break
                else:
                    font_obj = None
        except Exception as e:
            print(f"FreeType加载字体失败 {path}: {e}")
            continue

    if font_obj is None:
        print("使用默认FreeType字体")
        font_obj = freetype.SysFont(None, 24)  # 使用系统默认字体

    # 包装成兼容原接口的类
    class FontWrapper:
        def __init__(self, freetype_font, size):
            self.freetype_font = freetype_font
            self.size = size
            self.freetype_font.size = size
            self.name = "FreeTypeFont"  # 添加name属性

        def render(self, text, antialias, color, bgcolor=None):
            # freetype的render返回(surface, rect)元组
            if bgcolor:
                surface, rect = self.freetype_font.render(text, fgcolor=color, bgcolor=bgcolor)
            else:
                surface, rect = self.freetype_font.render(text, fgcolor=color)
            return surface

        def set_bold(self, bold):
            self.freetype_font.strong = bold

        def set_italic(self, italic):
            self.freetype_font.oblique = italic

    # 创建不同大小的字体包装器
    font = FontWrapper(font_obj, 24)
    big_font = FontWrapper(font_obj, 36)
    small_font = FontWrapper(font_obj, 18)

    # 测试所有字体
    print("\nFreeType字体测试:")
    for name, f in [("font", font), ("big_font", big_font), ("small_font", small_font)]:
        test = f.render("中文测试", True, (0, 0, 0))
        print(f"{name}: 宽度={test.get_width()}, 高度={test.get_height()}")

    # 创建窗口

# 棋盘参数
BOARD_SIZE = 5  # 5x5 的棋盘（包含中心点）
CELL_SIZE = 70  # 每个格子的大小
MARGIN = 140  # 边距
LINE_WIDTH = 3  # 线宽
DOT_RADIUS = 5  # 交叉点圆点半径
PIECE_RADIUS = 16  # 棋子半径

# 三角形参数 - 调整高度使其更像等边三角形
TRIANGLE_HEIGHT = CELL_SIZE  # 调整三角形高度，使其更自然

# 颜色定义
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BROWN = (210, 180, 140)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
GREEN = (0, 128, 0)
YELLOW = (255, 255, 0)
PURPLE = (128, 0, 128)
GRAY = (200, 200, 200)
LIGHT_GREEN = (144, 238, 144)
LIGHT_BLUE = (173, 216, 230)
LIGHT_RED = (255, 182, 193)
DARK_GREEN = (0, 100, 0)

# 计算窗口大小
BOARD_WIDTH = 2 * MARGIN + (BOARD_SIZE - 1) * CELL_SIZE
WINDOW_WIDTH = BOARD_WIDTH + 350  # 侧边栏宽度
WINDOW_HEIGHT = BOARD_WIDTH + 2 * TRIANGLE_HEIGHT  # 窗口高度


# 游戏状态枚举
class GameState(Enum):
    MENU = 0
    ROLE_SELECTION = 1  # 角色选择
    PLAYING = 2
    GAME_OVER = 3


# 棋子类型枚举
class PieceType(Enum):
    EMPTY = 0
    BLACK_KING = 1  # 国王
    WHITE_MINISTER = 2  # 大臣


# 游戏模式枚举
class GameMode(Enum):
    PVP = 0  # 人人对战
    PVE = 1  # 人机对战


# 玩家角色枚举
class PlayerRole(Enum):
    KING = 0  # 玩家扮演国王
    MINISTER = 1  # 玩家扮演大臣
    NONE = 2  # 未选择


class AlphaZeroAI:
    """AlphaZero AI"""

    def __init__(self, model_path=None):
        self.config = AlphaZeroConfig()
        self.encoder = AlphaZeroEncoder(self.config)

        # 确保配置具有所有必需的属性
        self._ensure_config_attributes()
        # 加载模型
        self.model = KingMinistersNet(self.config)

        if model_path and os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"AlphaZero模型已从 {model_path} 加载")
        else:
            print("使用随机初始化的AlphaZero模型")

        self.model.eval()
        self.mcts = AlphaZeroMCTS(self.model, self.encoder, self.config)

    def _ensure_config_attributes(self):
        """确保配置对象具有所有必需的属性"""
        # 添加缺失的属性
        if not hasattr(self.config, 'num_channels'):
            self.config.num_channels = 128  # 默认值，可能需要根据实际网络调整

        if not hasattr(self.config, 'num_res_blocks'):
            self.config.num_res_blocks = 10  # 残差块数量

        if not hasattr(self.config, 'num_filters'):
            self.config.num_filters = 256  # 滤波器数量

        if not hasattr(self.config, 'board_width'):
            self.config.board_width = 5  # 棋盘宽度

        if not hasattr(self.config, 'board_height'):
            self.config.board_height = 9  # 棋盘高度

        if not hasattr(self.config, 'num_actions'):
            self.config.num_actions = 2025  # 动作空间大小（5x9个位置）

        if not hasattr(self.config, 'c_puct'):
            self.config.c_puct = 1.0  # UCT探索参数

        if not hasattr(self.config, 'temperature'):
            self.config.temperature = 1.0  # 温度参数

    def get_move(self, game):
        """获取最佳移动"""
        # 将游戏转换为纯逻辑对象
        logic_game = self.convert_to_logic_game(game)

        # 打印调试信息
        print(f"AlphaZero AI: 转换后的游戏状态 - "
              f"current_player={logic_game.current_player}, "
              f"phase={logic_game.game_phase}, "
              f"white_pieces_placed={logic_game.white_pieces_placed}, "
              f"white_pieces_eaten={logic_game.white_pieces_eaten}")

        # 获取所有合法动作用于调试
        legal_actions = logic_game.get_all_legal_actions()
        print(f"AlphaZero AI: 合法动作数量: {len(legal_actions)}")
        if legal_actions:
            print(f"前5个合法动作: {legal_actions[:5]}")

        # 使用MCTS搜索
        action_probs, _ = self.mcts.search(logic_game, num_simulations=200)

        # 选择最佳动作
        if action_probs:
            best_action = max(action_probs.items(), key=lambda x: x[1])[0]
            print(f"AlphaZero AI选择动作: {best_action}, 概率: {action_probs[best_action]:.4f}")
            return best_action
        else:
            print("AlphaZero AI: 未找到有效动作")

        return None

    def convert_to_logic_game(self, pygame_game):
        """将Pygame游戏对象转换为纯逻辑对象"""
        from core.king_ministers_game import KingMinistersGame, PieceType as LogicPieceType

        logic_game = KingMinistersGame()

        # 复制棋盘状态 - 确保使用整数表示
        for i in range(5):
            for j in range(9):
                piece_type = pygame_game.board[i][j]
                # 将PieceType枚举转换为整数：EMPTY=0, BLACK_KING=1, WHITE_MINISTER=2
                # 注意：king_ministers_game.py中board存储的是整数值，不是枚举
                if piece_type == PieceType.EMPTY:
                    logic_game.board[i][j] = 0
                elif piece_type == PieceType.BLACK_KING:
                    logic_game.board[i][j] = 1
                elif piece_type == PieceType.WHITE_MINISTER:
                    logic_game.board[i][j] = 2
                else:
                    logic_game.board[i][j] = 0  # 默认空

        # 复制游戏状态 - current_player需要是枚举类型
        # 注意：king_ministers_game.py中的current_player是PieceType枚举
        if pygame_game.current_player == PieceType.BLACK_KING:
            logic_game.current_player = LogicPieceType.BLACK_KING
        else:
            logic_game.current_player = LogicPieceType.WHITE_MINISTER

        # 注意：king_ministers_game.py中初始white_pieces_placed是8
        # 但Main.py中的white_pieces_placed可能不同，需要同步
        logic_game.white_pieces_placed = pygame_game.white_pieces_placed

        # 确保不超出最大限制
        if logic_game.white_pieces_placed > 24:
            logic_game.white_pieces_placed = 24

        logic_game.white_pieces_eaten = pygame_game.white_pieces_eaten

        # 设置游戏阶段
        logic_game.game_phase = "placement" if logic_game.white_pieces_placed < 24 else "movement"

        # 同步turn_count
        logic_game.turn_count = pygame_game.turn_count if hasattr(pygame_game, 'turn_count') else 0

        if hasattr(pygame_game, 'forbidden_pairs'):
            logic_game.forbidden_pairs = pygame_game.forbidden_pairs
        else:
            # 设置默认的禁止连接
            logic_game.forbidden_pairs = [
                ((1, 1), (1, 2)), ((1, 2), (1, 1)),
                ((3, 1), (3, 2)), ((3, 2), (3, 1)),
                ((1, 6), (1, 7)), ((1, 7), (1, 6)),
                ((3, 6), (3, 7)), ((3, 7), (3, 6)),
                ((1, 2), (0, 3)), ((0, 3), (1, 2)),
                ((3, 2), (4, 3)), ((4, 3), (3, 2)),
                ((0, 5), (1, 6)), ((1, 6), (0, 5)),
                ((3, 6), (4, 5)), ((4, 5), (3, 6)),
                ((0, 2), (0, 1)), ((0, 1), (0, 2)),
                ((4, 2), (4, 1)), ((4, 1), (4, 2)),
                ((0, 6), (0, 7)), ((0, 7), (0, 6)),
                ((4, 6), (4, 7)), ((4, 7), (4, 6)),
            ]

        # 打印调试信息
        print(f"转换后：white_pieces_placed={logic_game.white_pieces_placed}, "
              f"white_pieces_eaten={logic_game.white_pieces_eaten}, "
              f"current_player={logic_game.current_player}, "
              f"phase={logic_game.game_phase}")

        return logic_game

class ZobristHash:
    """Zobrist哈希类，用于快速计算棋盘状态的哈希值"""

    def __init__(self, board_width=5, board_height=9):
        self.board_width = board_width
        self.board_height = board_height
        self.num_piece_types = 3  # EMPTY, BLACK_KING, WHITE_MINISTER

        # 初始化随机数表
        self.table = []
        for i in range(board_width):
            row = []
            for j in range(board_height):
                piece_randoms = []
                for piece_type in range(self.num_piece_types):
                    # 生成64位随机整数
                    piece_randoms.append(random.getrandbits(64))
                row.append(piece_randoms)
            self.table.append(row)

        # 玩家切换的随机数
        self.player_random = random.getrandbits(64)

    def compute_hash(self, board, current_player):
        """计算当前棋盘状态的哈希值"""
        h = 0
        for i in range(self.board_width):
            for j in range(self.board_height):
                piece_type = board[i][j].value
                h ^= self.table[i][j][piece_type]

        # 如果当前是白方回合，异或玩家随机数
        if current_player == PieceType.WHITE_MINISTER:
            h ^= self.player_random

        return h

    def update_hash(self, old_hash, i, j, old_piece, new_piece, player_changed=False):
        """增量更新哈希值"""
        # 移除旧位置的棋子
        old_hash ^= self.table[i][j][old_piece.value]
        # 添加新位置的棋子
        old_hash ^= self.table[i][j][new_piece.value]

        # 如果玩家切换了，更新玩家位
        if player_changed:
            old_hash ^= self.player_random

        return old_hash


# ============== MCTS算法实现 ==============
class MCTSNode:
    """蒙特卡洛树搜索节点"""

    def __init__(self, game_state, parent=None, parent_action=None, model=None, encoder=None):
        """
        初始化MCTS节点

        Args:
            game_state: 游戏状态（Game对象）
            parent: 父节点
            parent_action: 从父节点到达此节点的动作
            model: 可选的神经网络模型用于加速评估
            encoder: 对应的状态编码器
        """
        self.game_state = game_state  # 当前游戏状态
        self.parent = parent
        self.parent_action = parent_action
        self.children = []
        self.visits = 0
        self.wins = 0  # 对当前玩家有利的胜利次数
        self.untried_actions = self.get_legal_actions(game_state)
        
        # 神经网络加速支持
        self.model = model
        self.encoder = encoder

        # 存储状态哈希用于快速比较
        self.state_hash = game_state.zobrist_hash

    def get_legal_actions(self, game_state):
        """获取当前状态的所有合法动作"""
        actions = []

        # 如果是添子阶段
        if game_state.white_pieces_placed < 24 and game_state.current_player == PieceType.WHITE_MINISTER:
            # 所有空位都是合法动作，但排除无效点
            for i in range(5):
                for j in range(9):
                    # 检查是否是有效位置且不是无效点
                    if game_state.is_valid_position(i, j) and game_state.board[i][j] == PieceType.EMPTY:
                        # 额外检查是否在无效点列表中
                        if (i, j) not in game_state.invalid_points:
                            actions.append(('place', i, j))

        # 如果是移子阶段
        else:
            # 遍历所有棋子
            for i in range(5):
                for j in range(9):
                    # 跳过无效点
                    if not game_state.is_valid_position(i, j) or (i, j) in game_state.invalid_points:
                        continue

                    piece = game_state.board[i][j]
                    if piece == game_state.current_player:
                        # 获取所有合法移动（已经在get_valid_moves中过滤了无效点）
                        moves = game_state.get_valid_moves(i, j)
                        for move in moves:
                            to_i, to_j = move
                            # 确保目标点不是无效点
                            if (to_i, to_j) not in game_state.invalid_points:
                                actions.append(('move', i, j, to_i, to_j))

        return actions

    def is_fully_expanded(self):
        """检查节点是否完全扩展"""
        return len(self.untried_actions) == 0

    def is_terminal(self):
        """检查是否是终止节点（游戏结束）"""
        return self.game_state.state == GameState.GAME_OVER

    def best_child(self, exploration_weight=1.5):
        """使用UCT算法选择最佳子节点"""
        # UCT公式: UCB1 = wins/visits + C * sqrt(ln(parent_visits) / visits)
        # exploration_weight: 探索权重，平衡探索与利用
        # 1.5: 比标准值1.41略高，鼓励更多探索，适合复杂博弈
        # 调整建议：AI过于保守增加到1.8-2.0，过于冒险减少到1.0-1.2
        choices_weights = [
            (child.wins / (child.visits + 1e-6)) +
            exploration_weight * math.sqrt(math.log(self.visits + 1) / (child.visits + 1e-6))
            for child in self.children
        ]
        if choices_weights:
            return self.children[np.argmax(choices_weights)]
        return None

    def expand(self):
        """扩展节点：选择一个未尝试的动作创建新子节点"""
        if not self.untried_actions:
            return self

        action = self.untried_actions.pop()

        # 复制游戏状态
        new_game = self._copy_game_state(self.game_state)

        # 执行动作
        if action[0] == 'place':
            i, j = action[1], action[2]
            new_game.place_piece(i, j)
        else:  # move
            from_i, from_j, to_i, to_j = action[1], action[2], action[3], action[4]
            new_game.make_move(from_i, from_j, to_i, to_j)

        # 创建新节点并透传模型和编码器
        child_node = MCTSNode(new_game, parent=self, parent_action=action, 
                              model=self.model, encoder=self.encoder)
        self.children.append(child_node)

        return child_node

    def _copy_game_state(self, original_game):
        """复制游戏状态"""
        # 创建新游戏实例时禁用自动加载AI模型，避免重复加载
        new_game = Game(enable_deep_learning=False)
        new_game.reset_game()

        # 复制棋盘
        for i in range(5):
            for j in range(9):
                new_game.board[i][j] = original_game.board[i][j]

        # 复制游戏状态
        new_game.current_player = original_game.current_player
        new_game.white_pieces_placed = original_game.white_pieces_placed
        new_game.white_pieces_eaten = original_game.white_pieces_eaten
        new_game.turn_count = original_game.turn_count
        new_game.winner = original_game.winner
        new_game.state = original_game.state
        new_game.zobrist_hash = original_game.zobrist_hash

        # 复制位置计数
        new_game.position_counts = original_game.position_counts.copy()

        return new_game

    def rollout(self):
        """执行模拟。如果提供了神经网络，则使用神经网络评估代替随机模拟。"""
        # --- 神经网络加速逻辑 (AlphaZero 风格) ---
        if self.model is not None and self.encoder is not None:
            try:
                # 使用神经网络直接预测局面价值，替代耗时的长程模拟
                state_tensor = self.encoder.encode_state(self.game_state)
                # 获取模型所在的设备
                device = next(self.model.parameters()).device
                state_tensor = state_tensor.to(device)
                
                with torch.no_grad():
                    # 模型返回 (policy, value)
                    _, value = self.model(state_tensor)
                
                # 网络输出 value 通常在 -1 到 1 之间（-1:大臣胜, 1:国王胜）
                # MCTS 在 backpropagate 时累加胜率，因此映射到 0 到 1
                return 0.5 + 0.5 * value.item()
            except Exception as e:
                # 评估出错时降级到传统随机模拟
                pass

        # --- 传统启发式模拟逻辑 ---
        rollout_game = self._copy_game_state(self.game_state)

        depth = 0
        max_depth = 60  # 减少最大深度

        while rollout_game.state != GameState.GAME_OVER and depth < max_depth:
            # 获取所有合法动作
            legal_actions = self.get_legal_actions(rollout_game)
            if not legal_actions: break

            # 使用启发式策略选择动作
            action = self._select_rollout_action(rollout_game, legal_actions)

            # 执行动作
            if action[0] == 'place':
                rollout_game.place_piece(action[1], action[2])
            else:
                rollout_game.make_move(action[1], action[2], action[3], action[4])

            depth += 1

        # 根据游戏结果返回奖励
        if rollout_game.state == GameState.GAME_OVER:
            if rollout_game.winner == PieceType.WHITE_MINISTER:
                return 1.0  # 白方（大臣）胜利
            elif rollout_game.winner == PieceType.BLACK_KING:
                return 0.0  # 黑方（国王）胜利
            else:
                return 0.5  # 平局
        else:
            return rollout_game.evaluate_position_mcts()

    def _select_rollout_action(self, game, legal_actions):
        """为rollout选择启发式动作"""
        # 70%概率使用启发式，30%随机（保持探索性）
        if random.random() < 0.7:
            # 国王：优先吃子
            if game.current_player == PieceType.BLACK_KING:
                capture_actions = [
                    a for a in legal_actions 
                    if a[0] == 'move' and (abs(a[3] - a[1]) == 2 or abs(a[4] - a[2]) == 2)
                ]
                if capture_actions:
                    return random.choice(capture_actions)
            
            # 大臣：新策略（安全优先 + 包围）
            elif game.current_player == PieceType.WHITE_MINISTER:
                # 如果是放置阶段
                if game.white_pieces_placed < 24:
                    # 评估每个放置位置的安全性
                    scored_actions = []
                    for action in legal_actions:
                        if action[0] == 'place':
                            i, j = action[1], action[2]
                            score = self._evaluate_minister_placement(game, i, j)
                            scored_actions.append((action, score))
                    
                    if scored_actions:
                        # 选择分数最高的前3个位置之一
                        scored_actions.sort(key=lambda x: x[1], reverse=True)
                        top_actions = [a for a, _ in scored_actions[:min(3, len(scored_actions))]]
                        return random.choice(top_actions)
                
                # 如果是移动阶段
                else:
                    scored_actions = []
                    for action in legal_actions:
                        if action[0] == 'move':
                            from_i, from_j, to_i, to_j = action[1], action[2], action[3], action[4]
                            score = self._evaluate_minister_move(game, from_i, from_j, to_i, to_j)
                            scored_actions.append((action, score))
                    
                    if scored_actions:
                        # 选择分数最高的前3个动作之一
                        scored_actions.sort(key=lambda x: x[1], reverse=True)
                        top_actions = [a for a, _ in scored_actions[:min(3, len(scored_actions))]]
                        return random.choice(top_actions)

        
        # 默认随机选择
        return random.choice(legal_actions)

    def _evaluate_minister_placement(self, game, i, j):
        """评估大臣放置位置的分数"""
        score = 0.0
        
        # 1. 角落位置最安全（最高优先级）
        if game.is_corner_position(i, j):
            score += 100.0
        
        # 2. 与其他大臣连接（防止被跳吃）
        adjacent_ministers = game.count_adjacent_ministers(i, j)
        if adjacent_ministers >= 2:
            score += 50.0  # 非常安全
        elif adjacent_ministers == 1:
            score += 30.0  # 较安全
        
        # 3. 边缘位置（次安全）
        elif game.is_edge_position(i, j):
            score += 20.0
        
        # 4. 包围策略：靠近国王但不送死
        king_positions = []
        for ki in range(5):
            for kj in range(9):
                if game.board[ki][kj] == PieceType.BLACK_KING:
                    king_positions.append((ki, kj))
        
        if king_positions:
            min_dist = min(abs(i - ki) + abs(j - kj) for ki, kj in king_positions)
            # 只有在安全的情况下才靠近国王
            if adjacent_ministers >= 1 or game.is_corner_position(i, j) or game.is_edge_position(i, j):
                score += max(0, 10 - min_dist)  # 距离越近越好，但优先级低于安全
        
        return score
    
    def _evaluate_minister_move(self, game, from_i, from_j, to_i, to_j):
        """评估大臣移动的分数"""
        score = 0.0
        
        # 模拟移动后的棋盘状态
        old_piece = game.board[to_i][to_j]
        game.board[from_i][from_j] = PieceType.EMPTY
        game.board[to_i][to_j] = PieceType.WHITE_MINISTER
        
        # 1. 移动到角落位置
        if game.is_corner_position(to_i, to_j):
            score += 100.0
        
        # 2. 移动后与其他大臣的连接数
        adjacent_ministers = game.count_adjacent_ministers(to_i, to_j)
        if adjacent_ministers >= 2:
            score += 50.0
        elif adjacent_ministers == 1:
            score += 30.0
        
        # 3. 移动到边缘
        elif game.is_edge_position(to_i, to_j):
            score += 20.0
        
        # 4. 避免孤立（从安全位置移动到危险位置惩罚）
        from_adjacent = game.count_adjacent_ministers(from_i, from_j)
        if from_adjacent >= 2 and adjacent_ministers == 0:
            score -= 30.0  # 惩罚脱离队形
        
        # 5. 包围策略
        king_positions = []
        for ki in range(5):
            for kj in range(9):
                if game.board[ki][kj] == PieceType.BLACK_KING:
                    king_positions.append((ki, kj))
        
        if king_positions:
            min_dist = min(abs(to_i - ki) + abs(to_j - kj) for ki, kj in king_positions)
            # 只有在安全时才靠近
            if adjacent_ministers >= 1 or game.is_corner_position(to_i, to_j):
                score += max(0, 10 - min_dist)
        
        # 恢复棋盘
        game.board[from_i][from_j] = PieceType.WHITE_MINISTER
        game.board[to_i][to_j] = old_piece
        
        return score


    def backpropagate(self, result):
        """回传模拟结果"""
        self.visits += 1
        self.wins += result

        # 向上传播
        if self.parent:
            self.parent.backpropagate(1.0 - result)


class Game:
    def __init__(self, enable_deep_learning=True):
        # 初始化Zobrist哈希


        self.mcts_ai = None
        self.alpha_zero_available = True
        self.invalid_points = [
            (1, 0), (3, 0), (0, 1), (4, 1),
            (0, 7), (4, 7), (1, 8), (3, 8),
            (0, 1), (4, 1),  # 上方三角形边线中点
            (0, 7), (4, 7),
        ]

        self.zobrist = ZobristHash(5, 9)
        self.zobrist_hash = 0

        self.reset_game()
        self.state = GameState.MENU  # 初始状态为菜单
        self.mode = GameMode.PVP  # 默认模式
        self.player_role = PlayerRole.NONE  # 玩家角色
        self.selected_point = None
        self.valid_moves = []
        self.history = []
        self.initialize_points()

        # 用于重复状态检测
        self.position_counts = {}

        # 默认优先使用深度学习AI
        self.ai_thinking = False
        self.deep_ai = None
        self.use_deep_learning = True
        self.ai_enabled = True  # 默认启用AI
        self.ai_modes = ["MCTS", "deep Learning", "Alpha go Zero"]
        self.current_ai_mode = "MCTS"  # 默认
        # 自动尝试加载最优模型（可通过参数禁用）
        if enable_deep_learning:
            self.enable_deep_learning()
        self.alpha_zero_ai = None
        # 初始化MCTS AI（使用算法实现）
        self._init_mcts_ai()

        # 初始化Deep Learning AI
        self._init_deep_learning_ai(enable_deep_learning)



        if ALPHAZERO_AVAILABLE:
            try:
                # 尝试加载训练好的模型
                model_path = "models/best_model.pth"
                if os.path.exists(model_path):
                    self.alpha_zero_ai = AlphaZeroAI(model_path)
                    print("AlphaZero AI已初始化（使用训练好的模型）")
                else:
                    # 如果没有训练好的模型，使用随机初始化的
                    self.alpha_zero_ai = AlphaZeroAI()
                    print("AlphaZero AI已初始化（使用随机模型）")
            except Exception as e:
                print(f"AlphaZero AI初始化失败: {e}")
                self.alpha_zero_ai = None

            # 添加AI模式选项

    def _init_mcts_ai(self):
        """初始化MCTS AI（基于算法）"""
        if self.mcts_ai:
            return  # 已经初始化过了
        try:
            # 创建MCTS AI实例（使用已有的MCTSNode类）
            class SimpleMCTSAI:
                def __init__(self, game_instance):
                    self.game = game_instance

                def get_move(self, game):
                    # 创建一个根节点
                    root = MCTSNode(game)

                    # 执行MCTS搜索（简化版，只搜索100次）
                    search_time = 2.0
                    start_time = time.time()
                    iterations = 0

                    while time.time() - start_time < search_time:
                        node = root
                        # 选择
                        while not node.is_terminal() and node.is_fully_expanded():
                            node = node.best_child(exploration_weight=1.41)

                        # 扩展
                        if not node.is_terminal():
                            node = node.expand()

                        # 模拟
                        result = node.rollout()

                        # 回传
                        node.backpropagate(result)

                        iterations += 1

                    print(f"MCTS AI: {iterations} iterations")

                    # 选择访问次数最多的动作
                    if root.children:
                        best_child = max(root.children, key=lambda c: c.visits)
                        return best_child.parent_action

                    # 如果没有找到，返回随机动作
                    legal_actions = game.get_all_legal_actions()
                    if legal_actions:
                        return random.choice(legal_actions)
                    return None

            self.mcts_ai = SimpleMCTSAI(self)

            print("MCTS AI initialized")

        except Exception as e:
            print(f"MCTS AI initialization failed: {e}")
            self.mcts_ai = None

    def _init_deep_learning_ai(self, enable_deep_learning):
        """初始化Deep Learning AI"""
        if enable_deep_learning:
            try:
                from core.deep_learning_ai import DeepLearningAI
                # 尝试多个可能的模型路径
                model_paths = [
                    'models/king_minister_neural_net.pth',
                    'king_minister_neural_net.pth',
                    os.path.join(BASE_DIR, 'models', 'king_minister_neural_net.pth')
                ]

                for model_path in model_paths:
                    if os.path.exists(model_path):
                        try:
                            self.deep_ai = DeepLearningAI(model_path)
                            print(f"Deep Learning AI initialized with model: {os.path.basename(model_path)}")
                            break
                        except Exception as e:
                            print(f"Failed to load model {os.path.basename(model_path)}: {e}")

                if self.deep_ai is None:
                    print("No valid deep learning model found")

            except ImportError as e:
                print(f"Deep Learning AI module not found: {e}")
            except Exception as e:
                print(f"Deep Learning AI initialization error: {e}")



    # 在Game类中添加或修改获取AI移动的方法
    def get_ai_move(self):
        """根据当前AI模式获取移动"""

        if self.current_ai_mode == "Alpha go Zero" and self.alpha_zero_ai:
            print("AlphaZero AI正在思考...")
            try:
                move = self.alpha_zero_ai.get_move(self)
                if move:
                    return move
                else:
                    print("AlphaZero AI未能找到有效移动，回退到MCTS")
            except Exception as e:
                print(f"AlphaZero AI错误: {e}")
                # 回退到MCTS
                pass

        # 原有的MCTS或深度学习AI逻辑
        if self.current_ai_mode == "deep Learning" and hasattr(self, 'deep_learning_ai'):
            return self.deep_learning_ai.get_move(self)
        else:
            # 默认使用MCTS
            return self.mcts_ai.get_move(self)

    def enable_deep_learning(self, model_path=None):
        """启用深度学习AI"""
        try:
            from core.deep_learning_ai import DeepLearningAI
            if model_path is None:
                model_path = 'models/king_minister_neural_net.pth'
                # model_path = os.path.join(BASE_DIR, 'models', 'king_minister_neural_net.pth')
            elif not os.path.isabs(model_path):
                # 如果传入的是相对路径，则相对于项目根目录
                model_path = os.path.join(BASE_DIR, model_path)
            
            # 检查模型是否存在
            if os.path.exists(model_path):
                self.deep_ai = DeepLearningAI(model_path)
                self.use_deep_learning = True
                # 仅在主进程或主动切换时打印
                if not hasattr(multiprocessing, 'parent_process') or multiprocessing.parent_process() is None:
                    print(f"✓ 深度学习AI已就绪，加载模型: {os.path.basename(model_path)}")
            else:
                self.use_deep_learning = False
                # 只有显式指定且在主进程中才提示，避免子进程启动时刷屏
                if model_path is not None and (not hasattr(multiprocessing, 'parent_process') or multiprocessing.parent_process() is None):
                     print(f"ℹ 未检测到指定的模型文件 ({os.path.basename(model_path)})，AI将暂时回退至MCTS模式")
                
        except Exception as e:
            print(f"启用深度学习AI失败: {e}")
            self.use_deep_learning = False

    def toggle_ai_mode(self):
        """切换AI模式（MCTS/深度学习）"""
        if self.mode != GameMode.PVE:
            print("只有人机对战模式下可以切换AI模式")
            return

        self.use_deep_learning = not self.use_deep_learning
        if self.use_deep_learning:
            self.enable_deep_learning()
            print("=" * 50)
            print("✓ 已切换到深度学习AI模式")
            print("=" * 50)
        else:
            print("=" * 50)
            print("○ 已切换到MCTS AI模式")
            print("=" * 50)
    def reset_game(self):
        """重置游戏状态"""
        # 使用5x9的棋盘
        self.board = [[PieceType.EMPTY for _ in range(9)] for _ in range(5)]
        self.current_player = PieceType.BLACK_KING  # 黑棋先行
        self.white_pieces_placed = 8  # 初始已放置8个白棋
        self.white_pieces_eaten = 0  # 被吃掉的白棋数量
        self.turn_count = 0  # 回合计数
        self.history = []  # 悔棋历史
        self.winner = None
        self.selected_point = None
        self.valid_moves = []
        self.ai_thinking = False
        self.state = GameState.PLAYING

        # 重置Zobrist哈希
        self.zobrist_hash = self.zobrist.compute_hash(self.board, self.current_player)

        # 重置位置计数
        self.position_counts = {self.zobrist_hash: 1}

        # 修改国王位置 - 放在三角形与正方形棋盘的交点位置
        self.board[2][2] = PieceType.BLACK_KING  # 上方三角形与棋盘的交点
        self.board[2][6] = PieceType.BLACK_KING  # 下方三角形与棋盘的交点

        # 初始化大臣位置（8个，在棋盘中间围成空心正方形）
        minister_positions = [
            (1, 3), (2, 3), (3, 3),  # 上排
            (1, 5), (3, 5),  # 中排两侧
            (1, 4), (3, 4),  # 中排补充
            (2, 5)  # 右中
        ]

        for i, j in minister_positions:
            self.board[i][j] = PieceType.WHITE_MINISTER

        # 更新哈希值
        self.zobrist_hash = self.zobrist.compute_hash(self.board, self.current_player)

    def initialize_points(self):
        """初始化所有交点的坐标 - 5x9棋盘版本"""
        self.points = []

        # 重置坐标映射
        self.coord_to_pos = {}
        self.pos_to_coord = {}

        # 主棋盘区域的点 (5x5 网格) - 对应j=2到j=6
        for i in range(5):  # i: 0-4
            for j in range(5):  # j: 0-4
                x = MARGIN + i * CELL_SIZE
                y = TRIANGLE_HEIGHT + MARGIN + j * CELL_SIZE
                # 映射到棋盘的 j+2 位置
                board_j = j + 2
                self.points.append((i, board_j, x, y))
                self.coord_to_pos[(i, board_j)] = (x, y)
                self.pos_to_coord[(x, y)] = (i, board_j)

        # 上方三角形的点 - 对应j=0和j=1
        # 上方三角形顶点
        top_left = (MARGIN, TRIANGLE_HEIGHT)  # (0,0)
        top_center = (MARGIN + 2 * CELL_SIZE, TRIANGLE_HEIGHT + MARGIN)  # (2,2)
        top_right = (MARGIN + 4 * CELL_SIZE, TRIANGLE_HEIGHT)  # (4,0)

        # 上方三角形顶点
        self._add_point(0, 0, top_left[0], top_left[1])  # 左上角
        self._add_point(2, 2, top_center[0], top_center[1])  # 顶部中点
        self._add_point(4, 0, top_right[0], top_right[1])  # 右上角

        # 上方三角形边中点
        mid_AB = ((top_left[0] + top_center[0]) // 2, (top_left[1] + top_center[1]) // 2)  # (1,1)
        mid_BC = ((top_center[0] + top_right[0]) // 2, (top_center[1] + top_right[1]) // 2)  # (3,1)
        mid_CA = ((top_right[0] + top_left[0]) // 2, (top_right[1] + top_left[1]) // 2)  # (2,0)

        self._add_point(1, 1, mid_AB[0], mid_AB[1])  # AB中点
        self._add_point(3, 1, mid_BC[0], mid_BC[1])  # BC中点
        self._add_point(2, 0, mid_CA[0], mid_CA[1])  # CA中点

        # 添加上方三角形的水平中位线中点 (2,1)
        mid_horizontal_top = ((mid_AB[0] + mid_BC[0]) // 2, (mid_AB[1] + mid_BC[1]) // 2)
        self._add_point(2, 1, mid_horizontal_top[0], mid_horizontal_top[1])

        # 下方三角形的点 - 对应j=7和j=8
        # 下方三角形顶点
        bottom_left = (MARGIN, WINDOW_HEIGHT - TRIANGLE_HEIGHT)  # (0,8)
        bottom_center = (MARGIN + 2 * CELL_SIZE, WINDOW_HEIGHT - TRIANGLE_HEIGHT - MARGIN)  # (2,6)
        bottom_right = (MARGIN + 4 * CELL_SIZE, WINDOW_HEIGHT - TRIANGLE_HEIGHT)  # (4,8)

        # 下方三角形顶点
        self._add_point(0, 8, bottom_left[0], bottom_left[1])  # 左下角
        self._add_point(2, 6, bottom_center[0], bottom_center[1])  # 底部中点
        self._add_point(4, 8, bottom_right[0], bottom_right[1])  # 右下角

        # 下方三角形边中点
        mid_DE = ((bottom_left[0] + bottom_center[0]) // 2, (bottom_left[1] + bottom_center[1]) // 2)  # (1,7)
        mid_EF = ((bottom_center[0] + bottom_right[0]) // 2, (bottom_center[1] + bottom_right[1]) // 2)  # (3,7)
        mid_FD = ((bottom_right[0] + bottom_left[0]) // 2, (bottom_right[1] + bottom_left[1]) // 2)  # (2,8)

        self._add_point(1, 7, mid_DE[0], mid_DE[1])  # DE中点
        self._add_point(3, 7, mid_EF[0], mid_EF[1])  # EF中点
        self._add_point(2, 8, mid_FD[0], mid_FD[1])  # FD中点

        # 添加下方三角形的水平中位线中点 (2,7)
        mid_horizontal_bottom = ((mid_DE[0] + mid_EF[0]) // 2, (mid_DE[1] + mid_EF[1]) // 2)
        self._add_point(2, 7, mid_horizontal_bottom[0], mid_horizontal_bottom[1])

        # 定义有效区域：j=0,1,2,3,4,5,6,7,8
        # 但实际显示的区域是：
        # - 上方三角形：j=0,1
        # - 中间正方形：j=2,3,4,5,6
        # - 下方三角形：j=7,8

        # 定义四个小正方形区域的对角线连接关系
        self.diagonal_connections = self._define_diagonal_connections()

    def _add_point(self, i, j, x, y):
        """辅助方法：添加点到坐标系统"""
        self.points.append((i, j, x, y))
        self.coord_to_pos[(i, j)] = (x, y)
        self.pos_to_coord[(x, y)] = (i, j)

    def _define_diagonal_connections(self):
        """定义所有连线关系"""
        connections = set()

        # 正方形棋盘区域的直线连接
        # 水平连接 (j=2到j=6)
        for j in range(2, 7):
            for i in range(4):
                connections.add(((i, j), (i + 1, j)))
                connections.add(((i + 1, j), (i, j)))

        # 垂直连接 (i=0到i=4)
        for i in range(5):
            for j in range(2, 6):
                connections.add(((i, j), (i, j + 1)))
                connections.add(((i, j + 1), (i, j)))

        # 四个小正方形的对角线连接
        # 左上小正方形 (i: 0-1, j: 2-3)
        connections.add(((0, 2), (1, 3)))
        connections.add(((1, 3), (0, 2)))
        connections.add(((0, 3), (1, 2)))
        connections.add(((1, 2), (0, 3)))

        # 右上小正方形 (i: 0-1, j: 5-6)
        connections.add(((0, 5), (1, 6)))
        connections.add(((1, 6), (0, 5)))
        connections.add(((0, 6), (1, 5)))
        connections.add(((1, 5), (0, 6)))

        # 左下小正方形 (i: 3-4, j: 2-3)
        connections.add(((3, 2), (4, 3)))
        connections.add(((4, 3), (3, 2)))
        connections.add(((3, 3), (4, 2)))
        connections.add(((4, 2), (3, 3)))

        # 右下小正方形 (i: 3-4, j: 5-6)
        connections.add(((3, 5), (4, 6)))
        connections.add(((4, 6), (3, 5)))
        connections.add(((3, 6), (4, 5)))
        connections.add(((4, 5), (3, 6)))

        # 中心点与四个方向的连接
        connections.add(((2, 4), (1, 3)))
        connections.add(((1, 3), (2, 4)))
        connections.add(((2, 4), (1, 5)))
        connections.add(((1, 5), (2, 4)))
        connections.add(((2, 4), (3, 3)))
        connections.add(((3, 3), (2, 4)))
        connections.add(((2, 4), (3, 5)))
        connections.add(((3, 5), (2, 4)))

        # 添加国王跳吃所需的额外连接
        # 上方国王 (2,2) 到 (0,4) 和 (4,4) 的跳吃路径
        connections.add(((2, 2), (1, 3)))
        connections.add(((1, 3), (2, 2)))
        connections.add(((1, 3), (0, 4)))
        connections.add(((0, 4), (1, 3)))

        connections.add(((2, 2), (3, 3)))
        connections.add(((3, 3), (2, 2)))
        connections.add(((3, 3), (4, 4)))
        connections.add(((4, 4), (3, 3)))

        # 下方国王 (2,6) 到 (0,4) 和 (4,4) 的跳吃路径
        connections.add(((2, 6), (1, 5)))
        connections.add(((1, 5), (2, 6)))
        connections.add(((1, 5), (0, 4)))
        connections.add(((0, 4), (1, 5)))

        connections.add(((2, 6), (3, 5)))
        connections.add(((3, 5), (2, 6)))
        connections.add(((3, 5), (4, 4)))
        connections.add(((4, 4), (3, 5)))

        connections.add(((0, 0), (2, 0)))
        connections.add(((2, 0), (0, 0)))
        connections.add(((2, 0), (4, 0)))
        connections.add(((4, 0), (2, 0)))

        connections.add(((0, 8), (2, 8)))
        connections.add(((2, 8), (0, 8)))
        connections.add(((2, 8), (4, 8)))
        connections.add(((4, 8), (2, 8)))

        # 三角形区域的连接
        # 上方三角形 (j=0,1)
        connections.add(((0, 0), (1, 1)))  # 左上角到AB中点
        connections.add(((1, 1), (0, 0)))
        connections.add(((0, 0), (2, 0)))  # 左上角到CA中点
        connections.add(((2, 0), (0, 0)))

        connections.add(((2, 2), (1, 1)))  # 顶部中点到AB中点
        connections.add(((1, 1), (2, 2)))
        connections.add(((2, 2), (3, 1)))  # 顶部中点到BC中点
        connections.add(((3, 1), (2, 2)))
        connections.add(((2, 2), (2, 0)))  # 顶部中点到CA中点
        connections.add(((2, 0), (2, 2)))

        connections.add(((4, 0), (3, 1)))  # 右上角到BC中点
        connections.add(((3, 1), (4, 0)))
        connections.add(((4, 0), (2, 0)))  # 右上角到CA中点
        connections.add(((2, 0), (4, 0)))

        # 添加上方三角形的水平中位线
        connections.add(((1, 1), (2, 1)))  # AB中点到水平中位线中点
        connections.add(((2, 1), (1, 1)))
        connections.add(((2, 1), (3, 1)))  # 水平中位线中点到BC中点
        connections.add(((3, 1), (2, 1)))
        connections.add(((2, 1), (2, 0)))  # 水平中位线中点到CA中点
        connections.add(((2, 0), (2, 1)))
        connections.add(((2, 1), (2, 2)))  # 水平中位线中点到顶部中点
        connections.add(((2, 2), (2, 1)))

        # 下方三角形 (j=7,8)
        connections.add(((0, 8), (1, 7)))  # 左下角到DE中点
        connections.add(((1, 7), (0, 8)))
        connections.add(((0, 8), (2, 8)))  # 左下角到FD中点
        connections.add(((2, 8), (0, 8)))

        connections.add(((2, 6), (1, 7)))  # 底部中点到DE中点
        connections.add(((1, 7), (2, 6)))
        connections.add(((2, 6), (3, 7)))  # 底部中点到EF中点
        connections.add(((3, 7), (2, 6)))
        connections.add(((2, 6), (2, 8)))  # 底部中点到FD中点
        connections.add(((2, 8), (2, 6)))

        connections.add(((4, 8), (3, 7)))  # 右下角到EF中点
        connections.add(((3, 7), (4, 8)))
        connections.add(((4, 8), (2, 8)))  # 右下角到FD中点
        connections.add(((2, 8), (4, 8)))

        # 添加下方三角形的水平中位线
        connections.add(((1, 7), (2, 7)))  # DE中点到水平中位线中点
        connections.add(((2, 7), (1, 7)))
        connections.add(((2, 7), (3, 7)))  # 水平中位线中点到EF中点
        connections.add(((3, 7), (2, 7)))
        connections.add(((2, 7), (2, 8)))  # 水平中位线中点到FD中点
        connections.add(((2, 8), (2, 7)))
        connections.add(((2, 7), (2, 6)))  # 水平中位线中到底部中点
        connections.add(((2, 6), (2, 7)))

        connections.discard(((1, 1), (1, 2)))
        connections.discard(((1, 2), (1, 1)))

        connections.discard(((3, 1), (3, 2)))
        connections.discard(((3, 2), (3, 1)))
        # 第三组禁止连接
        connections.discard(((1, 6), (1, 7)))
        connections.discard(((1, 7), (1, 6)))
        # 第四组禁止连接
        connections.discard(((3, 6), (3, 7)))
        connections.discard(((3, 7), (3, 6)))

        connections.discard(((0, 2), (0, 1)))
        connections.discard(((0, 1), (0, 2)))
        connections.discard(((4, 2), (4, 1)))
        connections.discard(((4, 1), (4, 2)))

        connections.discard(((0, 6), (0, 7)))
        connections.discard(((0, 7), (0, 6)))
        connections.discard(((4, 6), (4, 7)))
        connections.discard(((4, 7), (4, 6)))

        return connections

    def is_connected_by_line(self, from_i, from_j, to_i, to_j):
        """判断两个点是否由线连接"""
        # 首先检查是否是禁止的移动对
        forbidden_pairs = [
            ((1, 1), (1, 2)), ((1, 2), (1, 1)),
            ((3, 1), (3, 2)), ((3, 2), (3, 1)),
            ((1, 6), (1, 7)), ((1, 7), (1, 6)),
            ((3, 6), (3, 7)), ((3, 7), (3, 6)),
            ((1, 2), (0, 3)), ((0, 3), (1, 2)),
            ((3, 2), (4, 3)), ((4, 3), (3, 2)),
            ((0, 5), (1, 6)), ((1, 6), (0, 5)),
            ((3, 6), (4, 5)), ((4, 5), (3, 6)),
            ((0, 2), (0, 1)), ((0, 1), (0, 2)),
            ((4, 2), (4, 1)), ((4, 1), (4, 2)),
            ((0, 6), (0, 7)), ((0, 7), (0, 6)),
            ((4, 6), (4, 7)), ((4, 7), (4, 6)),

        ]
        if ((from_i, from_j), (to_i, to_j)) in forbidden_pairs:
            return False

        # 先检查是否是三角形底边的长距离连接（最高优先级）
        if from_j == to_j and from_j in [0, 8]:  # 三角形底边（j=0或j=8）
            if (from_i, from_j) in [(0, from_j), (2, from_j), (4, from_j)] and \
                    (to_i, to_j) in [(0, from_j), (2, from_j), (4, from_j)]:
                return True

        # 检查是否在直接连线集合中
        if ((from_i, from_j), (to_i, to_j)) in self.diagonal_connections:
            return True

        # 检查直线相邻（上下左右）
        di, dj = abs(to_i - from_i), abs(to_j - from_j)
        if (di == 1 and dj == 0) or (di == 0 and dj == 1):
            return True

        # 检查对角线相邻
        if di == 1 and dj == 1:
            return ((from_i, from_j), (to_i, to_j)) in self.diagonal_connections

        # 检查跳吃路径（中间点连接）
        if (di == 2 and dj == 0) or (di == 0 and dj == 2) or (di == 2 and dj == 2):
            mid_i, mid_j = (from_i + to_i) // 2, (from_j + to_j) // 2
            return (self.is_connected_by_line(from_i, from_j, mid_i, mid_j) and
                    self.is_connected_by_line(mid_i, mid_j, to_i, to_j))

        return False

    def is_valid_position(self, i, j):
        """检查位置是否在有效区域内"""
        # 有效区域包括：
        # - 上方三角形: j=0,1
        # - 中间正方形: j=2,3,4,5,6
        # - 下方三角形: j=7,8
        if (i, j) in self.invalid_points:
            return False

        valid_positions = [
            # 上方三角形 (j=0,1)
            (0, 0), (2, 0), (4, 0),  # 三角形底边
            (1, 1), (3, 1),  # 三角形边中点
            (2, 1),  # 三角形水平中位线中点

            # 中间正方形区域 (j=2-6)
            # 5x5的正方形
            (0, 2), (1, 2), (2, 2), (3, 2), (4, 2),
            (0, 3), (1, 3), (2, 3), (3, 3), (4, 3),
            (0, 4), (1, 4), (2, 4), (3, 4), (4, 4),
            (0, 5), (1, 5), (2, 5), (3, 5), (4, 5),
            (0, 6), (1, 6), (2, 6), (3, 6), (4, 6),

            # 下方三角形 (j=7,8)
            (0, 8), (2, 8), (4, 8),  # 三角形底边
            (1, 7), (3, 7),  # 三角形边中点
            (2, 7),  # 三角形水平中位线中点

        ]
        # return 0 <= i < 5 and 0 <= j < 9
        return (i, j) in valid_positions

    def get_all_legal_actions(self):
        """获取所有合法动作（用于备用）"""
        actions = []

        # 如果是添子阶段
        if self.white_pieces_placed < 24 and self.current_player == PieceType.WHITE_MINISTER:
            # 所有空位都是合法动作，排除无效点
            for i in range(5):
                for j in range(9):
                    if self.is_valid_position(i, j) and self.board[i][j] == PieceType.EMPTY:
                        if (i, j) not in self.invalid_points:
                            actions.append(('place', i, j))

        # 如果是移子阶段
        else:
            # 遍历所有棋子
            for i in range(5):
                for j in range(9):
                    if not self.is_valid_position(i, j) or (i, j) in self.invalid_points:
                        continue

                    piece = self.board[i][j]
                    if piece == self.current_player:
                        # 获取所有合法移动
                        moves = self.get_valid_moves(i, j)
                        for move in moves:
                            to_i, to_j = move
                            if (to_i, to_j) not in self.invalid_points:
                                actions.append(('move', i, j, to_i, to_j))

        return actions

    def get_board_position(self, x, y):
        """根据屏幕坐标获取棋盘位置 (i, j)"""
        min_distance = float('inf')
        closest_pos = (-1, -1)

        for (px, py), (i, j) in self.pos_to_coord.items():
            # 跳过无效点
            if (i, j) in self.invalid_points:
                continue

            distance = math.hypot(x - px, y - py)
            if distance < min_distance and distance < PIECE_RADIUS + 10:
                min_distance = distance
                closest_pos = (i, j)

        return closest_pos

    def is_valid_move(self, from_i, from_j, to_i, to_j):
        """检查移动是否有效"""
        # 调试信息
        debug_info = {
            "from": (from_i, from_j),
            "to": (to_i, to_j),
            "is_valid_position": False,
            "target_empty": False,
            "is_connected": False,
            "piece_type": None
        }

        # 检查目标位置是否在有效区域内
        if not self.is_valid_position(to_i, to_j):
            debug_info["is_valid_position"] = False
            return False
        debug_info["is_valid_position"] = True

        # 目标位置必须为空
        if self.board[to_i][to_j] != PieceType.EMPTY:
            debug_info["target_empty"] = False
            return False
        debug_info["target_empty"] = True

        current_piece = self.board[from_i][from_j]
        debug_info["piece_type"] = current_piece

        # 国王的移动规则
        if current_piece == PieceType.BLACK_KING:
            # 检查是否沿着线移动
            if not self.is_connected_by_line(from_i, from_j, to_i, to_j):
                debug_info["is_connected"] = False
                return False
            debug_info["is_connected"] = True

            # 计算距离
            di = abs(to_i - from_i)
            dj = abs(to_j - from_j)

            # 上方三角形底边 (j=0): (0,0) ↔ (2,0) ↔ (4,0)
            if from_j == 0 and to_j == 0:
                if (from_i, to_i) in [(0, 4), (4, 0)]:  # (0,0) ↔ (4,0)
                    # 检查中间点(2,0)是否有白棋可吃
                    if self.board[2][0] == PieceType.WHITE_MINISTER:
                        return True

            # 下方三角形底边 (j=8): (0,8) ↔ (2,8) ↔ (4,8)
            if from_j == 8 and to_j == 8:
                if (from_i, to_i) in [(0, 4), (4, 0)]:  # (0,8) ↔ (4,8)
                    # 检查中间点(2,8)是否有白棋可吃
                    if self.board[2][8] == PieceType.WHITE_MINISTER:
                        return True

            # 允许三角形底边的长距离移动（如(2,0)到(0,0)是di=2, dj=0）
            # 但只允许相邻点之间（距离为2），不允许跨越整个底边（距离为4）
            if (from_j in [0, 8] and to_j == from_j and
                    (from_i, from_j) in [(0, from_j), (2, from_j), (4, from_j)] and
                    (to_i, to_j) in [(0, from_j), (2, from_j), (4, from_j)] and
                    di == 2):  # 限制距离为2，不允许4
                return True

            # 一步移动（直线或对角线）
            if (di == 1 and dj == 0) or (di == 0 and dj == 1) or (di == 1 and dj == 1):
                return True

            # 跳吃移动（直线或对角线，中间必须有大臣）
            if (di == 2 and dj == 0) or (di == 0 and dj == 2) or (di == 2 and dj == 2):
                mid_i = (from_i + to_i) // 2
                mid_j = (from_j + to_j) // 2
                # 检查中间位置是否有白棋可吃
                if self.is_valid_position(mid_i, mid_j):
                    return self.board[mid_i][mid_j] == PieceType.WHITE_MINISTER

        # 大臣的移动规则
        elif current_piece == PieceType.WHITE_MINISTER:
            # 检查是否已经放置完所有棋子 - 这里应该是24而不是16
            if self.white_pieces_placed < 24:
                return False

            # 计算距离
            di = abs(to_i - from_i)
            dj = abs(to_j - from_j)

            # 检查是否沿着线移动
            if not self.is_connected_by_line(from_i, from_j, to_i, to_j):
                debug_info["is_connected"] = False
                return False
            debug_info["is_connected"] = True

            # 检查是否在三角形底边上的移动
            if from_j == 0 and to_j == 0 and from_j == to_j:
                # 上方三角形底边 (0,0) ↔ (2,0) ↔ (4,0)
                if (from_i, from_j) in [(0, 0), (2, 0), (4, 0)] and \
                        (to_i, to_j) in [(0, 0), (2, 0), (4, 0)]:
                    # 检查是否是相邻点
                    if di == 2 and dj == 0:  # 从中间到两边的移动
                        return True

            if from_j == 8 and to_j == 8 and from_j == to_j:
                # 下方三角形底边 (0,8) ↔ (2,8) ↔ (4,8)
                if (from_i, from_j) in [(0, 8), (2, 8), (4, 8)] and \
                        (to_i, to_j) in [(0, 8), (2, 8), (4, 8)]:
                    # 检查是否是相邻点
                    if di == 2 and dj == 0:  # 从中间到两边的移动
                        return True

            # 正常的一步移动（直线或对角线）
            if (di == 1 and dj == 0) or (di == 0 and dj == 1) or (di == 1 and dj == 1):
                return True

        # 打印调试信息
        # print(f"移动被拒绝: {debug_info}")

        return False

    def get_valid_moves(self, i, j):
        """获取指定位置棋子的所有有效移动"""
        moves = []
        piece = self.board[i][j]

        if piece == PieceType.EMPTY:
            return moves

        # 国王的特殊跳吃：三角形底边的长距离跳吃
        if piece == PieceType.BLACK_KING:
            # 上方三角形底边 (j=0)
            if j == 0 and i in [0, 4]:
                # (0,0) ↔ (4,0)
                target_i = 4 if i == 0 else 0
                target_j = 0
                if self.is_valid_move(i, j, target_i, target_j):
                    moves.append((target_i, target_j))
            elif j == 0 and i == 2:
                # (2,0) ↔ (0,0) 和 (2,0) ↔ (4,0)
                for target_i in [0, 4]:
                    if self.is_valid_move(i, j, target_i, j):
                        moves.append((target_i, j))

            # 下方三角形底边 (j=8)
            if j == 8 and i in [0, 4]:
                # (0,8) ↔ (4,8)
                target_i = 4 if i == 0 else 0
                target_j = 8
                if self.is_valid_move(i, j, target_i, target_j):
                    moves.append((target_i, target_j))
            elif j == 8 and i == 2:
                # (2,8) ↔ (0,8) 和 (2,8) ↔ (4,8)
                for target_i in [0, 4]:
                    if self.is_valid_move(i, j, target_i, j):
                        moves.append((target_i, j))

        # 大臣的特殊移动：三角形底边的长距离移动
        if piece == PieceType.WHITE_MINISTER:
            # 上方三角形底边 (j=0)
            if j == 0:
                if i == 0:  # (0,0) 可以走到 (2,0)
                    target_i = 2
                    if self.is_valid_move(i, j, target_i, j):
                        moves.append((target_i, j))
                elif i == 4:  # (4,0) 可以走到 (2,0)
                    target_i = 2
                    if self.is_valid_move(i, j, target_i, j):
                        moves.append((target_i, j))
                elif i == 2:  # (2,0) 可以走到 (0,0) 和 (4,0)
                    for target_i in [0, 4]:
                        if self.is_valid_move(i, j, target_i, j):
                            moves.append((target_i, j))

            # 下方三角形底边 (j=8)
            if j == 8:
                if i == 0:  # (0,8) 可以走到 (2,8)
                    target_i = 2
                    if self.is_valid_move(i, j, target_i, j):
                        moves.append((target_i, j))
                elif i == 4:  # (4,8) 可以走到 (2,8)
                    target_i = 2
                    if self.is_valid_move(i, j, target_i, j):
                        moves.append((target_i, j))
                elif i == 2:  # (2,8) 可以走到 (0,8) 和 (4,8)
                    for target_i in [0, 4]:
                        if self.is_valid_move(i, j, target_i, j):
                            moves.append((target_i, j))

        # 检查所有可能的方向
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),  # 上下左右
                      (-1, -1), (-1, 1), (1, -1), (1, 1)]  # 四个斜方向

        for di, dj in directions:
            # 检查一步移动
            ni, nj = i + di, j + dj
            if self.is_valid_position(ni, nj):
                if self.is_valid_move(i, j, ni, nj):
                    moves.append((ni, nj))

            # 检查跳吃（仅国王）
            if piece == PieceType.BLACK_KING:
                ni, nj = i + 2 * di, j + 2 * dj
                if self.is_valid_position(ni, nj):
                    if self.is_valid_move(i, j, ni, nj):
                        moves.append((ni, nj))

        # 移除无效点
        values_to_remove = [(0, 1), (1, 0), (3, 0), (4, 1), (0, 7), (1, 8), (3, 8), (4, 7)]
        moves = [x for x in moves if x not in values_to_remove]

        return moves

    def make_move(self, from_i, from_j, to_i, to_j):
        """执行移动并记录历史"""
        # 保存当前状态用于悔棋
        old_hash = self.zobrist_hash
        self.history.append((
            [row.copy() for row in self.board],
            self.current_player,
            self.white_pieces_placed,
            self.white_pieces_eaten,
            self.turn_count,
            old_hash
        ))

        piece = self.board[from_i][from_j]
        captured = None

        # 更新Zobrist哈希 - 移除原位置的棋子
        self.zobrist_hash = self.zobrist.update_hash(
            self.zobrist_hash, from_i, from_j,
            self.board[from_i][from_j], PieceType.EMPTY, False
        )

        self.board[from_i][from_j] = PieceType.EMPTY
        # 检查是否是特殊跳吃 - 三角形底边的长距离跳吃
        if (piece == PieceType.BLACK_KING and
                ((from_j == 0 and to_j == 0 and (from_i, to_i) in [(0, 4), (4, 0)]) or
                 (from_j == 8 and to_j == 8 and (from_i, to_i) in [(0, 4), (4, 0)]))):
            # 吃掉中间的白棋
            mid_i, mid_j = 2, from_j  # 中间点总是(2,0)或(2,8)
            if self.board[mid_i][mid_j] == PieceType.WHITE_MINISTER:
                captured = (mid_i, mid_j)
                # 更新哈希 - 移除被吃的棋子
                self.zobrist_hash = self.zobrist.update_hash(
                    self.zobrist_hash, mid_i, mid_j,
                    self.board[mid_i][mid_j], PieceType.EMPTY, False
                )
                self.board[mid_i][mid_j] = PieceType.EMPTY
                self.white_pieces_eaten += 1

        # 检查是否是吃子 - 包括直线和对角线跳吃
        di = abs(to_i - from_i)
        dj = abs(to_j - from_j)
        if (di == 2 and dj == 0) or (di == 0 and dj == 2) or (di == 2 and dj == 2):  # 跳吃
            mid_i = (from_i + to_i) // 2
            mid_j = (from_j + to_j) // 2
            # 确保中间点有白棋
            if self.is_valid_position(mid_i, mid_j) and self.board[mid_i][mid_j] == PieceType.WHITE_MINISTER:
                captured = (mid_i, mid_j)
                # 更新哈希 - 移除被吃的棋子
                self.zobrist_hash = self.zobrist.update_hash(
                    self.zobrist_hash, mid_i, mid_j,
                    self.board[mid_i][mid_j], PieceType.EMPTY, False
                )
                self.board[mid_i][mid_j] = PieceType.EMPTY
                self.white_pieces_eaten += 1

        # 执行移动 - 更新目标位置
        self.board[to_i][to_j] = piece

        # 更新Zobrist哈希 - 添加目标位置的棋子
        self.zobrist_hash = self.zobrist.update_hash(
            self.zobrist_hash, to_i, to_j,
            PieceType.EMPTY, piece, False
        )

        # 切换玩家并更新哈希
        old_player = self.current_player
        self.current_player = PieceType.WHITE_MINISTER if self.current_player == PieceType.BLACK_KING else PieceType.BLACK_KING
        self.zobrist_hash = self.zobrist.update_hash(
            self.zobrist_hash, 0, 0,
            old_player, self.current_player, True
        )

        self.turn_count += 1

        # 更新位置计数用于重复检测
        if self.zobrist_hash in self.position_counts:
            self.position_counts[self.zobrist_hash] += 1
        else:
            self.position_counts[self.zobrist_hash] = 1

        # 检查游戏是否结束
        self.check_game_over()

        return captured

    def place_piece(self, i, j):
        """放置新棋子（仅大臣添子阶段）"""
        # 检查是否还在添子阶段 - 这里应该是24而不是16
        if self.white_pieces_placed >= 24:  # 总共24颗大臣棋
            return False

        if not self.is_valid_position(i, j) or self.board[i][j] != PieceType.EMPTY:
            return False

        # 保存当前状态用于悔棋
        old_hash = self.zobrist_hash
        self.history.append((
            [row.copy() for row in self.board],
            self.current_player,
            self.white_pieces_placed,
            self.white_pieces_eaten,
            self.turn_count,
            old_hash
        ))

        # 更新Zobrist哈希
        self.zobrist_hash = self.zobrist.update_hash(
            self.zobrist_hash, i, j,
            PieceType.EMPTY, PieceType.WHITE_MINISTER, False
        )

        self.board[i][j] = PieceType.WHITE_MINISTER
        self.white_pieces_placed += 1

        # 切换玩家并更新哈希
        old_player = self.current_player
        self.current_player = PieceType.BLACK_KING
        self.zobrist_hash = self.zobrist.update_hash(
            self.zobrist_hash, 0, 0,
            old_player, self.current_player, True
        )

        self.turn_count += 1

        # 更新位置计数
        if self.zobrist_hash in self.position_counts:
            self.position_counts[self.zobrist_hash] += 1
        else:
            self.position_counts[self.zobrist_hash] = 1

        # 检查游戏是否结束
        self.check_game_over()

        return True

    def check_game_over(self):
        """检查游戏是否结束"""
        # 检查大臣是否输了（被吃掉11颗）
        if self.white_pieces_eaten >= 11:
            self.winner = PieceType.BLACK_KING
            self.state = GameState.GAME_OVER
            return

        # 检查国王是否输了（无法移动也无法跳吃）
        king_positions = []
        for i in range(5):
            for j in range(9):
                if self.board[i][j] == PieceType.BLACK_KING:
                    king_positions.append((i, j))

        # 检查每个国王是否有有效移动
        has_valid_move = False
        for i, j in king_positions:
            if self.get_valid_moves(i, j):
                has_valid_move = True
                break

        # 检查是否有国王被堵死在三角形底边顶点
        king_in_triangle_corner = False
        for i, j in king_positions:
            # 检查是否在三角形底边顶点 (0,0), (4,0), (0,8), (4,8)
            if (i, j) in [(0, 0), (4, 0), (0, 8), (4, 8)]:
                king_in_triangle_corner = True
                break

        if not has_valid_move:
            if king_in_triangle_corner:
                # 和局
                self.winner = None
                self.state = GameState.GAME_OVER
            else:
                self.winner = PieceType.WHITE_MINISTER
                self.state = GameState.GAME_OVER

        # 检查重复局面（三次重复判和）
        if self.zobrist_hash in self.position_counts and self.position_counts[self.zobrist_hash] >= 3:
            self.winner = None
            self.state = GameState.GAME_OVER

    def undo_move(self):
        """悔棋"""
        if not self.history:
            return False

        # 在人机对战模式下，撤销两步（玩家的一步+AI的一步）
        # 这样悔棋后仍然是玩家的回合，避免AI立即走子
        steps_to_undo = 1
        if self.mode == GameMode.PVE and len(self.history) >= 2:
            steps_to_undo = 2

        # 执行撤销
        for _ in range(steps_to_undo):
            if not self.history:
                break
            
            prev_state = self.history.pop()
            self.board, self.current_player, self.white_pieces_placed, self.white_pieces_eaten, self.turn_count, self.zobrist_hash = prev_state

        # 重新计算position_counts，避免和局误触发
        self.position_counts = {}
        for i, (board, player, wp, we, tc, hash_val) in enumerate(self.history):
            if hash_val in self.position_counts:
                self.position_counts[hash_val] += 1
            else:
                self.position_counts[hash_val] = 1
        
        # 添加当前位置
        if self.zobrist_hash in self.position_counts:
            self.position_counts[self.zobrist_hash] += 1
        else:
            self.position_counts[self.zobrist_hash] = 1

        # 重置游戏状态
        self.winner = None
        self.state = GameState.PLAYING
        self.selected_point = None
        self.valid_moves = []
        return True


    def evaluate_position_mcts(self):
        """改进的评估函数（用于MCTS模拟）"""
        if self.state == GameState.GAME_OVER:
            if self.winner == PieceType.BLACK_KING:
                return 0.0  # 国王胜利
            elif self.winner == PieceType.WHITE_MINISTER:
                return 1.0  # 大臣胜利
            else:
                return 0.5  # 和局

        score = 0.5  # 基础分数

        # 计算材料优势
        white_pieces_remaining = 24 - self.white_pieces_eaten
        material_advantage = (24 - white_pieces_remaining) / 11.0  # 归一化到0-1

        if self.current_player == PieceType.BLACK_KING:
            # 国王评估
            score += material_advantage * 0.4  # 增加吃子权重

            # 吃子机会（即时威胁）
            capture_count = 0
            for i in range(5):
                for j in range(9):
                    if self.board[i][j] == PieceType.BLACK_KING:
                        moves = self.get_valid_moves(i, j)
                        for move in moves:
                            to_i, to_j = move
                            if abs(to_i - i) == 2 or abs(to_j - j) == 2:
                                capture_count += 1
            score += min(capture_count * 0.08, 0.2)  # 最多贡献0.2

            # 国王的移动自由度
            king_mobility = 0
            for i in range(5):
                for j in range(9):
                    if self.board[i][j] == PieceType.BLACK_KING:
                        king_mobility += len(self.get_valid_moves(i, j))
            score += min(king_mobility * 0.02, 0.15)  # 灵活性奖励

        else:
            # 大臣评估（新策略）
            score -= material_advantage * 0.3  # 被吃子惩罚

            # 1. 限制国王移动性（核心策略）
            king_mobility = 0
            for i in range(5):
                for j in range(9):
                    if self.board[i][j] == PieceType.BLACK_KING:
                        moves = self.get_valid_moves(i, j)
                        king_mobility += len(moves)
            score += (20 - min(king_mobility, 20)) * 0.3  # 从0.025提高到0.3 - 国王越受限越好

            # 2. 大臣安全性评估（新增）
            safe_ministers = 0
            connected_ministers = 0
            for i in range(5):
                for j in range(9):
                    if self.board[i][j] == PieceType.WHITE_MINISTER:
                        # 角落位置加分
                        if self.is_corner_position(i, j):
                            safe_ministers += 1
                        # 与其他大臣连接加分
                        adjacent = self.count_adjacent_ministers(i, j)
                        if adjacent >= 2:
                            connected_ministers += 1
                        elif adjacent >= 1:
                            connected_ministers += 0.5

            if white_pieces_remaining > 0:
                # 安全大臣比例
                score += (safe_ministers / white_pieces_remaining) * 0.1
                # 连接大臣比例
                score += (connected_ministers / white_pieces_remaining) * 0.15

            # 3. 包围圈紧密度（但不要太近避免被吃）
            king_positions = []
            for i in range(5):
                for j in range(9):
                    if self.board[i][j] == PieceType.BLACK_KING:
                        king_positions.append((i, j))

            if king_positions and white_pieces_remaining > 0:
                total_distance = 0
                for i in range(5):
                    for j in range(9):
                        if self.board[i][j] == PieceType.WHITE_MINISTER:
                            min_dist = min(abs(i - ki) + abs(j - kj) for ki, kj in king_positions)
                            # 距离2-4是最佳（不太近不太远）
                            if 2 <= min_dist <= 4:
                                total_distance += 10  # 最佳距离
                            elif min_dist < 2:
                                total_distance += 5   # 太近危险
                            else:
                                total_distance += max(0, 10 - min_dist)

                avg_score = total_distance / white_pieces_remaining
                score += min(avg_score * 0.01, 0.15)  # 限制最大贡献

        # 限制在0-1之间
        return max(0.0, min(1.0, score))


    def is_corner_position(self, i, j):
        """判断位置是否在角落（最安全）"""
        # 棋盘的四个角落
        corners = [(0, 0), (4, 0), (0, 2), (4, 2),(0,6),(4,6),(0,8),(4,8)]
        return (i, j) in corners
    
    def is_edge_position(self, i, j):
        """判断位置是否在边缘（次安全）"""
        # 边缘但非角落的位置
        edges = [
            # 上方三角形边缘
            (2, 0), (1, 1), (3, 1), (2, 1),
            # 中间正方形边缘
            (0, 2), (0, 3), (0, 4), (0, 5), (0, 6),  # 左边
            (4, 2), (4, 3), (4, 4), (4, 5), (4, 6),  # 右边
            (1, 2), (2, 2), (3, 2),  # 上边
            (1, 6), (2, 6), (3, 6),  # 下边
            # 下方三角形边缘
            (2, 8), (1, 7), (3, 7), (2, 7)
        ]
        return (i, j) in edges and not self.is_corner_position(i, j)
    
    def count_adjacent_ministers(self, i, j):
        """计算某位置相邻的大臣数量（用于判断连接）"""
        count = 0
        # 检查8个方向的相邻位置
        directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), 
                     (0, 1), (1, -1), (1, 0), (1, 1)]
        
        for di, dj in directions:
            ni, nj = i + di, j + dj
            if self.is_valid_position(ni, nj) and (ni, nj) not in self.invalid_points:
                # 检查是否有线连接且有大臣
                if self.is_connected_by_line(i, j, ni, nj):
                    if self.board[ni][nj] == PieceType.WHITE_MINISTER:
                        count += 1
        
        return count
    
    def is_position_safe_from_jump(self, i, j):
        """判断位置是否安全（不会被跳吃）"""
        # 角落绝对安全
        if self.is_corner_position(i, j):
            return True
        
        # 有2个及以上相邻大臣则安全（国王无法跳吃）
        if self.count_adjacent_ministers(i, j) >= 2:
            return True
        
        return False


    def is_ai_turn(self):
        """判断当前是否是AI的回合"""
        if not self.ai_enabled:
            return False
        if self.mode != GameMode.PVE:
            return False

        # 如果玩家扮演国王，AI扮演大臣
        if self.player_role == PlayerRole.KING:
            return self.current_player == PieceType.WHITE_MINISTER
        # 如果玩家扮演大臣，AI扮演国王
        elif self.player_role == PlayerRole.MINISTER:
            return self.current_player == PieceType.BLACK_KING

        return False

    def get_player_role_text(self):
        """获取玩家角色的文本描述"""
        if self.mode != GameMode.PVE:
            return "人人对战"

        if self.player_role == PlayerRole.KING:
            return "玩家: 国王 | AI: 大臣"
        elif self.player_role == PlayerRole.MINISTER:
            return "玩家: 大臣 | AI: 国王"
        else:
            return "未选择角色"

    # def ai_move(self):
    #     """执行AI移动（根据当前AI模式）"""
    #     if not self.ai_enabled:
    #         return
    #
    #     self.ai_thinking = True
    #
    #     try:
    #         # 根据当前AI模式选择不同的AI
    #         if self.current_ai_mode == "AlphaZero" and hasattr(self, 'alpha_zero_ai') and self.alpha_zero_ai:
    #             # 使用AlphaZero AI
    #             action = self.alpha_zero_ai.get_move(self)
    #
    #             if action:
    #                 if action[0] == 'place':
    #                     _, i, j = action
    #                     self.place_piece(i, j)
    #                 else:  # 'move'
    #                     _, from_i, from_j, to_i, to_j = action
    #                     self.make_move(from_i, from_j, to_i, to_j)
    #
    #                 print(f"AlphaZero AI执行: {action}")
    #             else:
    #                 print("AlphaZero AI未找到动作，使用传统AI")
    #                 self._fallback_ai_move()
    #
    #         elif self.current_ai_mode == "深度学习" and hasattr(self, 'deep_learning_ai'):
    #             # 使用深度学习AI
    #             action = self.deep_learning_ai.get_move(self)
    #             if action:
    #                 if action[0] == 'place':
    #                     _, i, j = action
    #                     self.place_piece(i, j)
    #                 else:
    #                     _, from_i, from_j, to_i, to_j = action
    #                     self.make_move(from_i, from_j, to_i, to_j)
    #             else:
    #                 self._fallback_ai_move()
    #
    #         else:
    #             # 默认使用MCTS AI
    #             self._fallback_ai_move()
    #
    #     except Exception as e:
    #         print(f"AI移动错误: {e}")
    #         # 发生错误时使用传统AI
    #         self._fallback_ai_move()
    #     finally:
    #         self.ai_thinking = False
    def ai_move(self):
        """执行AI移动"""
        if not self.ai_enabled:
            return

        self.ai_thinking = True

        try:
            # 根据当前AI模式选择
            if self.current_ai_mode == "Alpha go Zero" and self.alpha_zero_ai:
                print("AlphaZero AI thinking...")
                move = self.alpha_zero_ai.get_move(self)
                if move:
                    self._execute_action(move)
                else:
                    print("AlphaZero AI returned no move, using fallback")
                    self._random_ai_move()

            elif self.current_ai_mode == "deep Learning" and self.deep_ai:
                print("Deep Learning AI thinking...")
                move = self.deep_ai.get_move(self)
                if move:
                    self._execute_action(move)
                else:
                    print("Deep Learning AI returned no move, using fallback")
                    self._random_ai_move()

            elif self.current_ai_mode == "MCTS" and self.mcts_ai:
                print("MCTS AI thinking...")
                move = self.mcts_ai.get_move(self)
                if move:
                    self._execute_action(move)
                else:
                    print("MCTS AI returned no move, using random")
                    self._random_ai_move()

            else:
                # 如果没有可用的AI，使用随机
                print("No AI available, using random move")
                self._random_ai_move()

        except Exception as e:
            print(f"AI move error: {e}")
            # 出错时使用随机AI
            self._random_ai_move()
        finally:
            self.ai_thinking = False

    def _execute_action(self, action):
        """执行动作"""
        if action[0] == 'place':
            _, i, j = action
            self.place_piece(i, j)
        else:  # 'move'
            _, from_i, from_j, to_i, to_j = action
            self.make_move(from_i, from_j, to_i, to_j)

    def _random_ai_move(self):
        """简单的随机AI作为后备"""
        legal_actions = self.get_all_legal_actions()
        if legal_actions:
            action = random.choice(legal_actions)
            self._execute_action(action)
            print(f"Random AI executed: {action}")
        else:
            print("No legal actions available for random AI")

    def _fallback_ai_move(self):
        """回退到传统MCTS AI"""
        # 这里调用你原有的MCTS AI逻辑
        # 假设你有一个mcts_ai属性
        if hasattr(self, 'mcts_ai'):
            action = self.mcts_ai.get_move(self)
            if action:
                if action[0] == 'place':
                    _, i, j = action
                    self.place_piece(i, j)
                else:
                    _, from_i, from_j, to_i, to_j = action
                    self.make_move(from_i, from_j, to_i, to_j)

    # def ai_move(self):
    #     """AI移动（可选择使用深度学习或MCTS）"""
    #     if not self.is_ai_turn():
    #         return
    #     self.ai_thinking = True
    #
    #     # 如果启用了深度学习AI，优先使用它
    #     if self.use_deep_learning and self.deep_ai:
    #         print("AI: 使用深度学习策略...")
    #         success = self.deep_ai.integrate_with_game(self)
    #         if success:
    #             self.ai_thinking = False
    #             return
    #
    #     # 否则使用原来的MCTS
    #     print("AI: 使用MCTS策略...")
    #
    #     """AI移动（使用MCTS算法）"""
    #     if not self.is_ai_turn():
    #         return
    #
    #     self.ai_thinking = True
    #
    #     try:
    #         # 获取所有合法动作
    #         legal_actions = self.get_all_legal_actions()
    #
    #         if not legal_actions:
    #             print("AI: 没有合法动作可用")
    #             self.ai_thinking = False
    #             return
    #
    #         # 优先检测必胜动作（国王：吃第11个大臣立即获胜）
    #         if self.current_player == PieceType.BLACK_KING and self.white_pieces_eaten == 10:
    #             print("AI: 检测到必胜机会！已吃10个大臣，寻找致胜一击...")
    #             # 检查所有动作，找到能吃掉大臣的动作
    #             for action in legal_actions:
    #                 if action[0] == 'move':
    #                     from_i, from_j, to_i, to_j = action[1], action[2], action[3], action[4]
    #                     # 检查是否是吃子动作（距离为2）
    #                     if abs(to_i - from_i) == 2 or abs(to_j - from_j) == 2:
    #                         # 模拟这个动作，看是否能吃到大臣
    #                         di = abs(to_i - from_i)
    #                         dj = abs(to_j - from_j)
    #                         if (di == 2 and dj == 0) or (di == 0 and dj == 2) or (di == 2 and dj == 2):
    #                             mid_i = (from_i + to_i) // 2
    #                             mid_j = (from_j + to_j) // 2
    #                             if self.is_valid_position(mid_i, mid_j) and self.board[mid_i][mid_j] == PieceType.WHITE_MINISTER:
    #                                 # 找到了！立即执行
    #                                 print(f"AI: 找到致胜一击！从 ({from_i},{from_j}) 跳吃 ({mid_i},{mid_j}) 到 ({to_i},{to_j})")
    #                                 self.make_move(from_i, from_j, to_i, to_j)
    #                                 self.ai_thinking = False
    #                                 return
    #
    #                     # 检查三角形底边的长距离跳吃
    #                     if (from_j == 0 and to_j == 0 and (from_i, to_i) in [(0, 4), (4, 0)]) or \
    #                        (from_j == 8 and to_j == 8 and (from_i, to_i) in [(0, 4), (4, 0)]):
    #                         mid_i, mid_j = 2, from_j
    #                         if self.board[mid_i][mid_j] == PieceType.WHITE_MINISTER:
    #                             print(f"AI: 找到致胜一击！三角形底边跳吃 从 ({from_i},{from_j}) 到 ({to_i},{to_j})")
    #                             self.make_move(from_i, from_j, to_i, to_j)
    #                             self.ai_thinking = False
    #                             return
    #
    #         # 大臣关键堵位检测（当国王移动受限时，堵住逃生路线）
    #         if self.current_player == PieceType.WHITE_MINISTER and self.white_pieces_placed >= 24:
    #             # 找到所有国王位置
    #             king_positions = []
    #             for i in range(5):
    #                 for j in range(9):
    #                     if self.board[i][j] == PieceType.BLACK_KING:
    #                         king_positions.append((i, j))
    #
    #             # 统计国王的移动选项
    #             total_king_moves = 0
    #             king_escape_positions = []
    #             for ki, kj in king_positions:
    #                 king_moves = self.get_valid_moves(ki, kj)
    #                 total_king_moves += len(king_moves)
    #                 king_escape_positions.extend(king_moves)
    #
    #             # 如果国王移动受限（只有1-2个移动选项），优先堵住
    #             if 1 <= total_king_moves <= 2:
    #                 print(f"AI: 检测到关键时刻！国王只有{total_king_moves}个移动选项，寻找堵位...")
    #                 # 寻找能堵住国王逃生路线的移动
    #                 for action in legal_actions:
    #                     if action[0] == 'move':
    #                         from_i, from_j, to_i, to_j = action[1], action[2], action[3], action[4]
    #                         # 检查移动后是否能堵住国王的逃生位置
    #                         if (to_i, to_j) in king_escape_positions or \
    #                            any(abs(to_i - ki) + abs(to_j - kj) <= 1 for ki, kj in king_positions):
    #                             # 模拟这个移动，检查国王移动选项是否进一步减少
    #                             old_piece = self.board[to_i][to_j]
    #                             self.board[from_i][from_j] = PieceType.EMPTY
    #                             self.board[to_i][to_j] = PieceType.WHITE_MINISTER
    #
    #                             # 重新统计国王移动选项
    #                             new_king_moves = sum(len(self.get_valid_moves(ki, kj)) for ki, kj in king_positions)
    #
    #                             # 恢复棋盘
    #                             self.board[from_i][from_j] = PieceType.WHITE_MINISTER
    #                             self.board[to_i][to_j] = old_piece
    #
    #                             # 如果能减少国王移动选项，这是关键堵位
    #                             if new_king_moves < total_king_moves:
    #                                 print(f"AI: 找到关键堵位！从 ({from_i},{from_j}) 到 ({to_i},{to_j})，国王选项从{total_king_moves}减少到{new_king_moves}")
    #                                 self.make_move(from_i, from_j, to_i, to_j)
    #                                 self.ai_thinking = False
    #                                 return
    #
    #         # 使用MCTS算法进行决策
    #         # 创建MCTS根节点 (注入模型实现 AlphaZero 风格加速)
    #         model = self.deep_ai.model if self.use_deep_learning and self.deep_ai else None
    #         encoder = self.deep_ai.encoder if self.use_deep_learning and self.deep_ai else None
    #         root = MCTSNode(self, model=model, encoder=encoder)
    #
    #         # 执行MCTS搜索
    #         search_time = 4.0  # 搜索时间（秒）
    #         start_time = time.time()
    #         iterations = 0
    #
    #         while time.time() - start_time < search_time:
    #             # 1. 选择 - 从根节点开始，选择最有希望的子节点
    #             node = root
    #             while not node.is_terminal() and node.is_fully_expanded():
    #                 node = node.best_child(exploration_weight=1.41)
    #
    #             # 2. 扩展 - 如果节点未完全扩展，扩展一个新子节点
    #             if not node.is_terminal():
    #                 node = node.expand()
    #
    #             # 3. 模拟 - 从当前节点随机模拟到游戏结束
    #             result = node.rollout()
    #
    #             # 4. 回传 - 将模拟结果回传到祖先节点
    #             node.backpropagate(result)
    #
    #             iterations += 1
    #
    #         print(f"AI: MCTS完成 {iterations} 次迭代")
    #
    #         # 选择访问次数最多的子节点作为最佳动作
    #         if root.children:
    #             best_child = max(root.children, key=lambda c: c.visits)
    #             best_action = best_child.parent_action
    #
    #             print(f"AI: 选择最佳动作 {best_action}，访问次数: {best_child.visits}，胜率: {best_child.wins/max(best_child.visits, 1):.2f}")
    #
    #             # 执行最佳动作
    #             if best_action[0] == 'place':
    #                 i, j = best_action[1], best_action[2]
    #                 success = self.place_piece(i, j)
    #                 if not success:
    #                     print(f"AI: 放置失败，尝试备用策略")
    #                     # 备用策略：随机选择
    #                     best_action = random.choice(legal_actions)
    #                     if best_action[0] == 'place':
    #                         i, j = best_action[1], best_action[2]
    #                         self.place_piece(i, j)
    #                     else:
    #                         from_i, from_j, to_i, to_j = best_action[1], best_action[2], best_action[3], best_action[4]
    #                         self.make_move(from_i, from_j, to_i, to_j)
    #             else:  # move
    #                 from_i, from_j, to_i, to_j = best_action[1], best_action[2], best_action[3], best_action[4]
    #                 self.make_move(from_i, from_j, to_i, to_j)
    #         else:
    #             print("AI: MCTS未找到可行动作，使用备用策略")
    #             # 备用策略：随机选择
    #             best_action = random.choice(legal_actions)
    #             if best_action[0] == 'place':
    #                 i, j = best_action[1], best_action[2]
    #                 self.place_piece(i, j)
    #             else:
    #                 from_i, from_j, to_i, to_j = best_action[1], best_action[2], best_action[3], best_action[4]
    #                 self.make_move(from_i, from_j, to_i, to_j)
    #
    #     except Exception as e:
    #         print(f"AI移动时发生错误: {e}")
    #         import traceback
    #         traceback.print_exc()
    #
    #     finally:
    #         self.ai_thinking = False



def draw_board(game):
    # 填充背景色
    screen.fill(WHITE)

    # 绘制棋盘背景 - 只绘制有效区域
    pygame.draw.rect(screen, BROWN, (0, TRIANGLE_HEIGHT, BOARD_WIDTH, BOARD_WIDTH))

    # 绘制棋盘线 - 只绘制中间5x5区域
    for i in range(BOARD_SIZE):
        # 横线
        pygame.draw.line(
            screen,
            BLACK,
            (MARGIN, TRIANGLE_HEIGHT + MARGIN + i * CELL_SIZE),
            (BOARD_WIDTH - MARGIN, TRIANGLE_HEIGHT + MARGIN + i * CELL_SIZE),
            LINE_WIDTH
        )
        # 竖线
        pygame.draw.line(
            screen,
            BLACK,
            (MARGIN + i * CELL_SIZE, TRIANGLE_HEIGHT + MARGIN),
            (MARGIN + i * CELL_SIZE, TRIANGLE_HEIGHT + BOARD_WIDTH - MARGIN),
            LINE_WIDTH
        )

    # 绘制四个小正方形的对角线
    center_i = 2  # 中心点的i坐标
    center_j = 2  # 中心点在5x5网格中的j坐标（对应实际j=4）

    # 左上小正方形对角线
    pygame.draw.line(
        screen, BLACK,
        (MARGIN, TRIANGLE_HEIGHT + MARGIN),  # (0,0)
        (MARGIN + center_i * CELL_SIZE, TRIANGLE_HEIGHT + MARGIN + center_j * CELL_SIZE),  # 到中心点
        LINE_WIDTH
    )
    pygame.draw.line(
        screen, BLACK,
        (MARGIN + center_i * CELL_SIZE, TRIANGLE_HEIGHT + MARGIN),  # (2,0)
        (MARGIN, TRIANGLE_HEIGHT + MARGIN + center_j * CELL_SIZE),  # (0,2)
        LINE_WIDTH
    )

    # 右上小正方形对角线
    pygame.draw.line(
        screen, BLACK,
        (MARGIN + center_i * CELL_SIZE, TRIANGLE_HEIGHT + MARGIN),  # (2,0)
        (BOARD_WIDTH - MARGIN, TRIANGLE_HEIGHT + MARGIN + center_j * CELL_SIZE),  # (4,2)
        LINE_WIDTH
    )
    pygame.draw.line(
        screen, BLACK,
        (BOARD_WIDTH - MARGIN, TRIANGLE_HEIGHT + MARGIN),  # (4,0)
        (MARGIN + center_i * CELL_SIZE, TRIANGLE_HEIGHT + MARGIN + center_j * CELL_SIZE),  # 到中心点
        LINE_WIDTH
    )

    # 左下小正方形对角线
    pygame.draw.line(
        screen, BLACK,
        (MARGIN, TRIANGLE_HEIGHT + MARGIN + center_j * CELL_SIZE),  # (0,2)
        (MARGIN + center_i * CELL_SIZE, TRIANGLE_HEIGHT + BOARD_WIDTH - MARGIN),  # (2,4)
        LINE_WIDTH
    )
    pygame.draw.line(
        screen, BLACK,
        (MARGIN + center_i * CELL_SIZE, TRIANGLE_HEIGHT + MARGIN + center_j * CELL_SIZE),  # 中心点
        (MARGIN, TRIANGLE_HEIGHT + BOARD_WIDTH - MARGIN),  # (0,4)
        LINE_WIDTH
    )

    # 右下小正方形对角线
    pygame.draw.line(
        screen, BLACK,
        (MARGIN + center_i * CELL_SIZE, TRIANGLE_HEIGHT + MARGIN + center_j * CELL_SIZE),  # 中心点
        (BOARD_WIDTH - MARGIN, TRIANGLE_HEIGHT + BOARD_WIDTH - MARGIN),  # (4,4)
        LINE_WIDTH
    )
    pygame.draw.line(
        screen, BLACK,
        (BOARD_WIDTH - MARGIN, TRIANGLE_HEIGHT + MARGIN + center_j * CELL_SIZE),  # (4,2)
        (MARGIN + center_i * CELL_SIZE, TRIANGLE_HEIGHT + BOARD_WIDTH - MARGIN),  # (2,4)
        LINE_WIDTH
    )

    # 绘制国王跳吃所需的额外对角线
    # 上方国王 (2,2) 到 (0,4) 和 (4,4) 的跳吃路径
    if (2, 2) in game.coord_to_pos and (1, 3) in game.coord_to_pos:
        pygame.draw.line(
            screen, BLACK,
            game.coord_to_pos[(2, 2)],
            game.coord_to_pos[(1, 3)],
            LINE_WIDTH
        )
    if (1, 3) in game.coord_to_pos and (0, 4) in game.coord_to_pos:
        pygame.draw.line(
            screen, BLACK,
            game.coord_to_pos[(1, 3)],
            game.coord_to_pos[(0, 4)],
            LINE_WIDTH
        )
    if (2, 2) in game.coord_to_pos and (3, 3) in game.coord_to_pos:
        pygame.draw.line(
            screen, BLACK,
            game.coord_to_pos[(2, 2)],
            game.coord_to_pos[(3, 3)],
            LINE_WIDTH
        )
    if (3, 3) in game.coord_to_pos and (4, 4) in game.coord_to_pos:
        pygame.draw.line(
            screen, BLACK,
            game.coord_to_pos[(3, 3)],
            game.coord_to_pos[(4, 4)],
            LINE_WIDTH
        )

    # 下方国王 (2,6) 到 (0,4) 和 (4,4) 的跳吃路径
    if (2, 6) in game.coord_to_pos and (1, 5) in game.coord_to_pos:
        pygame.draw.line(
            screen, BLACK,
            game.coord_to_pos[(2, 6)],
            game.coord_to_pos[(1, 5)],
            LINE_WIDTH
        )
    if (1, 5) in game.coord_to_pos and (0, 4) in game.coord_to_pos:
        pygame.draw.line(
            screen, BLACK,
            game.coord_to_pos[(1, 5)],
            game.coord_to_pos[(0, 4)],
            LINE_WIDTH
        )
    if (2, 6) in game.coord_to_pos and (3, 5) in game.coord_to_pos:
        pygame.draw.line(
            screen, BLACK,
            game.coord_to_pos[(2, 6)],
            game.coord_to_pos[(3, 5)],
            LINE_WIDTH
        )
    if (3, 5) in game.coord_to_pos and (4, 4) in game.coord_to_pos:
        pygame.draw.line(
            screen, BLACK,
            game.coord_to_pos[(3, 5)],
            game.coord_to_pos[(4, 4)],
            LINE_WIDTH
        )

    # 绘制交叉点上的圆点 - 只绘制有效区域
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            pygame.draw.circle(
                screen,
                RED,
                (MARGIN + i * CELL_SIZE, TRIANGLE_HEIGHT + MARGIN + j * CELL_SIZE),
                DOT_RADIUS
            )


def draw_triangles(game):
    """绘制三角形区域及其连线"""
    # 绘制上方三角形连线
    # 获取上方三角形的所有点
    top_left = game.coord_to_pos[(0, 0)]
    top_center = game.coord_to_pos[(2, 2)]
    top_right = game.coord_to_pos[(4, 0)]
    mid_AB = game.coord_to_pos[(1, 1)]
    mid_BC = game.coord_to_pos[(3, 1)]
    mid_CA = game.coord_to_pos[(2, 0)]
    mid_horizontal_top = game.coord_to_pos[(2, 1)]

    # 绘制上方三角形边框
    pygame.draw.line(screen, BLACK, top_left, top_center, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, top_center, top_right, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, top_right, top_left, LINE_WIDTH)

    # 绘制上方三角形内部连线
    pygame.draw.line(screen, BLACK, top_left, mid_AB, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, top_center, mid_AB, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, top_center, mid_BC, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, top_right, mid_BC, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, top_left, mid_CA, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, top_right, mid_CA, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, top_center, mid_CA, LINE_WIDTH)

    # 绘制上方三角形水平中位线
    pygame.draw.line(screen, BLACK, mid_AB, mid_horizontal_top, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, mid_horizontal_top, mid_BC, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, mid_horizontal_top, mid_CA, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, mid_horizontal_top, top_center, LINE_WIDTH)

    # 绘制下方三角形连线
    # 获取下方三角形的所有点
    bottom_left = game.coord_to_pos[(0, 8)]
    bottom_center = game.coord_to_pos[(2, 6)]
    bottom_right = game.coord_to_pos[(4, 8)]
    mid_DE = game.coord_to_pos[(1, 7)]
    mid_EF = game.coord_to_pos[(3, 7)]
    mid_FD = game.coord_to_pos[(2, 8)]
    mid_horizontal_bottom = game.coord_to_pos[(2, 7)]

    # 绘制下方三角形边框
    pygame.draw.line(screen, BLACK, bottom_left, bottom_center, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, bottom_center, bottom_right, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, bottom_right, bottom_left, LINE_WIDTH)

    # 绘制下方三角形内部连线
    pygame.draw.line(screen, BLACK, bottom_left, mid_DE, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, bottom_center, mid_DE, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, bottom_center, mid_EF, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, bottom_right, mid_EF, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, bottom_left, mid_FD, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, bottom_right, mid_FD, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, bottom_center, mid_FD, LINE_WIDTH)

    # 绘制下方三角形水平中位线
    pygame.draw.line(screen, BLACK, mid_DE, mid_horizontal_bottom, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, mid_horizontal_bottom, mid_EF, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, mid_horizontal_bottom, mid_FD, LINE_WIDTH)
    pygame.draw.line(screen, BLACK, mid_horizontal_bottom, bottom_center, LINE_WIDTH)

    # 绘制所有有效点的圆点
    for (i, j), (x, y) in game.coord_to_pos.items():
        # 根据位置类型选择不同颜色
        if j in [0, 1]:  # 上方三角形
            color = BLUE
        elif j in [7, 8]:  # 下方三角形
            color = BLUE
        else:  # 中间正方形
            color = RED

        pygame.draw.circle(screen, color, (x, y), DOT_RADIUS)


def draw_pieces(game):
    """绘制棋子"""
    for i in range(5):
        for j in range(9):
            if game.board[i][j] != PieceType.EMPTY:
                # 找到对应点的屏幕坐标
                if (i, j) in game.coord_to_pos:
                    x, y = game.coord_to_pos[(i, j)]
                    if game.board[i][j] == PieceType.BLACK_KING:
                        pygame.draw.circle(screen, BLACK, (x, y), PIECE_RADIUS)
                        # 绘制国王标记
                        pygame.draw.circle(screen, YELLOW, (x, y), PIECE_RADIUS // 2)
                    elif game.board[i][j] == PieceType.WHITE_MINISTER:
                        pygame.draw.circle(screen, WHITE, (x, y), PIECE_RADIUS)
                        pygame.draw.circle(screen, BLACK, (x, y), PIECE_RADIUS, 1)  # 边框

    # 绘制选中效果
    if game.selected_point:
        i, j = game.selected_point
        if (i, j) in game.coord_to_pos:
            x, y = game.coord_to_pos[(i, j)]
            pygame.draw.circle(screen, GREEN, (x, y), PIECE_RADIUS + 5, 2)

    # 绘制有效移动提示
    for (i, j) in game.valid_moves:
        if (i, j) in game.coord_to_pos:
            x, y = game.coord_to_pos[(i, j)]
            pygame.draw.circle(screen, GREEN, (x, y), PIECE_RADIUS // 2)


# def draw_menu(game):
#     """绘制游戏菜单"""
#     screen.fill(LIGHT_BLUE)
#
#     # 绘制标题
#     title = big_font.render("国王与大臣棋", True, DARK_GREEN)
#     screen.blit(title, (WINDOW_WIDTH // 2 - title.get_width() // 2, 80))
#
#     # 绘制模式选择按钮
#     buttons = []
#
#     # PVP按钮
#     pvp_btn = pygame.Rect(WINDOW_WIDTH // 2 - 120, 180, 240, 60)
#     color = LIGHT_GREEN if game.mode == GameMode.PVP else GRAY
#     pygame.draw.rect(screen, color, pvp_btn, border_radius=10)
#     pygame.draw.rect(screen, BLACK, pvp_btn, 2, border_radius=10)
#     pvp_text = font.render("人人对战 (PVP)", True, BLACK)
#     screen.blit(pvp_text, (WINDOW_WIDTH // 2 - pvp_text.get_width() // 2, 200))
#     buttons.append(("pvp", pvp_btn))
#
#     # PVE按钮
#     pve_btn = pygame.Rect(WINDOW_WIDTH // 2 - 120, 260, 240, 60)
#     color = LIGHT_GREEN if game.mode == GameMode.PVE else GRAY
#     pygame.draw.rect(screen, color, pve_btn, border_radius=10)
#     pygame.draw.rect(screen, BLACK, pve_btn, 2, border_radius=10)
#     pve_text = font.render("人机对战 (PVE)", True, BLACK)
#     screen.blit(pve_text, (WINDOW_WIDTH // 2 - pve_text.get_width() // 2, 280))
#     buttons.append(("pve", pve_btn))
#
#     # 开始游戏按钮
#     start_btn = pygame.Rect(WINDOW_WIDTH // 2 - 100, 360, 200, 50)
#     pygame.draw.rect(screen, GREEN, start_btn, border_radius=10)
#     pygame.draw.rect(screen, BLACK, start_btn, 2, border_radius=10)
#     start_text = font.render("开始游戏", True, WHITE)
#     screen.blit(start_text, (WINDOW_WIDTH // 2 - start_text.get_width() // 2, 375))
#     buttons.append(("start", start_btn))
#
#     # 绘制说明
#     instruction = small_font.render("选择游戏模式后点击'开始游戏'", True, BLACK)
#     screen.blit(instruction, (WINDOW_WIDTH // 2 - instruction.get_width() // 2, 440))
#
#     return buttons

def draw_menu(game):
    """绘制主菜单界面"""
    buttons = []

    # 清屏
    screen.fill(WHITE)

    # 绘制标题
    title_font = pygame.font.Font(None, 60)
    title_text = big_font.render("King and Ministers Chess", True, BLACK)
    screen.blit(title_text, (WINDOW_WIDTH // 2 - title_text.get_width() // 2, 50))

    # 绘制模式选择按钮
    pvp_button = pygame.Rect(WINDOW_WIDTH // 2 - 100, 150, 200, 50)
    pve_button = pygame.Rect(WINDOW_WIDTH // 2 - 100, 220, 200, 50)
    start_button = pygame.Rect(WINDOW_WIDTH // 2 - 100, 290, 200, 50)

    # 绘制按钮
    pvp_color = BLUE if game.mode == GameMode.PVP else GRAY
    pve_color = BLUE if game.mode == GameMode.PVE else GRAY

    pygame.draw.rect(screen, pvp_color, pvp_button, border_radius=10)
    pygame.draw.rect(screen, pve_color, pve_button, border_radius=10)
    pygame.draw.rect(screen, GREEN, start_button, border_radius=10)

    # 绘制按钮文字
    font = pygame.font.Font(None, 36)
    pvp_text = font.render("Player vs Player", True, WHITE)
    pve_text = font.render("Player vs AI", True, WHITE)
    start_text = font.render("Start Game", True, WHITE)

    screen.blit(pvp_text,
                (pvp_button.centerx - pvp_text.get_width() // 2, pvp_button.centery - pvp_text.get_height() // 2))
    screen.blit(pve_text,
                (pve_button.centerx - pve_text.get_width() // 2, pve_button.centery - pve_text.get_height() // 2))
    screen.blit(start_text, (
    start_button.centerx - start_text.get_width() // 2, start_button.centery - start_text.get_height() // 2))

    # 添加按钮到列表
    buttons.append(("pvp", pvp_button))
    buttons.append(("pve", pve_button))
    buttons.append(("start", start_button))

    # ========== 新增：AI模式显示和切换按钮 ==========
    if ALPHAZERO_AVAILABLE:
        # 显示当前AI模式
        ai_mode_text = f"AIMode: {game.current_ai_mode}"
        ai_mode_surface = font.render(ai_mode_text, True, BLUE)
        screen.blit(ai_mode_surface, (WINDOW_WIDTH // 2 - 100, 360))

        # AI模式切换按钮
        ai_mode_button = pygame.Rect(WINDOW_WIDTH // 2 - 100, 400, 200, 40)
        pygame.draw.rect(screen, LIGHT_BLUE, ai_mode_button, border_radius=8)
        switch_text = font.render("Switch AI Mode", True, BLACK)
        screen.blit(switch_text, (ai_mode_button.centerx - switch_text.get_width() // 2,
                                  ai_mode_button.centery - switch_text.get_height() // 2))

        buttons.append(("ai_mode", ai_mode_button))

    # AI开关按钮
    toggle_button = pygame.Rect(WINDOW_WIDTH // 2 - 100, 450 if ALPHAZERO_AVAILABLE else 360, 200, 40)
    toggle_color = GREEN if game.ai_enabled else RED
    pygame.draw.rect(screen, toggle_color, toggle_button, border_radius=8)
    toggle_text = font.render("AI: " + ("ON" if game.ai_enabled else "OFF"), True, WHITE)
    screen.blit(toggle_text, (toggle_button.centerx - toggle_text.get_width() // 2,
                              toggle_button.centery - toggle_text.get_height() // 2))

    buttons.append(("toggle_ai", toggle_button))
    # ========== AI模式按钮结束 ==========

    return buttons

def draw_role_selection(game):
    """绘制角色选择界面"""
    screen.fill(LIGHT_BLUE)

    # 绘制标题
    title = big_font.render("Select Your Role", True, DARK_GREEN)
    screen.blit(title, (WINDOW_WIDTH // 2 - title.get_width() // 2, 80))

    # 绘制角色选择按钮
    buttons = []

    # 国王角色按钮
    king_btn = pygame.Rect(WINDOW_WIDTH // 2 - 150, 180, 300, 80)
    color = YELLOW if game.player_role == PlayerRole.KING else GRAY
    pygame.draw.rect(screen, color, king_btn, border_radius=10)
    pygame.draw.rect(screen, BLACK, king_btn, 3, border_radius=10)

    # 绘制国王图标
    king_icon_pos = (king_btn.x + 40, king_btn.y + king_btn.height // 2)
    pygame.draw.circle(screen, BLACK, king_icon_pos, 20)
    pygame.draw.circle(screen, YELLOW, king_icon_pos, 10)

    king_text = font.render("Play as King (Black)", True, BLACK)
    screen.blit(king_text, (king_btn.x + 80, king_btn.y + 25))

    buttons.append(("king", king_btn))

    # 大臣角色按钮
    minister_btn = pygame.Rect(WINDOW_WIDTH // 2 - 150, 300, 300, 80)
    color = WHITE if game.player_role == PlayerRole.MINISTER else GRAY
    pygame.draw.rect(screen, color, minister_btn, border_radius=10)
    pygame.draw.rect(screen, BLACK, minister_btn, 3, border_radius=10)

    # 绘制大臣图标
    minister_icon_pos = (minister_btn.x + 40, minister_btn.y + minister_btn.height // 2)
    pygame.draw.circle(screen, WHITE, minister_icon_pos, 20)
    pygame.draw.circle(screen, BLACK, minister_icon_pos, 20, 2)

    minister_text = font.render("Play as Minister (White)", True, BLACK)
    screen.blit(minister_text, (minister_btn.x + 80, minister_btn.y + 25))

    buttons.append(("minister", minister_btn))

    # 开始游戏按钮（只有在选择了角色时才可用）
    start_btn = pygame.Rect(WINDOW_WIDTH // 2 - 100, 420, 200, 50)
    if game.player_role != PlayerRole.NONE:
        pygame.draw.rect(screen, GREEN, start_btn, border_radius=10)
        start_text = font.render("Start Game", True, WHITE)
    else:
        pygame.draw.rect(screen, GRAY, start_btn, border_radius=10)
        start_text = font.render("Please Select Role", True, WHITE)

    pygame.draw.rect(screen, BLACK, start_btn, 2, border_radius=10)
    screen.blit(start_text, (WINDOW_WIDTH // 2 - start_text.get_width() // 2, 435))
    buttons.append(("start_game", start_btn))

    # 返回按钮
    back_btn = pygame.Rect(WINDOW_WIDTH // 2 - 100, 500, 200, 40)
    pygame.draw.rect(screen, GRAY, back_btn, border_radius=10)
    pygame.draw.rect(screen, BLACK, back_btn, 2, border_radius=10)
    back_text = font.render("Back to Menu", True, BLACK)
    screen.blit(back_text, (WINDOW_WIDTH // 2 - back_text.get_width() // 2, 510))
    buttons.append(("back", back_btn))

    # 绘制说明
    instruction = small_font.render("Select your role, AI will play the other side", True, BLACK)
    screen.blit(instruction, (WINDOW_WIDTH // 2 - instruction.get_width() // 2, 560))

    return buttons


# def draw_ui(game):
#     """绘制用户界面元素"""
#     # 绘制侧边栏
#     sidebar_x = BOARD_WIDTH + 20
#     sidebar_y = MARGIN
#
#     # 绘制游戏模式信息
#     mode_text = font.render(f"模式: {game.get_player_role_text()}", True, BLACK)
#     screen.blit(mode_text, (sidebar_x, sidebar_y))
#
#     # 绘制当前玩家信息
#     if game.current_player == PieceType.BLACK_KING:
#         text = font.render("当前玩家: 黑方国王", True, BLACK)
#     else:
#         text = font.render("当前玩家: 白方大臣", True, BLACK)
#     screen.blit(text, (sidebar_x, sidebar_y + 40))
#
#     # 绘制游戏状态信息
#     text = font.render(f"回合数: {game.turn_count}", True, BLACK)
#     screen.blit(text, (sidebar_x, sidebar_y + 80))
#
#     text = font.render(f"被吃大臣: {game.white_pieces_eaten}/11", True, BLACK)
#     screen.blit(text, (sidebar_x, sidebar_y + 120))
#
#     text = font.render(f"已放置大臣: {game.white_pieces_placed}/24", True, BLACK)
#     screen.blit(text, (sidebar_x, sidebar_y + 160))
#
#     # 绘制AI思考状态
#     if game.mode == GameMode.PVE and game.ai_thinking:
#         thinking_text = font.render("AI思考中...", True, RED)
#         screen.blit(thinking_text, (sidebar_x, sidebar_y + 200))
#
#     # 绘制操作提示
#     if game.state == GameState.PLAYING:
#         if game.current_player == PieceType.BLACK_KING:
#             if game.mode == GameMode.PVE and game.player_role == PlayerRole.MINISTER:
#                 text = font.render("AI回合: 国王移动", True, BLUE)
#             else:
#                 text = font.render("操作: 选择国王移动或跳吃", True, BLACK)
#         else:
#             if game.white_pieces_placed < 24:
#                 if game.mode == GameMode.PVE and game.player_role == PlayerRole.KING:
#                     text = font.render("AI回合: 放置大臣", True, BLUE)
#                 else:
#                     text = font.render("操作: 放置大臣棋子", True, BLACK)
#             else:
#                 if game.mode == GameMode.PVE and game.player_role == PlayerRole.KING:
#                     text = font.render("AI回合: 大臣移动", True, BLUE)
#                 else:
#                     text = font.render("操作: 移动大臣棋子", True, BLACK)
#         screen.blit(text, (sidebar_x, sidebar_y + 200 if not game.ai_thinking else sidebar_y + 240))
#
#     # 绘制按钮
#     buttons = []
#     button_y = sidebar_y + 240 if not game.ai_thinking else sidebar_y + 280
#
#     if game.mode == GameMode.PVE and game.state == GameState.PLAYING:
#         # AI模式显示和切换按钮
#         ai_mode_y = button_y + 200
#
#         # 显示当前AI模式
#         mode_label = font.render("当前AI模式:", True, BLACK)
#         screen.blit(mode_label, (sidebar_x, ai_mode_y - 30))
#
#         # AI模式切换按钮
#         toggle_btn = pygame.Rect(sidebar_x, ai_mode_y, 140, 50)
#
#         # 根据AI模式设置不同的颜色
#         if game.use_deep_learning:
#             btn_color = (100, 200, 100)  # 绿色 - 深度学习
#             btn_text = "深度学习AI"
#             text_color = WHITE
#         else:
#             btn_color = (100, 150, 255)  # 蓝色 - MCTS
#             btn_text = "MCTS AI"
#             text_color = WHITE
#
#         # 绘制按钮
#         pygame.draw.rect(screen, btn_color, toggle_btn, border_radius=8)
#         pygame.draw.rect(screen, BLACK, toggle_btn, 2, border_radius=8)
#
#         # 绘制按钮文字
#         text = font.render(btn_text, True, text_color)
#         text_rect = text.get_rect(center=toggle_btn.center)
#         screen.blit(text, text_rect)
#
#         # 添加提示文字
#         hint_text = small_font.render("(点击切换)", True, GRAY)
#         screen.blit(hint_text, (sidebar_x + 35, ai_mode_y + 55))
#
#         buttons.append(("toggle_ai", toggle_btn))
#
#     if game.state == GameState.PLAYING:
#         # 悔棋按钮
#         undo_btn = pygame.Rect(sidebar_x, button_y, 120, 40)
#         pygame.draw.rect(screen, GRAY, undo_btn, border_radius=5)
#         pygame.draw.rect(screen, BLACK, undo_btn, 1, border_radius=5)
#         text = font.render("悔棋", True, BLACK)
#         screen.blit(text, (sidebar_x + 40, button_y + 10))
#         buttons.append(("undo", undo_btn))
#
#     # 重置按钮
#     reset_btn = pygame.Rect(sidebar_x, button_y + 60, 120, 40)
#     pygame.draw.rect(screen, GRAY, reset_btn, border_radius=5)
#     pygame.draw.rect(screen, BLACK, reset_btn, 1, border_radius=5)
#     text = font.render("重置游戏", True, BLACK)
#     screen.blit(text, (sidebar_x + 20, button_y + 70))
#     buttons.append(("reset", reset_btn))
#
#     # 返回菜单按钮
#     menu_btn = pygame.Rect(sidebar_x, button_y + 120, 120, 40)
#     pygame.draw.rect(screen, GRAY, menu_btn, border_radius=5)
#     pygame.draw.rect(screen, BLACK, menu_btn, 1, border_radius=5)
#     text = font.render("返回菜单", True, BLACK)
#     screen.blit(text, (sidebar_x + 20, button_y + 130))
#     buttons.append(("menu", menu_btn))
#
#     # 游戏结束时显示结果
#     if game.state == GameState.GAME_OVER:
#         result_y = button_y + 180
#         if game.winner == PieceType.BLACK_KING:
#             text = big_font.render("国王胜利!", True, BLACK)
#         elif game.winner == PieceType.WHITE_MINISTER:
#             text = big_font.render("大臣胜利!", True, BLACK)
#         else:
#             text = big_font.render("和局! 国王被流放", True, BLACK)
#         screen.blit(text, (sidebar_x, result_y))
#
#         # 继续按钮
#         continue_btn = pygame.Rect(sidebar_x, result_y + 60, 120, 40)
#         pygame.draw.rect(screen, GREEN, continue_btn, border_radius=5)
#         pygame.draw.rect(screen, BLACK, continue_btn, 1, border_radius=5)
#         text = font.render("再来一局", True, WHITE)
#         screen.blit(text, (sidebar_x + 15, result_y + 70))
#         buttons.append(("continue", continue_btn))
#     if ALPHAZERO_AVAILABLE:
#         ai_mode_text = f"AI模式: {game.current_ai_mode}"
#         ai_mode_surface = font.render(ai_mode_text, True, BLUE)
#         screen.blit(ai_mode_surface, (sidebar_x, 250))
#
#         # 添加切换AI模式的按钮
#         ai_mode_button = pygame.Rect(sidebar_x, 280, 120, 30)
#         pygame.draw.rect(screen, LIGHT_BLUE, ai_mode_button)
#         switch_text = font.render("切换AI", True, BLACK)
#         screen.blit(switch_text, (sidebar_x + 20, 285))
#
#         # 返回按钮信息用于事件处理
#         buttons.append(("ai_mode", ai_mode_button))
#
#     return buttons
def draw_ui(game):
    """绘制游戏UI界面"""
    buttons = []

    sidebar_x = BOARD_WIDTH + 20
    y_offset = 20

    # 绘制侧边栏背景
    pygame.draw.rect(screen, LIGHT_GRAY, (sidebar_x, 0, WINDOW_WIDTH - sidebar_x, WINDOW_HEIGHT))

    # 游戏信息
    info_font = pygame.font.Font(None, 24)

    # 当前玩家
    player_text = "Current: " + ("King" if game.current_player == PieceType.BLACK_KING else "Minister")
    player_surface = info_font.render(player_text, True, BLACK)
    screen.blit(player_surface, (sidebar_x, y_offset))
    y_offset += 30

    # 游戏阶段
    phase_text = "Phase: " + ("Minister Placement" if game.white_pieces_placed < 24 else "Movement Phase")
    phase_surface = info_font.render(phase_text, True, BLACK)
    screen.blit(phase_surface, (sidebar_x, y_offset))
    y_offset += 30

    # 已放置/被吃大臣
    placed_text = f"Placed: {game.white_pieces_placed}/24"
    eaten_text = f"Eaten: {game.white_pieces_eaten}/11"
    placed_surface = info_font.render(placed_text, True, BLACK)
    eaten_surface = info_font.render(eaten_text, True, RED)
    screen.blit(placed_surface, (sidebar_x, y_offset))
    screen.blit(eaten_surface, (sidebar_x, y_offset + 25))
    y_offset += 60

    # ========== 新增：AI模式信息 ==========
    if game.mode == GameMode.PVE:
        # 显示当前AI模式
        ai_mode_text = f"AIMode: {game.current_ai_mode}"
        ai_mode_surface = info_font.render(ai_mode_text, True, BLUE)
        screen.blit(ai_mode_surface, (sidebar_x, y_offset))
        y_offset += 30

        # AI模式切换按钮
        if ALPHAZERO_AVAILABLE:
            ai_mode_button = pygame.Rect(sidebar_x, y_offset, 120, 30)
            pygame.draw.rect(screen, LIGHT_BLUE, ai_mode_button)
            switch_text = info_font.render("Switch AI", True, BLACK)
            screen.blit(switch_text, (sidebar_x + 20, y_offset + 5))
            buttons.append(("ai_mode", ai_mode_button))
            y_offset += 40

        # AI开关按钮
        toggle_button = pygame.Rect(sidebar_x, y_offset, 120, 30)
        toggle_color = GREEN if game.ai_enabled else RED
        pygame.draw.rect(screen, toggle_color, toggle_button)
        toggle_text = info_font.render("AI: " + ("ON" if game.ai_enabled else "OFF"), True, WHITE)
        screen.blit(toggle_text, (sidebar_x + 20, y_offset + 5))
        buttons.append(("toggle_ai", toggle_button))
        y_offset += 50
    # ========== AI模式信息结束 ==========

    # 游戏操作按钮
    button_height = 35
    button_spacing = 45

    # 悔棋按钮
    undo_button = pygame.Rect(sidebar_x, y_offset, 120, button_height)
    pygame.draw.rect(screen, ORANGE, undo_button)
    undo_text = info_font.render("Undo", True, WHITE)
    screen.blit(undo_text, (sidebar_x + 40, y_offset + 10))
    buttons.append(("undo", undo_button))
    y_offset += button_spacing

    # 重置按钮
    reset_button = pygame.Rect(sidebar_x, y_offset, 120, button_height)
    pygame.draw.rect(screen, RED, reset_button)
    reset_text = info_font.render("Restart", True, WHITE)
    screen.blit(reset_text, (sidebar_x + 20, y_offset + 10))
    buttons.append(("reset", reset_button))
    y_offset += button_spacing

    # 返回菜单按钮
    menu_button = pygame.Rect(sidebar_x, y_offset, 120, button_height)
    pygame.draw.rect(screen, GRAY, menu_button)
    menu_text = info_font.render("Back to menu", True, WHITE)
    screen.blit(menu_text, (sidebar_x + 20, y_offset + 10))
    buttons.append(("menu", menu_button))

    # 游戏结束时显示继续按钮
    if game.state == GameState.GAME_OVER:
        continue_button = pygame.Rect(sidebar_x, y_offset + button_spacing, 120, button_height)
        pygame.draw.rect(screen, GREEN, continue_button)
        continue_text = info_font.render("Continue", True, WHITE)
        screen.blit(continue_text, (sidebar_x + 20, y_offset + button_spacing + 10))
        buttons.append(("continue", continue_button))

    return buttons

def main():
    # 初始化 GUI
    init_gui()

    clock = pygame.time.Clock()
    game = Game()

    running = True
    while running:
        # 获取鼠标位置
        mouse_pos = pygame.mouse.get_pos()

        # 事件处理
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:  # 左键点击
                # 菜单状态
                if game.state == GameState.MENU:
                    menu_buttons = draw_menu(game)
                    for name, rect in menu_buttons:
                        if rect.collidepoint(mouse_pos):
                            if name == "pvp":
                                game.mode = GameMode.PVP
                            elif name == "pve":
                                game.mode = GameMode.PVE
                            elif name == "start":
                                if game.mode == GameMode.PVE:
                                    game.state = GameState.ROLE_SELECTION  # 进入角色选择
                                else:
                                    game.state = GameState.PLAYING  # 直接开始游戏

                    # ========== 在菜单中添加AI模式切换 ==========
                    for name, rect in menu_buttons:
                        if rect.collidepoint(mouse_pos):
                            if name == "toggle_ai":
                                game.toggle_ai_mode()
                            # 新增：AI模式选择
                            elif name == "ai_mode" and ALPHAZERO_AVAILABLE:
                                # 切换AI模式
                                current_index = game.ai_modes.index(game.current_ai_mode)
                                next_index = (current_index + 1) % len(game.ai_modes)
                                game.current_ai_mode = game.ai_modes[next_index]

                                print(f"切换到 {game.current_ai_mode} AI模式")

                                # 如果切换到AlphaZero但未初始化，尝试初始化
                                if game.current_ai_mode == "Alpha go Zero" and not game.alpha_zero_ai:
                                    try:
                                        model_path = "models/best_model.pth"
                                        if os.path.exists(model_path):
                                            game.alpha_zero_ai = AlphaZeroAI(model_path)
                                            print("AlphaZero AI已初始化（使用训练好的模型）")
                                        else:
                                            game.alpha_zero_ai = AlphaZeroAI()
                                            print("AlphaZero AI已初始化（使用随机模型）")
                                    except Exception as e:
                                        print(f"AlphaZero AI初始化失败: {e}")
                                        game.alpha_zero_ai = None
                                        # 如果初始化失败，回退到上一个模式
                                        prev_index = (next_index - 1) % len(game.ai_modes)
                                        game.current_ai_mode = game.ai_modes[prev_index]
                                        print(f"AlphaZero初始化失败，已回退到 {game.current_ai_mode} 模式")
                    # ========== AI模式切换结束 ==========

                # 角色选择状态
                elif game.state == GameState.ROLE_SELECTION:
                    role_buttons = draw_role_selection(game)
                    for name, rect in role_buttons:
                        if rect.collidepoint(mouse_pos):
                            if name == "king":
                                game.player_role = PlayerRole.KING
                            elif name == "minister":
                                game.player_role = PlayerRole.MINISTER
                            elif name == "start_game" and game.player_role != PlayerRole.NONE:
                                game.state = GameState.PLAYING
                            elif name == "back":
                                game.state = GameState.MENU
                                game.player_role = PlayerRole.NONE

                # 游戏状态
                elif game.state == GameState.PLAYING:
                    buttons = draw_ui(game)

                    # 检查是否点击了按钮
                    button_clicked = False
                    for name, rect in buttons:
                        if rect.collidepoint(mouse_pos):
                            button_clicked = True
                            if name == "undo":
                                game.undo_move()
                            elif name == "reset":
                                game.reset_game()
                            elif name == "menu":
                                game.reset_game()
                                game.state = GameState.MENU
                                game.player_role = PlayerRole.NONE
                            elif name == "continue":
                                game.reset_game()
                            elif name == "toggle_ai":
                                game.toggle_ai_mode()
                            # ========== 在游戏中添加AI模式切换 ==========
                            elif name == "ai_mode" and ALPHAZERO_AVAILABLE:
                                # 切换AI模式
                                current_index = game.ai_modes.index(game.current_ai_mode)
                                next_index = (current_index + 1) % len(game.ai_modes)
                                game.current_ai_mode = game.ai_modes[next_index]

                                print(f"切换到 {game.current_ai_mode} AI模式")

                                # 如果切换到AlphaZero但未初始化，尝试初始化
                                if game.current_ai_mode == "Alpha go Zero" and not game.alpha_zero_ai:
                                    try:
                                        model_path = "models/best_model.pth"
                                        if os.path.exists(model_path):
                                            game.alpha_zero_ai = AlphaZeroAI(model_path)
                                            print("AlphaZero AI已初始化（使用训练好的模型）")
                                        else:
                                            game.alpha_zero_ai = AlphaZeroAI()
                                            print("AlphaZero AI已初始化（使用随机模型）")
                                    except Exception as e:
                                        print(f"AlphaZero AI初始化失败: {e}")
                                        game.alpha_zero_ai = None
                                        # 如果初始化失败，回退到上一个模式
                                        prev_index = (next_index - 1) % len(game.ai_modes)
                                        game.current_ai_mode = game.ai_modes[prev_index]
                                        print(f"AlphaZero初始化失败，已回退到 {game.current_ai_mode} 模式")
                            # ========== AI模式切换结束 ==========

                    if not button_clicked:
                        # 检查是否是玩家回合
                        is_player_turn = True
                        if game.mode == GameMode.PVE:
                            if game.player_role == PlayerRole.KING:
                                is_player_turn = (game.current_player == PieceType.BLACK_KING)
                            elif game.player_role == PlayerRole.MINISTER:
                                is_player_turn = (game.current_player == PieceType.WHITE_MINISTER)

                        if is_player_turn:
                            i, j = game.get_board_position(mouse_pos[0], mouse_pos[1])
                            if i != -1 and j != -1:
                                # 白方放置阶段
                                if (game.current_player == PieceType.WHITE_MINISTER and
                                        game.white_pieces_placed < 24):
                                    game.place_piece(i, j)

                                else:
                                    # 选中棋子
                                    if game.board[i][j] == game.current_player:
                                        game.selected_point = (i, j)
                                        game.valid_moves = game.get_valid_moves(i, j)

                                    # 移动棋子
                                    elif game.selected_point and (i, j) in game.valid_moves:
                                        from_i, from_j = game.selected_point
                                        game.make_move(from_i, from_j, i, j)
                                        game.selected_point = None
                                        game.valid_moves = []

                                    # 取消选中
                                    else:
                                        game.selected_point = None
                                        game.valid_moves = []

                # 游戏结束状态
                elif game.state == GameState.GAME_OVER:
                    buttons = draw_ui(game)
                    for name, rect in buttons:
                        if rect.collidepoint(mouse_pos) and name == "continue":
                            game.reset_game()
                        if rect.collidepoint(mouse_pos) and name == "menu":
                            game.reset_game()
                            game.state = GameState.MENU
                            game.player_role = PlayerRole.NONE

        # 绘制游戏元素
        if game.state == GameState.MENU:
            draw_menu(game)
        elif game.state == GameState.ROLE_SELECTION:
            draw_role_selection(game)
        else:
            draw_board(game)
            draw_triangles(game)
            draw_pieces(game)
            draw_ui(game)

        # 在AI回合自动执行AI移动
        if (game.state == GameState.PLAYING and game.mode == GameMode.PVE and
                not game.ai_thinking and game.is_ai_turn()):
            # ========== 修改AI移动调用以支持不同AI模式 ==========
            game.ai_move()
            # if game.current_ai_mode == "AlphaZero" and game.alpha_zero_ai:
            #     # 使用AlphaZero AI
            #     try:
            #         action = game.alpha_zero_ai.get_move(game)
            #         if action:
            #             # 执行AlphaZero的动作
            #             if action[0] == 'place':
            #                 _, i, j = action
            #                 game.place_piece(i, j)
            #             else:  # 'move'
            #                 _, from_i, from_j, to_i, to_j = action
            #                 game.make_move(from_i, from_j, to_i, to_j)
            #             print(f"AlphaZero AI执行动作: {action}")
            #         else:
            #             print("AlphaZero AI未找到有效动作，使用默认AI")
            #             game.ai_move()  # 回退到默认AI
            #     except Exception as e:
            #         print(f"AlphaZero AI错误: {e}")
            #         game.ai_move()  # 回退到默认AI
            # else:
            #     # 使用默认AI（MCTS或深度学习）
            #     game.ai_move()
            # ========== AI移动调用结束 ==========

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()