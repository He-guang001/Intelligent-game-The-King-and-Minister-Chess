import numpy as np
from enum import Enum
import copy


class PieceType(Enum):
    EMPTY = 0
    BLACK_KING = 1
    WHITE_MINISTER = 2


class KingMinistersGame:
    """国王与大臣棋游戏逻辑"""

    def __init__(self):
        self.diagonal_connections = None
        self.forbidden_pairs = [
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
        self.board_width = 5
        self.board_height = 9
        self.board = np.zeros((self.board_width, self.board_height), dtype=int)
        self.current_player = PieceType.BLACK_KING  # 黑方先手（国王）
        self.white_pieces_placed = 8  # 初始已放置8个白棋
        self.white_pieces_eaten = 0
        self.game_phase = "placement"  # placement, movement
        self.invalid_points = self.get_invalid_points()
        self.winner = None
        self.turn_count = 0

        # 初始化棋盘（匹配Main.py的初始布局）
        self.reset()
        self.diagonal_connections = self._define_diagonal_connections()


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
    def get_invalid_points(self):
        """获取无效位置 - 匹配Main.py"""
        return [
            (1, 0), (3, 0), (0, 1), (4, 1),
            (0, 7), (4, 7), (1, 8), (3, 8)
        ]

    def is_valid_position(self, i, j):
        """检查位置是否有效 - 简化版本，匹配Main.py的有效位置"""
        # 有效区域包括：0,1,2,3,4,5,6,7,8列
        # 但需要排除无效点
        if (i, j) in self.invalid_points:
            return False

        # 基本边界检查
        if i < 0 or i >= self.board_width or j < 0 or j >= self.board_height:
            return False

        # 简化：所有非无效点的位置都是有效的
        # 实际游戏中还有更复杂的规则，这里简化
        return True

    def reset(self):
        """重置游戏 - 匹配Main.py的初始布局"""
        self.board = np.zeros((self.board_width, self.board_height), dtype=int)

        # 放置两个国王在(2,2)和(2,6) - 匹配Main.py
        self.board[2][2] = PieceType.BLACK_KING.value
        self.board[2][6] = PieceType.BLACK_KING.value

        # 初始化大臣位置（8个，在棋盘中间围成空心正方形）- 匹配Main.py
        minister_positions = [
            (1, 3), (2, 3), (3, 3),  # 上排
            (1, 5), (3, 5),  # 中排两侧
            (1, 4), (3, 4),  # 中排补充
            (2, 5)  # 右中
        ]

        for i, j in minister_positions:
            self.board[i][j] = PieceType.WHITE_MINISTER.value

        self.current_player = PieceType.BLACK_KING
        self.white_pieces_placed = 8  # 初始已放置8个
        self.white_pieces_eaten = 0
        self.game_phase = "placement"
        self.winner = None
        self.turn_count = 0

    def copy(self):
        """深拷贝游戏状态"""
        new_game = KingMinistersGame()
        new_game.board = self.board.copy()
        new_game.current_player = self.current_player
        new_game.white_pieces_placed = self.white_pieces_placed
        new_game.white_pieces_eaten = self.white_pieces_eaten
        new_game.game_phase = self.game_phase
        new_game.winner = self.winner
        new_game.turn_count = self.turn_count
        return new_game

    def get_all_legal_actions(self):
        """获取所有合法动作 - 简化版本"""
        actions = []

        # 如果是添子阶段
        if self.white_pieces_placed < 24 and self.current_player == PieceType.WHITE_MINISTER:
            # 所有空位都是合法动作，但排除无效点
            for i in range(self.board_width):
                for j in range(self.board_height):
                    if self.is_valid_position(i, j) and self.board[i][j] == PieceType.EMPTY.value:
                        if (i, j) not in self.invalid_points:
                            actions.append(('place', i, j))
        # 如果是移子阶段
        else:
            # 简化：遍历所有棋子
            for i in range(self.board_width):
                for j in range(self.board_height):
                    if not self.is_valid_position(i, j):
                        continue

                    piece = self.board[i][j]
                    # 检查棋子类型是否匹配当前玩家
                    if (self.current_player == PieceType.BLACK_KING and piece == PieceType.BLACK_KING.value) or \
                            (
                                    self.current_player == PieceType.WHITE_MINISTER and piece == PieceType.WHITE_MINISTER.value):
                        # 获取所有合法移动（简化版本）
                        moves = self.get_simplified_moves(i, j)
                        for move in moves:
                            to_i, to_j = move
                            # 确保目标点不是无效点
                            if (to_i, to_j) not in self.invalid_points:
                                actions.append(('move', i, j, to_i, to_j))

        return actions

    def get_simplified_moves(self, i, j):
        """获取简化版本的移动 - 只处理基本移动"""
        moves = []
        piece = self.board[i][j]

        if piece == PieceType.EMPTY.value:
            return moves

        # 获取有效移动
        for ni in range(self.board_width):
            for nj in range(self.board_height):
                if self.is_valid_position(ni, nj) and self.board[ni][nj] == PieceType.EMPTY.value:
                    if self.is_valid_move(i, j, ni, nj):
                        moves.append((ni, nj))

        return moves

    def is_valid_move(self, from_i, from_j, to_i, to_j):
        """检查移动是否有效 - 匹配Main.py规则"""
        # 检查禁止连接
        for forbidden_pair in self.forbidden_pairs:
            if ((from_i, from_j), (to_i, to_j)) == forbidden_pair:
                return False

        # 目标位置必须为空
        if self.board[to_i][to_j] != PieceType.EMPTY.value:
            return False

        # 检查是否由线连接
        if not self.is_connected_by_line(from_i, from_j, to_i, to_j):
            return False

        # 根据棋子类型检查移动距离
        di = abs(to_i - from_i)
        dj = abs(to_j - from_j)

        if self.board[from_i][from_j] == PieceType.BLACK_KING.value:
            # 国王：一步移动或跳吃
            if (di == 1 and dj == 0) or (di == 0 and dj == 1) or (di == 1 and dj == 1):
                return True
            # 跳吃（距离为2）
            if (di == 2 and dj == 0) or (di == 0 and dj == 2) or (di == 2 and dj == 2):
                mid_i = (from_i + to_i) // 2
                mid_j = (from_j + to_j) // 2
                return self.board[mid_i][mid_j] == PieceType.WHITE_MINISTER.value
        else:  # 大臣
            # 大臣：一步移动
            return (di == 1 and dj == 0) or (di == 0 and dj == 1) or (di == 1 and dj == 1)

        return False

    def get_valid_moves(self):
        """获取所有合法动作（兼容mcts_alpha_zero.py）"""
        return self.get_all_legal_actions()

    def make_move(self, action):
        """执行动作"""
        try:
            move_type = action[0]

            if move_type == 'place':
                _, i, j = action
                # 检查边界
                if i < 0 or i >= self.board_width or j < 0 or j >= self.board_height:
                    print(f"无效的放置位置: ({i}, {j})")
                    return False

                if self.board[i][j] == PieceType.EMPTY.value:
                    self.board[i][j] = PieceType.WHITE_MINISTER.value
                    self.white_pieces_placed += 1

                    # 检查是否进入移动阶段
                    if self.white_pieces_placed >= 24:  # 修改为24
                        self.game_phase = "movement"

                    # 切换玩家
                    self.current_player = PieceType.BLACK_KING
                    self.turn_count += 1
                    return True

            else:  # 'move'
                _, from_i, from_j, to_i, to_j = action

                # 检查边界
                if (from_i < 0 or from_i >= self.board_width or
                        from_j < 0 or from_j >= self.board_height or
                        to_i < 0 or to_i >= self.board_width or
                        to_j < 0 or to_j >= self.board_height):
                    print(f"无效的移动边界: ({from_i}, {from_j}) -> ({to_i}, {to_j})")
                    return False

                piece = self.board[from_i][from_j]

                if piece == PieceType.EMPTY.value:
                    print(f"没有棋子可以移动: ({from_i}, {from_j})")
                    return False

                # 移动棋子
                self.board[to_i][to_j] = piece
                self.board[from_i][from_j] = PieceType.EMPTY.value

                # 检查是否是国王跳吃
                if piece == PieceType.BLACK_KING.value:
                    di = to_i - from_i
                    dj = to_j - from_j

                    # 如果移动了2步，则是跳吃
                    if abs(di) == 2 or abs(dj) == 2:
                        # 移除中间的大臣
                        mid_i = from_i + di // 2
                        mid_j = from_j + dj // 2

                        if self.board[mid_i][mid_j] == PieceType.WHITE_MINISTER.value:
                            self.board[mid_i][mid_j] = PieceType.EMPTY.value
                            self.white_pieces_eaten += 1

                # 切换玩家
                self.current_player = (
                    PieceType.BLACK_KING if self.current_player == PieceType.WHITE_MINISTER
                    else PieceType.WHITE_MINISTER
                )
                self.turn_count += 1
                return True

        except Exception as e:
            print(f"执行动作时出错: {action}, 错误: {e}")
            return False

        return False

    def is_game_over(self):
        """检查游戏是否结束"""
        # 大臣被吃掉11个
        if self.white_pieces_eaten >= 11:
            self.winner = PieceType.BLACK_KING
            return True, self.winner

        # 检查国王是否有合法移动
        king_has_moves = False
        for i in range(self.board_width):
            for j in range(self.board_height):
                if self.board[i][j] == PieceType.BLACK_KING.value:
                    # 检查是否有合法移动
                    moves = self.get_simplified_moves(i, j)
                    if moves:
                        king_has_moves = True
                        break
            if king_has_moves:
                break

        if not king_has_moves:
            self.winner = PieceType.WHITE_MINISTER
            return True, self.winner

        return False, None

    def get_result(self, player):
        """获取游戏结果（从指定玩家视角）"""
        game_over, winner = self.is_game_over()

        if not game_over:
            return 0  # 未结束

        if winner == player:
            return 1  # 胜利
        elif winner is None:
            return 0  # 平局
        else:
            return -1  # 失败

    def __str__(self):
        """字符串表示，用于调试"""
        result = ""
        for j in range(self.board_height):
            row = ""
            for i in range(self.board_width):
                if self.board[i][j] == PieceType.EMPTY.value:
                    row += ". "
                elif self.board[i][j] == PieceType.BLACK_KING.value:
                    row += "K "
                elif self.board[i][j] == PieceType.WHITE_MINISTER.value:
                    row += "M "
            result += row + "\n"
        return result