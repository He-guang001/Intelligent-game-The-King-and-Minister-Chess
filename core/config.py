# config.py
import torch


class AlphaZeroConfig:
    """AlphaZero配置 - 国王与大臣棋专用"""

    def __init__(self):
        # 神经网络架构参数（小写，用于网络层）
        self.num_channels = 128
        self.num_res_blocks = 5
        self.num_filters = 128

        # 游戏参数（小写）
        self.board_width = 5
        self.board_height = 9
        self.num_actions = 45  # 5x9=45个可能位置

        # MCTS参数（小写）
        self.c_puct = 1.0
        self.temperature = 1.0
        self.num_simulations = 200
        self.dirichlet_alpha = 0.3
        self.dirichlet_epsilon = 0.25

        # 以下是大写属性（用于兼容代码中不同地方的引用）
        # 游戏设置
        self.BOARD_WIDTH = self.board_width
        self.BOARD_HEIGHT = self.board_height
        self.ACTION_SIZE = self.board_width * self.board_height * 3

        # 神经网络设置
        self.NUM_RES_BLOCKS = self.num_res_blocks
        self.NUM_FILTERS = self.num_filters
        self.VALUE_HEAD_SIZE = 1
        self.POLICY_HEAD_SIZE = self.ACTION_SIZE
        self.NUM_INPUT_PLANES = 8  # 特征平面数

        # 训练设置
        self.LEARNING_RATE = 0.001
        self.MOMENTUM = 0.9
        self.WEIGHT_DECAY = 1e-4
        self.BATCH_SIZE = 32
        self.EPOCHS = 50

        # MCTS设置
        self.NUM_SIMULATIONS = self.num_simulations
        self.C_PUCT = self.c_puct
        self.TEMPERATURE = self.temperature
        self.TEMPERATURE_THRESHOLD = 15
        self.DIRICHLET_ALPHA = self.dirichlet_alpha
        self.DIRICHLET_EPSILON = self.dirichlet_epsilon

        # 自我对弈
        self.NUM_SELF_PLAY_GAMES = 1000
        self.NUM_PARALLEL_SELF_PLAY = 4
        self.MAX_MOVES_PER_GAME = 200

        # 训练循环
        self.NUM_ITERATIONS = 3
        self.NUM_EPOCHS_PER_ITERATION = 5

        # 设备
        self.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

        # 路径
        self.MODEL_DIR = 'models'
        self.DATA_DIR = 'datasets'
        self.LOG_DIR = 'logs'