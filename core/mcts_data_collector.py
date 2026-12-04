"""
使用MCTS自我对弈收集训练数据
真正的MCTS数据收集实现 (支持多进程并行)
"""
import pickle
from collections import deque
import random
import os
import multiprocessing
from functools import partial


class PieceType:
    EMPTY = 0
    BLACK_KING = 1
    WHITE_MINISTER = 2


def _simulate_single_game_worker(game_idx, mcts_iterations, max_moves=200, model_path=None):
    """
    单局对弈的独立工进程函数 (支持神经网络加速)
    """
    try:
        from Main import Game, GameState, MCTSNode
        from core.board_encoder import BoardEncoder
        
        # 尝试加载模型以加速 MCTS 评估 (AlphaZero 风格)
        model = None
        encoder = BoardEncoder()
        if model_path and os.path.exists(model_path):
            try:
                from core.deep_learning_ai import DeepLearningAI
                temp_ai = DeepLearningAI(model_path)
                model = temp_ai.model
                # encoder 已在外部创建，共享相同逻辑
            except:
                pass

        game = Game()
        game.reset_game()
        game.state = GameState.PLAYING
        game_history = []
        move_count = 0
        
        # MCTS自我对弈
        while game.state != GameState.GAME_OVER and move_count < max_moves:
            state = encoder.encode_state(game)
            current_player = 1 if game.current_player.value == PieceType.BLACK_KING else -1
            
            legal_actions = game.get_all_legal_actions()
            if not legal_actions: break
            
            # 使用模型加速 MCTS 搜索
            root = MCTSNode(game, model=model, encoder=encoder)
            for _ in range(mcts_iterations):
                node = root
                while not node.is_terminal() and node.is_fully_expanded():
                    node = node.best_child(exploration_weight=1.41)
                if not node.is_terminal() and not node.is_fully_expanded():
                    node = node.expand()
                result = node.rollout()
                node.backpropagate(result)
            
            if root.children:
                best_child = max(root.children, key=lambda c: c.visits)
                action = best_child.parent_action
            else:
                action = random.choice(legal_actions)
            
            if not action: break
            
            action_vec = encoder.encode_action(action)
            game_history.append({
                'state': state.squeeze(0),
                'action': action_vec,
                'player': current_player
            })
            
            if action[0] == 'place':
                game.place_piece(action[1], action[2])
            else:
                game.make_move(action[1], action[2], action[3], action[4])
            move_count += 1

        # 结算逻辑
        if game.state == GameState.GAME_OVER:
            final_result = 1 if game.winner and game.winner.value == PieceType.BLACK_KING else -1 if game.winner else 0
        else:
            eval_score = game.evaluate_position_mcts()
            final_result = 1 if eval_score < 0.4 else -1 if eval_score > 0.6 else 0
            
        samples = [{'state': d['state'], 'action': d['action'], 'value': final_result * d['player']} for d in game_history]
        print(f"  [进程 {os.getpid()}] 完成对弈 {game_idx+1}, 样本: {len(samples)} {'(模型加速中)' if model else ''}")
        return samples
    except Exception as e:
        print(f"  [进程 {os.getpid()}] 错误: {e}")
        return []


class MCTSDataCollector:
    """使用MCTS自我对弈收集训练数据"""
    
    def __init__(self, buffer_size=10000):
        self.buffer = deque(maxlen=buffer_size)
    
    def collect_parallel(self, num_games=10, mcts_iterations=200, num_processes=None, model_path=None):
        """
        使用多进程并行收集数据
        """
        if num_processes is None:
            num_processes = max(1, multiprocessing.cpu_count() - 1)
            
        # 默认尝试加载最新训练好的模型进行加速
        if model_path is None:
            default_model = 'models/trained_model_parallel.pth'
            if os.path.exists(default_model):
                model_path = default_model
            elif os.path.exists('models/king_minister_model.pth'):
                model_path = 'models/king_minister_model.pth'

        print(f"启动多进程收集: {num_games} 局对弈, 并行: {num_processes}, 模型辅助: {model_path if model_path else '无'}")
        
        with multiprocessing.Pool(processes=num_processes) as pool:
            worker_func = partial(_simulate_single_game_worker, mcts_iterations=mcts_iterations, model_path=model_path)
            results = pool.map(worker_func, range(num_games))
            
        for game_samples in results:
            self.buffer.extend(game_samples)
            
        print(f"并行收集完成! 总样本数: {len(self.buffer)}")

    def collect_from_mcts(self, game, num_games=10, mcts_iterations=200, model_path=None):
        """保持单进程收集逻辑 (向后兼容且支持模型加速)"""
        original_state = game.state
        
        # 默认尝试加载模型位置
        if model_path is None:
            for p in ['models/trained_model_parallel.pth', 'models/king_minister_model.pth']:
                if os.path.exists(p):
                    model_path = p
                    break

        for game_idx in range(num_games):
            print(f"收集第 {game_idx + 1}/{num_games} 场MCTS对弈 (单进程)...")
            # 调用复用工人逻辑进行单局对弈
            samples = _simulate_single_game_worker(game_idx, mcts_iterations, model_path=model_path)
            if samples:
                self.buffer.extend(samples)
            
        game.state = original_state

    def save_data(self, filename='datasets/mcts_chess_data.pkl'):
        """保存收集的数据"""
        dir_name = os.path.dirname(filename)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
            
        data_list = list(self.buffer)
        with open(filename, 'wb') as f:
            pickle.dump(data_list, f)
        print(f"MCTS数据已保存到 {filename}")
    
    def load_data(self, filename='datasets/mcts_chess_data.pkl'):
        """加载数据"""
        try:
            if os.path.exists(filename):
                with open(filename, 'rb') as f:
                    loaded_data = pickle.load(f)
                    self.buffer = deque(loaded_data, maxlen=self.buffer.maxlen)
                print(f"从 {filename} 加载了 {len(self.buffer)} 个MCTS样本")
        except Exception as e:
            print(f"加载数据失败: {e}")


def collect_mcts_data(num_games=50, mcts_iterations=200, save_file='datasets/mcts_chess_data.pkl', parallel=True):
    """便捷函数: 收集MCTS数据"""
    print("=" * 60)
    print("使用MCTS自我对弈收集训练数据")
    print("=" * 60)
    
    collector = MCTSDataCollector(buffer_size=50000)
    collector.load_data(save_file)
    
    if parallel:
        collector.collect_parallel(num_games, mcts_iterations)
    else:
        from Main import Game
        game = Game()
        collector.collect_from_mcts(game, num_games, mcts_iterations)
    
    collector.save_data(save_file)
    return collector


if __name__ == "__main__":
    # 多进程必须在 if __name__ == "__main__" 下运行
    multiprocessing.freeze_support()
    collect_mcts_data(num_games=10, mcts_iterations=100)
