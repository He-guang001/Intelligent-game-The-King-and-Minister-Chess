import numpy as np
import math
import torch


class MCTSNode:
    """MCTS节点"""

    def __init__(self, game, parent=None, action=None, prior=0):
        self.game = game
        self.parent = parent
        self.action = action
        self.prior = prior

        self.children = {}
        self.visit_count = 0
        self.value_sum = 0

        # 缓存合法动作
        self._legal_actions = None

    @property
    def legal_actions(self):
        """获取合法动作（延迟计算）"""
        if self._legal_actions is None:
            try:
                self._legal_actions = self.game.get_valid_moves()
                # 确保动作格式正确
                valid_actions = []
                for action in self._legal_actions:
                    if self._validate_action(action):
                        valid_actions.append(action)
                    else:
                        print(f"警告：过滤掉无效动作: {action}")
                self._legal_actions = valid_actions
            except Exception as e:
                print(f"获取合法动作时出错: {e}")
                self._legal_actions = []
        return self._legal_actions

    def _validate_action(self, action):
        """验证动作是否有效"""
        try:
            if action[0] == 'place':
                _, i, j = action
                # 检查边界
                if i < 0 or i >= 5 or j < 0 or j >= 9:
                    return False
                return True
            else:  # 'move'
                _, from_i, from_j, to_i, to_j = action
                # 检查边界
                if (from_i < 0 or from_i >= 5 or from_j < 0 or from_j >= 9 or
                        to_i < 0 or to_i >= 5 or to_j < 0 or to_j >= 9):
                    return False
                return True
        except:
            return False

    @property
    def is_terminal(self):
        """是否为终止节点"""
        try:
            # 修改：如果游戏对象有 is_game_over 方法，使用它
            if hasattr(self.game, 'is_game_over'):
                game_over, _ = self.game.is_game_over()
                return game_over
            # 否则检查游戏状态
            elif hasattr(self.game, 'state'):
                from Main import GameState  # 需要导入
                return self.game.state == GameState.GAME_OVER
            else:
                return False
        except:
            return False

    @property
    def value(self):
        """节点价值"""
        if self.visit_count == 0:
            return 0
        return self.value_sum / self.visit_count

    def expand(self, action_probs):
        """扩展节点"""
        for action, prob in action_probs.items():
            if action in self.legal_actions and action not in self.children:
                try:
                    # 创建子游戏状态
                    child_game = self.game.copy()

                    # 执行动作
                    success = child_game.make_move(action)
                    if not success:
                        print(f"动作执行失败: {action}")
                        continue

                    # 创建子节点
                    self.children[action] = MCTSNode(
                        child_game,
                        parent=self,
                        action=action,
                        prior=prob
                    )
                except Exception as e:
                    print(f"扩展节点时出错，动作: {action}, 错误: {e}")
                    continue

    def select_child(self, c_puct):
        """选择子节点"""
        best_score = -float('inf')
        best_child = None
        best_action = None

        for action, child in self.children.items():
            # UCB分数
            ucb_score = child.get_ucb_score(c_puct)

            if ucb_score > best_score:
                best_score = ucb_score
                best_child = child
                best_action = action

        return best_action, best_child

    def get_ucb_score(self, c_puct):
        """计算UCB分数"""
        if self.visit_count == 0:
            return float('inf')

        # Q值（平均价值）
        q_value = self.value

        # U值（探索奖励）
        parent_visits = self.parent.visit_count if self.parent else 1
        u_value = c_puct * self.prior * math.sqrt(parent_visits) / (1 + self.visit_count)

        return q_value + u_value

    def backpropagate(self, value):
        """反向传播价值"""
        self.visit_count += 1
        self.value_sum += value

        if self.parent:
            # 从父节点视角，价值取反
            self.parent.backpropagate(-value)


class AlphaZeroMCTS:
    """AlphaZero蒙特卡洛树搜索"""

    def __init__(self, neural_net, encoder, config):
        self.neural_net = neural_net
        self.encoder = encoder
        self.config = config

        # 设置模型为评估模式
        self.neural_net.eval()

        # 统一设备管理：使用配置中的设备或自动检测
        if hasattr(config, 'DEVICE'):
            self.device = config.DEVICE
        else:
            # 如果没有指定设备，使用模型所在的设备
            self.device = next(self.neural_net.parameters()).device

        # 确保神经网络在正确的设备上
        self.neural_net.to(self.device)

        print(f"MCTS使用设备: {self.device}")

    def _encode_state(self, game):
        """编码游戏状态并确保在正确的设备上"""
        try:
            state_tensor = self.encoder.encode_state(game)
            if not isinstance(state_tensor, torch.Tensor):
                state_tensor = torch.tensor(state_tensor, dtype=torch.float32)

            # 添加batch维度（如果需要）
            if len(state_tensor.shape) == 3:
                state_tensor = state_tensor.unsqueeze(0)

            # 移动到正确的设备
            return state_tensor.to(self.device)
        except Exception as e:
            print(f"编码状态时出错: {e}")
            # 返回一个默认的状态张量
            return torch.zeros((1, 3, 5, 9), device=self.device, dtype=torch.float32)

    def _get_action_index(self, action, game):
        """获取动作的索引 - 简化版本"""
        try:
            if action[0] == 'place':
                _, i, j = action
                # 确保索引在有效范围内
                i = max(0, min(4, i))
                j = max(0, min(8, j))
                return i * 9 + j
            else:  # 'move'
                _, from_i, from_j, to_i, to_j = action
                # 使用目标位置作为动作索引
                to_i = max(0, min(4, to_i))
                to_j = max(0, min(8, to_j))
                return to_i * 9 + to_j
        except:
            return 0  # 默认索引

    def search(self, game, num_simulations=None, temperature=None):
        """执行MCTS搜索

        Args:
            game: 游戏状态
            num_simulations: 模拟次数
            temperature: 温度参数，控制探索程度
        """
        try:
            if num_simulations is None:
                num_simulations = getattr(self.config, 'NUM_SIMULATIONS', 50)

            if temperature is None:
                temperature = getattr(self.config, 'TEMPERATURE', 1.0)

            root = MCTSNode(game)

            for sim in range(num_simulations):
                node = root
                search_path = [node]

                # 1. 选择阶段
                while node.children and not node.is_terminal:
                    c_puct = getattr(self.config, 'C_PUCT', 1.0)
                    action, node = node.select_child(c_puct)
                    if node is None:
                        break
                    search_path.append(node)

                if node is None:
                    continue

                # 2. 评估和扩展阶段
                if not node.is_terminal:
                    # 编码游戏状态
                    state_tensor = self._encode_state(node.game)

                    # 神经网络预测
                    with torch.no_grad():
                        policy_logits, value = self.neural_net(state_tensor)
                        value = value.item()  # 转换为标量

                    # 获取合法动作概率
                    legal_actions = node.legal_actions
                    action_probs = {}

                    for action in legal_actions:
                        try:
                            # 获取动作索引
                            action_idx = self._get_action_index(action, node.game)

                            # 确保索引在有效范围内
                            if action_idx >= policy_logits.shape[1]:
                                # 如果索引超出范围，跳过这个动作
                                continue

                            # 从策略中获取概率
                            prob = torch.softmax(policy_logits, dim=1)[0, action_idx].item()
                            action_probs[action] = prob
                        except Exception as e:
                            continue

                    # 如果没有有效动作，跳过这次模拟
                    if not action_probs:
                        continue

                    # 归一化概率
                    total_prob = sum(action_probs.values())
                    if total_prob > 0:
                        action_probs = {a: p / total_prob for a, p in action_probs.items()}
                    else:
                        # 如果所有概率都为0，均匀分布
                        if legal_actions:
                            action_probs = {a: 1.0 / len(legal_actions) for a in legal_actions}
                        else:
                            action_probs = {}

                    # 扩展节点
                    node.expand(action_probs)
                else:
                    # 游戏结束
                    try:
                        # 修改：检查游戏是否结束
                        if hasattr(node.game, 'is_game_over'):
                            game_over, winner = node.game.is_game_over()
                            if game_over:
                                # 修改：根据游戏对象类型处理winner
                                if hasattr(node.game, 'current_player'):
                                    current_player_value = node.game.current_player
                                    # 如果current_player是整数
                                    if isinstance(current_player_value, int):
                                        if winner == current_player_value:
                                            value = 1
                                        elif winner is None:
                                            value = 0
                                        else:
                                            value = -1
                                    else:
                                        # 否则假设它有value属性
                                        if winner == current_player_value.value:
                                            value = 1
                                        elif winner is None:
                                            value = 0
                                        else:
                                            value = -1
                                else:
                                    # 默认处理
                                    if winner == 1:  # 假设1是国王
                                        value = 1
                                    elif winner == 2:  # 假设2是大臣
                                        value = -1
                                    else:
                                        value = 0
                            else:
                                value = 0
                        else:
                            value = 0
                    except Exception as e:
                        print(f"获取游戏结果时出错: {e}")
                        value = 0

                # 3. 反向传播阶段
                for node in reversed(search_path):
                    node.backpropagate(value)
                    value = -value  # 切换视角

            # 获取动作访问计数
            action_visits = {}
            for action, child in root.children.items():
                action_visits[action] = child.visit_count

            # 计算动作概率（基于访问次数）
            total_visits = sum(action_visits.values())

            if total_visits > 0:
                # 根据温度参数调整概率分布
                if temperature > 0:
                    # 应用温度
                    visits_array = np.array(list(action_visits.values()))
                    probs = visits_array ** (1 / temperature)
                    probs = probs / probs.sum()
                    action_probs = {a: probs[i] for i, a in enumerate(action_visits.keys())}
                else:
                    # 温度=0时选择访问次数最多的动作
                    max_visit = max(action_visits.values())
                    best_actions = [a for a, v in action_visits.items() if v == max_visit]
                    action_probs = {a: 1.0 / len(best_actions) if a in best_actions else 0
                                    for a in action_visits.keys()}
            else:
                # 如果没有访问，使用合法动作均匀分布
                legal_actions = root.legal_actions
                if legal_actions:
                    action_probs = {a: 1 / len(legal_actions) for a in legal_actions}
                else:
                    action_probs = {}

            return action_probs, root

        except Exception as e:
            print(f"MCTS搜索时出错: {e}")
            import traceback
            traceback.print_exc()
            # 返回空的动作概率
            return {}, None