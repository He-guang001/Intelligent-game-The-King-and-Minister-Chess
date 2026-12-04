import pygame
import pickle
import os
import sys
import math

# 添加项目根目录到路径，以便导入 Main 和 core
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# 导入游戏核心组件
from Main import Game, PieceType, GameState, GameMode, PlayerRole
from Main import (
    WINDOW_WIDTH, WINDOW_HEIGHT, WHITE, BLACK, BLUE, RED, GREEN, GRAY, 
    draw_board, draw_triangles, draw_pieces, draw_ui,
    BOARD_WIDTH, MARGIN
)
import Main
from core.board_encoder import BoardEncoder

class PVPExpertCollector:
    """人类专家对弈数据收集器"""
    
    def __init__(self, filename=None):
        if filename is None:
            # 始终相对于项目根目录
            self.filename = os.path.join(ROOT_DIR, 'datasets', 'human_expert_data.pkl')
        else:
            self.filename = filename
            
        self.encoder = BoardEncoder()
        self.current_game_history = []
        self.total_samples = 0
        
        # 确保目录存在
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)
        
        if os.path.exists(self.filename):
            try:
                with open(self.filename, 'rb') as f:
                    data = pickle.load(f)
                    self.total_samples = len(data)
            except:
                pass

    def record_step(self, game, action):
        """记录每一步的状态和动作"""
        # 在执行动作前编码状态
        state_tensor = self.encoder.encode_state(game)
        # 获取当前玩家视角 (1: 国王, -1: 大臣)
        # 注意：此处记录的是动作发起者的视角
        player_view = 1 if game.current_player == PieceType.BLACK_KING else -1
        
        # 编码动作
        try:
            action_vec = self.encoder.encode_action(action)
            self.current_game_history.append({
                'state': state_tensor.squeeze(0),
                'action': action_vec,
                'player': player_view
            })
        except Exception as e:
            print(f"编码动作失败: {e}")

    def finalize_game(self, winner):
        """游戏结束，根据胜负为所有步骤分配价值并保存"""
        if not self.current_game_history:
            return

        print(f"对弈结束! 胜者: {winner}")
        
        # 决定价
        result = 0
        if winner == PieceType.BLACK_KING:
            result = 1
        elif winner == PieceType.WHITE_MINISTER:
            result = -1
            
        # 为每一步分配标签
        final_samples = []
        for step in self.current_game_history:
            # 价值 = 结果 * step['player']
            step['value'] = result * step['player']
            final_samples.append(step)

        # 保存到文件
        all_data = []
        if os.path.exists(self.filename):
            try:
                with open(self.filename, 'rb') as f:
                    all_data = pickle.load(f)
            except:
                all_data = []
        
        all_data.extend(final_samples)
        with open(self.filename, 'wb') as f:
            pickle.dump(all_data, f)
        
        self.total_samples = len(all_data)
        print(f"已保存本局 {len(final_samples)} 个专家样本。累计总样本: {self.total_samples}")
        
        # 清空当前历史
        self.current_game_history = []

def main():
    """专门用于收集人类专家数据的 PvP 对弈程序"""
    pygame.init()
    
    # 初始化 GUI 环境
    from Main import init_gui
    init_gui()
    
    collector = PVPExpertCollector()
    game = Game()
    # 强制设置为 PvP 模式
    game.mode = GameMode.PVP
    game.reset_game()
    game.state = GameState.PLAYING
    
    clock = pygame.time.Clock()
    running = True
    
    print("="*50)
    print("国王与大臣棋 - 专家数据收集模式 (PvP)")
    print("请进行高质量对弈，结束后数据将自动保存至 human_expert_data.pkl")
    print("="*50)

    while running:
        buttons = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                x, y = event.pos
                
                # 优先处理 UI 按钮点击
                # 我们需要先拿到当前界面的按钮布局
                current_buttons = draw_ui(game) 
                button_clicked = False
                for btn_type, rect in current_buttons:
                    if rect.collidepoint(x, y):
                        button_clicked = True
                        if btn_type == "reset":
                            game.reset_game()
                            game.state = GameState.PLAYING
                            if hasattr(game, 'recorded'): del game.recorded
                            collector.current_game_history = []
                            print("游戏重置")
                        elif btn_type == "undo":
                            if game.undo_move():
                                # 移除最后一条历史记录
                                if collector.current_game_history:
                                    collector.current_game_history.pop()
                                print("已悔棋")
                        elif btn_type == "menu":
                            running = False
                        elif btn_type == "continue":
                            game.reset_game()
                            game.state = GameState.PLAYING
                            if hasattr(game, 'recorded'): del game.recorded
                            collector.current_game_history = []
                
                if button_clicked:
                    continue

                # 棋盘交互逻辑
                if game.state == GameState.PLAYING:
                    pos = game.get_board_position(x, y)
                    if pos != (-1, -1):
                        i, j = pos
                        
                        # 1. 添子阶段
                        if game.white_pieces_placed < 24 and game.current_player == PieceType.WHITE_MINISTER:
                            if game.board[i][j] == PieceType.EMPTY and (i, j) not in game.invalid_points:
                                action = ('place', i, j)
                                collector.record_step(game, action)
                                game.place_piece(i, j)
                        
                        # 2. 移子阶段
                        else:
                            if game.selected_point:
                                if (i, j) in game.valid_moves:
                                    si, sj = game.selected_point
                                    action = ('move', si, sj, i, j)
                                    collector.record_step(game, action)
                                    game.make_move(si, sj, i, j)
                                    game.selected_point = None
                                    game.valid_moves = []
                                else:
                                    if game.board[i][j] == game.current_player:
                                        game.selected_point = (i, j)
                                        game.valid_moves = game.get_valid_moves(i, j)
                                    else:
                                        game.selected_point = None
                                        game.valid_moves = []
                            else:
                                if game.board[i][j] == game.current_player:
                                    game.selected_point = (i, j)
                                    game.valid_moves = game.get_valid_moves(i, j)
                    
                    # 检查胜负
                    if game.state == GameState.GAME_OVER and not hasattr(game, 'recorded'):
                        collector.finalize_game(game.winner)
                        game.recorded = True
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    game.reset_game()
                    game.state = GameState.PLAYING
                    if hasattr(game, 'recorded'): del game.recorded
                    collector.current_game_history = []

        # 绘制流程
        Main.screen.fill(WHITE)
        draw_board(game)
        draw_triangles(game) # 新增：绘制上下三角形区域
        draw_pieces(game)
        buttons = draw_ui(game) # 绘制侧边栏并返回按钮
        
        # 在侧边栏下方绘制收集信息
        sidebar_x = BOARD_WIDTH + 20
        # 找到一个合适的起始 Y 坐标 (通常在按钮下方)
        info_y = WINDOW_HEIGHT - 120
        
        # 绘制收集统计
        title_surface = Main.font.render("[数据收集模式]", True, RED)
        Main.screen.blit(title_surface, (sidebar_x, info_y))
        
        stat_text = f"总样本: {collector.total_samples}"
        curr_text = f"当前历史: {len(collector.current_game_history)}"
        
        stat_surface = Main.small_font.render(stat_text, True, BLACK)
        curr_surface = Main.small_font.render(curr_text, True, BLACK)
        
        Main.screen.blit(stat_surface, (sidebar_x, info_y + 30))
        Main.screen.blit(curr_surface, (sidebar_x, info_y + 55))
        
        hint_text = "提示: 胜负将决定价值标注"
        hint_surface = Main.small_font.render(hint_text, True, BLUE)
        Main.screen.blit(hint_surface, (sidebar_x, info_y + 80))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    main()
