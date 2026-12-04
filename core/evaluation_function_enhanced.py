def evaluate_position_enhanced(game_instance):
    """增强版评估函数（用于MCTS模拟和数据标注）
    
    改进点:
    1. 游戏阶段权重调整
    2. 胜利紧迫性判断
    3. 强化国王限制权重 (0.025 → 0.3)
    4. 防线完整性评估
    5. 更精细的安全性计算
    
    Args:
        game_instance: Game实例
        
    Returns:
        float: 0.0-1.0之间，0.0=国王优势，1.0=大臣优势
    """
    from Main import GameState, PieceType
    
    game = game_instance
    
    if game.state == GameState.GAME_OVER:
        if game.winner == PieceType.BLACK_KING:
            return 0.0  # 国王胜利
        elif game.winner == PieceType.WHITE_MINISTER:
            return 1.0  # 大臣胜利
        else:
            return 0.5  # 和局

    score = 0.5  # 基础分数
    
    # 基础数据
    white_pieces_remaining = 24 - game.white_pieces_eaten
    material_advantage = game.white_pieces_eaten / 11.0
    
    # 游戏阶段判断
    if game.white_pieces_placed < 24:
        game_phase = "placement"
    elif game.white_pieces_eaten < 5:
        game_phase = "opening"
    elif game.white_pieces_eaten < 9:
        game_phase = "middle"
    else:
        game_phase = "endgame"

    # ===== 国王评估 =====
    if game.current_player == PieceType.BLACK_KING:
        # 1. 材料优势（根据阶段调整权重）
        if game_phase == "endgame":
            score += material_advantage * 0.5  # 残局吃子更重要
        else:
            score += material_advantage * 0.35
        
        # 2. 胜利紧迫性（接近获胜时大幅加分）
        if game.white_pieces_eaten >= 9:
            urgency = (game.white_pieces_eaten - 8) * 0.15
            score += urgency
        
        # 3. 吃子威胁
        capture_count = 0
        for i in range(5):
            for j in range(9):
                if game.board[i][j] == PieceType.BLACK_KING:
                    moves = game.get_valid_moves(i, j)
                    for to_i, to_j in moves:
                        if abs(to_i - i) == 2 or abs(to_j - j) == 2:
                            capture_count += 1
        score += min(capture_count * 0.08, 0.2)
        
        # 4. 移动自由度
        king_mobility = 0
        for i in range(5):
            for j in range(9):
                if game.board[i][j] == PieceType.BLACK_KING:
                    king_mobility += len(game.get_valid_moves(i, j))
        score += min(king_mobility * 0.015, 0.12)
        
        # 5. 中心控制（早中期重要）
        if game_phase in ["opening", "middle"]:
            center_positions = [(2, 4), (1, 4), (3, 4), (2, 3), (2, 5)]
            center_control = 0
            for i, j in center_positions:
                if game.is_valid_position(i, j) and game.board[i][j] == PieceType.BLACK_KING:
                    center_control += 1
            score += (center_control / len(center_positions)) * 0.1

    # ===== 大臣评估 =====
    else:
        # 1. 被吃子惩罚（根据阶段调整）
        if game_phase == "endgame":
            score -= material_advantage * 0.4  # 残局损失更严重
        else:
            score -= material_advantage * 0.25
        
        # 2. 限制国王移动（核心策略，大幅提高权重）
        king_mobility = 0
        for i in range(5):
            for j in range(9):
                if game.board[i][j] == PieceType.BLACK_KING:
                    king_mobility += len(game.get_valid_moves(i, j))
        restriction = (30 - min(king_mobility, 30)) / 30.0
        score += restriction * 0.3  # 从0.025提高到0.3 ⭐关键改进
        
        # 3. 大臣安全性
        if white_pieces_remaining > 0:
            safe_count = 0
            for i in range(5):
                for j in range(9):
                    if game.board[i][j] == PieceType.WHITE_MINISTER:
                        # 角落和边缘更安全
                        if game.is_corner_position(i, j):
                            safe_count += 2
                        elif i == 0 or i == 4 or j == 0 or j == 8:
                            safe_count += 1
                        # 有邻居更安全
                        if game.count_adjacent_ministers(i, j) >= 1:
                            safe_count += 1
            
            minister_safety = safe_count / (white_pieces_remaining * 3)
            score += minister_safety * 0.15
        
        # 4. 防线完整性
        left_line = 0
        right_line = 0
        for i in range(5):
            if game.is_valid_position(i, 0) and game.board[i][0] == PieceType.WHITE_MINISTER:
                left_line += 1
            if game.is_valid_position(i, 8) and game.board[i][8] == PieceType.WHITE_MINISTER:
                right_line += 1
        defense_line = (left_line + right_line) / 10.0
        score += defense_line * 0.12
        
        # 5. 包围圈评估
        if white_pieces_remaining > 0:
            king_positions = [(i, j) for i in range(5) for j in range(9) 
                            if game.board[i][j] == PieceType.BLACK_KING]
            
            if king_positions:
                total_score = 0
                for i in range(5):
                    for j in range(9):
                        if game.board[i][j] == PieceType.WHITE_MINISTER:
                            min_dist = min(abs(i - ki) + abs(j - kj) for ki, kj in king_positions)
                            # 最佳距离2-4
                            if 2 <= min_dist <= 4:
                                total_score += 1.0
                            elif min_dist == 1:
                                total_score += 0.5  # 太近有风险
                            elif min_dist <= 6:
                                total_score += 0.3
                
                avg_score = total_score / white_pieces_remaining
                encirclement = min(avg_score * 0.08, 0.15)
                score += encirclement

    # 限制在0-1之间
    return max(0.0, min(1.0, score))


# 使用说明:
# 在ruanjian2_final.py中，可以将evaluate_position_mcts方法修改为:
# def evaluate_position_mcts(self):
#     from evaluation_function_enhanced import evaluate_position_enhanced
#     return evaluate_position_enhanced(self)
