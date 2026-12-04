# 国王与大臣棋 (King & Minister Chess)

​	这是一个基于 Pygame 实现的传统益智棋类游戏，集成了 **蒙特卡洛树搜索 (MCTS)** 与 **深度卷积神经网络 (CNN)**。本项目采用了类似 AlphaZero 的架构原型，支持多进程并行数据采集与模型辅助决策。

## 🚀 技术亮点

*   **AlphaZero 风格 MCTS**：将传统随机模拟 (Rollout) 替换为神经网络价值评价 (Value Prediction)，大幅缩短搜索时间并提升决策精度。
*   **多进程并行采样**：支持 CPU 多核心并行对弈数据收集，采集效率提升 5-7 倍。
*   **CNN 局面评估**：基于 PyTorch 构建的深度神经网络，能自动提取棋盘特征并预判胜率。
*   **双模式 AI 切换**：游戏中可随时在经典 MCTS 算法与深度学习增强 AI 之间一键切换。
*   **物理路径加固**：采用绝对路径管理，支持在任何目录下启动脚本而不会导致文件路径偏移。

---

## 📁 项目结构

```text
file
├── Main.py                 # 游戏主程序 (基于 Pygame 的交互界面)
├── core/                   # 核心算法模块
│   ├── neural_network.py   # 神经网络定义 (PyTorch)
│   ├── chess_trainer.py    # 模型训练框架
│   ├── mcts_data_collector.py # MCTS 数据采集 (多进程版)
│   ├── board_encoder.py    # 棋盘状态与动作编码器
│   └── deep_learning_ai.py # 深度学习 AI 逻辑集成
├── tools/                  # 工具脚本
│   ├── train_with_real_data.py # 正式训练入口 (并行加速版)
│   ├── pvp_data_collector.py   # 人类专家对弈录入工具
│   └── self_learning_manager.py # 自我进化管理
├── datasets/               # 训练数据集目录
│   ├── human_expert_data.pkl # 人类专家对弈数据 (由 pvp_data_collector 录入)
│   ├── mcts_self_play_data.pkl # 核心棋谱库 (由 train_with_real_data 并行采样积累)
│   └── self_play_v1.pkl    # AI 强化学习数据 (由 self_learning 迭代产生)
├── models/                 # 已训练模型存放目录
│   ├── king_minister_neural_net.pth # 核心深度学习模型 (项目默认加载路径)
│   └── self_learning_model.pth # 处于自我进化循环中的迭代模型
├── outputs/                # 训练曲线与统计图表
└── reports/                # 自动生成的训练报告
```

---

## 🛠️ 环境搭建

1.  **推荐环境**：Python 3.8+ 
2.  **安装依赖**：
    ```bash
    pip install torch numpy matplotlib pygame
    ```

---

## 🎮 快速运行

### 1. 开始游戏
直接运行根目录下的 `Main.py` 即可进入游戏：
```bash
python Main.py
```
*   **玩法**：在“人机对战”中，点击屏幕右侧的**绿色按钮**可在“MCTS”与“深度学习”AI 模式间自由切换。

### 2. 开始 AI 训练
如果你想体验 AI 从零进化的过程，运行：
```bash
python tools/train_with_real_data.py
```
该工具会自动执行：**多进程并行数据采样** -> **CNN 模型训练** -> **结果可视化与自动评估报告生成**。

---

## 📈 AI 进化流程指南

本项目支持从“小白”进化为“棋神”的完整链路：

1.  **专家指导** (可选)：运行 `python tools/pvp_data_collector.py` 录入人类高手的对弈数据。
2.  **大规模采样**：运行 `python tools/train_with_real_data.py`。它会利用你所有的 CPU 核心并行对弈，并将数据存入 `datasets/`。
3.  **模型训练**：采样结束后，脚本会自动启动 GPU/CPU 训练，并在 `outputs/` 下生成损失曲线。
4.  **实战检验**：将训练好的模型放入 `models/`，在游戏界面开启“深度学习模式”与 AI 进行巅峰对决。

---

## 📋 游戏规则简述

*   **操作角色**：国王（黑棋，2枚）vs 大臣（白棋，初始8枚，最多24枚）。
*   **国王目标**：吃掉 11 个大臣。
*   **大臣目标**：困死国王（使其无路可走且无法跳吃）。
*   **特殊动作**：国王可以通过跳过大臣来“吃子”；大臣棋子通过“围堵”限制国王移动。

---
