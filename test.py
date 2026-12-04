# 创建 test_collector.py
from core.config import AlphaZeroConfig
from core.alpha_zero_net import KingMinistersNet
from core.encoder_alpha_zero import AlphaZeroEncoder
from self_play.alpha_zero_collector import SelfPlayCollector

config = AlphaZeroConfig()
encoder = AlphaZeroEncoder(config)
model = KingMinistersNet(config)
collector = SelfPlayCollector(config)

print("收集器创建成功")
print("开始收集测试数据（少量游戏）...")

# 收集少量数据用于测试
data = collector.collect_self_play_data(model, encoder, num_games=2)
print(f"收集到 {len(data)} 个样本")
print("数据收集测试通过")