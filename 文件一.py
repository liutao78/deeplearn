import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import numpy as np
import os
import signal
import sys

MODEL_TYPE = 'LSTM'

CHECKPOINT_PATH = f'urban_{MODEL_TYPE.lower()}_checkpoint.pth'
FINAL_WEIGHTS_PATH = f'urban_{MODEL_TYPE.lower()}_weights.pth'

def receive_signal(signum, frame):
    print(f"\n[警告] 收到资源回收信号 (Signal: {signum})! 正在紧急保存当前进度...")
    global model, optimizer, epoch, loss
    save_checkpoint(epoch, model, optimizer, loss, path=CHECKPOINT_PATH)
    print(f"[退出] {MODEL_TYPE} 模型的进度已安全保存，程序优雅退出。")
    sys.exit(0)


signal.signal(signal.SIGTERM, receive_signal)
signal.signal(signal.SIGINT, receive_signal)


def save_checkpoint(epoch, model, optimizer, loss, path):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, path)
    print(f"> 检查点已保存至: {path}")


class UrbanTrafficPredictor(nn.Module):
    def __init__(self, cell_type='LSTM', input_size=1, hidden_size=32, num_layers=1, output_size=1):
        super(UrbanTrafficPredictor, self).__init__()
        self.cell_type = cell_type.upper()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # 教学重点：对比三种核心时序组件的API和内部结构
        if self.cell_type == 'RNN':
            # 标准RNN：存在严重的梯度消失问题，适合短序列
            self.rnn_core = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        elif self.cell_type == 'GRU':
            # GRU：引入更新门和重置门，参数更少，计算更快
            self.rnn_core = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        elif self.cell_type == 'LSTM':
            # LSTM：引入遗忘门、输入门、输出门和细胞状态(C)，长期记忆能力最强
            self.rnn_core = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        else:
            raise ValueError("未知的网络类型！请选择'RNN','GRU'或'LSTM'")

        # 统一的线性输出层：将隐藏层映射到预测值
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # 教学重点：理解不同网络的隐状态（Hidden States）结构差异
        device = x.device
        batch_size = x.size(0)

        # 初始化基础隐状态 h0 (所有模型都有)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)

        if self.cell_type == 'LSTM':
            # LSTM 特有：需要额外初始化细胞状态 c0
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
            out, (hn, cn) = self.rnn_core(x, (h0, c0))
        else:
            # RNN 和 GRU 只需要 h0
            out, hn = self.rnn_core(x, h0)

        return self.fc(out)

def generate_urban_multimodal_data(device):
    """
    生成模拟的城市交通流量 + 空气质量复合时序数据
    数据特征：
    - 日周期趋势（早晚高峰）
    - 周周期波动
    - 突发交通事件/污染事件
    - 多源噪声
    """
    t = np.linspace(0, 100, 800)  # 增加数据点

    # 1. 基础交通流量（日周期：早晚双峰）
    daily_traffic = 0.8 * np.sin(t * 0.3) + 0.3 * np.sin(t * 0.6 + 1.0)

    # 2. 周周期趋势
    weekly_cycle = 0.3 * np.sin(t * 0.04)

    # 3. 空气质量指数（与交通相关，但有滞后）
    air_quality = 0.5 * np.sin(t * 0.2 + 0.5) + 0.2 * np.cos(t * 0.08)

    # 4. 突发事件（交通拥堵/污染峰值）
    incident_1 = 0.6 * np.exp(-((t - 20) ** 2) / 5)  # 事件1
    incident_2 = 0.5 * np.exp(-((t - 55) ** 2) / 8)  # 事件2
    incident_3 = 0.4 * np.exp(-((t - 80) ** 2) / 6)  # 事件3

    # 5. 多源噪声（模拟传感器误差）
    noise = np.random.normal(0, 0.06, t.shape)

    # 融合为综合城市状态指标
    data = (daily_traffic * 0.6 + weekly_cycle * 0.2 +
            air_quality * 0.3 + incident_1 + incident_2 + incident_3 + noise)

    # 归一化到[-1.5, 1.5]区间，便于可视化
    data = data / np.max(np.abs(data)) * 1.5

    x = torch.tensor(data[:-1], dtype=torch.float32).view(1, -1, 1).to(device)
    y = torch.tensor(data[1:], dtype=torch.float32).view(1, -1, 1).to(device)
    return x, y


# =============================================================
# 4. 主训练逻辑
# =============================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"========= 教学实验: 当前正在训练 【{MODEL_TYPE}】 模型 ==========")
    print(f"应用场景: 城市交通流量与空气质量多模态时序预测")
    print(f"运行设备: {device}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 实例化指定的模型
    model = UrbanTrafficPredictor(cell_type=MODEL_TYPE).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    start_epoch = 0
    total_epochs = 200
    loss = torch.tensor(0.0)

    # 断点续训自动绑定当前模型类型
    if os.path.exists(CHECKPOINT_PATH):
        print(f"发现【{MODEL_TYPE}】的历史训练记录，正在恢复...")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        loss = checkpoint['loss']
        print(f"成功恢复！从第 {start_epoch} 个 Epoch 继续。")

    x, y = generate_urban_multimodal_data(device)

    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"【{MODEL_TYPE}】总参数量: {total_params:,}")

    try:
        for epoch in range(start_epoch, total_epochs):
            model.train()
            outputs = model(x)
            loss = criterion(outputs, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 10 == 0:
                print(f'[{MODEL_TYPE}] Epoch [{epoch + 1}/{total_epochs}], Loss: {loss.item():.6f}')

            # 每50个epoch保存一次检查点
            if (epoch + 1) % 50 == 0:
                save_checkpoint(epoch, model, optimizer, loss, path=CHECKPOINT_PATH)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(f"\n[成功] {MODEL_TYPE} 模型训练完成！")

        # 导出特定模型的轻量化参数
        torch.save(model.state_dict(), FINAL_WEIGHTS_PATH)
        print(f"部署权重已保存至: {FINAL_WEIGHTS_PATH}, 请下载至本地。")

        # 训练完成后删除检查点文件（可选）
        if os.path.exists(CHECKPOINT_PATH):
            os.remove(CHECKPOINT_PATH)
            print(f"临时检查点已清理。")

    except Exception as e:
        print(f"训练发生意外: {e}")
        save_checkpoint(epoch, model, optimizer, loss, path=CHECKPOINT_PATH)