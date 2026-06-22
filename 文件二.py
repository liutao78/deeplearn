import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import numpy as np
import asyncio
import json
import time
import random

MODEL_TYPE = 'LSTM'  # 学生可在此修改为 'RNN' 或 'GRU' 以加载不同模型
WEIGHTS_PATH = f'urban_{MODEL_TYPE.lower()}_weights.pth'
HOST = "127.0.0.1"
PORT = 8765

class UrbanTrafficPredictor(nn.Module):
    def __init__(self, cell_type='LSTM', input_size=1, hidden_size=32, num_layers=1, output_size=1):
        super(UrbanTrafficPredictor, self).__init__()
        self.cell_type = cell_type.upper()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        if self.cell_type == 'RNN':
            self.rnn_core = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        elif self.cell_type == 'GRU':
            self.rnn_core = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        elif self.cell_type == 'LSTM':
            self.rnn_core = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        else:
            raise ValueError("未知的网络类型！请选择'RNN','GRU'或'LSTM'")

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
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
async def stream_data(websocket):
    print(f"\n[终端接入] 客户端已连接。开始下发 {MODEL_TYPE} 城市环境遥测数据...")

    # 初始化模型
    model = UrbanTrafficPredictor(cell_type=MODEL_TYPE)
    model.eval()  # 设置为评估模式

    try:
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=torch.device('cpu')))
        print(f"[系统] 成功加载本地权重文件: {WEIGHTS_PATH}")
    except FileNotFoundError:
        print(f"[警告] 未找到 {WEIGHTS_PATH}，将使用未经训练的初始权重进行仿真演示。")

    # ===== 生成城市多模态数据流 =====
    t = np.linspace(0, 200, 5000)  # 更长时间序列

    # 1. 交通流量（日周期+周趋势）
    traffic_flow = 0.7 * np.sin(t * 0.25) + 0.4 * np.sin(t * 0.05 + 0.8)

    # 2. 空气质量（与交通相关，但更平滑）
    air_quality = 0.4 * np.sin(t * 0.15 + 0.3) + 0.2 * np.sin(t * 0.03)

    # 3. 突发交通事件（模拟事故或拥堵）
    events = (0.8 * np.exp(-((t - 30) ** 2) / 6) +
              0.6 * np.exp(-((t - 70) ** 2) / 10) +
              0.7 * np.exp(-((t - 120) ** 2) / 8) +
              0.5 * np.exp(-((t - 160) ** 2) / 7))

    # 4. 噪声（模拟传感器误差和通信干扰）
    noise = np.random.normal(0, 0.05, t.shape)

    # 融合为综合城市状态指标
    test_signal = (traffic_flow * 0.5 + air_quality * 0.3 +
                   events * 0.6 + noise * 0.5)

    # 归一化
    test_signal = test_signal / np.max(np.abs(test_signal)) * 1.5

    try:
        with torch.no_grad():
            for i in range(len(test_signal) - 1):
                start_time = time.time()

                # ===== 修复：正确构造输入维度 =====
                # 输入形状应为 (batch_size=1, seq_len=1, input_size=1)
                input_point = torch.tensor([[[test_signal[i]]]], dtype=torch.float32)

                pred_point = model(input_point).item()
                actual_point = test_signal[i + 1]

                # 模拟系统处理延迟（包含真实的计算耗时 + 模拟的网络抖动）
                calc_time = (time.time() - start_time) * 1000
                simulated_latency = calc_time + random.uniform(5.0, 15.0)

                # 打包工业标准 JSON 数据帧
                payload = {
                    "timestamp": time.time() * 1000,
                    "model_type": MODEL_TYPE,
                    "ch1_actual": float(actual_point),  # 真实城市状态
                    "ch2_predict": float(pred_point),  # 预测城市状态
                    "error_abs": abs(float(actual_point) - float(pred_point)),
                    "latency_ms": round(simulated_latency, 2)
                }
                await websocket.send(json.dumps(payload))

                # 控制采样率（工业标准通常为 20ms - 50ms 一帧）
                await asyncio.sleep(0.03)

    except Exception as e:
        print(f"[断开] 客户端连接中断或发生异常: {e}")


# =============================================================
# 3. 主程序入口
# =============================================================
async def main():
    import websockets
    async with websockets.serve(stream_data, HOST, PORT):
        print("===========")
        print(f" [SYS] 城市环境智能监测边缘终端已启动")
        print(f" [SYS] 当前挂载计算核心: {MODEL_TYPE} 神经网络")
        print(f" [SYS] 监测指标: 交通流量 + 空气质量 多模态融合")
        print(f" [SYS] 监听端口: ws://{HOST}:{PORT}")
        print("===========")
        print("等待前端监控面板接入...")
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())