import torch
import numpy as np
import pandas as pd
import joblib
from SpT.model import MyModel
from SpT.save import Save
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import os

# ================= 配置区域 =================
MODEL_NAME = "train_the_model" # 对应 train_the_model.py 的文件名
WEIGHT_PATH = f"model_status/{MODEL_NAME}/weight/093.pth" # 选一个最好的权重 (看日志 early stopping 前的一个)
SCALER_PATH = f"model_status/{MODEL_NAME}/scaler.pkl"
CONFIG_PATH = f"model_status/{MODEL_NAME}/config.pkl"

# 实测数据路径 (请修改!)
REAL_DATA_PATH_CH1 = "/home/ftong/work/proffastpylot/example/analysis/futong_SNF017/251122/cal/251122091425SNF017.0"
REAL_DATA_PATH_CH2 = "/home/ftong/work/proffastpylot/example/analysis/futong_SNF017/251122/cal/251122091425SNF017.1"

# 对应的物理参数 (必须手动提供，或者从 logfile.dat 读取)
# 这里先手动填一个大概值测试
REAL_SZA = 64.7  # 太阳天顶角
REAL_PRES = 102965.0 # 气压 (Pa)
REAL_TEMP = 288.1 # 温度 (K)
REAL_APRIORI = 427.0 # 先验浓度 (PPM)
# ===========================================

# Job 配置 (必须与训练一致)
JOB_CONFIG = {
    1: (8353.4, 8463.1, 396), 2: (7765.0, 8005.0, 865), 3: (6173.0, 6390.0, 782),
    4: (5897.0, 6145.0, 894), 5: (4820.0, 4884.0, 231), 6: (4208.7, 4318.8, 398)
}

def read_proffast_bin(filepath):
    # ... (复用之前的读取函数) ...
    # 为了简洁，这里假设你已经有 read_proffast_bin 函数了
    # 如果没有，请把之前 process_dual_channels.py 里的代码拷过来
    pass 

# (此处省略 read_proffast_bin 函数，请务必补全或 import)

def process_real_spectrum(x1, y1, x2, y2):
    processed_segments = []
    for job_id in sorted(JOB_CONFIG.keys()):
        wn_start, wn_end, target_points = JOB_CONFIG[job_id]
        
        # 智能选择源
        if x1[0] <= wn_start and x1[-1] >= wn_end:
            sx, sy = x1, y1
        elif x2[0] <= wn_start and x2[-1] >= wn_end:
            sx, sy = x2, y2
        else:
            raise ValueError(f"Job {job_id} 范围缺失")
            
        # 裁切 & 重采样
        mask = (sx >= wn_start) & (sx <= wn_end)
        tx = np.linspace(wn_start, wn_end, target_points)
        f = interp1d(sx[mask], sy[mask], kind='linear', fill_value="extrapolate")
        ry = f(tx)
        
        # 归一化
        processed_segments.append(ry / np.max(ry))
        
    return np.concatenate(processed_segments)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}...")

    # 1. 加载配置和 Scaler
    save = Save(MODEL_NAME)
    # 注意：save.load_scaler 可能返回列表，我们需要解包
    # 顺序: label, feature, spectrum
    scalers = joblib.load(SCALER_PATH) 
    label_scaler, feature_scaler, spectrum_scalers = scalers
    
    config = joblib.load(CONFIG_PATH)
    
    # 2. 初始化模型
    model = MyModel(**config)
    model.load_state_dict(torch.load(WEIGHT_PATH, map_location=device))
    model.to(device)
    model.eval()

    # 3. 准备输入数据
    print("Processing real spectrum...")
    # 这里需要你自己补全 read_proffast_bin 的调用
    # x1, y1 = read_proffast_bin(REAL_DATA_PATH_CH1)
    # x2, y2 = read_proffast_bin(REAL_DATA_PATH_CH2)
    # spectrum_vec = process_real_spectrum(x1, y1, x2, y2)
    
    # 【模拟数据测试】如果你暂时不想读实测文件，可以用随机数测试流程
    spectrum_vec = np.random.rand(3566).astype(np.float32) 
    
    # 4. 标准化输入
    # Features: [Apriori, SZA, P, T]
    feat_vec = np.array([[REAL_APRIORI, REAL_SZA, REAL_PRES, REAL_TEMP]], dtype=np.float32)
    feat_norm = feature_scaler.transform(feat_vec)
    
    # Spectrum: 逐点标准化
    # 注意: spectrum_scalers 是个字典，我们需要按顺序拼凑
    # 这步比较麻烦，因为 scaler 是按 'radiances_combined' 存的
    # 最简单的方法：直接用 combined 的 scaler
    spec_scaler = spectrum_scalers['radiances_combined']
    spec_norm = spec_scaler.transform(spectrum_vec.reshape(1, -1))
    
    # 5. 转 Tensor
    feat_tensor = torch.tensor(feat_norm, dtype=torch.float32).to(device)
    spec_tensor = torch.tensor(spec_norm, dtype=torch.float32).unsqueeze(-1).to(device) # [1, 3566, 1]
    
    # 6. 推理
    with torch.no_grad():
        output = model(feat_tensor, spec_tensor)
        
    # 7. 反标准化
    # output 是标准化的，需要反转
    # pred_ppm = output * label_std + label_mean
    pred_norm = output.cpu().numpy().flatten()[0]
    pred_ppm = label_scaler.inverse_transform([[pred_norm]])[0][0]
    
    print("="*40)
    print(f"Predicted XCO2: {pred_ppm:.2f} ppm")
    print("="*40)

if __name__ == "__main__":
    main()