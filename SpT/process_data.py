from typing import Dict, List
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Subset
from sklearn.preprocessing import StandardScaler
import glob
import os
import gc
import random

DTYPE = torch.float32

# =========================================================
# 1. 读取数据 (适配 PPM 标签)
# =========================================================
def read_data():
    DATA_DIR = "/home/ftong/work/SpT/data_parquet" # 请确认路径

    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.parquet")))

    if not files:
        raise FileNotFoundError(f"在 {DATA_DIR} 下没找到 parquet 文件！")
    
    print(f"找到 {len(files)} 个数据分片，准备读取...")

    dfs = []
    for i, fpath in enumerate(files):
        try:
            df_chunk = pd.read_parquet(fpath)

            # 【核心修改】适配新的 Parquet 结构
            # 现在的 Parquet 里应该有 ('labels', 'xco2') 和 ('features', 'xco2_apriori')
            
            if ("labels", "xco2") in df_chunk.columns and ("features", "xco2_apriori") in df_chunk.columns:
                # 计算 Diff: 真值 - 先验
                # 这正是模型要学习的目标：相对于先验的偏差量
                df_chunk[("labels", "xco2_diff")] = df_chunk[("labels", "xco2")] - df_chunk[("features", "xco2_apriori")]
            else:
                # 如果找不到，说明 dataset 生成步骤有误
                cols = df_chunk.columns.tolist()
                raise KeyError(f"列名不匹配！需要 ('labels', 'xco2')。当前列: {cols[:5]}...")
        
            # 辅助索引
            df_chunk[("features", "sounding_index")] = df_chunk.index % 10 

            dfs.append(df_chunk)
            
            # 打印进度
            if (i + 1) % 5 == 0:
                print(f"  已处理 {i + 1}/{len(files)} 个文件")
        
        except Exception as e:
            print(f"读取文件 {fpath} 失败: {e}")
            continue

    if not dfs:
        raise RuntimeError("未能读取任何有效数据")

    print("正在合并 DataFrame (concat)...")
    full_df = pd.concat(dfs, ignore_index=True)
    
    # 强制转换为 float32，节省 50% 内存
    full_df = full_df.astype(np.float32)
    
    # 手动清理
    del dfs
    gc.collect()
    
    print(f"数据加载完成。总样本数: {len(full_df)}")
    return full_df

# =========================================================
# 2. 构建 Scaler (保持不变)
# =========================================================
def build_scaler(df, features_names: List[str], band_names: List[str], 
                 array_names: List[str], label_names: List[str]):
    
    print("Fitting Scalers...")
    
    # 1. 标签标准化
    label_scaler = StandardScaler()
    label_scaler = label_scaler.fit(df["labels"][label_names].values.reshape(-1, 1))

    # 2. 特征标准化
    feature_scaler = StandardScaler()
    feature_scaler = feature_scaler.fit(df['features'][features_names].values)

    # 3. 光谱标准化
    spectrum_scalers = {}
    for array_name in array_names: 
        for band_name in band_names:
            name = f"{array_name}_{band_name}"
            # 提取 float32 数组进行拟合
            spec_values = df[name].values.astype(np.float32)
            
            scaler = StandardScaler()
            scaler.fit(spec_values)
            spectrum_scalers[name] = scaler

    return label_scaler, feature_scaler, spectrum_scalers

# =========================================================
# 3. 创建 Dataset (保持 float32 优化)
# =========================================================
def create_dataset(df, label_scaler, feature_scaler, spectrum_scalers,
                   features_names, band_names, array_names, label_names):
    
    print("Transforming data & creating dataset...")
    
    # 1. 特征转换
    data_features = df['features'][features_names].values.astype(np.float32)
    data_features = feature_scaler.transform(data_features)
    
    # 2. 标签转换
    data_labels = df['labels'][label_names].values.astype(np.float32)
    data_labels = label_scaler.transform(data_labels.reshape(-1, 1))

    # 3. 光谱转换
    data_spectrums = {}
    for array_name in array_names:
        for band_name in band_names:
            name = f"{array_name}_{band_name}"
            raw_spec = df[name].values.astype(np.float32)
            data_spectrums[name] = spectrum_scalers[name].transform(raw_spec)
    
    dataset = SpectraDataset(data_features, data_spectrums, data_labels, 
                             band_names, array_names)
    return dataset

def random_subset(dataset, subset_size):
    if subset_size > len(dataset):
        subset_size = len(dataset)
    indices = random.sample(range(len(dataset)), subset_size)
    return Subset(dataset, indices)

# =========================================================
# 4. Dataset 类 (保持不变)
# =========================================================
class SpectraDataset(Dataset):
    def __init__(self, data_features: np.ndarray,
                 data_spectrums: Dict[str, np.ndarray],
                 data_labels: np.ndarray,
                 band_names: List[str], 
                 array_names: List[str]):
        self.data_features = data_features
        self.data_spectrums = data_spectrums
        self.data_labels = data_labels
        self.band_names = band_names
        self.array_names = array_names

    def __len__(self):
        return len(self.data_labels)

    def __getitem__(self, idx):
        features = self.data_features[idx, :]
        labels = self.data_labels[idx, :]
        
        # 固定权重为 1.0
        error_weights = torch.tensor(1.0, dtype=DTYPE)
        
        spectra = []
        for band_name in self.band_names:
            # 堆叠通道: (Length,) -> (Length, 1)
            raw_array = np.stack([
                self.data_spectrums[f"{array_name}_{band_name}"][idx] 
                for array_name in self.array_names
            ], axis=1)
            spectra.append(torch.tensor(raw_array, dtype=DTYPE))
            
        return {
            "features": torch.tensor(features, dtype=DTYPE),
            "spectra": torch.cat(spectra, dim=0),
            "labels": torch.tensor(labels, dtype=DTYPE),
            "error_weights": error_weights
        }