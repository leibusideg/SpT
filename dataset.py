# import numpy as np
# import pandas as pd
# import os
# import gc

# # ================= 配置区域 =================
# # 你的 6 个 .bin 文件所在的文件夹
# DATA_DIR = "/home/ftong/work/proffastpylot/example/train_data"

# # 输出的 Parquet 数据集文件夹
# OUTPUT_DIR = "data_parquet"

# # 每次处理多少条样本 (根据你的内存大小调整)
# # 8G 内存建议 10000 ~ 20000
# CHUNK_SIZE = 1000

# # Job 配置 (必须与 Fortran 一致)
# JOB_IDS = [1, 2, 3, 4, 5, 6]
# JOB_POINTS = {
#     1: 396, 2: 865, 3: 782, 
#     4: 894, 5: 231, 6: 398
# }
# # ===========================================

# def get_file_info(data_dir):
#     """
#     检查文件是否存在，并计算最小公共样本数。
#     """
#     file_handles = {}
#     record_lengths = {}
#     min_samples = float('inf')
    
#     print("正在检查文件完整性...")
    
#     for jid in JOB_IDS:
#         fname = f"training_data_job{jid}.bin"
#         fpath = os.path.join(data_dir, fname)
        
#         if not os.path.exists(fpath):
#             raise FileNotFoundError(f"缺失文件: {fpath}")
            
#         file_size = os.path.getsize(fpath)
        
#         # 计算单条记录长度 (5个物理量 + 光谱点数) * 4字节
#         n_points = JOB_POINTS[jid]
#         floats_per_record = 5 + n_points
#         bytes_per_record = floats_per_record * 4
        
#         n_samples = file_size // bytes_per_record
        
#         print(f"  Job {jid}: 大小 {file_size/1024/1024:.1f} MB, 样本数 {n_samples}")
        
#         min_samples = min(min_samples, n_samples)
#         record_lengths[jid] = floats_per_record
        
#         # 保持文件句柄打开，准备读取
#         file_handles[jid] = open(fpath, 'rb')

#     print(f"✅ 对齐后总样本数: {min_samples}")
#     return file_handles, record_lengths, min_samples

# def process_chunk(file_handles, record_lengths, current_batch_size):
#     """
#     从所有打开的文件中读取 current_batch_size 条数据
#     """
#     chunk_spectra = []
#     chunk_features = None # [Scale, TotCol, SZA, P, T]
    
#     for jid in JOB_IDS:
#         f = file_handles[jid]
#         rec_len = record_lengths[jid]
        
#         # 读取数据: batch_size * rec_len 个 float
#         count = current_batch_size * rec_len
#         raw = np.fromfile(f, dtype=np.float32, count=count)
        
#         # 如果读不够（文件结束），返回 None
#         if len(raw) < count:
#             return None
            
#         # Reshape: [Batch, Features]
#         mat = raw.reshape(current_batch_size, rec_len)
        
#         # 提取 Features (以 Job 1 为准)
#         if jid == 1:
#             # 0:Scale, 1:TotCol, 2:SZA, 3:P, 4:T
#             chunk_features = mat[:, :5]
            
#         # 提取光谱 (Index 5 之后)
#         chunk_spectra.append(mat[:, 5:])
        
#     # 横向拼接所有 Job 的光谱
#     final_spectra = np.concatenate(chunk_spectra, axis=1) # [Batch, 3566]
    
#     return chunk_features, final_spectra

# def main():
#     # 1. 准备环境
#     if not os.path.exists(OUTPUT_DIR):
#         os.makedirs(OUTPUT_DIR)
        
#     handles, lengths, total_samples = get_file_info(DATA_DIR)
    
#     total_chunks = (total_samples + CHUNK_SIZE - 1) // CHUNK_SIZE
#     print(f"🚀 开始处理: 共 {total_samples} 条数据, 分 {total_chunks} 块处理...")
    
#     try:
#         # 2. 循环切片处理
#         for chunk_idx in range(total_chunks):
#             # 计算当前块的大小 (最后一块可能不满)
#             current_size = min(CHUNK_SIZE, total_samples - chunk_idx * CHUNK_SIZE)
            
#             print(f"[{chunk_idx+1}/{total_chunks}] 读取 {current_size} 条...", end="", flush=True)
            
#             # 读取数据
#             result = process_chunk(handles, lengths, current_size)
#             if result is None:
#                 print("❌ 读取错误或文件意外结束")
#                 break
                
#             features, spectra = result
            
#             # 3. 构建 DataFrame
#             # Features: TotCol(1), SZA(2), P(3), T(4)
#             # Labels: Scale(0)
            
#             # MultiIndex Columns 构建
#             label_cols = pd.MultiIndex.from_tuples([("labels", "scale_factor")])
#             df_labels = pd.DataFrame(features[:, 0:1], columns=label_cols)
            
#             feat_col_names = ["xco2_apriori", "solar_zenith", "surface_pressure_apriori", "temperature"]
#             feat_cols = pd.MultiIndex.from_tuples([("features", n) for n in feat_col_names])
#             df_features = pd.DataFrame(features[:, 1:5], columns=feat_cols)
            
#             # Spectra
#             spec_col_names = [f"{i:04d}" for i in range(spectra.shape[1])]
#             rad_cols = pd.MultiIndex.from_tuples([("radiances_combined", c) for c in spec_col_names])
#             df_spectra = pd.DataFrame(spectra, columns=rad_cols)
            
#             # 合并
#             df_final = pd.concat([df_features, df_labels, df_spectra], axis=1)
            
#             # 4. 保存分片
#             save_path = os.path.join(OUTPUT_DIR, f"part_{chunk_idx:03d}.parquet")
#             df_final.to_parquet(save_path)
            
#             print(f" ✅ 保存: {save_path}")
            
#             # 5. 释放内存
#             del df_final, df_features, df_labels, df_spectra
#             del features, spectra
#             gc.collect()

#     finally:
#         # 关闭所有文件
#         for f in handles.values():
#             f.close()
            
#     print("="*50)
#     print(f"处理完成！数据已保存在: {OUTPUT_DIR}")

# if __name__ == "__main__":
#     main()

import numpy as np
import pandas as pd
import os
import gc
import glob
from pathlib import Path

# ================= 配置区域 =================
# 你的 .bin 文件所在的文件夹
DATA_DIR = "/home/ftong/work/proffastpylot/example/train_data"

# 输出的 Parquet 数据集文件夹
OUTPUT_DIR = "data_parquet"

[os.remove(f) for f in Path(OUTPUT_DIR).glob("*.parquet")if f.is_file()] 

# 每次处理多少条样本
CHUNK_SIZE = 1000

# Job 配置 (必须与 Fortran 一致)
JOB_IDS = [1, 2, 3, 4, 5, 6]
JOB_POINTS = {
    1: 396, 2: 865, 3: 782, 
    4: 894, 5: 231, 6: 398
}
# ===========================================

def get_file_info(data_dir):
    file_handles = {}
    record_lengths = {}
    min_samples = float('inf')
    
    print("正在检查文件完整性...")
    
    for jid in JOB_IDS:
        fname = f"training_data_job{jid}.bin"
        fpath = os.path.join(data_dir, fname)
        
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"缺失文件: {fpath}")
            
        file_size = os.path.getsize(fpath)
        
        # 【关键】头部依然是 5 个浮点数 (Label, Apriori, SZA, P, T)
        # 所以结构长度计算公式不变
        n_points = JOB_POINTS[jid]
        floats_per_record = 5 + n_points
        bytes_per_record = floats_per_record * 4
        
        n_samples = file_size // bytes_per_record
        
        print(f"  Job {jid}: 大小 {file_size/1024/1024:.1f} MB, 样本数 {n_samples}")
        
        min_samples = min(min_samples, n_samples)
        record_lengths[jid] = floats_per_record
        
        file_handles[jid] = open(fpath, 'rb')

    print(f"对齐后总样本数: {min_samples}")
    return file_handles, record_lengths, min_samples

def process_chunk(file_handles, record_lengths, current_batch_size):
    chunk_spectra = []
    chunk_features = None 
    
    for jid in JOB_IDS:
        f = file_handles[jid]
        rec_len = record_lengths[jid]
        
        count = current_batch_size * rec_len
        raw = np.fromfile(f, dtype=np.float32, count=count)
        
        if len(raw) < count:
            return None
            
        mat = raw.reshape(current_batch_size, rec_len)
        
        if jid == 1:
            # 【关键】提取头部信息
            # Index 0: Label (现在是 XCO2 PPM)
            # Index 1: Feature (现在是 Apriori PPM)
            # Index 2,3,4: SZA, P, T
            chunk_features = mat[:, :5]
            
        chunk_spectra.append(mat[:, 5:])
        
    final_spectra = np.concatenate(chunk_spectra, axis=1)
    
    return chunk_features, final_spectra

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    handles, lengths, total_samples = get_file_info(DATA_DIR)
    
    total_chunks = (total_samples + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"开始处理: 共 {total_samples} 条数据, 分 {total_chunks} 块处理...")
    
    try:
        for chunk_idx in range(total_chunks):
            current_size = min(CHUNK_SIZE, total_samples - chunk_idx * CHUNK_SIZE)
            
            print(f"[{chunk_idx+1}/{total_chunks}] 读取 {current_size} 条...", end="", flush=True)
            
            result = process_chunk(handles, lengths, current_size)
            if result is None:
                print("读取错误")
                break
                
            features, spectra = result
            
            # --- 构建 DataFrame ---
            
            # 1. Labels
            # 【修改】这里改名为 "xco2"，因为 Fortran 输出的是真实 PPM 值
            label_cols = pd.MultiIndex.from_tuples([("labels", "xco2")])
            df_labels = pd.DataFrame(features[:, 0:1], columns=label_cols)
            
            # 2. Features
            # 顺序对应: [Apriori(1), SZA(2), P(3), T(4)]
            # 这里的 xco2_apriori 现在对应的是 Index 1 (Fortran 里的 Apriori PPM)，完全正确
            feat_col_names = ["xco2_apriori", "solar_zenith", "surface_pressure_apriori", "temperature"]
            feat_cols = pd.MultiIndex.from_tuples([("features", n) for n in feat_col_names])
            # 取出 1, 2, 3, 4 列
            df_features = pd.DataFrame(features[:, 1:5], columns=feat_cols)
            
            # 3. Spectra
            spec_col_names = [f"{i:04d}" for i in range(spectra.shape[1])]
            rad_cols = pd.MultiIndex.from_tuples([("radiances_combined", c) for c in spec_col_names])
            df_spectra = pd.DataFrame(spectra, columns=rad_cols)
            
            # 合并
            df_final = pd.concat([df_features, df_labels, df_spectra], axis=1)
            
            save_path = os.path.join(OUTPUT_DIR, f"part_{chunk_idx:03d}.parquet")
            df_final.to_parquet(save_path)
            
            print(f"保存")
            
            del df_final, df_features, df_labels, df_spectra
            del features, spectra
            gc.collect()

    finally:
        for f in handles.values():
            f.close()
            
    print("="*50)
    print(f"处理完成！数据已保存在: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()