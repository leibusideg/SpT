from SpT.model import *
from SpT.process_data import *
from SpT.train import *
from SpT.save import Save

import numpy as np
import pandas as pd
import random

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多个 GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(1237)  # 你可以选择任何喜欢的数字作为种子

if torch.cuda.is_available():
    print("CUDA is available. Running on GPU.")
    device = torch.device("cuda")
else:
    print("CUDA is not available. Running on CPU.")
    device = torch.device("cpu")
    
    
file_name = __file__.split("/")[-1]
file_name = file_name.split(".")[0]
TRAIN_NAME = f'runs_xco2/{file_name}'

# ==============================================================================
# [修改模块 1] 数据读取与手动切分
# ==============================================================================
print("正在读取所有数据...")
# 调用我们修改后的无参 read_data，它会读取文件夹下所有 Parquet 分片
df_all = read_data()

# 【可选】如果你只想快速测试，取消下面这行的注释
df_all = df_all.iloc[:10000] # 只取前1万条，速度会飞快

# 手动切分训练集 (Train) 和未来测试集 (Future)
# 策略：按时间顺序（文件读取顺序），取后 10% 作为模拟的"未来数据"
split_ratio = 0.9
split_index = int(len(df_all) * split_ratio)

print(f"数据总条数: {len(df_all)}. 执行切分 (Ratio={split_ratio})...")

# reset_index ，防止切分后索引不连续导致报错
df_train = df_all.iloc[:split_index].reset_index(drop=True)
df_future = df_all.iloc[split_index:].reset_index(drop=True)

print(f"训练集规模: {len(df_train)}")
print(f"未来集规模: {len(df_future)}")

# ==============================================================================
# [修改模块 2] 特征配置与标准化
# ==============================================================================

# 1. 定义特征名 (对应 process_data.py 读取到的列名)
# 我们的 .bin 文件包含 SZA, Pressure, Temperature, TotCol
features_names = [
    "xco2_apriori",
    "solar_zenith", 
    "surface_pressure_apriori", 
    "temperature", 
]

# 2. 定义波段和数组名
band_names = ["combined"]   # 我们只有一个拼接好的大波段
array_names = ["radiances"] # 我们只有强度，没有 snr

# 3. 定义标签名
# 在 process_data 中我们把 scale_factor 映射为了 xco2_diff
label_names = ["xco2"]

# 4. 误差列名 (留空，我们没有)
error_scale_names = [] 

# 5. 构建 Scaler
# 注意：build_scaler 的参数和返回值都变了，这里适配新接口
print("正在构建 Scaler...")
label_scaler, feature_scaler, spectrum_scalers = build_scaler(
    df_train, 
    features_names, 
    band_names, 
    array_names, 
    label_names
)

# 打包 scalers (只有3个)
scalers = [label_scaler, feature_scaler, spectrum_scalers]

# 6. 保存配置
# Save 类可能还在期待 error_scale_names，传个空列表给它
save = Save(file_name)
save.save_columns_names(features_names, band_names, array_names, label_names, error_scale_names)
# save.save_scaler 可能需要修改 Save.py 才能适配 3 个参数
# 这里我们假设 Save.py 比较灵活，或者你可以暂时注释掉 save_scaler
save.save_scaler(*scalers) 
print("配置已保存。")


# ==============================================================================
# [修改模块 3] 数据集构建与模型配置
# ==============================================================================

print("正在创建数据集...")
# 1. 创建训练集 Dataset
dataset = create_dataset(
    df_train, 
    label_scaler, feature_scaler, spectrum_scalers,
    features_names, band_names, array_names, label_names
)

# 划分 Train / Valid / Test (8:1:1)
idxs = np.random.permutation(np.arange(len(dataset)))
train_dataset = Subset(dataset, idxs[:int(len(idxs)*0.8)])
valid_dataset = Subset(dataset, idxs[int(len(idxs)*0.8):int(len(idxs)*0.9)])
test_dataset = Subset(dataset, idxs[int(len(idxs)*0.9):])

# 2. 创建未来集 Dataset
future_dataset = create_dataset(
    df_future, 
    label_scaler, feature_scaler, spectrum_scalers,
    features_names, band_names, array_names, label_names
)
# 未来集也打乱一下
idxs_f = np.random.permutation(np.arange(len(future_dataset)))
future_dataset = Subset(future_dataset, idxs_f)

datasets = [train_dataset, valid_dataset, test_dataset, future_dataset]

# 打印数据集大小
print(f"Train: {len(train_dataset)}, Valid: {len(valid_dataset)}, Test: {len(test_dataset)}, Future: {len(future_dataset)}")

# 3. 自动获取模型输入维度
# 取出第一条数据看看形状
sample_data = datasets[0][0]
# shape 应该是 [3566, 1] (Seq_Len, Channels)
input_len = sample_data["spectra"].shape[0]  
feature_dim = sample_data["features"].shape[0]

print(f"检测到光谱长度 (input_len): {input_len}")
print(f"检测到特征维度 (feature_dim): {feature_dim}")

# 4. 模型配置
d_model = 256

config = {
    'input_len': input_len,      # [关键新增] 动态传入 3566
    'patch_size': 64,
    'stride': 64,
    'feature_dim': feature_dim,  # 应该是 4
    'd_model': d_model,
    'nhead': 2,
    'num_transformer_layers': 8,
    'dim_feedforward': 1024,
    'final_mlp_layers': [128, 1]
}

save.save_config(config)

# ==============================================================================
# [修改模块 4] 模型初始化与训练
# ==============================================================================

# 1. 实例化模型
model = MyModel(**config)
model.to(device)

# 2. Dry Run (试运行一次，确保维度匹配)
print("正在进行试运行 (Dry Run)...")
with torch.no_grad():
    model.eval()
    for data in DataLoader(train_dataset, batch_size=10):
        # 这里的 key 必须和 SpectraDataset.__getitem__ 返回的字典一致
        features = data["features"].to(device)
        spectra = data["spectra"].to(device)
        labels = data["labels"].to(device)
        
        print(f"Input Spectra Shape: {spectra.shape}")   # Expect: [10, 3566, 1]
        print(f"Input Features Shape: {features.shape}") # Expect: [10, 4]
        
        output = model(features, spectra)
        print(f"Output Shape: {output.shape}")           # Expect: [10, 1]
        break
print("试运行通过。")

# 3. 训练参数设置
label_info = [label_scaler.mean_, label_scaler.scale_]
print(f"Label Mean: {label_info[0]}, Label Std: {label_info[1]}")

learning_rate = 1e-4
decay_rate = 1e-2
decay_steps = 20
batch_size = 32
epochs = 141

patience = 40.0
min_delta = 1e-6

# Loss 函数 (HuberLoss 对异常值不敏感，适合光谱回归)
criterion = nn.HuberLoss(delta=0.5)

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, 
    T_max=decay_steps,
    eta_min=0
)
early_stopper = EarlyStopper(patience=patience, min_delta=min_delta)

# 4. 启动训练类
# TrainInClass 是原作者封装好的训练逻辑，只要我们传入的 datasets 格式对，它就能跑
print("开始正式训练...")
train_in_class = TrainInClass(
    TRAIN_NAME, file_name, model, criterion, optimizer,
    scheduler, epochs, batch_size, early_stopper, device,
    datasets, label_info, feature_scaler
)

train_in_class.train()

# 5. 保存结果图
fig = train_in_class.make_plot(10000)
output_img_path = f"model_status/{file_name}/img/final.png"
# 确保目录存在
os.makedirs(os.path.dirname(output_img_path), exist_ok=True)
fig.savefig(output_img_path)
print(f"训练完成！结果图已保存至 {output_img_path}")

