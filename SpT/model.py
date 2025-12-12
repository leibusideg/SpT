import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

DTYPE = torch.float32

# =========================================================================
# 1. 辅助模块 (Helper Classes)
# =========================================================================

class TransformerWithLearnedPositionalEmbedding(nn.Module):
    """
    带可学习位置编码的 Transformer 模块。
    用于给经过 Patching 后的光谱序列添加位置信息。
    """
    def __init__(self, d_model, max_len):
        super().__init__()
        # max_len 是序列切分后的长度 (Sequence Length)
        self.positional_embeddings = nn.Embedding(max_len, d_model)
    
    def forward(self, x):
        # x shape: [Batch, Seq_Len, Dim]
        seq_len = x.size(1)
        positions = torch.arange(0, seq_len, dtype=torch.long, device=x.device)
        pos_embeddings = self.positional_embeddings(positions)
        return x + pos_embeddings

    
class SimpleMLP(nn.Module):
    """
    简单的多层感知机 (MLP)。
    用于模型的输出头 (Prediction Head)。
    """
    def __init__(self, layer_sizes):
        super(SimpleMLP, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
            # 除了最后一层外，每一层后面都加ReLU激活函数
            if i < len(layer_sizes) - 2:
                self.layers.append(nn.ReLU())

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

def estimate_unfold_length(input_length, patch_size, stride):
    """
    计算 Unfold (滑动窗口切分) 后的序列长度。
    公式: (L - Kernel) / Stride + 1
    """
    if stride <= 0:
        raise ValueError("Stride must be a positive integer.")
    if patch_size > input_length:
        return 0
    
    unfold_length = (input_length - patch_size) // stride + 1
    return unfold_length

# (已删除未使用的 SimpleConvolve 类)

# =========================================================================
# 2. 主模型 (Main Model)
# =========================================================================

class MyModel(nn.Module):
    def __init__(self, input_len, patch_size, stride,  # <--- [修改] 新增 input_len
                 feature_dim, d_model, nhead, num_transformer_layers, 
                 dim_feedforward, final_mlp_layers):
        super(MyModel, self).__init__()
        
        # [修改] 动态计算序列长度
        # 原代码写死为 1024*3*2，这里改为传入实际长度 (e.g. 3566)
        seq_len = estimate_unfold_length(input_len, patch_size, stride)
        
        # 加上 CLS Token 的位置 (Seq_Len + 1)
        total_seq_len = seq_len + 1
        
        print(f"Model Init: Input Len={input_len}, Patch={patch_size}, Stride={stride}")
        print(f"Calculated Sequence Length (Patches): {seq_len} (+1 CLS token)")
        
        # 位置编码器
        self.positional_encoder = TransformerWithLearnedPositionalEmbedding(d_model=d_model, max_len=total_seq_len)
        
        self.patch_size = patch_size
        self.stride = stride
        
        # 1. 光谱特征映射 (Spectral Embedding)
        # 将一个 patch (例如64个点) 映射到 d_model 维度
        self.radiance_linear = nn.Linear(patch_size, d_model)
        
        # 2. 物理特征映射 (Auxiliary Feature Embedding)
        # 将 feature_dim (4个物理参数) 映射到 d_model 维度
        self.uniform_linear = nn.Linear(feature_dim, d_model)
        
        self.d_model = d_model
        
        # 3. CLS Token (全局特征锚点)
        # [优化] 采纳建议：使用正态分布初始化 CLS Token，有助于打破对称性加速收敛
        # std=0.02 是 Transformer 类模型的常用初始化标准差
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        # Transformer 编码器层
        # 注意：默认 batch_first=False，所以 forward 里需要 permute，保持原逻辑不变
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dtype=DTYPE, 
            dropout=0.1
        )
        self.transformer_encoder = nn.TransformerEncoder(
            self.transformer_layer, num_layers=num_transformer_layers, 
            enable_nested_tensor = False)
        
        # 输出头 (MLP)
        print("MLP layers: ", [d_model] + final_mlp_layers)
        self.final_nn = SimpleMLP([d_model] + final_mlp_layers)

    def forward(self, features: torch.tensor, radiances: torch.tensor):
        """
        前向传播逻辑
        Args:
            features: 物理特征 [Batch, feature_dim] (例如 SZA, P, T, TotCol)
            radiances: 光谱数据 [Batch, Seq_Len, 1]
        """
        
        # 1. 维度调整 [关键修改]
        # Dataset 输出的是 [Batch, Seq_Len, 1]，但 unfold 操作需要 [Batch, Seq_Len]
        # 所以我们需要把最后一个维度压缩掉
        if radiances.dim() == 3 and radiances.shape[-1] == 1:
            radiances = radiances.squeeze(-1)
            
        # 2. Patching (序列分块)
        # 将长光谱切成小段。假设 Patch=64, Stride=64
        # x shape: [Batch, N_Patches, Patch_Size]
        x = radiances.unfold(1, self.patch_size, self.stride)
        
        # 3. 线性映射 (Embedding)
        # 将每个 Patch 投影到 d_model 维度
        x = self.radiance_linear(x)
        
        # 4. 特征融合 (Physics-Informed CLS Token)
        # 原作者的精髓设计：用物理特征来"点亮" CLS Token
        batch_size = x.size(0)
        
        # 将物理特征映射到 d_model: [Batch, 1, d_model]
        phys_embed = self.uniform_linear(features).unsqueeze(1)
        
        # CLS Token 扩展到 Batch 大小，并乘以物理特征
        # 这相当于告诉模型："在这个气压/角度下，你应该关注什么"
        cls_tokens = self.cls_token.expand(batch_size, -1, -1) * phys_embed
        
        # 拼接到序列最前面: [CLS, Patch_1, Patch_2, ...]
        x = torch.cat((cls_tokens, x), dim=1)
        
        # 5. 位置编码
        x = self.positional_encoder(x)
        
        # 6. Transformer 编码
        # PyTorch 默认需要 [Seq_Len, Batch, Dim]，所以要 permute
        x = x.permute(1, 0, 2)  
        x = self.transformer_encoder(x)
        x = x.permute(1, 0, 2)  # 变回 [Batch, Seq_Len, Dim]
        
        # 7. 输出头 (Prediction Head)
        # 只取第一个 Token (CLS Token) 的结果进行预测
        x = x[:, 0, :]
        x = self.final_nn(x)
        
        return x
