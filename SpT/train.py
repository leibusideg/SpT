from matplotlib import pyplot as plt
from tqdm import tqdm
import numpy as np
from scipy.stats import gaussian_kde
from sklearn.metrics import mean_squared_error
import torch
from torch.utils.tensorboard import SummaryWriter
from typing import List
from torch.utils.data import DataLoader
from torch.utils.data import Subset
import os # 新增

from .process_data import *
from .support_func import r2

# --- 绘图配置 (保持不变) ---
SMALL_SIZE = 8
MEDIUM_SIZE = 8
BIGGER_SIZE = 10
plt.rc('font', size=SMALL_SIZE)
plt.rc('axes', titlesize=MEDIUM_SIZE)
plt.rc('axes', labelsize=MEDIUM_SIZE)
plt.rc('xtick', labelsize=SMALL_SIZE)
plt.rc('ytick', labelsize=SMALL_SIZE)
plt.rc('legend', fontsize=SMALL_SIZE)
plt.rc('figure', titlesize=BIGGER_SIZE)
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.dpi'] = 300

def my_plot(x, y, fig, ax):
    """
    绘制预测 vs 真值散点图 (PPM)
    """
    # 限制点数
    limit = min(len(x), 10000)
    LBL = x[:limit]  # 真值 (PPM)
    MLP = y[:limit]  # 预测 (PPM)

    xy = np.vstack([MLP, LBL])
    z = gaussian_kde(xy)(xy)
    z = (z - np.min(z)) / (np.max(z) - np.min(z))
    idx = z.argsort()
    MMLP, LLBL, z = MLP[idx], LBL[idx], z[idx]
    
    # 设定 PPM 的显示范围
    # 自动根据数据范围调整，留 2ppm 的余量
    data_min = min(np.min(LBL), np.min(MLP))
    data_max = max(np.max(LBL), np.max(MLP))
    min_value = data_min - 2
    max_value = data_max + 2
    
    xyline = np.linspace(min_value, max_value, 61)

    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
    
    ax.set_ylabel('Predicted XCO$_2$ [ppm]')
    ax.set_xlabel('Ground Truth XCO$_2$ [ppm]')
    ax.axis([min_value, max_value, min_value, max_value])
    ax.set_aspect(1.0)
    
    text1 = 'N:' + str(len(LBL)) 
    R2_test = r2(LBL, MLP)
    text2 = 'R$^2$:' + str("%.4f" % R2_test)
    text3 = 'ME: ' + str("%.3f" % np.mean(LBL - MLP)) + ' ppm'
    text4 = 'RMSE: ' + str("%.3f" % np.sqrt(mean_squared_error(LBL, MLP))) + ' ppm'
    
    ax.plot(xyline, xyline, 'r-', label='Ideal', linewidth=2)
    # 绘制 +/- 1% 误差带
    ax.fill_between(xyline, xyline * 1.01, xyline * 0.99,
        alpha=0.5, edgecolor='0.4', facecolor='0.4',
        linewidth=1, linestyle='--', antialiased=True)
        
    cf = ax.scatter(LLBL, MMLP, c=z, s=3, alpha=1.0)
    # fig.colorbar(cf, label='Density') 

    z0 = 0.97
    dz = 0.07
    ax.text(0.02, z0, text1, ha='left', va='top', transform=ax.transAxes, fontsize=6)
    ax.text(0.02, z0 - dz, text2, ha='left', va='top', transform=ax.transAxes, fontsize=6)
    ax.text(0.02, z0 - dz * 2, text3, ha='left', va='top', transform=ax.transAxes, fontsize=6)
    ax.text(0.02, z0 - dz * 3, text4, ha='left', va='top', transform=ax.transAxes, fontsize=6)
    return fig, ax

def predict(data, model, device, batch_size, stad_info, feature_scaler):
    """
    修改重点：
    只进行 Label 的反标准化，不再加 Apriori。
    因为模型直接预测的就是 PPM。
    """
    model.eval()
    with torch.no_grad():
        x_all, y_all = [], []
        # [mean, std]
        label_mean = float(stad_info[0])
        label_std = float(stad_info[1])
        
        for batch in DataLoader(data, batch_size=batch_size, shuffle=False, pin_memory=device.type == 'cuda'):
            features = batch["features"].to(device)
            radiances = batch["spectra"].to(device)
            labels = batch["labels"] # CPU
            
            output = model(features, radiances)
            
            # --- 反标准化 (StandardScaler Inverse) ---
            # X_real = X_std * Std + Mean
            trues_ppm = labels.numpy().flatten() * label_std + label_mean
            preds_ppm = output.cpu().numpy().flatten() * label_std + label_mean
            
            x_all.append(trues_ppm)
            y_all.append(preds_ppm)
            
    return np.concatenate(x_all), np.concatenate(y_all)

# EarlyStopper (保持不变)
class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss):
        if validation_loss > (self.min_validation_loss - self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        elif validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        return False

# TrainInClass (微调)
class TrainInClass:
    def __init__(self, name: str, file_name: str, model: torch.nn.Module, 
                 criterion: torch.nn.Module, 
                 optimizer: torch.optim.Optimizer, 
                 scheduler: torch.optim.lr_scheduler._LRScheduler, 
                 epochs: int, batch_size: int, 
                 early_stopper: EarlyStopper, device: torch.device, 
                 datas: List[torch.utils.data.Dataset], stad_info: List, feature_scaler):
        self.writer = SummaryWriter(name)
        self.file_name = file_name
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.epochs = epochs
        self.batch_size = batch_size
        self.early_stopper = early_stopper
        self.device = device
        self.datasets = datas
        self.stad_info = stad_info
        self.feature_scaler = feature_scaler

    def make_plot(self, plot_max_n = 1000):
        fig, axs = plt.subplots(1, 4, figsize=[14, 2.7])
        titles = ["Train", "Test", "Valid", "Future"]
        
        for i, dataset in enumerate(self.datasets):
            ax = axs[i]
            n = len(dataset)
            if n == 0: continue
            
            n = min(plot_max_n, n)
            subset = random_subset(dataset, n)
            x, y = predict(subset, self.model, self.device, self.batch_size, 
                           self.stad_info, self.feature_scaler)
            fig, _ = my_plot(x, y, fig, ax)
            ax.set_title(titles[i])
            
        fig.tight_layout()
        return fig

    def train(self):
        valid_loss = float('inf')
        
        # 确保保存目录存在
        weight_dir = f"model_status/{self.file_name}/weight"
        img_dir = f"model_status/{self.file_name}/img"
        os.makedirs(weight_dir, exist_ok=True)
        os.makedirs(img_dir, exist_ok=True)

        for epoch in range(self.epochs):
            self.model.train()
            train_loss = 0
            
            train_dataset, valid_dataset, _, _ = self.datasets
            
            train_dataloader = DataLoader(
                train_dataset, batch_size=self.batch_size, shuffle=True, 
                num_workers=0, pin_memory=self.device.type == 'cuda') # 只在 GPU 时开启 pin_memory
            
            progress_bar = tqdm(train_dataloader, total=len(train_dataloader), 
                                desc=f'Epoch {epoch+1} Progress', leave=True)
            
            for i, data in enumerate(progress_bar):
                features = data["features"].to(self.device)
                radiances = data["spectra"].to(self.device)
                labels = data["labels"].to(self.device)
                # 忽略 error_weights
                
                self.optimizer.zero_grad()
                
                output = self.model(features, radiances)
                
                if output.shape != labels.shape:
                    output = output.view_as(labels)
                    
                loss = self.criterion(output, labels)
                
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()
                
                progress_bar.set_postfix(loss=f"{train_loss/(i+1):.3e}", 
                                        last_val_loss = f"{valid_loss:.3e}", 
                                        stop_counter = f"{self.early_stopper.counter}",
                                        learning_rate = f"{self.optimizer.param_groups[0]['lr']:.3e}")
            
            self.writer.add_scalars('Loss', {"train": train_loss/(i+1)}, epoch)
            
            # --- Validation ---
            self.model.eval()
            valid_loss = 0
            with torch.no_grad():
                valid_dataloader = DataLoader(
                    valid_dataset, batch_size=self.batch_size, shuffle=False, 
                    num_workers=0, pin_memory=self.device.type == 'cuda')
                
                for data in valid_dataloader:
                    features = data["features"].to(self.device)
                    radiances = data["spectra"].to(self.device)
                    labels = data["labels"].to(self.device)

                    output = self.model(features, radiances)
                    if output.shape != labels.shape:
                        output = output.view_as(labels)
                        
                    loss = self.criterion(output, labels)
                    valid_loss += loss.item() * len(features)
                    
            valid_loss /= len(valid_dataset)
            
            self.writer.add_scalars('Loss', {"valid": valid_loss}, epoch)
            
            # Plot
            if epoch % 5 == 0:
                plot_n = 10000 if (epoch % 40 == 20) else 1000
                fig = self.make_plot(plot_n)
                fig.savefig(f"{img_dir}/{epoch:03d}.png")
                self.writer.add_figure('Scatter', fig, epoch)
                plt.close(fig) # 释放内存
        
            if self.early_stopper.early_stop(valid_loss):
                print(f"Early stopping at epoch {epoch}")
                break
                
            torch.save(self.model.state_dict(), f"{weight_dir}/{epoch:03d}.pth")
            self.scheduler.step()