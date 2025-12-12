import json
import joblib
import os
import shutil

class Save:
    def __init__(self, model_name):
        self.base_dir = f"model_status/{model_name}"
        
        # 清空旧目录并重建
        if os.path.exists(self.base_dir):
            shutil.rmtree(self.base_dir)
        os.makedirs(self.base_dir)
        os.makedirs(f"{self.base_dir}/img")
        os.makedirs(f"{self.base_dir}/weight")
        os.makedirs(f"{self.base_dir}/post")
        
    def save_columns_names(self, features_names, band_names, array_names, 
                           label_names, error_scale_names):
        save_dict = {
            "features_names": features_names, 
            "band_names": band_names, 
            "array_names": array_names, 
            "label_names": label_names, 
            "error_scale_names": error_scale_names
        }
        with open(f"{self.base_dir}/column_names.json", "w") as file:
            json.dump(save_dict, file)
    
    # 适配：只保存 3 个 scaler
    def save_scaler(self, label_scaler, feature_scaler, spectrum_scalers):
        joblib.dump(label_scaler, f"{self.base_dir}/label_scaler.pkl")
        joblib.dump(feature_scaler, f"{self.base_dir}/feature_scaler.pkl")
        joblib.dump(spectrum_scalers, f"{self.base_dir}/spectrum_scalers.pkl")
        # 不再保存 error_scaler
    
    def save_config(self, config):
        with open(f"{self.base_dir}/config.json", "w") as file:
            json.dump(config, file)
