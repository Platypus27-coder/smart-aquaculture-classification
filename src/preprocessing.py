import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def encode_categorical_features(df):
    """
    Mã hóa các cột phân loại: Farm_Type và Efficiency.
    Trả về DataFrame đã mã hóa và các LabelEncoder đã khớp.
    """
    df_encoded = df.copy()
    
    # Mã hóa Farm_Type
    le_farm = LabelEncoder()
    df_encoded["Farm_Type"] = le_farm.fit_transform(df_encoded["Farm_Type"])
    
    # Mã hóa Efficiency nếu có trong cột
    le_eff = None
    if "Efficiency" in df_encoded.columns:
        le_eff = LabelEncoder()
        df_encoded["Efficiency"] = le_eff.fit_transform(df_encoded["Efficiency"])
        
    return df_encoded, le_farm, le_eff

class GroupedImputer:
    """
    Lớp điền dữ liệu khuyết thiếu theo nhóm để tránh rò rỉ dữ liệu.
    Tính toán trung vị trên tập huấn luyện và áp dụng độc lập cho tập kiểm thử.
    """
    def __init__(self):
        self.do_medians = None
        self.train_medians = None
        
    def fit(self, X_train):
        # Tính trung vị Dissolved_Oxygen_mgL theo Farm_Type chỉ trên tập huấn luyện
        self.do_medians = X_train.groupby("Farm_Type")["Dissolved_Oxygen_mgL"].median()
        # Tính trung vị tổng quát của tập huấn luyện cho các cột khác làm fallback
        self.train_medians = X_train.median(numeric_only=True)
        return self
        
    def transform(self, df):
        df_imputed = df.copy()
        
        # Điền khuyết thiếu theo nhóm
        if self.do_medians is not None:
            for farm_val, do_med in self.do_medians.items():
                mask = (df_imputed["Farm_Type"] == farm_val) & (df_imputed["Dissolved_Oxygen_mgL"].isna())
                df_imputed.loc[mask, "Dissolved_Oxygen_mgL"] = do_med
                
        # Điền khuyết thiếu cho các cột còn lại bằng trung vị tập huấn luyện
        if self.train_medians is not None:
            df_imputed = df_imputed.fillna(self.train_medians)
            
        return df_imputed
