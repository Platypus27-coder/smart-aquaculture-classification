import pandas as pd
import numpy as np

def engineer_base_features(df):
    """
    Thiết kế các đặc trưng cơ bản trước khi điền khuyết thiếu.
    """
    df_fe = df.copy()
    
    # 1. Tổng số cá thả trong ao
    df_fe["Total_Fish"] = df_fe["Stocking_Density_fish_m2"] * df_fe["Pond_Size_m2"]
    
    # 2. Lượng thức ăn phân bổ trung bình cho mỗi con cá (g/con)
    df_fe["Feed_per_fish_g"] = (df_fe["Feed_per_day_kg"] * 1000) / (df_fe["Total_Fish"] + 1e-5)
    
    # 3. Điện năng tiêu thụ trung bình trên mỗi mét vuông (kWh/m2)
    df_fe["Electricity_per_m2"] = df_fe["Electricity_kWh"] / df_fe["Pond_Size_m2"]
    
    # 4. Chi phí nhân công trung bình trên mỗi mét vuông (triệu VND/m2)
    df_fe["Labor_per_m2"] = df_fe["Labor_Cost_million_VND"] / df_fe["Pond_Size_m2"]
    
    # 5. Độ lệch pH và nhiệt độ nước so với ngưỡng tối ưu sinh trưởng
    df_fe["pH_Deviation"] = (df_fe["pH"] - 7.5).abs()
    df_fe["Temp_Deviation"] = (df_fe["Water_Temp_C"] - 28.0).abs()
    
    return df_fe

def engineer_post_imputation_features(df):
    """
    Thiết kế các đặc trưng sau khi đã điền khuyết thiếu để tránh giá trị NaN.
    """
    df_fe = df.copy()
    
    # 1. Đặc trưng Oxy thấp sinh học (Low_Oxygen)
    df_fe["Low_Oxygen"] = (df_fe["Dissolved_Oxygen_mgL"] < 5.0).astype(int)
    
    # 2. Chi phí điện và lao động phân bổ trên mỗi đầu cá
    df_fe["Electricity_per_fish"] = df_fe["Electricity_kWh"] / (df_fe["Total_Fish"] + 1e-5)
    df_fe["Labor_cost_per_fish"] = df_fe["Labor_Cost_million_VND"] / (df_fe["Total_Fish"] + 1e-5)
    
    return df_fe
