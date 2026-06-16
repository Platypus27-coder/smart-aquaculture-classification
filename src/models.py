import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score

def train_logistic_regression(X_train_scaled, y_train, X_test_scaled, y_test):
    """
    Huấn luyện và đánh giá mô hình Logistic Regression bằng 5-Fold Cross-Validation và Test Set.
    """
    # Khởi tạo mô hình
    lr = LogisticRegression(max_iter=1000, random_state=42)
    
    # Đánh giá Cross-Validation
    cv_scores = cross_val_score(lr, X_train_scaled, y_train, cv=5, scoring='accuracy')
    
    # Huấn luyện trên toàn bộ tập train
    lr.fit(X_train_scaled, y_train)
    
    # Dự đoán
    y_pred = lr.predict(X_test_scaled)
    y_proba = lr.predict_proba(X_test_scaled)[:, 1]
    
    metrics = {
        "model": lr,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_roc_auc": roc_auc_score(y_test, y_proba),
        "y_pred": y_pred,
        "y_proba": y_proba
    }
    
    return metrics

def train_random_forest_optimized(X_train_scaled, y_train, X_test_scaled, y_test, param_grid=None):
    """
    Tìm siêu tham số tốt nhất qua GridSearchCV và huấn luyện Random Forest Classifier.
    """
    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 8, 10],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
    rf_base = RandomForestClassifier(random_state=42)
    
    # GridSearchCV
    grid_search = GridSearchCV(
        estimator=rf_base,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )
    grid_search.fit(X_train_scaled, y_train)
    rf_best = grid_search.best_estimator_
    
    # Đánh giá Cross-Validation trên mô hình tốt nhất
    cv_scores = cross_val_score(rf_best, X_train_scaled, y_train, cv=5, scoring='accuracy')
    
    # Dự đoán
    y_pred = rf_best.predict(X_test_scaled)
    y_proba = rf_best.predict_proba(X_test_scaled)[:, 1]
    
    metrics = {
        "model": rf_best,
        "best_params": grid_search.best_params_,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_roc_auc": roc_auc_score(y_test, y_proba),
        "y_pred": y_pred,
        "y_proba": y_proba
    }
    
    return metrics

def run_error_analysis(X_test, y_test, y_pred, le_farm, le_eff):
    """
    Phân tích chi tiết các mẫu bị phân loại sai trên tập kiểm thử.
    """
    errors_df = X_test.copy()
    errors_df["Actual_Efficiency"] = le_eff.inverse_transform(y_test)
    errors_df["Predicted_Efficiency"] = le_eff.inverse_transform(y_pred)
    errors_df["Farm_Type_Name"] = le_farm.inverse_transform(errors_df["Farm_Type"])
    
    wrong_predictions = errors_df[errors_df["Actual_Efficiency"] != errors_df["Predicted_Efficiency"]]
    
    analysis_results = {
        "total_wrong": len(wrong_predictions),
        "total_test": len(X_test),
        "wrong_percentage": len(wrong_predictions) / len(X_test) * 100,
        "farm_type_counts": wrong_predictions["Farm_Type_Name"].value_counts().to_dict(),
        "mean_biological_features": wrong_predictions[["Water_Temp_C", "pH", "Dissolved_Oxygen_mgL"]].mean().to_dict()
    }
    
    return analysis_results
