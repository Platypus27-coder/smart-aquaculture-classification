import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import modules from src
from src.preprocessing import encode_categorical_features, GroupedImputer
from src.features import engineer_base_features, engineer_post_imputation_features
from src.models import train_logistic_regression, train_random_forest_optimized, run_error_analysis

def main():
    print("=== STARTING INTEGRATION TEST FOR SRC PACKAGE ===")
    
    # 1. Load data
    data_path = os.path.join("data", "fish_farming_efficiency_dataset.csv")
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Loaded shape: {df.shape}")
    
    # 2. Categorical encoding
    print("\nEncoding categorical columns...")
    df_encoded, le_farm, le_eff = encode_categorical_features(df)
    
    # 3. Base feature engineering
    print("Running base feature engineering...")
    df_fe = engineer_base_features(df_encoded)
    
    # 4. Target leakage column removal & Split
    print("Dropping target leakage columns...")
    X = df_fe.drop(["Efficiency", "Profit_million_VND", "Survival_Rate_percent"], axis=1, errors='ignore')
    y = df_fe["Efficiency"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train set size: {X_train.shape}, Test set size: {X_test.shape}")
    
    # 5. Grouped median imputation
    print("Running leak-free grouped imputation...")
    imputer = GroupedImputer()
    imputer.fit(X_train)
    X_train = imputer.transform(X_train)
    X_test = imputer.transform(X_test)
    
    # 6. Post imputation feature engineering
    print("Running post-imputation feature engineering...")
    X_train = engineer_post_imputation_features(X_train)
    X_test = engineer_post_imputation_features(X_test)
    
    # 7. Scale features
    print("Standardizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 8. Train Logistic Regression
    print("\nTraining Logistic Regression...")
    lr_metrics = train_logistic_regression(X_train_scaled, y_train, X_test_scaled, y_test)
    print(f"Logistic Regression 5-Fold CV Accuracy: {lr_metrics['cv_mean']:.4f} +/- {lr_metrics['cv_std']:.4f}")
    print(f"Logistic Regression Test Accuracy: {lr_metrics['test_accuracy']:.4f}")
    
    # 9. Train Random Forest (GridSearchCV)
    print("\nTraining Random Forest Classifier (Optimized)...")
    # Using a smaller param grid for faster test run
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [5, 8, 10],
        'min_samples_split': [5, 10],
        'min_samples_leaf': [2, 4]
    }
    rf_metrics = train_random_forest_optimized(X_train_scaled, y_train, X_test_scaled, y_test, param_grid=param_grid)
    print(f"Best parameters: {rf_metrics['best_params']}")
    print(f"Random Forest 5-Fold CV Accuracy: {rf_metrics['cv_mean']:.4f} +/- {rf_metrics['cv_std']:.4f}")
    print(f"Random Forest Test Accuracy: {rf_metrics['test_accuracy']:.4f}")
    
    # 10. Run Error Analysis
    print("\nRunning Error Analysis on Random Forest predictions...")
    analysis = run_error_analysis(X_test, y_test, rf_metrics['y_pred'], le_farm, le_eff)
    print(f"Total wrong predictions: {analysis['total_wrong']} / {analysis['total_test']} ({analysis['wrong_percentage']:.2f}%)")
    print(f"Wrong predictions by Farm Type: {analysis['farm_type_counts']}")
    print(f"Mean biological parameters of wrong predictions: {analysis['mean_biological_features']}")
    
    print("\n=== INTEGRATION TEST FOR SRC PACKAGE PASSED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
