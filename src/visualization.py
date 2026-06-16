import os
import matplotlib
# Sử dụng Agg backend để vẽ ảnh trực tiếp xuống đĩa không cần hiển thị giao diện GUI (tránh bị treo luồng chạy nền)
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc

def plot_distributions(df, output_dir):
    """
    Vẽ phân phối Farm_Type và Efficiency và lưu thành farm_type_distribution.png.
    """
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Phân phối Farm_Type
    sns.countplot(data=df, x='Farm_Type', ax=axes[0], palette='muted')
    axes[0].set_title('Phân phối kiểu trang trại (Farm_Type)')
    axes[0].set_xlabel('Kiểu trang trại')
    axes[0].set_ylabel('Số lượng')
    
    # 2. Phân phối Efficiency
    sns.countplot(data=df, x='Efficiency', ax=axes[1], palette='pastel')
    axes[1].set_title('Phân phối nhãn hiệu quả (Efficiency)')
    axes[1].set_xlabel('Trạng thái hiệu quả')
    axes[1].set_ylabel('Số lượng')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "farm_type_distribution.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

def plot_correlation_matrix(df, output_dir):
    """
    Vẽ ma trận tương quan và lưu thành correlation_matrix.png.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Loại bỏ các cột rò rỉ mục tiêu
    corr_data = df.drop(["Profit_million_VND", "Survival_Rate_percent"], axis=1, errors='ignore')
    corr = corr_data.corr(numeric_only=True)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Ma trận tương quan giữa các đặc trưng (Có bổ sung đặc trưng tối ưu)")
    
    output_path = os.path.join(output_dir, "correlation_matrix.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

def plot_evaluation_curves(y_test, pred_lr, pred_lr_proba, pred_rf, pred_rf_proba, output_dir):
    """
    Vẽ Confusion Matrix và ROC Curve rồi lưu thành confusion_matrix.png và roc_curve.png.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Vẽ Confusion Matrix cho cả hai mô hình
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Logistic Regression CM
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred_lr,
        display_labels=["Efficient", "Inefficient"],
        ax=axes[0], cmap="Blues"
    )
    axes[0].set_title("Logistic Regression Confusion Matrix")
    
    # Random Forest CM
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred_rf,
        display_labels=["Efficient", "Inefficient"],
        ax=axes[1], cmap="Greens"
    )
    axes[1].set_title("Random Forest Confusion Matrix")
    
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {cm_path}")
    
    # 2. Vẽ ROC Curve so sánh
    fpr_lr, tpr_lr, _ = roc_curve(y_test, pred_lr_proba)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, pred_rf_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {auc(fpr_lr, tpr_lr):.4f})", color="blue")
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc(fpr_rf, tpr_rf):.4f})", color="green")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.grid(True)
    
    roc_path = os.path.join(output_dir, "roc_curve.png")
    plt.savefig(roc_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {roc_path}")

def plot_feature_importance(importance_df, output_dir):
    """
    Vẽ biểu đồ mức độ quan trọng của đặc trưng và lưu thành feature_importance.png.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(8, 6))
    sns.barplot(
        data=importance_df.head(10),
        x="Importance",
        y="Feature",
        palette="viridis"
    )
    plt.title("Độ quan trọng của các đặc trưng (Random Forest tốt nhất)")
    plt.xlabel("Mức độ quan trọng")
    plt.ylabel("Đặc trưng")
    
    output_path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")
