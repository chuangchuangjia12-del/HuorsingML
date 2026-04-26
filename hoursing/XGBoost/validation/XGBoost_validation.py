import pandas as pd
import numpy as np
import json
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

# 定义列名清洗函数（必须与训练脚本完全一致）
def clean_column_names(df):
    df.columns = df.columns.str.replace('[', '_', regex=False) \
                               .str.replace(']', '_', regex=False) \
                               .str.replace('<', '_', regex=False) \
                               .str.replace('>', '_', regex=False) \
                               .str.replace(',', '_', regex=False)
    return df

valid_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.dirname(valid_dir)

figures_dir = os.path.join(model_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)

# 加载验证数据
X_val = pd.read_csv('data/processed/val_features.csv')
y_val = pd.read_csv('data/processed/val_labels.csv').squeeze()

# 清洗验证数据的列名（必须与训练时一致）
X_val = clean_column_names(X_val)

# 加载模型
model_path = os.path.join(model_dir, 'model.pkl')
model = joblib.load(model_path)

# 预测
y_val_pred = model.predict(X_val)
val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
val_r2 = r2_score(y_val, y_val_pred)

print(f"验证集 RMSE: {val_rmse:.2f}")
print(f"验证集 R2: {val_r2:.4f}")

metrics = {
    'val_rmse': round(float(val_rmse), 2),
    'val_r2': round(float(val_r2), 4)
}
metrics_path = os.path.join(valid_dir, 'validation_metrics.json')
with open(metrics_path, 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"验证指标已保存至 {metrics_path}")

# ========== 可视化 ==========
plt.figure(figsize=(8, 8))
plt.scatter(y_val, y_val_pred, alpha=0.3, edgecolors='k', linewidth=0.5)
plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted Values (Validation Set)')
plt.tight_layout()
scatter_path = os.path.join(figures_dir, 'val_pred_vs_true.png')
plt.savefig(scatter_path, dpi=150)
plt.close()
print(f"验证集散点图已保存至 {scatter_path}")

residuals = y_val - y_val_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals (Validation Set)')
plt.tight_layout()
resid_path = os.path.join(figures_dir, 'val_residuals_hist.png')
plt.savefig(resid_path, dpi=150)
plt.close()
print(f"验证集残差直方图已保存至 {resid_path}")