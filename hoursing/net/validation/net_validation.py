import pandas as pd
import numpy as np
import json
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
import tensorflow as tf

valid_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.dirname(valid_dir)

figures_dir = os.path.join(model_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)

X_val = pd.read_csv('data/processed/val_features.csv').values
y_val = pd.read_csv('data/processed/val_labels.csv').squeeze().values

# 加载 scaler 并缩放
scaler_path = os.path.join(model_dir, 'scaler.pkl')
scaler = joblib.load(scaler_path)
X_val_scaled = scaler.transform(X_val)

# 加载模型（使用 compile=False 避免反序列化问题）
model_path = os.path.join(model_dir, 'model.h5')
model = tf.keras.models.load_model(model_path, compile=False)

y_val_pred = model.predict(X_val_scaled).flatten()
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