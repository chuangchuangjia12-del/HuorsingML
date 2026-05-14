import pandas as pd
import numpy as np
import json
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
import tensorflow as tf

test_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.dirname(test_dir)

figures_dir = os.path.join(model_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)

# TensorBoard 日志目录
log_dir = os.path.join(model_dir, 'logs', 'test')
os.makedirs(log_dir, exist_ok=True)

X_test = pd.read_csv('data/processed/test_features.csv').values
y_test = pd.read_csv('data/processed/test_labels.csv').squeeze().values

# 加载 scaler 并缩放
scaler_path = os.path.join(model_dir, 'scaler.pkl')
scaler = joblib.load(scaler_path)
X_test_scaled = scaler.transform(X_test)

# 加载模型（添加 compile=False）
model_path = os.path.join(model_dir, 'model.h5')
model = tf.keras.models.load_model(model_path, compile=False)

y_test_pred = model.predict(X_test_scaled).flatten()
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)

print(f"测试集 RMSE: {test_rmse:.2f}")
print(f"测试集 R2: {test_r2:.4f}")

metrics = {
    'test_rmse': round(float(test_rmse), 2),
    'test_r2': round(float(test_r2), 4)
}
metrics_path = os.path.join(test_dir, 'test_metrics.json')
with open(metrics_path, 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"测试指标已保存至 {metrics_path}")

# 记录到 TensorBoard
with tf.summary.create_file_writer(log_dir).as_default():
    tf.summary.scalar('rmse', test_rmse, step=0)
    tf.summary.scalar('r2', test_r2, step=0)
print(f"测试指标已记录到 TensorBoard: {log_dir}")

# ========== 可视化 ==========
plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_test_pred, alpha=0.3, edgecolors='k', linewidth=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted Values (Test Set)')
plt.tight_layout()
scatter_path = os.path.join(figures_dir, 'test_pred_vs_true.png')
plt.savefig(scatter_path, dpi=150)
plt.close()
print(f"测试集散点图已保存至 {scatter_path}")

residuals = y_test - y_test_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals (Test Set)')
plt.tight_layout()
resid_path = os.path.join(figures_dir, 'test_residuals_hist.png')
plt.savefig(resid_path, dpi=150)
plt.close()
print(f"测试集残差直方图已保存至 {resid_path}")