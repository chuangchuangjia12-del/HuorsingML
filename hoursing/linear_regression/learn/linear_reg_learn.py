import pandas as pd
import numpy as np
import yaml
import json
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 获取脚本所在目录的上一级（linear_regression根目录）
learn_dir = os.path.dirname(os.path.abspath(__file__))
linear_reg_dir = os.path.dirname(learn_dir)

# 创建图片保存目录
figures_dir = os.path.join(linear_reg_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)

# 加载训练数据（使用相对路径，根据实际情况调整）
X_train = pd.read_csv('data/processed/train_features.csv')
y_train = pd.read_csv('data/processed/train_labels.csv').squeeze()

# 读取参数文件 para.yaml（位于 linear_regression 根目录）
para_path = os.path.join(linear_reg_dir, 'para.yaml')
if os.path.exists(para_path):
    with open(para_path, 'r') as f:
        params = yaml.safe_load(f)
    print("使用 para.yaml 中的参数:", params)
else:
    params = {}
    print("未找到 para.yaml，使用默认参数")

# 创建并训练模型
model = LinearRegression(**params)
model.fit(X_train, y_train)

# 预测训练集
y_train_pred = model.predict(X_train)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)

print(f"训练集 RMSE: {train_rmse:.2f}")
print(f"训练集 R2: {train_r2:.4f}")

# 保存模型到 linear_regression 根目录
model_path = os.path.join(linear_reg_dir, 'model.pkl')
joblib.dump(model, model_path)

# 保存训练指标
metrics = {
    'train_rmse': round(float(train_rmse), 2),
    'train_r2': round(float(train_r2), 4)
}
metrics_path = os.path.join(linear_reg_dir, 'learn_metrics.json')
with open(metrics_path, 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"模型已保存至 {model_path}")
print(f"指标已保存至 {metrics_path}")

# ========== 可视化部分 ==========
# 1. 系数条形图
feature_names = X_train.columns.tolist()
coefs = model.coef_

# 按系数绝对值排序，取前20个（避免图片拥挤）
sorted_idx = np.argsort(np.abs(coefs))[::-1][:20]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_coefs = coefs[sorted_idx]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_coefs)), sorted_coefs, align='center')
plt.yticks(range(len(sorted_coefs)), sorted_names)
plt.xlabel('Coefficient Value')
plt.title('Top 20 Feature Coefficients in Linear Regression')
plt.tight_layout()
coef_plot_path = os.path.join(figures_dir, 'coefficients.png')
plt.savefig(coef_plot_path, dpi=150)
plt.close()
print(f"系数图已保存至 {coef_plot_path}")

# 2. 预测值 vs 真实值散点图
plt.figure(figsize=(8, 8))
plt.scatter(y_train, y_train_pred, alpha=0.3, edgecolors='k', linewidth=0.5)
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted Values (Training Set)')
plt.tight_layout()
scatter_path = os.path.join(figures_dir, 'pred_vs_true.png')
plt.savefig(scatter_path, dpi=150)
plt.close()
print(f"散点图已保存至 {scatter_path}")

# 3. 残差分布直方图
residuals = y_train - y_train_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals')
plt.tight_layout()
resid_path = os.path.join(figures_dir, 'residuals_hist.png')
plt.savefig(resid_path, dpi=150)
plt.close()
print(f"残差直方图已保存至 {resid_path}")