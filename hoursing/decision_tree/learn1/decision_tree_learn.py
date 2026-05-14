import pandas as pd
import numpy as np
import yaml
import json
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, plot_tree  # 确保导入 plot_tree
from sklearn.metrics import mean_squared_error, r2_score

# 获取脚本所在目录的上一级（decision_tree根目录）
learn_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.dirname(learn_dir)

# 创建图片保存目录
figures_dir = os.path.join(model_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)

# 加载训练数据
X_train = pd.read_csv('data/processed/train_features.csv')
y_train = pd.read_csv('data/processed/train_labels.csv').squeeze()

# 读取参数文件 para.yaml
para_path = os.path.join(model_dir, 'para.yaml')
if os.path.exists(para_path):
    with open(para_path, 'r') as f:
        params = yaml.safe_load(f)
    print("使用 para.yaml 中的参数:", params)
else:
    params = {}
    print("未找到 para.yaml，使用默认参数")

# 创建并训练模型
model = DecisionTreeRegressor(**params)
model.fit(X_train, y_train)

# 预测训练集
y_train_pred = model.predict(X_train)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)

print(f"训练集 RMSE: {train_rmse:.2f}")
print(f"训练集 R2: {train_r2:.4f}")

# 保存模型
model_path = os.path.join(model_dir, 'model.pkl')
joblib.dump(model, model_path)

# 保存训练指标
metrics = {
    'train_rmse': round(float(train_rmse), 2),
    'train_r2': round(float(train_r2), 4)
}
metrics_path = os.path.join(model_dir, 'learn_metrics.json')
with open(metrics_path, 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"模型已保存至 {model_path}")
print(f"指标已保存至 {metrics_path}")

# ========== 可视化 ==========
# 1. 特征重要性
feature_names = X_train.columns.tolist()
importances = model.feature_importances_

sorted_idx = np.argsort(importances)[::-1][:20]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_importances = importances[sorted_idx]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_importances)), sorted_importances, align='center')
plt.yticks(range(len(sorted_importances)), sorted_names)
plt.xlabel('Feature Importance')
plt.title('Top 20 Feature Importance (Decision Tree)')
plt.tight_layout()
imp_plot_path = os.path.join(figures_dir, 'feature_importance.png')
plt.savefig(imp_plot_path, dpi=150)
plt.close()
print(f"特征重要性图已保存至 {imp_plot_path}")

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

# ========== 新增：绘制决策树前几层（限制深度为3） ==========
plt.figure(figsize=(20, 10))
plot_tree(model, feature_names=feature_names, filled=True, max_depth=3, fontsize=10)
plt.title('Decision Tree (first 3 levels)')
plt.tight_layout()
tree_plot_path = os.path.join(figures_dir, 'decision_tree_structure.png')
plt.savefig(tree_plot_path, dpi=150)
plt.close()
print(f"决策树结构图已保存至 {tree_plot_path}")