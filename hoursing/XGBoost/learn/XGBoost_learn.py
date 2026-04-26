import pandas as pd
import numpy as np
import yaml
import json
import joblib
import os
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score

learn_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.dirname(learn_dir)

figures_dir = os.path.join(model_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)

# 加载训练数据
X_train = pd.read_csv('data/processed/train_features.csv')
y_train = pd.read_csv('data/processed/train_labels.csv').squeeze()

# 清理特征列名（移除非法字符）
def clean_column_names(df):
    df.columns = df.columns.str.replace('[', '_', regex=False) \
                               .str.replace(']', '_', regex=False) \
                               .str.replace('<', '_', regex=False) \
                               .str.replace('>', '_', regex=False) \
                               .str.replace(',', '_', regex=False)
    return df

X_train = clean_column_names(X_train)

# 读取参数
para_path = os.path.join(model_dir, 'para.yaml')
if os.path.exists(para_path):
    with open(para_path, 'r') as f:
        params = yaml.safe_load(f)
    print("使用 para.yaml 中的参数:", params)
else:
    params = {}
    print("未找到 para.yaml，使用默认参数")

model = xgb.XGBRegressor(**params)
model.fit(X_train, y_train, eval_set=[(X_train, y_train)], verbose=False)

y_train_pred = model.predict(X_train)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)

print(f"训练集 RMSE: {train_rmse:.2f}")
print(f"训练集 R2: {train_r2:.4f}")

model_path = os.path.join(model_dir, 'model.pkl')
joblib.dump(model, model_path)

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
feature_names = X_train.columns.tolist()
importances = model.feature_importances_

sorted_idx = np.argsort(importances)[::-1][:20]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_importances = importances[sorted_idx]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_importances)), sorted_importances, align='center')
plt.yticks(range(len(sorted_importances)), sorted_names)
plt.xlabel('Feature Importance')
plt.title('Top 20 Feature Importance (XGBoost)')
plt.tight_layout()
imp_plot_path = os.path.join(figures_dir, 'feature_importance.png')
plt.savefig(imp_plot_path, dpi=150)
plt.close()
print(f"特征重要性图已保存至 {imp_plot_path}")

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