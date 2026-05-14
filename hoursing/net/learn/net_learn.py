import pandas as pd
import numpy as np
import yaml
import json
import joblib
import os
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.preprocessing import RobustScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ================== 1. 路径与日志设置 ==================
learn_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.dirname(learn_dir)

timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
log_dir = os.path.join(model_dir, 'logs', 'fit', timestamp)
figures_dir = os.path.join(model_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

# ================== 2. 数据加载与对数变换 ==================
X_train = pd.read_csv('data/processed/train_features.csv').values
y_train_raw = pd.read_csv('data/processed/train_labels.csv').squeeze().values

# 关键点 1：标签取对数，压缩量级
y_train_log = np.log1p(y_train_raw)

# 关键点 2：使用 RobustScaler 替代 StandardScaler
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))

# ================== 3. 自定义权重直方图回调 ==================
class WeightHistogramCallback(tf.keras.callbacks.Callback):
    """
    每个 epoch 结束时，将 Dense 层的权重和偏置写入 TensorBoard 的 HISTOGRAMS 面板。
    使用明确的命名空间 `weights/` 和 `biases/` 来分层显示。
    """
    def __init__(self, log_dir):
        super().__init__()
        self.writer = tf.summary.create_file_writer(log_dir)

    def on_epoch_end(self, epoch, logs=None):
        with self.writer.as_default():
            for layer in self.model.layers:
                # 只记录 Dense 层
                if isinstance(layer, tf.keras.layers.Dense):
                    w, b = layer.get_weights()
                    tf.summary.histogram(f"weights/{layer.name}", w, step=epoch)
                    tf.summary.histogram(f"biases/{layer.name}",  b, step=epoch)
        self.writer.flush()

# ================== 4. 模型构建（层名改为 dense_X，对应参考图） ==================
model = keras.Sequential([
    layers.Dense(256, activation='relu', input_shape=(X_train_scaled.shape[1],), name="dense_1"),
    layers.BatchNormalization(),
    layers.Dropout(0.3),

    layers.Dense(128, activation='relu', name="dense_2"),
    layers.BatchNormalization(),
    layers.Dropout(0.2),

    layers.Dense(64, activation='relu', name="dense_3"),
    layers.Dense(1, name="dense_4")
])

# 关键词 3：在对数空间，使用 MAE 作为 Loss 有助于降低百分比误差 (MAPE)
model.compile(optimizer='adam', loss='mae', metrics=['mse'])

# ================== 5. 训练 ==================
callbacks = [
    WeightHistogramCallback(log_dir),                 # 手动记录权重直方图
    keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=0),  # 关闭内置直方图，避免重复
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=40, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=15, verbose=1)
]

history = model.fit(
    X_train_scaled, y_train_log,
    epochs=600,
    batch_size=64,
    validation_split=0.15,
    callbacks=callbacks,
    verbose=1
)

# ================== 6. 核心：后处理评估 ==================
# 6.1 获取对数预测
y_log_pred = model.predict(X_train_scaled).flatten()

# 关键词 4：还原并截断 (Clipping)
y_pred_raw = np.expm1(y_log_pred)
y_pred_raw = np.clip(y_pred_raw, a_min=y_train_raw.min()*0.8, a_max=y_train_raw.max()*1.2)

# 6.2 计算真实金钱指标
final_rmse = np.sqrt(mean_squared_error(y_train_raw, y_pred_raw))
final_r2 = r2_score(y_train_raw, y_pred_raw)
final_mape = mean_absolute_percentage_error(y_train_raw, y_pred_raw)

# ================== 7. 保存结果 ==================
model.save(os.path.join(model_dir, 'model.keras'))

metrics = {
    'train_rmse': round(float(final_rmse), 2),
    'train_r2': round(float(final_r2), 4),
    'train_mape': f"{final_mape:.2%}",
    'train_msle': round(float(mean_squared_error(y_train_log, y_log_pred)), 6)
}

with open(os.path.join(model_dir, 'learn_metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"\n🚀 修复后结果：")
print(f"📊 真实 R2: {final_r2:.4f}")
print(f"📊 平均百分比误差 (MAPE): {final_mape:.2%}")
print(f"📊 真实金钱 RMSE: {final_rmse:.2f}")

# 8. 可视化
plt.figure(figsize=(10, 6))
plt.scatter(y_train_raw, y_pred_raw, alpha=0.3, color='blue')
plt.plot([y_train_raw.min(), y_train_raw.max()], [y_train_raw.min(), y_train_raw.max()], 'r--')
plt.title(f'True vs Pred (MAPE: {final_mape:.2%})')
plt.xlabel('True Price')
plt.ylabel('Predicted Price')
plt.savefig(os.path.join(figures_dir, 'final_scatter.png'))
plt.show()