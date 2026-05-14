# predict.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import os

RANDOM_STATE = 42

# 创建输出目录
os.makedirs('data/processed', exist_ok=True)

# 1. 加载原始数据
df = pd.read_csv('D:/study/study2/ML/test1/tpu_8EM52_ML_course/6\data/raw/housing.csv')

# 2. 填补缺失值
median_bedrooms = df['total_bedrooms'].median()
df['total_bedrooms'].fillna(median_bedrooms, inplace=True)

# 3. 创建比率特征
df['rooms_per_household'] = df['total_rooms'] / df['households']
df['bedrooms_per_household'] = df['total_bedrooms'] / df['households']
df['population_per_household'] = df['population'] / df['households']
df['bedrooms_ratio'] = df['total_bedrooms'] / df['total_rooms']

# 4. 分离特征和标签
X = df.drop('median_house_value', axis=1)
y = df['median_house_value']

# 5. 划分数据集 (60% train, 20% val, 20% test)
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=RANDOM_STATE
)  # 0.25 * 0.8 = 0.2

# 6. 定义特征列
numerical_cols = ['longitude', 'latitude', 'housing_median_age',
                  'total_rooms', 'total_bedrooms', 'population',
                  'households', 'median_income',
                  'rooms_per_household', 'bedrooms_per_household',
                  'population_per_household', 'bedrooms_ratio']
categorical_cols = ['ocean_proximity']

# 7. 构建预处理器
numerical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])
preprocessor = ColumnTransformer([
    ('num', numerical_pipeline, numerical_cols),
    ('cat', categorical_pipeline, categorical_cols)
])

# 8. 在训练集上拟合预处理器，并转换所有数据集
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# 9. 转换为 DataFrame 并保存
feature_names = preprocessor.get_feature_names_out()
pd.DataFrame(X_train_processed, columns=feature_names).to_csv('data/processed/train_features.csv', index=False)
pd.Series(y_train.values, name='median_house_value').to_csv('data/processed/train_labels.csv', index=False)

pd.DataFrame(X_val_processed, columns=feature_names).to_csv('data/processed/val_features.csv', index=False)
pd.Series(y_val.values, name='median_house_value').to_csv('data/processed/val_labels.csv', index=False)

pd.DataFrame(X_test_processed, columns=feature_names).to_csv('data/processed/test_features.csv', index=False)
pd.Series(y_test.values, name='median_house_value').to_csv('data/processed/test_labels.csv', index=False)

print("数据预处理和划分完成！")