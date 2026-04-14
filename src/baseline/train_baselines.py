import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor
import matplotlib.pyplot as plt

# 获取项目根目录绝对路径
current_file=os.path.abspath(__file__)
baseline_dir=os.path.dirname(current_file)
src_dir=os.path.dirname(baseline_dir)
project_root=os.path.dirname(src_dir)

# 导入 dataset && totalDatabase (oldDatabase里 FF有 NAN 随机森林会报错)
sys.path.append(project_root)
from src.dataset import NUMERIC_FEATURES, TARGET
data_path=os.path.join(project_root,"data","totalDatabase.csv")

# 读数据
df = pd.read_csv(data_path)

# 取特征 & 标签
X = df[NUMERIC_FEATURES]
y = df[TARGET]

# 划分数据集（80% 训练，20% 测试）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- 1.构建线性回归模型 训练 预测 ---
lr_model=LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr=lr_model.predict(X_test)

# 评估
r2_lr = r2_score(y_test, y_pred_lr)
rmse_lr = mean_squared_error(y_test, y_pred_lr, squared=False)

print("---1.线性模型性能评估🍎---")
print(f"R2: {r2_lr:.3f}") #强非线性
print(f"RMSE: {rmse_lr:.3f}")

# # 线性回归画图
# plt.figure(figsize=(6,6))
# plt.scatter(y_test,y_pred_lr,alpha=0.7)
# plt.plot(
#     [y_test.min(), y_test.max()],
#     [y_test.min(), y_test.max()],
#     '--'
# )
# plt.xlabel("Experimental PCE")
# plt.ylabel("Predicted PCE")
# plt.title("Predicted vs Experimental PCE of LinearRegression")
# plt.show()


# --- 2.构建随机森林模型 训练 预测 ---
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)

# 评估
print("---2.随机森林性能评估🍎---")
r2 = r2_score(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)

print(f"R2: {r2:.3f}")
print(f"RMSE: {rmse:.3f}")

# # 随机森林画图
# plt.figure(figsize=(6,6))
# plt.scatter(y_test,y_pred,alpha=0.7)
# plt.plot(
#     [y_test.min(), y_test.max()],
#     [y_test.min(), y_test.max()],
#     '--'
# )
# plt.xlabel("Experimental PCE")
# plt.ylabel("Predicted PCE")
# plt.title("Predicted vs Experimental PCE of Random Forest")
# plt.show()

# --- 3.构建XGBoost模型 训练 预测 ---
xgb_model=XGBRegressor(
    n_estimators=300, #树Num
    learning_rate=0.05, #每步修正幅度
    max_depth=5, #树复杂度
    subsample=0.8, #随机抽样防止过拟合
    colsample_bytree=0.8,
    random_state=42 #可复现
)
xgb_model.fit(X_train, y_train)
y_pred_xgb=xgb_model.predict(X_test)

# 评估
r2_xgb = r2_score(y_test, y_pred_xgb)
rmse_xgb = mean_squared_error(y_test, y_pred_xgb, squared=False)

print("---3.XGBoost性能评估🍎---")
print(f"R2: {r2_xgb:.3f}")
print(f"RMSE: {rmse_xgb:.3f}")

# # XGBoost画图
# plt.figure(figsize=(6,6))
# plt.scatter(y_test,y_pred_xgb,alpha=0.7)
# plt.plot(
#     [y_test.min(), y_test.max()],
#     [y_test.min(), y_test.max()],
#     '--'
# )
# plt.xlabel("Experimental PCE")
# plt.ylabel("Predicted PCE")
# plt.title("Predicted vs Experimental PCE of XGBoost")
# plt.show()

# ---4.三种基线对照结果整合---
results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "XGBoost"],
    "R2": [r2_lr, r2, r2_xgb],
    "RMSE": [rmse_lr, rmse, rmse_xgb]
})

print(results)