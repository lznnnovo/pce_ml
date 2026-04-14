import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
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

# 定义模型
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

# 训练
rf_model.fit(X_train, y_train)

# 预测
y_pred = rf_model.predict(X_test)

# 评估
print("随机森林性能评估🍎")
r2 = r2_score(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)

print(f"R2: {r2:.3f}")
print(f"RMSE: {rmse:.3f}")

# 画图
plt.figure(figsize=(6,6))
plt.scatter(y_test,y_pred,alpha=0.7)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    '--'
)
plt.xlabel("Experimental PCE")
plt.ylabel("Predicted PCE")
plt.title("Predicted vs Experimental PCE of Random Forest")
plt.show()

# 特征重要性 贡献度评价
importance=rf_model.feature_importances_
importance_df=pd.DataFrame({
    "Feature":NUMERIC_FEATURES,
    "Importance":importance
}).sort_values(by="Importance",ascending=False)
# print(importance_df)

# 生成重要性图示
plt.figure(figsize=(6,6))
plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)
plt.xlabel("Feature Importance")
plt.title("Feature Importance of RandomForest")
plt.gca().invert_yaxis()
plt.show()