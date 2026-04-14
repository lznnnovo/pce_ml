import os
import sys
import torch
import torch.nn as nn
from  torch.utils.data import DataLoader
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

from src.dataset import PropertyDataset
from src.features.feature_property import PropertyEncoder

class PropertyMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim_1, hidden_dim_2, output_dim):
        super().__init__()

        # 构建感知机
        self.regressor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
            nn.Linear(hidden_dim_2, output_dim)
        )

    def forward(self, x):
        return self.regressor(x).squeeze(-1)


# 获取项目根目录绝对路径
current_file = os.path.abspath(__file__)
ablation_dir = os.path.dirname(current_file)
src_dir = os.path.dirname(ablation_dir)
project_root = os.path.dirname(src_dir)

# 导入 dataset && totalDatabase
sys.path.append(project_root)
# data_path = os.path.join(project_root, "data", "oldDatabase.csv")
data_path = os.path.join(project_root, "data", "totalDatabase.csv")

# 读数据
df = pd.read_csv(data_path, header=0)

# 划分数据集
train_df = df.sample(frac=0.8, random_state=42)
temp_df = df.drop(train_df.index)
val_df = temp_df.sample(frac=0.5, random_state=42)
test_df = temp_df.drop(val_df.index)

# 加载编码器并先fit，计算E和S
encoder = PropertyEncoder()
encoder.fit(train_df)

# 加载Dataset
train_dataset = PropertyDataset(train_df, encoder)
val_dataset = PropertyDataset(val_df, encoder)
test_dataset = PropertyDataset(test_df, encoder)

# 加载样本训练loader,一次用32个样本，每轮打乱顺序
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)
val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=True
)
test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=True
)

# 模型，损失函数，优化器
model = PropertyMLP(13, 32, 64, 1)  # 模型 预测PCE
criterion = nn.MSELoss()  # 预测错了扣的分
optimizer = optim.Adam(model.parameters(), lr=1e-3)  # 教模型改参数
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',  # 监控loss最小化
    patience=3,   # 连续3epoch不下降就降低学习率
    factor=0.5    # 每次降为原来的一半
)

num_epochs = 100
train_losses = []  # 训练损失
val_losses = []  # 验证损失

# 跑训练集
for epoch in range(num_epochs):
    # 训练
    model.train()
    total_loss = 0.0

    for x, y in train_loader:
        optimizer.zero_grad()  # 清空上次梯度

        y_pred = model(x)  # 执行前向传播计算PCE预测值
        loss = criterion(y_pred, y)  # 计算损失

        loss.backward()  # 反向传播 看哪里不好
        optimizer.step()  # Adam算法 修改参数

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    # print(f"Epoch {epoch+1}, total loss:{total_loss: .4f}, average loss:{avg_loss: .4f}")
    train_losses.append(avg_loss)
    scheduler.step(avg_loss)

    # 验证
    model.eval()
    val_loss = 0.0
    with torch.no_grad():  # 不计算梯度
        for x, y in val_loader:
            y_val_pred = model(x)  # 预测
            val_loss += criterion(y_val_pred, y).item()  # 批改

    avg_val_loss = val_loss / len(val_loader)
    val_losses.append(avg_val_loss)
    print(f"Epoch {epoch + 1}: 训练loss={avg_loss:.4f}, 验证loss={avg_val_loss:.4f}")


# 🖼️loss图
train_losses = torch.tensor(train_losses, dtype=float)

plt.figure()
plt.plot(train_losses)
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training Loss Curve")
plt.legend()
plt.grid(True)
plt.show()

# 跑测试集：真实vs预测
y_true_test = []
y_pred_test = []
with torch.no_grad():
    for x, y in test_loader:
        pred = model(x)

        y_true_test.extend(y.cpu().numpy())
        y_pred_test.extend(pred.cpu().numpy())

r2 = r2_score(y_true_test, y_pred_test)
print(f"✅ R²分数: {r2:.4f}")

plt.figure()
plt.scatter(y_true_test, y_pred_test, alpha=0.6)
plt.plot(
    [min(y_true_test), max(y_true_test)],
    [min(y_true_test), max(y_true_test)],
    linestyle="--"
)
plt.xlabel("True PCE")
plt.ylabel("Predicted PCE")
plt.title("PCE Prediction")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()