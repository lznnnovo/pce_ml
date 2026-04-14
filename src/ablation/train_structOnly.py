import os
import sys
import time
import json
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt

from src.dataset import StructureDataset
from src.features.feature_structure import smiles_to_graph, GNN, PairModel

# 忽略警告
import warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# 获取项目根目录绝对路径
current_file = os.path.abspath(__file__)
ablation_dir = os.path.dirname(current_file)
src_dir = os.path.dirname(ablation_dir)
project_root = os.path.dirname(src_dir)

# 导入 dataset && totalDatabase
sys.path.append(project_root)
# data_path = os.path.join(project_root, "data", "oldDatabase.csv")
data_path = os.path.join(project_root, "data", "totalDatabase.csv")

# 格式转换批处理函数
def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    donor_list, acceptor_list, y_list = zip(*batch)

    donor_batch = Batch.from_data_list(donor_list)
    acceptor_batch = Batch.from_data_list(acceptor_list)
    y = torch.tensor(y_list, dtype=torch.float)

    return donor_batch, acceptor_batch, y

# 验证函数
def evaluate(model, loader, device):
    model.eval()

    preds = []
    targets = []

    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue

            donor_batch, acceptor_batch, y = batch

            donor_batch = donor_batch.to(device)
            acceptor_batch = acceptor_batch.to(device)
            y = y.to(device)

            pred = model(donor_batch, acceptor_batch)

            preds.append(pred.cpu())
            targets.append(y.cpu())

    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()

    # 指标
    rmse = ((preds - targets) ** 2).mean() ** 0.5
    mae = abs(preds - targets).mean()
    r2 = r2_score(targets, preds)

    return rmse, mae, r2, preds, targets

def main():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 读数据
    df = pd.read_csv(data_path, header=0)
    # 划分数据
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

    print(f"训练集: {len(train_df)}")
    print(f"验证集: {len(val_df)}")

    # 归一化PCE标签
    scaler = StandardScaler()
    y_train = train_df['PCE'].values.reshape(-1, 1)
    scaler.fit(y_train)  # 只用训练集fit

    # 转换训练集和验证集
    train_df['PCE_normalized'] = scaler.transform(y_train).flatten()
    y_val = val_df['PCE'].values.reshape(-1, 1)
    val_df['PCE_normalized'] = scaler.transform(y_val).flatten()

    print(f"训练集PCE范围: {train_df['PCE'].min():.3f} - {train_df['PCE'].max():.3f}")
    print(f"验证集PCE范围: {val_df['PCE'].min():.3f} - {val_df['PCE'].max():.3f}")

    # 创建数据集 创建DataLoader
    train_dataset = StructureDataset(train_df, smiles_to_graph, cache_path='cache_train.pkl')
    val_dataset = StructureDataset(val_df, smiles_to_graph, cache_path='cache_val.pkl')

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        # pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        # pin_memory=True
    )

    # gnn实例
    gnn = GNN(
        node_dim=7,
        edge_dim=5,
        hidden_dim=128,
        out_dim=128
    )

    model = PairModel(gnn, hidden_dim=128).to(device)
    # 优化器和学习率调度
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer, mode='min', factor=0.5, patience=10, verbose=True
    # )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=100,  # 100轮一个周期
        eta_min=1e-5  # 最低学习率
    )
    criterion = nn.MSELoss()

    # 训练循环
    num_epochs = 200
    best_val_r2 = -float('inf')
    best_val_rmse = float('inf')
    train_losses = []
    val_r2s = []
    val_rmses = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        num_batches = 0

        # 1.训练
        for batch in train_loader:
            if batch is None:
                continue

            donor_batch, acceptor_batch, y = batch
            donor_batch = donor_batch.to(device, non_blocking=True)
            acceptor_batch = acceptor_batch.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()

            # 前向传播
            pred = model(donor_batch, acceptor_batch)
            loss = criterion(pred, y)

            # 反向传播 + 梯度裁剪
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        train_loss = total_loss / num_batches
        train_losses.append(train_loss)
        current_lr = optimizer.param_groups[0]['lr']

        # 2.验证
        val_rmse, val_mae, val_r2, preds, targets = evaluate(model, val_loader, device)
        val_r2s.append(val_r2)
        val_rmses.append(val_rmse)

        # 更新学习率
        scheduler.step(train_loss)
        # 打印训练信息
        print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | LR: {current_lr:.2e} | Val RMSE: {val_rmse:.4f} | R2: {val_r2:.4f}")
        # 保存最佳模型
        if val_r2 > best_val_r2:
            best_val_r2 = val_r2
            best_val_rmse = val_rmse
            best_epoch = epoch

            # 保存完整信息
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_rmse': val_rmse,
                'val_r2': val_r2,
                'scaler': scaler  # 保存归一化器
            }, 'best_model_structOnly.pth')

            print(f"  -> 新最佳模型!")

        # 训练结束，输出最佳结果
    print("\n" + "=" * 60)
    print("训练完成！最佳模型（按验证集R²）:")
    print("=" * 60)
    print(f"最佳Epoch: {best_epoch}")
    print(f"最佳R²: {best_val_r2:.4f}")
    print(f"对应Val RMSE: {best_val_rmse:.4f}")
    print(f"对应原始PCE RMSE: {best_val_rmse * scaler.scale_[0]:.3f}%")

    # loss曲线
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_rmse, label="Val RMSE")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Curve")
    plt.grid()
    plt.savefig("loss_struct.png")
    plt.show()

    # 预测vs真实
    plt.figure(figsize=(6, 6))
    plt.scatter(targets, preds, alpha=0.6)
    plt.xlabel("True PCE")
    plt.ylabel("Predicted PCE")
    plt.title("Prediction vs True")

    # 理想对角线
    min_val = min(targets.min(), preds.min())
    max_val = max(targets.max(), preds.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')

    plt.grid()
    plt.savefig("scatter_struct.png")
    plt.show()


if __name__ == "__main__":
    main()