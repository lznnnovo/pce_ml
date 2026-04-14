import os
import sys
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import r2_score, mean_squared_error
from src.dataset import SemanticDataset

# 配置代理，为了顺利链接hugging face
os.environ["http_proxy"] = "http://127.0.0.1:7890"
os.environ["https_proxy"] = "http://127.0.0.1:7890"


# class: 语义回归模型，融合供受体语义信息
class SemanticMLP(nn.Module):

    def __init__(self, chemberta):
        super().__init__()
        self.encoder = chemberta

        # self.regressor = nn.Sequential(
        #     nn.Linear(1536, 512),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Linear(512, 128),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Linear(128, 1)
        # )
        # 🚀 更深的回归头
        self.regressor = nn.Sequential(
            nn.Linear(1536, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, input_ids_d, attention_mask_d, input_ids_a, attention_mask_a):
        # 调用chemberta构建输出格式
        donor_outputs = self.encoder(
            input_ids=input_ids_d,
            attention_mask=attention_mask_d
        )
        acceptor_outputs = self.encoder(
            input_ids=input_ids_a,
            attention_mask=attention_mask_a
        )
        # 取特殊token[CLS]做语义向量，拼接供受体向量
        donor_cls = donor_outputs.last_hidden_state[:, 0, :]
        acceptor_cls = acceptor_outputs.last_hidden_state[:, 0, :]
        fused = torch.cat([donor_cls, acceptor_cls], dim=1)
        # 回归预测
        out = self.regressor(fused).squeeze(1)

        return out


# 获取项目根目录绝对路径
current_file = os.path.abspath(__file__)
ablation_dir = os.path.dirname(current_file)
src_dir = os.path.dirname(ablation_dir)
project_root = os.path.dirname(src_dir)

# 导入 dataset && totalDatabase
sys.path.append(project_root)
data_path = os.path.join(project_root, "data", "oldDatabase.csv")
# data_path = os.path.join(project_root, "data", "totalDatabase.csv")

# 读数据
df = pd.read_csv(data_path, header=0)

# 加载预训练模型做翻译器
print("🔄 加载ChemBERTa...")
tokenizer = AutoTokenizer.from_pretrained(
    "seyonec/ChemBERTa-zinc-base-v1",
    force_download=True
)

# # 加载ChemBERTa本体
# chemberta = AutoModel.from_pretrained(
#     "seyonec/ChemBERTa-zinc-base-v1"
# )
print("✅ ChemBERTa加载成功！")

# 划分数据集
train_df = df.sample(frac=0.8, random_state=42)
temp_df = df.drop(train_df.index)
val_df = temp_df.sample(frac=0.5, random_state=42)
test_df = temp_df.drop(val_df.index)
# 注意：供体和受体的Dataset要使用相同的索引顺序！
# 方法：重置索引保证对齐
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)
"""
_d: 供体
_a: 受体
"""
# 加载Dataset（处理数据->描述->语义向量）
train_dataset_d = SemanticDataset(role="donor", data=train_df, tokenizer=tokenizer)
val_dataset_d = SemanticDataset(role="donor", data=val_df, tokenizer=tokenizer)
test_dataset_d = SemanticDataset(role="donor", data=test_df, tokenizer=tokenizer)

train_dataset_a = SemanticDataset(role="acceptor", data=train_df, tokenizer=tokenizer)
val_dataset_a = SemanticDataset(role="acceptor", data=val_df, tokenizer=tokenizer)
test_dataset_a = SemanticDataset(role="acceptor", data=test_df, tokenizer=tokenizer)


# 配对数据加载器
class PairDataset(torch.utils.data.Dataset):
    def __init__(self, donor_dataset, acceptor_dataset):
        self.donor_dataset = donor_dataset
        self.acceptor_dataset = acceptor_dataset

    def __len__(self):
        return len(self.donor_dataset)

    def __getitem__(self, idx):
        d = self.donor_dataset[idx]
        a = self.acceptor_dataset[idx]

        return {
            "d_input_ids": d["input_ids"],
            "d_mask": d["attention_mask"],
            "a_input_ids": a["input_ids"],
            "a_mask": a["attention_mask"],
            "label": d["label"]
        }


# 创建配对Dataset
train_pair_dataset = PairDataset(train_dataset_d, train_dataset_a)
val_pair_dataset = PairDataset(val_dataset_d, val_dataset_a)
test_pair_dataset = PairDataset(test_dataset_d, test_dataset_a)

# 创建DataLoader（直接用配对Dataset）
train_loader = DataLoader(
    train_pair_dataset,
    batch_size=8,
    shuffle=True
)
val_loader = DataLoader(
    val_pair_dataset,
    batch_size=8,
    shuffle=False
)
test_loader = DataLoader(
    test_pair_dataset,
    batch_size=8,
    shuffle=False
)

print("🔄 初始化语义模型中...")
model = SemanticMLP(
    AutoModel.from_pretrained(
        "seyonec/ChemBERTa-zinc-base-v1"
    )
)

# # 🚨 冻结ChemBERTa的大部分层（只微调最后几层）我们只验证“语义表示是否有信息”，而不是重新学化学语言。
# for name, param in model.encoder.named_parameters():
#     if "encoder.layer.11" in name or "encoder.layer.10" in name:
#         param.requires_grad = True  # 微调最后两层
#     else:
#         param.requires_grad = False  # 冻结其他层

# 统计可训练参数
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"📊 可训练参数: {trainable_params}/{total_params} ({trainable_params / total_params * 100:.2f}%)")

# 训练配置
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)

# 3. 添加梯度裁剪
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)



num_epochs = 50
train_losses = []
val_losses = []
best_val_loss = float('inf')
patience = 10
patience_counter = 0
min_delta = 0.05  # 添加最小改善阈值

print("\n🚀 开始训练...")
print("=" * 50)

for epoch in range(num_epochs):
    # --- 训练 ---
    model.train()
    total_loss = 0.0

    for batch in train_loader:
        labels = batch["label"]
        # 清空上一轮梯度
        optimizer.zero_grad()
        # 前向传播学习
        y_pred = model(
            batch["d_input_ids"],
            batch["d_mask"],
            batch["a_input_ids"],
            batch["a_mask"]
        )
        # 计算损失
        loss = criterion(y_pred, labels)
        # 反向传播
        loss.backward()
        # 梯度裁剪（防止梯度爆炸）
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        # 更新参数
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss)

    # --- 评估 ---
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            labels = batch["label"]

            y_val_pred = model(
                batch["d_input_ids"],
                batch["d_mask"],
                batch["a_input_ids"],
                batch["a_mask"]
            )
            val_loss += criterion(y_val_pred, labels).item()

    avg_val_loss = val_loss / len(val_loader)
    val_losses.append(avg_val_loss)

    # 在验证阶段后添加
    with torch.no_grad():
        train_preds = []
        for batch in train_loader:
            preds = model(batch["d_input_ids"], batch["d_mask"],
                          batch["a_input_ids"], batch["a_mask"])
            train_preds.extend(preds.cpu().numpy())

        print(f"📊 预测分布: min={np.min(train_preds):.2f}, "
              f"max={np.max(train_preds):.2f}, "
              f"mean={np.mean(train_preds):.2f}, "
              f"std={np.std(train_preds):.2f}")


    # 进度打印
    print(
        f"Epoch {epoch + 1}: 训练loss={avg_loss:.4f}, 验证loss={avg_val_loss:.4f}，LR: {optimizer.param_groups[0]['lr']:.2e}")
    # 打印预测分布
    if epoch % 5 == 0:
        with torch.no_grad():
            sample_preds = y_pred[:10].cpu().numpy()
            print(f"  预测样本: {sample_preds.round(2)}")
            print(f"  真实样本: {labels[:10].cpu().numpy().round(2)}")
    # 早停检查
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        # 保存最佳模型
        torch.save(model.state_dict(), "best_model_wordOnly.pth")
        print(f"  ✅ 保存最佳模型 (val_loss={avg_val_loss:.4f})")
    else:
        patience_counter += 1
        print(f"  ⚠️ 验证loss未显著改善 ({patience_counter}/{patience})")
        if patience_counter >= patience:
            print(f"🛑 早停触发！在Epoch {epoch + 1}")
            break

print("=" * 50)
print("✅ 训练完成！")

# 跑测试集：真实vs预测
print("\n📊 测试集评估...")
# 加载最佳模型
model.load_state_dict(torch.load("best_model_wordOnly.pth"))
model.eval()

y_true_test = []
y_pred_test = []

# 🚨 关键：确保test_loader的shuffle=False（你已经设置了，但再检查一下）
print(f"🔍 测试集大小: {len(test_pair_dataset)} 个样本")
print(f"📦 测试集batches: {len(test_loader)} 个batch")

with torch.no_grad():
    for batch in test_loader:
        # 获取原始标签（未归一化的）
        labels = batch["label"]

        preds = model(
            batch["d_input_ids"],
            batch["d_mask"],
            batch["a_input_ids"],
            batch["a_mask"]
        )

        # # 将预测值反归一化回原始尺度
        # preds_original = preds * test_pair_dataset.std + test_pair_dataset.mean

        y_true_test.extend(labels.cpu().numpy())
        y_pred_test.extend(preds.cpu().numpy())

# 检查长度
print(f"\n📊 最终收集: true={len(y_true_test)}, pred={len(y_pred_test)}")

# 确保长度相同
assert len(y_true_test) == len(y_pred_test), f"长度不匹配: {len(y_true_test)} vs {len(y_pred_test)}"

r2 = r2_score(y_true_test, y_pred_test)
rmse = mean_squared_error(y_true_test, y_pred_test, squared=False)
mae = torch.mean(torch.abs(torch.tensor(y_pred_test) - torch.tensor(y_true_test))).item()
print(f"✅ R²分数: {r2:.4f}")
print(f"✅ rmse分数: {rmse:.4f}")
print(f"✅ mae分数: {mae:.4f}")

# ==================== 可视化 ====================
# 1. Loss曲线
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss', color='blue')
plt.plot(val_losses, label='Val Loss', color='red')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True)

# 2. 预测 vs 真实
plt.subplot(1, 2, 2)
plt.scatter(y_true_test, y_pred_test, alpha=0.6, color='green')
plt.plot([min(y_true_test), max(y_true_test)], [min(y_true_test), max(y_true_test)], 'r--', label='Perfect Prediction')
plt.xlabel('True PCE')
plt.ylabel('Predicted PCE')
plt.title(f'PCE Prediction (R²={r2:.3f}, RMSE={rmse:.3f})')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. 误差分布
plt.figure(figsize=(8, 5))
errors = np.array(y_pred_test) - np.array(y_true_test)
plt.hist(errors, bins=30, edgecolor='black', alpha=0.7)
plt.xlabel('Prediction Error')
plt.ylabel('Frequency')
plt.title(f'Error Distribution (Mean={errors.mean():.3f}, Std={errors.std():.3f})')
plt.grid(True)
plt.show()
# ==================== 特征分析 ====================
print("\n🔍 分析语义嵌入...")

def collect_embeddings(model, loader):
    """收集所有样本的嵌入向量"""
    model.eval()
    donor_embs = []
    acceptor_embs = []

    with torch.no_grad():
        for batch in loader:
            # 获取中间层的输出
            donor_outputs = model.encoder(
                input_ids=batch["d_input_ids"],
                attention_mask=batch["d_mask"]
            )
            acceptor_outputs = model.encoder(
                input_ids=batch["a_input_ids"],
                attention_mask=batch["a_mask"]
            )

            donor_cls = donor_outputs.last_hidden_state[:, 0, :]
            acceptor_cls = acceptor_outputs.last_hidden_state[:, 0, :]

            donor_embs.append(donor_cls)
            acceptor_embs.append(acceptor_cls)

    return torch.cat(donor_embs, dim=0), torch.cat(acceptor_embs, dim=0)


# 收集嵌入
donor_embs, acceptor_embs = collect_embeddings(model, train_loader)

print(f"📊 供体嵌入形状: {donor_embs.shape}")
print(f"📊 受体嵌入形状: {acceptor_embs.shape}")

# 统计信息
print(f"\n📈 嵌入统计:")
print(f"   供体 - 均值: {donor_embs.mean():.4f}, 标准差: {donor_embs.std():.4f}")
print(f"   受体 - 均值: {acceptor_embs.mean():.4f}, 标准差: {acceptor_embs.std():.4f}")


# 在训练后添加
def analyze_predictions(model, loader, dataset):
    """分析预测误差与特征的关系"""
    model.eval()
    errors = []
    features_list = []

    with torch.no_grad():
        for batch in loader:
            # 获取预测
            preds = model(
                batch["d_input_ids"], batch["d_mask"],
                batch["a_input_ids"], batch["a_mask"]
            )

            # 计算误差
            error = (preds - batch["label"]).abs()
            errors.extend(error.cpu().numpy())

            # 这里可以添加你想分析的特征
            # 比如从dataset中获取原始特征

    return np.array(errors)


# PCA可视化
from sklearn.decomposition import PCA

# 供体PCA
pca_d = PCA(n_components=2)
donor_2d = pca_d.fit_transform(donor_embs.cpu().numpy())

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(donor_2d[:, 0], donor_2d[:, 1], s=5, alpha=0.5, c='blue')
plt.xlabel(f'PC1 ({pca_d.explained_variance_ratio_[0]:.2%})')
plt.ylabel(f'PC2 ({pca_d.explained_variance_ratio_[1]:.2%})')
plt.title('Donor Embeddings (PCA)')
plt.grid(True)

# 受体PCA
pca_a = PCA(n_components=2)
acceptor_2d = pca_a.fit_transform(acceptor_embs.cpu().numpy())

plt.subplot(1, 2, 2)
plt.scatter(acceptor_2d[:, 0], acceptor_2d[:, 1], s=5, alpha=0.5, c='red')
plt.xlabel(f'PC1 ({pca_a.explained_variance_ratio_[0]:.2%})')
plt.ylabel(f'PC2 ({pca_a.explained_variance_ratio_[1]:.2%})')
plt.title('Acceptor Embeddings (PCA)')
plt.grid(True)

plt.tight_layout()
plt.show()

# 用t-SNE看嵌入与PCE的关系
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# 收集所有标签
all_labels = []
for batch in train_loader:
    all_labels.extend(batch["label"].cpu().numpy())
all_labels = np.array(all_labels)

# t-SNE降维
tsne = TSNE(n_components=2, random_state=42)
emb_2d = tsne.fit_transform(donor_embs.cpu().numpy())

# 用颜色表示PCE高低
plt.figure(figsize=(10, 8))
scatter = plt.scatter(emb_2d[:, 0], emb_2d[:, 1],
                      c=all_labels, cmap='viridis',
                      s=20, alpha=0.6)
plt.colorbar(scatter, label='PCE')
plt.title('Donor Embeddings Colored by PCE (t-SNE)')
plt.show()

print("\n🎉 所有任务完成！")
