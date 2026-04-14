import os
import sys
import torch
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from transformers import AutoTokenizer, AutoModel
from src.dataset import SemanticDataset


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

# 加载预训练模型做翻译器
tokenizer = AutoTokenizer.from_pretrained(
    "seyonec/ChemBERTa-zinc-base-v1"
)

# 加载ChemBERTa本体
chemberta = AutoModel.from_pretrained(
    "seyonec/ChemBERTa-zinc-base-v1"
)

# 划分数据集
train_df = df.sample(frac=0.8, random_state=42)
temp_df = df.drop(train_df.index)
val_df = temp_df.sample(frac=0.5, random_state=42)
test_df = temp_df.drop(val_df.index)

# 加载Dataset
train_dataset = SemanticDataset(train_df, tokenizer)
val_dataset = SemanticDataset(val_df, tokenizer)
test_dataset = SemanticDataset(test_df, tokenizer)

print(train_dataset)

# class SmilesVocab:
#     def __init__(self):
#         self.chars = set()
#         self.char2idx = {}
#         self.idx2char = {}
#
#     def fit(self, smiles_list):
#         for s in smiles_list:
#             for c in s:
#                 self.chars.add(c)
#
#         self.char2idx = {c: i+1 for i, c in enumerate(sorted(self.chars))}
#         self.char2idx["<PAD>"] = 0
#         self.idx2char = {i: c for c, i in self.char2idx.items()}
#
# def encode_smiles(smiles, char2idx, max_len=120):
#     encoded = [char2idx[c] for c in smiles[:max_len]]
#     return encoded + [0] * (max_len - len(encoded))
# class SmilesEncoder(nn.Module):
#     def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
#         super().__init__()
#
#         self.embedding = nn.Embedding(
#             vocab_size,
#             embed_dim,
#             padding_idx=0
#         )
#
#         self.lstm = nn.LSTM(
#             embed_dim,
#             hidden_dim,
#             batch_first=True
#         )
#
#     def forward(self, x):
#         # x: (batch, seq_len)
#         emb = self.embedding(x)
#         _, (h_n, _) = self.lstm(emb)
#         return h_n.squeeze(0)  # (batch, hidden_dim)
#
# class SmilesMLP(nn.Module):
#     def __init__(self, encoder):
#         super().__init__()
#         self.encoder = encoder
#         self.regressor = nn.Sequential(
#             nn.Linear(128, 64),
#             nn.ReLU(),
#             nn.Linear(64, 1)
#         )
#
#     def forward(self, x):
#         h = self.encoder(x)
#         return self.regressor(h).squeeze(1)
