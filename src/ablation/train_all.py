import os
import pickle
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import random
from rdkit import Chem
from rdkit.Chem import Descriptors

# 获取项目根目录绝对路径
current_file = os.path.abspath(__file__)
ablation_dir = os.path.dirname(current_file)
src_dir = os.path.dirname(ablation_dir)
project_root = os.path.dirname(src_dir)

# 导入 dataset && totalDatabase
sys.path.append(project_root)
data_path = os.path.join(project_root, "data", "totalDatabase.csv")

from src.features.feature_structure import smiles_to_graph, GNN, PairModel
from src.features.feature_property import PropertyEncoder


# 忽略警告
import warnings

warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

# 移除代理设置，直接连接Hugging Face
# os.environ["http_proxy"] = "http://127.0.0.1:7890"
# os.environ["https_proxy"] = "http://127.0.0.1:7890"

# 从dataset.py中复制的辅助函数
def feature_calc(smiles):
    # 创建分子对象
    mol = Chem.MolFromSmiles(smiles)
    # 检测是否创建成功
    if mol is None:
        # print(f"⚠️Warning: 无法从无效的SMILES中创建分子: {smiles}")
        # 对无效SMILES使用默认全0值
        return {
            "mw": 0.0,
            "atom_num": 0,
            "aromatic_ring_num": 0,
            "has_hydroxyl": False
        }
    # 对于正确SMILES进行分析
    features = {}
    features["mw"] = Descriptors.MolWt(mol)  # molecular_weight 分子重量
    features["atom_num"] = mol.GetNumAtoms()  # 原子数
    features["aromatic_ring_num"] = Chem.Lipinski.NumAromaticRings(mol)  # 环数
    features["has_hydroxyl"] = any(
        atom.GetSymbol() == "O" and atom.GetDegree() == 1
        for atom in mol.GetAtoms()
    )  # 是否有官能团羟基

    return features


# func: 数值->语义等级
def size_level(mw):
    if mw < 250:
        return "small"
    elif mw < 500:
        return "medium"
    else:
        return "large"


def aromatic_level(ring_num):
    if ring_num == 0:
        return "none"
    elif ring_num <= 2:
        return "low"
    else:
        return "high"


# 计算分位数阈值
def compute_quantiles(df, col):
    return {
        "low": df[col].quantile(0.33),
        "high": df[col].quantile(0.66)
    }


# 根据分位数判断分子特征等级
def bucketize(value, q):
    if value <= q["low"]:
        return "low"
    elif value >= q["high"]:
        return "high"
    else:
        return "medium"


# 多模态数据集类
class MultiModalDataset(torch.utils.data.Dataset):
    def __init__(self, df, smiles_to_graph=None, property_encoder=None, tokenizer=None, num=0, cache_path=None):
        """
        num: 模态组合类型
        0: 三模态（结构+性质+语义）
        1: 结构模态
        2: 性质模态
        3: 语义模态
        4: 结构+性质双模态
        5: 结构+语义双模态
        6: 性质+语义双模态
        """
        self.df = df
        self.smiles_to_graph = smiles_to_graph
        self.property_encoder = property_encoder
        self.tokenizer = tokenizer
        self.num = num
        self.cache_path = cache_path
        self.data = []

        # 结构模态缓存
        if self.num in [0, 1, 4, 5]:
            # 1-如果缓存文件存在，直接加载
            if cache_path and os.path.exists(cache_path):
                print(f"从缓存加载: {cache_path}")
                with open(cache_path, 'rb') as f:
                    self.data = pickle.load(f)
                print(f"加载了 {len(self.data)} 个样本")
                # 加载缓存时，确保df的长度与data一致
                self.df = self.df.iloc[:len(self.data)].reset_index(drop=True)
            else:
                # 2.1-否则，预处理并保存
                print("预处理分子图...")
                valid_indices = []
                for i, row in df.iterrows():
                    try:
                        donor = smiles_to_graph(row["SMILES-D"])
                        acceptor = smiles_to_graph(row["SMILES-A"])
                        y = row["PCE_normalized"] if "PCE_normalized" in row else row["PCE"]
                        self.data.append((donor, acceptor, y))
                        valid_indices.append(i)
                    except Exception as e:
                        print(f"⚠️ 跳过无效SMILES: {e}")
                        continue
                # 2.2-保存到文件，下次直接使用
                if cache_path:
                    with open(cache_path, 'wb') as f:
                        pickle.dump(self.data, f)
                    print(f"缓存保存到: {cache_path}")
                # 2.3-更新df为仅包含有效样本
                if len(valid_indices) > 0:
                    self.df = df.iloc[valid_indices].reset_index(drop=True)
                    print(f"有效样本数: {len(self.data)}")
                else:
                    print("❌ 没有有效样本，将使用空数据")

        # 语义模态相关
        if self.num in [0, 3, 5, 6]:
            self.max_length = 128
            self.numeric_cols = [
                "VOC", "JSC", "FF",
                "HOMO-D", "LUMO-D", "HL-D", "DM-D", "Volume-D",
                "HOMO-A", "LUMO-A", "DM-A", "Polarility-A", "Volume-A"
            ]
            self.means = self.df[self.numeric_cols].mean()
            self.stds = self.df[self.numeric_cols].std()

            # 初始化器件级特征等级分位数
            self.quantiles = {
                "VOC": compute_quantiles(self.df, "VOC"),
                "JSC": compute_quantiles(self.df, "JSC"),
                "FF": compute_quantiles(self.df, "FF")
            }
            # 初始化供体级特征等级分位数
            for col in ["HOMO-D", "LUMO-D", "HL-D", "DM-D", "Volume-D"]:
                self.quantiles[col] = compute_quantiles(self.df, col)
            # 初始化受体级特征等级分位数
            for col in ["LUMO-A", "Polarility-A", "Volume-A"]:
                self.quantiles[col] = compute_quantiles(self.df, col)

    def __len__(self):
        # 对于结构模态，返回data的长度，因为可能有无效SMILES被过滤
        if self.num in [0, 1, 4, 5] and len(self.data) > 0:
            return len(self.data)
        return len(self.df)

    def __getitem__(self, idx):
        # 确保idx不超出范围
        if self.num in [0, 1, 4, 5] and len(self.data) > 0:
            if idx >= len(self.data):
                raise IndexError(f"索引 {idx} 超出范围，数据长度为 {len(self.data)}")
            # 从data中获取结构模态数据
            donor_graph, acceptor_graph, y = self.data[idx]
            # 获取对应的行数据
            row = self.df.iloc[idx]
        else:
            row = self.df.iloc[idx]
            y = row['PCE_normalized'] if 'PCE_normalized' in row else row['PCE']

        # 2. 性质模态
        if self.num in [0, 2, 4, 6]:
            try:
                prop_features = self.property_encoder.encode(row)
            except Exception as e:
                print(f"⚠️ 处理性质特征时出错: {e}")
                return None

        # 3. 语义模态
        if self.num in [0, 3, 5, 6]:
            try:
                # 供体语义
                donor_smiles = row['SMILES-D']
                donor_features = feature_calc(donor_smiles)
                donor_role_token = "This molecule acts as a donor."
                donor_word = donor_role_token + self.word_template(donor_features, row, "donor")
                donor_encoding = self.tokenizer(
                    donor_word,
                    padding='max_length',
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors='pt'
                )

                # 受体语义
                acceptor_smiles = row['SMILES-A']
                acceptor_features = feature_calc(acceptor_smiles)
                acceptor_role_token = "This molecule acts as an acceptor."
                acceptor_word = acceptor_role_token + self.word_template(acceptor_features, row, "acceptor")
                acceptor_encoding = self.tokenizer(
                    acceptor_word,
                    padding='max_length',
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors='pt'
                )
            except Exception as e:
                print(f"⚠️ 处理语义特征时出错: {e}")
                return None

        # 根据num返回不同的内容
        if self.num == 0:  # 三模态
            return {
                'donor_graph': donor_graph,
                'acceptor_graph': acceptor_graph,
                'prop_features': prop_features,
                'donor_input_ids': donor_encoding['input_ids'].squeeze(0),
                'donor_attention_mask': donor_encoding['attention_mask'].squeeze(0),
                'acceptor_input_ids': acceptor_encoding['input_ids'].squeeze(0),
                'acceptor_attention_mask': acceptor_encoding['attention_mask'].squeeze(0),
                'label': y
            }
        elif self.num == 1:  # 结构模态
            return donor_graph, acceptor_graph, y
        elif self.num == 2:  # 性质模态
            return prop_features, y
        elif self.num == 3:  # 语义模态
            return {
                "d_input_ids": donor_encoding['input_ids'].squeeze(0),
                "d_mask": donor_encoding['attention_mask'].squeeze(0),
                "a_input_ids": acceptor_encoding['input_ids'].squeeze(0),
                "a_mask": acceptor_encoding['attention_mask'].squeeze(0),
                "label": y
            }
        elif self.num == 4:  # 结构+性质双模态
            return {
                'donor_graph': donor_graph,
                'acceptor_graph': acceptor_graph,
                'prop_features': prop_features,
                'label': y
            }
        elif self.num == 5:  # 结构+语义双模态
            return {
                'donor_graph': donor_graph,
                'acceptor_graph': acceptor_graph,
                'donor_input_ids': donor_encoding['input_ids'].squeeze(0),
                'donor_attention_mask': donor_encoding['attention_mask'].squeeze(0),
                'acceptor_input_ids': acceptor_encoding['input_ids'].squeeze(0),
                'acceptor_attention_mask': acceptor_encoding['attention_mask'].squeeze(0),
                'label': y
            }
        elif self.num == 6:  # 性质+语义双模态
            return {
                'prop_features': prop_features,
                'donor_input_ids': donor_encoding['input_ids'].squeeze(0),
                'donor_attention_mask': donor_encoding['attention_mask'].squeeze(0),
                'acceptor_input_ids': acceptor_encoding['input_ids'].squeeze(0),
                'acceptor_attention_mask': acceptor_encoding['attention_mask'].squeeze(0),
                'label': y
            }

    # 从dataset.py中复制的word_template函数
    def word_template(self, features, row, role):
        """
        features: 从SMILES计算的特征
        row: DataFrame的一行，包含所有数值特征
        role: donor或acceptor
        """
        # 分子级语料库
        SIZE_TEXTS = {
            "small": [
                "The molecule is small in size.",
                "This is a compact organic molecule."
            ],
            "medium": [
                "The molecule has a medium molecular scale.",
                "This molecule exhibits moderate molecular size."
            ],
            "large": [
                "The molecule is relatively large.",
                "This is a large-sized organic molecule."
            ]
        }
        AROMATIC_TEXTS = {
            "none": [
                "The molecule is fully non-aromatic.",
                "No aromatic system is present in the structure."
            ],
            "low": [
                "The molecule contains limited aromatic character.",
                "Only a small aromatic fragment is present."
            ],
            "high": [
                "The molecule contains dominant aromatic systems.",
                "Aromatic rings form the core of the molecular backbone."
            ]
        }
        # 器件级语料库
        VOC_TEXTS = {
            "low": [
                "The device exhibits a relatively low open-circuit voltage.",
                "The open-circuit voltage of the device is limited."
            ],
            "medium": [
                "The device shows a moderate open-circuit voltage.",
                "An average open-circuit voltage is observed."
            ],
            "high": [
                "The device achieves a high open-circuit voltage.",
                "A high open-circuit voltage is obtained, indicating favorable energy level alignment."
            ]
        }
        JSC_TEXTS = {
            "low": [
                "The short-circuit current density is relatively low.",
                "Limited photocurrent generation is observed."
            ],
            "medium": [
                "The device shows a moderate short-circuit current density.",
                "An average level of photocurrent is generated."
            ],
            "high": [
                "The device exhibits a high short-circuit current density.",
                "Efficient charge generation leads to a high photocurrent."
            ]
        }
        FF_TEXTS = {
            "low": [
                "The fill factor of the device is relatively low.",
                "Significant charge recombination limits the fill factor."
            ],
            "medium": [
                "The device exhibits a moderate fill factor.",
                "Balanced charge transport leads to an average fill factor."
            ],
            "high": [
                "A high fill factor is obtained.",
                "Efficient charge extraction results in a high fill factor."
            ]
        }
        # 供体级语料库
        HOMO_D_TEXTS = {
            "low": [
                "The donor has a shallow HOMO level.",
                "A relatively shallow HOMO level is present in the donor."
            ],
            "medium": [
                "The donor exhibits a moderately deep HOMO level.",
                "The HOMO level of the donor is at an intermediate depth."
            ],
            "high": [
                "The donor has a deep-lying HOMO level.",
                "A relatively deep HOMO level is observed for the donor."
            ]
        }
        LUMO_D_TEXTS = {
            "low": [
                "The donor shows a low-lying LUMO level.",
                "The LUMO level of the donor is relatively low."
            ],
            "medium": [
                "The donor exhibits a moderate LUMO level.",
                "An intermediate LUMO level is observed for the donor."
            ],
            "high": [
                "The donor has a high-lying LUMO level.",
                "The LUMO level of the donor is relatively elevated."
            ]
        }
        HL_D_TEXTS = {
            "low": [
                "The donor has a narrow HOMO–LUMO gap.",
                "A small bandgap is observed for the donor."
            ],
            "medium": [
                "The donor exhibits a moderate bandgap.",
                "An intermediate HOMO–LUMO gap is present."
            ],
            "high": [
                "The donor has a wide HOMO–LUMO gap.",
                "A large bandgap characterizes the donor."
            ]
        }
        DM_D_TEXTS = {
            "low": [
                "The donor molecule exhibits low dipole moment.",
                "Weak molecular polarity is observed in the donor."
            ],
            "medium": [
                "The donor has a moderate dipole moment.",
                "An intermediate molecular polarity is present."
            ],
            "high": [
                "The donor exhibits a strong dipole moment.",
                "High molecular polarity characterizes the donor."
            ]
        }
        VOLUME_D_TEXTS = {
            "low": [
                "The donor molecule has a compact molecular volume.",
                "A small molecular volume is observed for the donor."
            ],
            "medium": [
                "The donor exhibits a moderate molecular volume.",
                "An intermediate molecular size is present."
            ],
            "high": [
                "The donor has a large molecular volume.",
                "The molecular structure of the donor is relatively bulky."
            ]
        }
        # 受体级语料库
        LUMO_A_TEXTS = {
            "low": [
                "The acceptor exhibits a low-lying LUMO level.",
                "A deep LUMO level facilitates electron acceptance."
            ],
            "medium": [
                "The acceptor shows a moderate LUMO level.",
                "An intermediate electron affinity is observed."
            ],
            "high": [
                "The acceptor has a high-lying LUMO level.",
                "The LUMO level of the acceptor is relatively elevated."
            ]
        }
        POLARITY_A_TEXTS = {
            "low": [
                "The acceptor exhibits weak molecular polarity.",
                "Low polarity characterizes the acceptor molecule."
            ],
            "medium": [
                "The acceptor has moderate molecular polarity.",
                "An intermediate polarity is observed."
            ],
            "high": [
                "The acceptor exhibits strong molecular polarity.",
                "High polarity facilitates charge separation."
            ]
        }
        VOLUME_A_TEXTS = {
            "low": [
                "The acceptor molecule has a compact molecular structure.",
                "A small molecular volume characterizes the acceptor."
            ],
            "medium": [
                "The acceptor exhibits a moderate molecular volume.",
                "An intermediate molecular size is present."
            ],
            "high": [
                "The acceptor has a bulky molecular structure.",
                "A large molecular volume is observed for the acceptor."
            ]
        }

        text = []
        # 计算分子级种类
        size_cat = size_level(features["mw"])
        aromatic_cat = aromatic_level(features["aromatic_ring_num"])
        # 根据种类随机选句子
        size_text = random.choice(SIZE_TEXTS[size_cat])
        text.append(size_text)
        aromatic_text = random.choice(AROMATIC_TEXTS[aromatic_cat])
        text.append(aromatic_text)
        if features["has_hydroxyl"]:
            text.append("It contains a hydroxyl group.")
        else:
            text.append("It does not contain a hydroxyl group.")

        # 器件级语料选择
        for col, template in [
            ("VOC", VOC_TEXTS),
            ("JSC", JSC_TEXTS),
            ("FF", FF_TEXTS)
        ]:
            bucket = bucketize(row[col], self.quantiles[col])
            text.append(random.choice(template[bucket]))

        # 供受体语料选择
        if role == "donor":
            mapping = {
                "HOMO-D": HOMO_D_TEXTS,
                "LUMO-D": LUMO_D_TEXTS,
                "HL-D": HL_D_TEXTS,
                "DM-D": DM_D_TEXTS,
                "Volume-D": VOLUME_D_TEXTS
            }
        else:
            mapping = {
                "LUMO-A": LUMO_A_TEXTS,
                "Polarility-A": POLARITY_A_TEXTS,
                "Volume-A": VOLUME_A_TEXTS
            }
        for col, template in mapping.items():
            bucket = bucketize(row[col], self.quantiles[col])
            text.append(random.choice(template[bucket]))

        return " ".join(text)


# 多模态数据加载器的collate函数
def collate_fn(batch, num=0):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    if num == 0:  # 三模态
        # 结构模态
        donor_list = [item['donor_graph'] for item in batch]
        acceptor_list = [item['acceptor_graph'] for item in batch]

        donor_batch = Batch.from_data_list(donor_list)
        acceptor_batch = Batch.from_data_list(acceptor_list)

        # 性质模态
        prop_features = torch.stack([torch.tensor(item['prop_features'], dtype=torch.float) for item in batch])

        # 语义模态
        donor_input_ids = torch.stack([item['donor_input_ids'] for item in batch])
        donor_attention_mask = torch.stack([item['donor_attention_mask'] for item in batch])
        acceptor_input_ids = torch.stack([item['acceptor_input_ids'] for item in batch])
        acceptor_attention_mask = torch.stack([item['acceptor_attention_mask'] for item in batch])

        # 标签
        y = torch.tensor([item['label'] for item in batch], dtype=torch.float)

        return (
            donor_batch, acceptor_batch,
            prop_features,
            donor_input_ids, donor_attention_mask,
            acceptor_input_ids, acceptor_attention_mask,
            y
        )
    elif num == 1:  # 结构模态
        donor_graphs, acceptor_graphs, ys = zip(*batch)
        donor_batch = Batch.from_data_list(donor_graphs)
        acceptor_batch = Batch.from_data_list(acceptor_graphs)
        y = torch.tensor(ys, dtype=torch.float)
        return donor_batch, acceptor_batch, y
    elif num == 2:  # 性质模态
        prop_features, ys = zip(*batch)
        prop_features = torch.stack([torch.tensor(f, dtype=torch.float) for f in prop_features])
        y = torch.tensor(ys, dtype=torch.float)
        return prop_features, y
    elif num == 3:  # 语义模态
        d_input_ids = torch.stack([item['d_input_ids'] for item in batch])
        d_mask = torch.stack([item['d_mask'] for item in batch])
        a_input_ids = torch.stack([item['a_input_ids'] for item in batch])
        a_mask = torch.stack([item['a_mask'] for item in batch])
        y = torch.tensor([item['label'] for item in batch], dtype=torch.float)
        return d_input_ids, d_mask, a_input_ids, a_mask, y
    elif num == 4:  # 结构+性质双模态
        donor_graphs = [item['donor_graph'] for item in batch]
        acceptor_graphs = [item['acceptor_graph'] for item in batch]
        donor_batch = Batch.from_data_list(donor_graphs)
        acceptor_batch = Batch.from_data_list(acceptor_graphs)
        prop_features = torch.stack([torch.tensor(item['prop_features'], dtype=torch.float) for item in batch])
        y = torch.tensor([item['label'] for item in batch], dtype=torch.float)
        return donor_batch, acceptor_batch, prop_features, y
    elif num == 5:  # 结构+语义双模态
        donor_graphs = [item['donor_graph'] for item in batch]
        acceptor_graphs = [item['acceptor_graph'] for item in batch]
        donor_batch = Batch.from_data_list(donor_graphs)
        acceptor_batch = Batch.from_data_list(acceptor_graphs)
        donor_input_ids = torch.stack([item['donor_input_ids'] for item in batch])
        donor_attention_mask = torch.stack([item['donor_attention_mask'] for item in batch])
        acceptor_input_ids = torch.stack([item['acceptor_input_ids'] for item in batch])
        acceptor_attention_mask = torch.stack([item['acceptor_attention_mask'] for item in batch])
        y = torch.tensor([item['label'] for item in batch], dtype=torch.float)
        return donor_batch, acceptor_batch, donor_input_ids, donor_attention_mask, acceptor_input_ids, acceptor_attention_mask, y
    elif num == 6:  # 性质+语义双模态
        prop_features = torch.stack([torch.tensor(item['prop_features'], dtype=torch.float) for item in batch])
        donor_input_ids = torch.stack([item['donor_input_ids'] for item in batch])
        donor_attention_mask = torch.stack([item['donor_attention_mask'] for item in batch])
        acceptor_input_ids = torch.stack([item['acceptor_input_ids'] for item in batch])
        acceptor_attention_mask = torch.stack([item['acceptor_attention_mask'] for item in batch])
        y = torch.tensor([item['label'] for item in batch], dtype=torch.float)
        return prop_features, donor_input_ids, donor_attention_mask, acceptor_input_ids, acceptor_attention_mask, y


# 多模态融合模型
class MultiModalModel(nn.Module):
    def __init__(self, gnn, chemberta, hidden_dim=128):
        super().__init__()

        # 1. 结构模态子模型
        self.struct_model = PairModel(gnn, hidden_dim=hidden_dim)

        # 2. 性质模态子模型
        self.prop_model = nn.Sequential(
            nn.Linear(13, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim)
        )

        # 3. 语义模态子模型
        self.chemberta = chemberta
        self.semantic_fc = nn.Linear(1536, hidden_dim)

        # 4. 融合层
        # 调整融合层输入维度，考虑struct_feature是标量（1维），prop_feature和semantic_feature是hidden_dim维
        self.fusion = nn.Sequential(
            nn.Linear(1 + hidden_dim * 2, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, donor_batch, acceptor_batch, prop_features,
                donor_input_ids, donor_attention_mask,
                acceptor_input_ids, acceptor_attention_mask):
        # 1. 结构模态特征
        struct_feature = self.struct_model(donor_batch, acceptor_batch)

        # 2. 性质模态特征
        prop_feature = self.prop_model(prop_features)

        # 3. 语义模态特征
        donor_outputs = self.chemberta(input_ids=donor_input_ids, attention_mask=donor_attention_mask)
        acceptor_outputs = self.chemberta(input_ids=acceptor_input_ids, attention_mask=acceptor_attention_mask)
        donor_cls = donor_outputs.last_hidden_state[:, 0, :]
        acceptor_cls = acceptor_outputs.last_hidden_state[:, 0, :]
        semantic_feature = torch.cat([donor_cls, acceptor_cls], dim=1)
        semantic_feature = self.semantic_fc(semantic_feature)

        # 4. 融合特征
        # 确保所有特征都是二维张量
        struct_feature = struct_feature.unsqueeze(1)  # 变为 [batch_size, 1]
        # 直接拼接三个二维张量
        fused_feature = torch.cat([struct_feature, prop_feature, semantic_feature], dim=1)

        # 5. 预测
        output = self.fusion(fused_feature).squeeze(1)

        return output


# 验证函数
def evaluate(model, loader, device, num=0):
    model.eval()

    preds = []
    targets = []

    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue

            # 根据num处理不同的batch格式
            if num == 0:  # 三模态
                donor_batch, acceptor_batch, prop_features, donor_input_ids, donor_attention_mask, acceptor_input_ids, acceptor_attention_mask, y = batch

                donor_batch = donor_batch.to(device)
                acceptor_batch = acceptor_batch.to(device)
                prop_features = prop_features.to(device)
                donor_input_ids = donor_input_ids.to(device)
                donor_attention_mask = donor_attention_mask.to(device)
                acceptor_input_ids = acceptor_input_ids.to(device)
                acceptor_attention_mask = acceptor_attention_mask.to(device)
                y = y.to(device)

                pred = model(donor_batch, acceptor_batch, prop_features, donor_input_ids, donor_attention_mask,
                             acceptor_input_ids, acceptor_attention_mask)
            elif num == 1:  # 结构模态
                donor_batch, acceptor_batch, y = batch

                donor_batch = donor_batch.to(device)
                acceptor_batch = acceptor_batch.to(device)
                y = y.to(device)

                pred = model(donor_batch, acceptor_batch)
            elif num == 2:  # 性质模态
                prop_features, y = batch

                prop_features = prop_features.to(device)
                y = y.to(device)

                pred = model(prop_features).squeeze(1)
            elif num == 3:  # 语义模态
                d_input_ids, d_mask, a_input_ids, a_mask, y = batch

                d_input_ids = d_input_ids.to(device)
                d_mask = d_mask.to(device)
                a_input_ids = a_input_ids.to(device)
                a_mask = a_mask.to(device)
                y = y.to(device)

                pred = model(d_input_ids, d_mask, a_input_ids, a_mask)
            elif num == 4:  # 结构+性质双模态
                donor_batch, acceptor_batch, prop_features, y = batch

                donor_batch = donor_batch.to(device)
                acceptor_batch = acceptor_batch.to(device)
                prop_features = prop_features.to(device)
                y = y.to(device)

                pred = model(donor_batch, acceptor_batch, prop_features)
            elif num == 5:  # 结构+语义双模态
                donor_batch, acceptor_batch, donor_input_ids, donor_attention_mask, acceptor_input_ids, acceptor_attention_mask, y = batch

                donor_batch = donor_batch.to(device)
                acceptor_batch = acceptor_batch.to(device)
                donor_input_ids = donor_input_ids.to(device)
                donor_attention_mask = donor_attention_mask.to(device)
                acceptor_input_ids = acceptor_input_ids.to(device)
                acceptor_attention_mask = acceptor_attention_mask.to(device)
                y = y.to(device)

                pred = model(donor_batch, acceptor_batch, donor_input_ids, donor_attention_mask, acceptor_input_ids,
                             acceptor_attention_mask)
            elif num == 6:  # 性质+语义双模态
                prop_features, donor_input_ids, donor_attention_mask, acceptor_input_ids, acceptor_attention_mask, y = batch

                prop_features = prop_features.to(device)
                donor_input_ids = donor_input_ids.to(device)
                donor_attention_mask = donor_attention_mask.to(device)
                acceptor_input_ids = acceptor_input_ids.to(device)
                acceptor_attention_mask = acceptor_attention_mask.to(device)
                y = y.to(device)

                pred = model(prop_features, donor_input_ids, donor_attention_mask, acceptor_input_ids,
                             acceptor_attention_mask)

            preds.append(pred.cpu())
            targets.append(y.cpu())

    if len(preds) == 0 or len(targets) == 0:
        return float('inf'), float('inf'), -float('inf'), [], []

    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()

    # 检查是否有NaN或无穷大值
    if np.isnan(preds).any() or np.isinf(preds).any() or np.isnan(targets).any() or np.isinf(targets).any():
        return float('inf'), float('inf'), -float('inf'), preds, targets

    # 指标
    rmse = ((preds - targets) ** 2).mean() ** 0.5
    mae = abs(preds - targets).mean()
    r2 = r2_score(targets, preds)

    return rmse, mae, r2, preds, targets


# 训练日志
class TrainingLogger:
    def __init__(self):
        self.history = {'epoch': [], 'loss': [], 'lr': [], 'time': []}
        self.start_time = time.time()

    def log(self, epoch, loss, lr):
        elapsed = time.time() - self.start_time
        self.history['epoch'].append(epoch)
        self.history['loss'].append(loss)
        self.history['lr'].append(lr)
        self.history['time'].append(elapsed)

    def save(self, path='training_history_all.json'):
        with open(path, 'w') as f:
            json.dump(self.history, f)
        print(f"训练历史已保存到 {path}")


def main(num=0):
    """
    num: 模态组合类型
    0: 三模态（结构+性质+语义）
    1: 结构模态
    2: 性质模态
    3: 语义模态
    4: 结构+性质双模态
    5: 结构+语义双模态
    6: 性质+语义双模态
    """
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

    # 初始化编码器和模型
    property_encoder = None
    tokenizer = None
    gnn = None
    chemberta = None
    model = None

    # 根据num初始化不同的组件
    if num in [0, 1, 4, 5]:
        # 结构模态需要的组件
        gnn = GNN(
            node_dim=7,
            edge_dim=5,
            hidden_dim=128,
            out_dim=128
        )

    if num in [0, 2, 4, 6]:
        # 性质模态需要的组件
        property_encoder = PropertyEncoder()
        property_encoder.fit(train_df)

    if num in [0, 3, 5, 6]:
        # 语义模态需要的组件
        # 尝试加载tokenizer，添加错误处理
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                "seyonec/ChemBERTa-zinc-base-v1",
                force_download=False,  # 优先使用缓存
                local_files_only=False  # 允许从网络下载
            )
            print("✅ 成功加载ChemBERTa tokenizer")
        except Exception as e:
            print(f"⚠️ 加载tokenizer失败: {e}")
            print("🔄 尝试使用本地缓存...")
            # 尝试使用本地缓存
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    "seyonec/ChemBERTa-zinc-base-v1",
                    local_files_only=True
                )
                print("✅ 从本地缓存加载tokenizer成功")
            except Exception as e2:
                print(f"❌ 本地缓存也失败: {e2}")
                print("📋 请确保您已下载ChemBERTa模型或有网络连接")
                return

        # 尝试加载ChemBERTa模型，添加错误处理
        try:
            chemberta = AutoModel.from_pretrained(
                "seyonec/ChemBERTa-zinc-base-v1",
                force_download=False,  # 优先使用缓存
                local_files_only=False  # 允许从网络下载
            )
            print("✅ 成功加载ChemBERTa模型")
        except Exception as e:
            print(f"⚠️ 加载ChemBERTa模型失败: {e}")
            print("🔄 尝试使用本地缓存...")
            # 尝试使用本地缓存
            try:
                chemberta = AutoModel.from_pretrained(
                    "seyonec/ChemBERTa-zinc-base-v1",
                    local_files_only=True
                )
                print("✅ 从本地缓存加载ChemBERTa模型成功")
            except Exception as e2:
                print(f"❌ 本地缓存也失败: {e2}")
                print("📋 请确保您已下载ChemBERTa模型或有网络连接")
                return

    # 创建数据集
    train_dataset = MultiModalDataset(train_df, smiles_to_graph, property_encoder, tokenizer, num, cache_path='cache_train.pkl')
    val_dataset = MultiModalDataset(val_df, smiles_to_graph, property_encoder, tokenizer, num, cache_path='cache_val.pkl')

    # 创建数据加载器
    # 使用lambda函数传递num参数给collate_fn
    train_loader = DataLoader(
        train_dataset,
        # batch_size=32 if num != 3 else 8,  # 语义模态batch size更小
        batch_size=32,
        shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, num),
        # collate_fn=collate_fn,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        # batch_size=32 if num != 3 else 8,
        batch_size=32,
        shuffle=False,
        collate_fn=lambda batch: collate_fn(batch, num),
        # collate_fn=collate_fn,
        num_workers=0
    )

    # 根据num初始化不同的模型
    if num == 0:  # 三模态
        model = MultiModalModel(gnn, chemberta, hidden_dim=128).to(device)
    elif num == 1:  # 结构模态
        model = PairModel(gnn, hidden_dim=128).to(device)
    elif num == 2:  # 性质模态
        model = nn.Sequential(
            nn.Linear(13, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        ).to(device)
    elif num == 3:  # 语义模态
        class SemanticMLP(nn.Module):
            def __init__(self, chemberta):
                super().__init__()
                self.encoder = chemberta
                # 增加模型深度和dropout以提高性能
                self.regressor = nn.Sequential(
                    nn.Linear(1536, 512),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Linear(128, 1)
                )
            
            def forward(self, d_input_ids, d_mask, a_input_ids, a_mask):
                # 冻结编码器参数，只训练回归头
                with torch.no_grad():
                    donor_outputs = self.encoder(input_ids=d_input_ids, attention_mask=d_mask)
                    acceptor_outputs = self.encoder(input_ids=a_input_ids, attention_mask=a_mask)
                donor_cls = donor_outputs.last_hidden_state[:, 0, :]
                acceptor_cls = acceptor_outputs.last_hidden_state[:, 0, :]
                fused = torch.cat([donor_cls, acceptor_cls], dim=1)
                out = self.regressor(fused).squeeze(1)
                return out
        model = SemanticMLP(chemberta).to(device)
        # 冻结编码器参数
        for param in model.encoder.parameters():
            param.requires_grad = False
    elif num == 4:  # 结构+性质双模态
        class StructPropModel(nn.Module):
            def __init__(self, gnn, hidden_dim=128):
                super().__init__()
                self.struct_model = PairModel(gnn, hidden_dim=hidden_dim)
                self.prop_model = nn.Sequential(
                    nn.Linear(13, 32),
                    nn.ReLU(),
                    nn.Linear(32, 64),
                    nn.ReLU(),
                    nn.Linear(64, hidden_dim)
                )
                # 调整融合层输入维度，考虑struct_feature是标量（1维）和prop_feature是hidden_dim维
                self.fusion = nn.Sequential(
                    nn.Linear(1 + hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 1)
                )

            def forward(self, donor_batch, acceptor_batch, prop_features):
                struct_feature = self.struct_model(donor_batch, acceptor_batch)
                prop_feature = self.prop_model(prop_features)
                # 确保struct_feature是二维张量
                struct_feature = struct_feature.unsqueeze(1)  # 变为 [batch_size, 1]
                # 直接拼接两个二维张量
                fused = torch.cat([struct_feature, prop_feature], dim=1)
                return self.fusion(fused).squeeze(1)

        model = StructPropModel(gnn, hidden_dim=128).to(device)
    elif num == 5:  # 结构+语义双模态
        class StructSemanticModel(nn.Module):
            def __init__(self, gnn, chemberta, hidden_dim=128):
                super().__init__()
                self.struct_model = PairModel(gnn, hidden_dim=hidden_dim)
                self.chemberta = chemberta
                self.semantic_fc = nn.Linear(1536, hidden_dim)
                # 调整融合层输入维度，考虑struct_feature是标量（1维）和semantic_feature是hidden_dim维
                self.fusion = nn.Sequential(
                    nn.Linear(1 + hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 1)
                )

            def forward(self, donor_batch, acceptor_batch, donor_input_ids, donor_attention_mask, acceptor_input_ids,
                        acceptor_attention_mask):
                struct_feature = self.struct_model(donor_batch, acceptor_batch)
                donor_outputs = self.chemberta(input_ids=donor_input_ids, attention_mask=donor_attention_mask)
                acceptor_outputs = self.chemberta(input_ids=acceptor_input_ids, attention_mask=acceptor_attention_mask)
                donor_cls = donor_outputs.last_hidden_state[:, 0, :]
                acceptor_cls = acceptor_outputs.last_hidden_state[:, 0, :]
                semantic_feature = torch.cat([donor_cls, acceptor_cls], dim=1)
                semantic_feature = self.semantic_fc(semantic_feature)
                # 确保struct_feature是二维张量
                struct_feature = struct_feature.unsqueeze(1)  # 变为 [batch_size, 1]
                # 直接拼接两个二维张量
                fused = torch.cat([struct_feature, semantic_feature], dim=1)
                return self.fusion(fused).squeeze(1)

        model = StructSemanticModel(gnn, chemberta, hidden_dim=128).to(device)
    elif num == 6:  # 性质+语义双模态
        class PropSemanticModel(nn.Module):
            def __init__(self, chemberta, hidden_dim=128):
                super().__init__()
                self.prop_model = nn.Sequential(
                    nn.Linear(13, 32),
                    nn.ReLU(),
                    nn.Linear(32, 64),
                    nn.ReLU(),
                    nn.Linear(64, hidden_dim)
                )
                self.chemberta = chemberta
                self.semantic_fc = nn.Linear(1536, hidden_dim)
                self.fusion = nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 1)
                )

            def forward(self, prop_features, donor_input_ids, donor_attention_mask, acceptor_input_ids,
                        acceptor_attention_mask):
                prop_feature = self.prop_model(prop_features)
                donor_outputs = self.chemberta(input_ids=donor_input_ids, attention_mask=donor_attention_mask)
                acceptor_outputs = self.chemberta(input_ids=acceptor_input_ids, attention_mask=acceptor_attention_mask)
                donor_cls = donor_outputs.last_hidden_state[:, 0, :]
                acceptor_cls = acceptor_outputs.last_hidden_state[:, 0, :]
                semantic_feature = torch.cat([donor_cls, acceptor_cls], dim=1)
                semantic_feature = self.semantic_fc(semantic_feature)
                fused = torch.cat([prop_feature.unsqueeze(1), semantic_feature.unsqueeze(1)], dim=1)
                fused = fused.view(fused.size(0), -1)
                return self.fusion(fused).squeeze(1)

        model = PropSemanticModel(chemberta, hidden_dim=128).to(device)

    # 优化器和学习率调度
    if num == 1:  # 结构模态使用更高的学习率
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=200,  # 200轮一个周期
            eta_min=1e-5  # 最低学习率
        )
    elif num == 3:  # 语义模态使用不同的优化器
        # 为语义模态使用更高的学习率，因为我们只训练回归头
        optimizer = torch.optim.AdamW(model.regressor.parameters(), lr=1e-3)
        # 使用更适合小批量的学习率调度
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=20,
            gamma=0.5
        )
    elif num in [0, 5, 6]:  # 包含语义模态的多模态模型
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=200,  # 200轮一个周期
            eta_min=1e-6  # 最低学习率
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=200,  # 200轮一个周期
            eta_min=1e-6  # 最低学习率
        )
    criterion = nn.MSELoss()

    # 训练日志
    logger = TrainingLogger()

    # 训练循环
    num_epochs = 100 if num in [0, 3, 5, 6] else 200
    best_epoch = 0
    best_loss = float('inf')
    best_val_rmse = float('inf')
    best_val_r2 = -float('inf')
    best_combined_score = -float('inf')  # 综合评分
    train_losses = []
    val_losses = []
    val_r2s = []
    epochs_without_improvement = 0
    patience = 30 if num not in [1, 4] else 50  # 结构模态和结构+性质双模态使用更长的早停耐心值

    print(
        f"\n🚀 开始训练{'三模态' if num == 0 else '结构模态' if num == 1 else '性质模态' if num == 2 else '语义模态' if num == 3 else '结构+性质双模态' if num == 4 else '结构+语义双模态' if num == 5 else '性质+语义双模态'}模型...")
    print("=" * 50)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        num_batches = 0

        # 1.训练
        for batch in train_loader:
            if batch is None:
                continue

            # 根据num处理不同的batch格式
            if num == 0:  # 三模态
                donor_batch, acceptor_batch, prop_features, donor_input_ids, donor_attention_mask, acceptor_input_ids, acceptor_attention_mask, y = batch

                donor_batch = donor_batch.to(device, non_blocking=True)
                acceptor_batch = acceptor_batch.to(device, non_blocking=True)
                prop_features = prop_features.to(device, non_blocking=True)
                donor_input_ids = donor_input_ids.to(device, non_blocking=True)
                donor_attention_mask = donor_attention_mask.to(device, non_blocking=True)
                acceptor_input_ids = acceptor_input_ids.to(device, non_blocking=True)
                acceptor_attention_mask = acceptor_attention_mask.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad()
                pred = model(donor_batch, acceptor_batch, prop_features, donor_input_ids, donor_attention_mask,
                             acceptor_input_ids, acceptor_attention_mask)
            elif num == 1:  # 结构模态
                donor_batch, acceptor_batch, y = batch

                donor_batch = donor_batch.to(device, non_blocking=True)
                acceptor_batch = acceptor_batch.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad()
                pred = model(donor_batch, acceptor_batch)
            elif num == 2:  # 性质模态
                prop_features, y = batch

                prop_features = prop_features.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad()
                pred = model(prop_features).squeeze(1)
            elif num == 3:  # 语义模态
                d_input_ids, d_mask, a_input_ids, a_mask, y = batch

                d_input_ids = d_input_ids.to(device, non_blocking=True)
                d_mask = d_mask.to(device, non_blocking=True)
                a_input_ids = a_input_ids.to(device, non_blocking=True)
                a_mask = a_mask.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad()
                pred = model(d_input_ids, d_mask, a_input_ids, a_mask)
            elif num == 4:  # 结构+性质双模态
                donor_batch, acceptor_batch, prop_features, y = batch

                donor_batch = donor_batch.to(device, non_blocking=True)
                acceptor_batch = acceptor_batch.to(device, non_blocking=True)
                prop_features = prop_features.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad()
                pred = model(donor_batch, acceptor_batch, prop_features)
            elif num == 5:  # 结构+语义双模态
                donor_batch, acceptor_batch, donor_input_ids, donor_attention_mask, acceptor_input_ids, acceptor_attention_mask, y = batch

                donor_batch = donor_batch.to(device, non_blocking=True)
                acceptor_batch = acceptor_batch.to(device, non_blocking=True)
                donor_input_ids = donor_input_ids.to(device, non_blocking=True)
                donor_attention_mask = donor_attention_mask.to(device, non_blocking=True)
                acceptor_input_ids = acceptor_input_ids.to(device, non_blocking=True)
                acceptor_attention_mask = acceptor_attention_mask.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad()
                pred = model(donor_batch, acceptor_batch, donor_input_ids, donor_attention_mask, acceptor_input_ids,
                             acceptor_attention_mask)
            elif num == 6:  # 性质+语义双模态
                prop_features, donor_input_ids, donor_attention_mask, acceptor_input_ids, acceptor_attention_mask, y = batch

                prop_features = prop_features.to(device, non_blocking=True)
                donor_input_ids = donor_input_ids.to(device, non_blocking=True)
                donor_attention_mask = donor_attention_mask.to(device, non_blocking=True)
                acceptor_input_ids = acceptor_input_ids.to(device, non_blocking=True)
                acceptor_attention_mask = acceptor_attention_mask.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad()
                pred = model(prop_features, donor_input_ids, donor_attention_mask, acceptor_input_ids,
                             acceptor_attention_mask)

            loss = criterion(pred, y)

            # 反向传播 + 梯度裁剪
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        if num_batches == 0:
            continue

        train_loss = total_loss / num_batches
        train_losses.append(train_loss)
        current_lr = optimizer.param_groups[0]['lr']

        # 2.验证
        rmse, mae, r2, preds, targets = evaluate(model, val_loader, device, num)
        val_losses.append(rmse)
        val_r2s.append(r2)

        # 计算综合评分
        # 归一化训练loss和rmse（越小越好）
        normalized_loss = 1.0 / (1.0 + train_loss)
        normalized_rmse = 1.0 / (1.0 + rmse)
        # 综合评分，平衡训练loss和验证集R²
        combined_score = 0.2 * normalized_loss+ 0.2 * normalized_rmse + 0.6 * r2 

        # 更新学习率
        scheduler.step()
        # 记录日志
        logger.log(epoch, train_loss, current_lr)
        # 打印训练信息
        print(
            f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | LR: {current_lr:.2e} | Val RMSE: {rmse:.4f} | R2: {r2:.4f}")
        # 保存最佳模型（基于综合评分）
        if combined_score > best_combined_score:
            best_epoch = epoch
            best_loss = train_loss
            best_val_r2 = r2
            best_val_rmse = rmse
            best_combined_score = combined_score
            model_name = f'best_model_{"allModal" if num == 0 else "structOnly" if num == 1 else "propOnly" if num == 2 else "wordOnly" if num == 3 else "structProp" if num == 4 else "structWord" if num == 5 else "propWord"}.pth'
            torch.save(model.state_dict(), model_name)
            print(f"  -> Best model saved (Combined Score: {best_combined_score:.4f}, Loss: {best_loss:.4f}, R2: {best_val_r2:.4f})")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            
        # 早停检查
        if epochs_without_improvement >= patience:
            print(f"早停于第 {epoch+1} 轮")
            break

    print(f"\n训练完成！最佳模型（综合评分）:")
    print(f"最佳Epoch: {best_epoch+1}")
    print(f"对应Train Loss: {best_loss:.4f}")
    print(f"对应Val RMSE: {best_val_rmse:.4f}")
    print(f"对应R²: {best_val_r2:.4f}")
    print(f"对应的RMSE（原始PCE尺度）: {best_val_rmse * scaler.scale_[0]:.4f}")

    # 重新评估以获取预测结果用于绘图
    rmse, mae, r2, preds, targets = evaluate(model, val_loader, device, num)

    # 保存历史
    name = "all" if num == 0 else "struct" if num == 1 else "prop" if num == 2 else "word" if num == 3 else "structProp" if num == 4 else "structWord" if num == 5 else "propWord"
    logger.save(f'training_history_{name}.json')

    # loss曲线
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val RMSE")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(
        f"Training Curve ({'Multi-Modal' if num == 0 else 'Structure' if num == 1 else 'Property' if num == 2 else 'Semantic' if num == 3 else 'Structure+Property' if num == 4 else 'Structure+Semantic' if num == 5 else 'Property+Semantic'})")
    plt.grid()
    plt.savefig(f"loss_curve_{name}.png")
    plt.show()

    # 预测vs真实
    if len(preds) > 0 and len(targets) > 0:
        plt.figure(figsize=(6, 6))
        plt.scatter(targets, preds, alpha=0.6)
        plt.xlabel("True PCE")
        plt.ylabel("Predicted PCE")
        plt.title(
            f"Prediction vs True ({'Multi-Modal' if num == 0 else 'Structure' if num == 1 else 'Property' if num == 2 else 'Semantic' if num == 3 else 'Structure+Property' if num == 4 else 'Structure+Semantic' if num == 5 else 'Property+Semantic'})")

        # 理想对角线
        min_val = min(targets.min(), preds.min())
        max_val = max(targets.max(), preds.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--')

        plt.grid()
        plt.savefig(f"scatter_{name}.png")
        plt.show()


if __name__ == "__main__":
    # 默认运行三模态模型
    main(num=3)