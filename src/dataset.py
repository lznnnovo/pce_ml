import os
import pickle
import random
import pandas as pd
import torch
from torch.utils.data import Dataset
from rdkit import Chem
from rdkit.Chem import Descriptors

'''
基线对照实验 baseline 使用的 feature
'''
# NUMERIC_FEATURES = [
#     "VOC", "JSC", "FF",
#     "HOMO-D", "LUMO-D",
#     "HOMO-A", "LUMO-A",
# ]
NUMERIC_FEATURES = [
    "VOC",
    "JSC",
    "FF",
    # "MW-D",
    "HOMO-D",
    "LUMO-D",
    "HL-D",
    "DM-D",
    # "Polarility-D",
    # "Rot. Bonds-D",
    "Volume-D",
    # "MW-A",
    "HOMO-A",
    "LUMO-A",
    "DM-A",
    "Polarility-A",
    "Volume-A"
]
TARGET = "PCE"


# func: 文件数据加载
def load_data(csv_path):
    df = pd.read_csv(csv_path)
    return df


'''
结构模态 传入SMILES编码与函数，输出供受体分子图
'''
class StructureDataset(Dataset):
    def __init__(self, df, smiles_to_graph, cache_path=None):
        self.df = df
        self.smiles_to_graph = smiles_to_graph
        self.cache_path = cache_path

        # 如果缓存文件存在，直接加载
        if cache_path and os.path.exists(cache_path):
            print(f"从缓存加载: {cache_path}")
            with open(cache_path, 'rb') as f:
                self.data = pickle.load(f)
            print(f"加载了 {len(self.data)} 个样本")
            return

        # 否则，预处理并保存
        self.data = []
        print("预处理分子图...")

        for i, row in df.iterrows():
            try:
                donor = smiles_to_graph(row["SMILES-D"])
                acceptor = smiles_to_graph(row["SMILES-A"])
                y = row["PCE_normalized"] if "PCE_normalized" in row else row["PCE"]
                self.data.append((donor, acceptor, y))
            except:
                continue

        # 保存到文件，下次直接使用
        if cache_path:
            with open(cache_path, 'wb') as f:
                pickle.dump(self.data, f)
            print(f"缓存保存到: {cache_path}")


    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        donor_graph, acceptor_graph, pce = self.data[idx]
        return donor_graph, acceptor_graph, pce


'''
性质模态 传入性质和已经计算好ES的编码器，编码后输出性质向量x和预测标签y
'''
# class: 性质模态特征处理，给出x：性质向量 y：PCE标签
class PropertyDataset(Dataset):
    def __init__(self, data, property_encoder):
        """
        data: dataframe或者数据文件路径
        property_encoder: 已经 fit 好的 PropertyEncoder
        """
        if isinstance(data, str):
            self.df = pd.read_csv(data, header=0)
        else:
            self.df = data

        self.encoder = property_encoder

    def __len__(self):
        """
        计算数据集文件长度 即样本条数
        """
        return len(self.df)

    def __getitem__(self, idx):
        '''
        取某行，调用编码器归一化编码某些特征，返回 性质特征向量 与 PCE标签
        '''
        row = self.df.iloc[idx]
        # 调用传入的encoder里的encode方法编码性质标签
        prop_f = self.encoder.encode(row)
        # 取出目标标签 PCE
        y = torch.tensor(row["PCE"], dtype=torch.float32)
        return prop_f, y

'''
语义模态：先从SMILES中提取出需要描述的信息，再组合成描述句子，最后返回处理好的数值向量
'''
#func: 计算需要描述的特征数值
def feature_calc(smiles):
    # 创建分子对象
    mol = Chem.MolFromSmiles(smiles)
    # 检测是否创建成功
    if mol is None:
        print(f"⚠️Warning: 无法从无效的SMILES中创建分子: {smiles}")
        # 对无效SMILES使用默认全0值
        return{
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
    return{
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


# class: 语义模态特征处理 SMILES->语义信息
class SemanticDataset(Dataset):
    def __init__(self, role, data, tokenizer, max_length=128, skip_invalid=True):
        """
        role: 是donor还是acceptor
        data: dataframe或者文件路径
        tokenizer: 把“字符串文本”翻译成“模型能读的数字序列”
        max_length: 一句话最多多少token（模型处理文本最小单位）
        skip_invalid: 是否跳过无效SMILES
        """
        if isinstance(data, str):
            self.df = pd.read_csv(data, header=0)
        else:
            self.df = data
        self.role = role
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.skip_invalid = skip_invalid

        self.numeric_cols = [
            "VOC", "JSC", "FF",
            "HOMO-D", "LUMO-D", "HL-D", "DM-D", "Volume-D",
            "HOMO-A", "LUMO-A", "DM-A", "Polarility-A", "Volume-A"
        ]
        self.means = self.df[self.numeric_cols].mean()
        self.stds = self.df[self.numeric_cols].std()

        if self.skip_invalid:
            self.__filter_invalid_smiles__()

        # 初始化器件级特征等级分位数
        self.quantiles = {
            "VOC": compute_quantiles(data, "VOC"),
            "JSC": compute_quantiles(data, "JSC"),
            "FF": compute_quantiles(data, "FF")
        }

        if self.role == "donor":
            # 初始化供体级特征等级分位数
            for col in ["HOMO-D", "LUMO-D", "HL-D", "DM-D", "Volume-D"]:
                self.quantiles[col] = compute_quantiles(data, col)
        else:
            # 初始化受体级特征等级分位数
            for col in ["LUMO-A", "Polarility-A", "Volume-A"]:
                self.quantiles[col] = compute_quantiles(data, col)

    def __filter_invalid_smiles__(self):
        """
        过滤掉无效SMILES，并初始化分位数
        """
        valid_indices = []

        print("🔍 检查SMILES有效性...")
        for idx in range(len(self.df)):
            smiles_d = self.df.iloc[idx]["SMILES-D"]
            smiles_a = self.df.iloc[idx]["SMILES-A"]
            if pd.isna(smiles_d) and pd.isna(smiles_a):
                continue

            mol_d = Chem.MolFromSmiles(str(smiles_d))
            mol_a = Chem.MolFromSmiles(str(smiles_a))
            if mol_d is not None and mol_a is not None:
                valid_indices.append(idx)

        original_len = len(self.df)
        self.df = self.df.iloc[valid_indices].reset_index(drop=True)
        filtered = original_len - len(self.df)

        print(f"✅ 有效分子: {len(self.df)}/{original_len}")
        if filtered > 0:
            print(f"⚠️  过滤掉 {filtered} 个无效SMILES")

    # func: 模板函数，利用特征至套模板生成描述文字
    def word_template(self, features, row):
        """
        features: 从SMILES计算的特征
        row: DataFrame的一行，包含所有数值特征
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
        if self.role == "donor":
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

    def __len__(self):
        """
        计算数据集文件长度 即样本条数
        """
        return len(self.df)

    def __getitem__(self, idx):
        '''
        取某行，根据SMILES生成描述文段，返回 描述文段 与 PCE标签
        '''
        row = self.df.iloc[idx]

        # 取出SMILES & PCE
        if self.role == "donor":
            smiles = row["SMILES-D"]
            role_token = "This molecule acts as a donor."
        else:
            smiles = row["SMILES-A"]
            role_token = "This molecule acts as an acceptor. "

        # 根据SMILES算特征，根据特征填模板
        features = feature_calc(smiles)
        word = role_token + self.word_template(features, row)
        label = torch.tensor(row["PCE"], dtype=torch.float32)

        # 取出特征值
        numeric_features = torch.tensor([
            row["VOC"],
            row["JSC"],
            row["FF"],
            row["HOMO-D"],
            row["LUMO-D"],
            row["HL-D"],
            row["DM-D"],
            row["Volume-D"],
            row["HOMO-A"],
            row["LUMO-A"],
            row["DM-A"],
            row["Polarility-A"],
            row["Volume-A"]
        ], dtype=torch.float)

        # 计算标准化数值
        numeric = []
        for col in self.numeric_cols:
            value = (row[col] - self.means[col]) / (self.stds[col] + 1e-8)
            numeric.append(value)

        numeric_features = torch.tensor(numeric, dtype=torch.float)


        # 使用tokenizer编码语义描述段word
        encoding = self.tokenizer(
            word,
            padding="max_length",  # 不够长的地方补0
            truncation=True,  # 过长截断
            max_length=self.max_length,
            return_tensors="pt"  # 返回PyTorch tensor
        )

        # 返回id&语义模态向量&标签PCE
        return{
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),  # 文本位1 填充位0
            "label": label,
            "numeric": numeric_features,
            "row": self.role
        }


if __name__ == "__main__":
    df = load_data("../data/totalDatabase.csv")
    print(df.shape)
    print(df.head())
