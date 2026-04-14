import os
import sys
import pandas as pd
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from src.dataset import PropertyDataset


# class: 编码性质, 一行性质 -> 标准化一个性质特征向量
class PropertyEncoder:
    def __init__(self):
        self.donor_cols = [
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
            "Volume-D"
        ]
        self.acceptor_cols = [
            # "MW-A",
            "HOMO-A",
            "LUMO-A",
            "DM-A",
            "Polarility-A",
            "Volume-A"
        ]
        self.scaler = StandardScaler()
        self.fitted = False

    # 在训练集拟合
    def fit(self, df):
        features = []
        for _, row in df.iterrows():
            donor_f = row[self.donor_cols].values.astype(float)
            acceptor_f = row[self.acceptor_cols].values.astype(float)

            feat = np.concatenate([donor_f, acceptor_f])
            features.append(feat)

        features = np.array(features)

        self.scaler.fit(features)  # 计算 E & S
        self.fitted = True

    def encode(self, row):
        if not self.fitted:
            raise RuntimeError("特征编码前必须先fit再encode")

        donor_f = row[self.donor_cols].astype(float).values
        acceptor_f = row[self.acceptor_cols].astype(float).values

        feat = np.concatenate([donor_f, acceptor_f]).reshape(1, -1)
        feat_norm = self.scaler.transform(feat)  # 标准化

        return torch.tensor(feat_norm, dtype=torch.float32).squeeze(0)

#
# if __name__ == "__main__":
#     # 获取项目根目录绝对路径
#     current_file = os.path.abspath(__file__)
#     training_dir = os.path.dirname(current_file)
#     src_dir = os.path.dirname(training_dir)
#     project_root = os.path.dirname(src_dir)
#
#     # 导入 dataset && totalDatabase
#     sys.path.append(project_root)
#     data_path = os.path.join(project_root, "data", "oldDatabase.csv")
#
#     # 读数据
#     df = pd.read_csv(data_path, header=0)
#
#     # 划分数据集, 构建dataset
#     train_df = df.sample(frac=0.8, random_state=42)
#     test_df = df.drop(train_df.index)
#
#     # 加载编码器并先fit，计算E和S
#     encoder = PropertyEncoder()
#     encoder.fit(train_df)
#
#     # 加载Dataset
#     train_dataset = PropertyDataset(data_path, encoder)
#
#     for x, y in train_dataset:
#         print(x, y)