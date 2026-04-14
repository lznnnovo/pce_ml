import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, GINEConv, global_mean_pool

# ---1.预处理原子与边信息的函数（信息->向量）---
# func: 封装处理单个原子信息的向量
def atom_features(atom):
    return [
        atom.GetAtomicNum(),            # 原子序数
        atom.GetDegree(),               # 连接数
        atom.GetFormalCharge(),         # 形式电荷
        int(atom.GetHybridization()),   # 杂化方式（枚举类型 sp几 → 整数）
        int(atom.GetIsAromatic()),      # 是否芳香
        int(atom.IsInRing()),            # 是否在环中
        atom.GetTotalNumHs()             # 氢原子数量
    ]

# mapping：键类型映射
bond_type_mapping={
    Chem.rdchem.BondType.SINGLE: 1, # 单
    Chem.rdchem.BondType.DOUBLE: 2, # 双
    Chem.rdchem.BondType.TRIPLE: 3, # 三
    Chem.rdchem.BondType.AROMATIC: 4, # 芳香
}

# func：封装处理单条边信息的向量
def edge_features(bond):
    bond_type=bond_type_mapping.get(bond.GetBondType(),1) #默认单键
    return [
        bond_type, # 键类型
        bond.GetBondTypeAsDouble(), # 键级数值
        int(bond.GetIsConjugated()), # 是否共轭
        int(bond.IsInRing()), # 在不在环中
        int(bond.GetStereo()) # 立体化学
    ]

# ---2.将点&边信息向量处理为图结构---
# func：将SMILES编码转换成图
def smiles_to_graph(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invaild SMILES: {smiles}")

    # --- 节点特征 ---
    node_features = []
    for atom in mol.GetAtoms():
        node_features.append(atom_features(atom))

    x = torch.tensor(node_features, dtype=torch.float)

    # --- 边 ---
    edge_index = []
    edge_attr=[]
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = edge_features(bond)

        edge_index.append([i, j])
        edge_attr.append(bf)
        edge_index.append([j, i])  # 无向图 → 双向边
        edge_attr.append(bf)

    edge_index = torch.tensor(edge_index, dtype=torch.long).t()
    edge_attr = torch.tensor(edge_attr,dtype=torch.float)

    # PyG 的图对象
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles) # 一个分子图
    return data

# ---3.GNN 图对象-卷积->结构向量---
# func: 处理边特征 3维edge_attr-MLP->和node_features同维
def build_edge_mlp(in_dim,out_dim):
    return nn.Sequential(
        nn.Linear(in_dim,out_dim),
        nn.ReLU(),
        nn.Linear(out_dim,out_dim)
    )

# class：将单个分子图 经图卷积 转成分子级结构向量
class GNN(nn.Module):
    """改进版GNN，添加残差连接和LayerNorm"""
    def __init__(self, node_dim, edge_dim, hidden_dim, out_dim):
        super().__init__()

        # self.conv1 = GCNConv(in_channels=7, out_channels=16)
        # self.conv2 = GCNConv(16, 32)

        self.edge_mlp1 = build_edge_mlp(node_dim, hidden_dim)
        self.conv1 = GINEConv(
            nn=self.edge_mlp1,
            edge_dim=edge_dim,
            eps=0.0 # 自己和邻居权重相等
        )
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.edge_mlp2 = build_edge_mlp(hidden_dim, hidden_dim)
        self.conv2 = GINEConv(
            nn=self.edge_mlp2,
            edge_dim=edge_dim,
            eps=0.0
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.edge_mlp3 = build_edge_mlp(hidden_dim, hidden_dim)
        self.conv3 = GINEConv(
            nn=self.edge_mlp3,
            edge_dim=edge_dim,
            eps=0.0
        )
        self.norm3 = nn.LayerNorm(hidden_dim)

        self.fc = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(p=0.3)


    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        # 第一层图卷积
        x1 = self.conv1(x, edge_index, edge_attr)
        x1 = self.norm1(x1)
        x1 = F.relu(x1)
        x1 = self.dropout(x1)
        # 第二层图卷积
        x2 = self.conv2(x1, edge_index, edge_attr)
        x2 = self.norm2(x2)
        x2 = F.relu(x2 + x1)  # 残差连接
        x2 = self.dropout(x2)
        # # 第三层图卷积
        # x3 = self.conv3(x2, edge_index, edge_attr)
        # x3 = self.norm3(x3)
        # x3 = F.relu(x3 + x2)  # 残差连接
        # 图级聚合 全局池化 计算出分子向量
        x = global_mean_pool(x2, batch)
        # output = self.fc(x)
        # return output
        return x


# class: 配对模型
class PairModel(nn.Module):
    def __init__(self, gnn, hidden_dim):
        super().__init__()
        self.gnn = gnn
        # 增加MLP的复杂度，添加更多层和更大的隐藏维度
        # 输入维度变为hidden_dim * 3（供体嵌入 + 受体嵌入 + 交互特征）
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
    def forward(self, donor_data, acceptor_data):
        donor_emb = self.gnn(donor_data)
        aceptor_emb = self.gnn(acceptor_data)

        # 添加供体和受体嵌入的交互特征
        interaction = donor_emb * aceptor_emb
        x = torch.cat([donor_emb, aceptor_emb, interaction], dim=1)
        out = self.mlp(x)

        return out.squeeze()

if __name__ == "__main__":
    # SMILES生成图
    g = smiles_to_graph("c1ccccc1O")
    # 图进模型变成单分子结构向量
    model = GNN(7, 5, 64, 32)
    out = model(g)
    print(out)
    print("Molecule embedding shape:", out.shape)