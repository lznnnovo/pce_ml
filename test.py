# # # import pandas as pd
# # # from rdkit import Chem
# # # from rdkit.Chem import AllChem, rdFingerprintGenerator, Descriptors
# # # import numpy as np
# # #
# # # # 1. 读取数据
# # # df = pd.read_csv("../data/test.csv")
# # #
# # # # 2. 把 SMILES 变成 RDKit 分子对象
# # # def smiles_to_mol(smiles):
# # #     return Chem.MolFromSmiles(smiles)
# # #
# # # df["donor_mol"] = df["donor_smiles"].apply(smiles_to_mol)
# # # df["acceptor_mol"] = df["acceptor_smiles"].apply(smiles_to_mol)
# # #
# # # # 3. 计算 Morgan 指纹（结构模态）
# # # # def mol_to_fingerprint(mol, n_bits=1024):
# # # #     return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
# # # def mol_to_fingerprint(mol, n_bits=1024):
# # #     generator = rdFingerprintGenerator.GetMorganGenerator(
# # #         radius=2,
# # #         fpSize=n_bits
# # #     )
# # #     return generator.GetFingerprint(mol)
# # #
# # # df["donor_fp"] = df["donor_mol"].apply(mol_to_fingerprint)
# # # df["acceptor_fp"] = df["acceptor_mol"].apply(mol_to_fingerprint)
# # #
# # # print("指纹计算完成！")
# # #
# # # # 4. 计算简单的分子性质（第二模态）
# # # def calc_properties(mol):
# # #     return [
# # #         Descriptors.MolWt(mol),      # 分子量
# # #         Descriptors.MolLogP(mol),    # 疏水性
# # #         Descriptors.TPSA(mol)        # 极性表面积
# # #     ]
# # #
# # # df["donor_props"] = df["donor_mol"].apply(calc_properties)
# # # df["acceptor_props"] = df["acceptor_mol"].apply(calc_properties)
# # #
# # # print("多模态（结构 + 性质）特征准备完成！")
# # #
# # #
# # # # print("\n=== 数据预览 ===")
# # # # print(f"总样本数: {len(df)}")
# # # # # 显示第一行的详细特征信息
# # # # if len(df) > 0:
# # # #     print("\n第一行样本的特征信息:")
# # # #     print(f"给体SMILES: {df['donor_smiles'].iloc[0]}")
# # # #     print(f"受体SMILES: {df['acceptor_smiles'].iloc[0]}")
# # # #     print(f"给体分子量: {df['donor_props'].iloc[0][0]:.2f}")
# # # #     print(f"给体LogP: {df['donor_props'].iloc[0][1]:.2f}")
# # # #     print(f"给体TPSA: {df['donor_props'].iloc[0][2]:.2f}")
# # # #
# # # #     # 查看指纹的统计信息
# # # #     donor_fp = df['donor_fp'].iloc[0]
# # # #     acceptor_fp = df['acceptor_fp'].iloc[0]
# # # #     print(f"给体指纹中1的数量: {sum(donor_fp.GetOnBits())}")
# # # #     print(f"受体指纹中1的数量: {sum(acceptor_fp.GetOnBits())}")
# # #
# # # # 5.把RDKit指纹转成numpy数组
# # # from rdkit.DataStructs import ConvertToNumpyArray
# # #
# # # def fp_to_array(fp, n_bits=1024):
# # #     arr = np.zeros((n_bits,), dtype=int)
# # #     ConvertToNumpyArray(fp, arr)
# # #     return arr
# # #
# # # df["donor_fp_arr"] = df["donor_fp"].apply(fp_to_array)
# # # df["acceptor_fp_arr"] = df["acceptor_fp"].apply(fp_to_array)
# # # df["structure_features"] = df.apply(
# # #     lambda row: np.concatenate([row["donor_fp_arr"], row["acceptor_fp_arr"]]),
# # #     axis=1
# # # )
# # # df["property_features"] = df.apply(
# # #     lambda row: np.array(row["donor_props"] + row["acceptor_props"]),
# # #     axis=1
# # # )
# # # X = np.vstack(
# # #     df.apply(
# # #         lambda row: np.concatenate([row["structure_features"], row["property_features"]]),
# # #         axis=1
# # #     )
# # # )
# # #
# # # y = df["PCE"].values
# #
# #
# # # 化学结构提取
# # from rdkit import Chem
# # from rdkit.Chem import Descriptors, Lipinski
# #
# #
# # # === 第一步：化学特征提取函数 ===
# # def extract_chemical_features(smiles):
# #     """
# #     从SMILES字符串中提取预设的化学特征。
# #     返回一个包含特征信息的字典。
# #     """
# #     mol = Chem.MolFromSmiles(smiles)  # 核心：将SMILES转为分子对象
# #     if mol is None:
# #         return None  # 无效的SMILES
# #
# #     features = {}
# #
# #     # 1. 识别关键官能团（通过子结构SMARTS匹配）
# #     # SMARTS是一种描述分子子结构的语言
# #     functional_groups = {
# #         'carboxylic_acid': 'C(=O)O',
# #         'ester': 'C(=O)O[C;H]',  # 简化匹配
# #         'thiophene': 'c1ccsc1',  # 噻吩环
# #         'aldehyde': 'C=O[H]',  # 醛基
# #         'nitro': '[N+](=O)[O-]',  # 硝基
# #         'benzene': 'c1ccccc1',  # 苯环（芳香环检测）
# #     }
# #     present_groups = []
# #     for group_name, group_smarts in functional_groups.items():
# #         pattern = Chem.MolFromSmarts(group_smarts)
# #         if mol.HasSubstructMatch(pattern):
# #             present_groups.append(group_name)
# #     features['functional_groups'] = present_groups
# #
# #     # 2. 分析环系统与芳香性
# #     # 判断分子中是否存在芳香键（对OSC材料很重要）
# #     aromatic_atoms = [mol.GetAtomWithIdx(i).GetIsAromatic() for i in range(mol.GetNumAtoms())]
# #     features['has_aromatic_ring'] = any(aromatic_atoms)
# #     # 获取环信息
# #     ring_info = mol.GetRingInfo()
# #     features['ring_count'] = ring_info.NumRings()
# #
# #     # 3. 计算简单的物理化学性质（可直接用于你的“性质模态”）
# #     features['mol_weight'] = round(Descriptors.MolWt(mol), 2)  # 分子量，保留两位小数
# #     features['logp'] = round(Descriptors.MolLogP(mol), 2)  # 脂水分配系数
# #     features['h_bond_donors'] = Lipinski.NumHDonors(mol)  # 氢键供体数
# #     features['h_bond_acceptors'] = Lipinski.NumHAcceptors(mol)  # 氢键受体数
# #
# #     # 4. 判断分子类型倾向（给体/受体）—— 基于简单的结构规则
# #     # 注意：这是简化规则，你可以根据你的OSC材料库优化这些规则
# #     donor_patterns = [
# #         '[#6]~[#7]',  # 含氮的碳链（如胺类）
# #         '[O;H]',  # 羟基
# #     ]
# #     acceptor_patterns = [
# #         'C=O',  # 羰基
# #         '[N+](=O)[O-]',  # 硝基
# #         'c1ccccc1',  # 芳香环（可接受电子）
# #     ]
# #
# #     features['donor_matches'] = sum([mol.HasSubstructMatch(Chem.MolFromSmarts(p)) for p in donor_patterns])
# #     features['acceptor_matches'] = sum([mol.HasSubstructMatch(Chem.MolFromSmarts(p)) for p in acceptor_patterns])
# #
# #     return features
# #
# #
# # # === 第二步：特征到文本的转换函数 ===
# # def features_to_description(features):
# #     """
# #     将特征字典转换为自然语言描述句子。
# #     """
# #     if features is None:
# #         return "无法解析该分子结构。"
# #
# #     # 1. 将官能团列表转为中文描述
# #     group_names_map = {
# #         'carboxylic_acid': '羧基',
# #         'ester': '酯基',
# #         'thiophene': '噻吩环',
# #         'aldehyde': '醛基',
# #         'nitro': '硝基',
# #         'benzene': '苯环',
# #     }
# #
# #     func_groups = features['functional_groups']
# #     if func_groups:
# #         # 将英文标识转换为中文名
# #         group_chinese_names = [group_names_map.get(g, g) for g in func_groups]
# #         # 去重（同一个官能团可能被多个模式匹配到）
# #         unique_groups = list(set(group_chinese_names))
# #         if len(unique_groups) > 1:
# #             groups_str = '、'.join(unique_groups[:-1]) + '和' + unique_groups[-1]
# #         else:
# #             groups_str = unique_groups[0] if unique_groups else '常见'
# #     else:
# #         groups_str = '常见'
# #
# #     # 2. 判断分子类型
# #     if features['donor_matches'] > features['acceptor_matches']:
# #         mol_type = '给体'
# #     elif features['acceptor_matches'] > features['donor_matches']:
# #         mol_type = '受体'
# #     else:
# #         mol_type = '有机'
# #
# #     # 3. 判断芳香性
# #     aromatic_str = '芳香' if features['has_aromatic_ring'] else '脂肪'
# #
# #     # 4. 选择并填充模板（这里提供几个可选的模板）
# #     templates = [
# #         f"这是一个含有{groups_str}的{aromatic_str}{mol_type}分子，其脂水分配系数(logP)约为{features['logp']}，分子量约为{features['mol_weight']}。",
# #         f"该{mol_type}分子具有{groups_str}结构，属于{aromatic_str}体系，预测logP为{features['logp']}。",
# #         f"该化合物是一个{aromatic_str}{mol_type}分子，包含{groups_str}，分子量{features['mol_weight']}，logP值{features['logp']}。"
# #     ]
# #
# #     # 简单选择第一个模板，你也可以随机选择增加多样性
# #     description = templates[0]
# #     return description
# #
# #
# # # === 第三步：主函数（一步调用） ===
# # def smiles_to_description(smiles):
# #     """
# #     将SMILES字符串转换为自然语言描述的入口函数。
# #     """
# #     features = extract_chemical_features(smiles)
# #     return features_to_description(features)
# #
# #
# # # === 使用示例 ===
# # if __name__ == "__main__":
# #     # 测试几个分子
# #     test_smiles_list = [
# #         'O=C(O)c1ccc(cc1)C(=O)O',  # 对苯二甲酸
# #         'c1ccsc1',  # 噻吩
# #         'CC(=O)OC',  # 乙酸甲酯
# #         'C1=CC=C(C=C1)C=O',  # 苯甲醛
# #     ]
# #
# #     for smiles in test_smiles_list:
# #         print(f"SMILES: {smiles}")
# #         description = smiles_to_description(smiles)
# #         print(f"描述: {description}")
# #         print("-" * 50)
# #
# # # # 模型导入，语义向量生成
# # # from sentence_transformers import SentenceTransformer
# # # import pandas as pd
# # #
# # # # === 1. 一次性加载模型（整个程序只做一次）===
# # # print("正在加载语义编码模型...（首次运行可能需要几分钟下载）")
# # # # 模型会下载到本地缓存，例如：C:\Users\你的用户名\.cache\torch\sentence_transformers
# # # model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
# # # print("模型加载完毕！")
# # #
# # # # === 2. 加载你的数据集（假设是CSV文件）===
# # # df = pd.read_csv('your_dataset.csv')  # 包含SMILES和PCE值
# # # print(f"数据集加载完毕，共有 {len(df)} 条分子数据。")
# # #
# # # # === 3. 预先批量生成所有描述文本 ===
# # # print("正在生成分子描述文本...")
# # # # 假设你已有这个函数
# # # def smiles_to_description(smiles):
# # #     # ... 你之前编写的规则代码 ...
# # #     return description
# # #
# # # # 为数据集中的每个SMILES生成描述，得到一个“描述列表”
# # # description_list = []
# # # for smiles in df['smiles']:  # 假设你的SMILES列名叫'smiles'
# # #     desc = smiles_to_description(smiles)
# # #     description_list.append(desc)
# # #
# # # # === 4. 批量编码所有描述文本（核心步骤）===
# # # print("正在将描述文本转换为语义向量...")
# # # # 关键：这里直接使用已加载的 `model`，传入所有描述文本的列表
# # # # `model.encode` 会自动进行批量处理，效率远高于在循环里单条处理
# # # semantic_vectors = model.encode(description_list,
# # #                                 batch_size=32,           # 一次处理32条，效率更高
# # #                                 show_progress_bar=True)  # 显示进度条
# # #
# # # print(f"语义向量生成完成！形状: {semantic_vectors.shape}")
# # # # 输出例如: (10000, 384) 表示一万个分子，每个对应384维向量
# # #
# # # # === 5. 保存结果，避免重复计算 ===
# # # import numpy as np
# # # np.save('dataset_semantic_vectors.npy', semantic_vectors)
# # # print("语义向量已保存到 'dataset_semantic_vectors.npy'。")
# # # # 下次训练模型时，可以直接加载这个 .npy 文件，o无需再运行上述流程。
#
# # fix_descriptions.py
# def improved_word_template(features):
#     """改进的语义描述模板"""
#
#     # 基础信息
#     text = (
#         f"This is an organic photovoltaic donor molecule with molecular weight {features['mw']:.1f} g/mol. "
#         f"The structure contains {features['aromatic_ring_num']} aromatic rings, "
#         f"indicating strong π-conjugation for charge transport. "
#     )
#
#     # 大小分类
#     if features['mw'] > 800:
#         text += "It is a large conjugated molecule suitable for bulk heterojunction solar cells. "
#     elif features['mw'] > 400:
#         text += "It is a medium-sized organic semiconductor. "
#     else:
#         text += "It is a relatively small donor molecule. "
#
#     # 原子数信息
#     if features['atom_num'] > 80:
#         text += "The high atom count suggests extended molecular backbone. "
#     elif features['atom_num'] > 40:
#         text += "Moderate molecular size with balanced properties. "
#
#     # 官能团信息
#     if features['has_hydroxyl']:
#         text += "Hydroxyl groups may improve solubility and film morphology. "
#     else:
#         text += "No hydroxyl groups present. "
#
#     # 芳香性信息
#     if features['aromatic_ring_num'] >= 4:
#         text += "Multiple aromatic rings enhance stability and charge mobility. "
#     elif features['aromatic_ring_num'] >= 2:
#         text += "Aromatic rings provide conjugation pathways. "
#
#     return text
#
#
# # 测试改进的模板
# test_features = {
#     'mw': 1317.2,
#     'atom_num': 93,
#     'aromatic_ring_num': 6,
#     'has_hydroxyl': False
# }
#
# print("📝 改进后的语义描述:")
# print("=" * 60)
# print(improved_word_template(test_features))
# print("=" * 60)
#
# # check_correlation.py
# import pandas as pd
# import numpy as np
#
# # 加载数据
# df = pd.read_csv("data/totalDatabase.csv")
#
# print("🔍 检查特征与PCE的相关性...")
# print("=" * 50)
#
# # 计算每个特征与PCE的相关系数
# correlations = {}
# for col in df.columns:
#     if col != 'PCE' and df[col].dtype in [np.float64, np.int64]:
#         corr = df['PCE'].corr(df[col])
#         correlations[col] = corr
#
# # 排序并显示top 10
# sorted_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
#
# print("📈 与PCE最相关的特征（绝对值）：")
# for i, (feat, corr) in enumerate(sorted_corr[:10]):
#     print(f"{i+1:2d}. {feat:20s}: {corr:.3f}")
#
# print("\n💡 建议：把这些相关特征加入语义描述！")
# test_chemberta.py
# from transformers import AutoTokenizer, AutoModel
# import torch
#
# print("🧪 测试ChemBERTa功能...")
# import os
#
#
#
# # # 如果不使用代理
# # # os.environ.pop("http_proxy", None)
# # # os.environ.pop("https_proxy", None)
# # import torch
# # from transformers import BertModel, BertTokenizer
# #
# # from transformers import BertTokenizer
# #
# # tokenizer = BertTokenizer.from_pretrained("bert-base-uncased", mirror="https://huggingface.co")
# # # tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
# #
# # model = BertModel.from_pretrained("bert-base-uncased")
# #
# # inputs = tokenizer("Hello, world!", return_tensors="pt")
# # outputs = model(**inputs)  # 自动生成正确的 attention_mask
# # print(outputs.last_hidden_state.shape)
# # 1. 加载模型
# try:
#     tokenizer = AutoTokenizer.from_pretrained("seyonec/ChemBERTa-zinc-base-v1", mirror="https://huggingface.co")
#     model = AutoModel.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")
#     print("✅ ChemBERTa加载成功！")
#
#     # 2. 测试编码
#     test_smiles = "CCCC"
#     inputs = tokenizer(test_smiles, return_tensors="pt", padding=True, truncation=True)
#     print(f"📊 输入形状: {inputs['input_ids'].shape}")
#
#     # 3. 测试前向传播
#     with torch.no_grad():
#         outputs = model(**inputs)
#         print(f"📊 输出形状: {outputs.last_hidden_state.shape}")
#         print(f"📊 CLS向量维度: {outputs.last_hidden_state[:, 0, :].shape}")
#
# except Exception as e:
#     print(f"❌ ChemBERTa测试失败: {e}")