# """
#     MRI ROI 特征数据集类：用于加载每个病人基于 8 个脑区模板生成的 ROI 向量数据。
#
#     每个样本应为一个文件夹，包含如下文件：
#       - roi1.mat ~ roi8.mat：表示 8 个脑区模板下提取的灰质平均体素值（ROI 向量）
#
#     SRC1_ROOT = "./data/domain1"
#     SRC2_ROOT = "./data/domain2"
#     TGT_ROOT  = "./data/target"
#
#     样本结构示例：
#     ./data/domain1/AD/sub001/roi1.mat ~ roi8.mat
#     ./data/domain2/CN/sub003/roi1.mat ~ roi8.mat
#     ./data/target/MCI/sub009/roi1.mat ~ roi8.mat
#
#     功能说明：
#     - 每个 ROI 向量进行 min-max 归一化；
#     - 若长度不足 246，则右侧补零至 246；
#     - 将所有 8 个向量组合成一个 (8, 246) 的二维矩阵；
#     - 标签由自身所在路径的类别文件夹决定；
#     - 每个数据集（domain1、domain2、target）是完全独立的，标签不混合。
# """
#
# import torch
# from torch.utils.data import Dataset
# from pathlib import Path
# import numpy as np
# import scipy.io
# import random
# from config import cfg
#
# def log_message(message):
#     with open(cfg.LOG_SAVE_PATH, 'a') as log_file:
#         log_file.write(message + "\n")
#     print(message, flush=True)
#
# classification MRIDataset(Dataset):
#     _shuffle_logged = False
#     """
#     MRI ROI 特征数据集类。
#     每个样本目录包含 8 个 .mat 文件（roi1.mat ~ roi8.mat），
#     按标签文件夹划分为 CN, MCI, AD。
#
#     参数：
#     - root_dir: 数据根目录（包含 CN, MCI, AD 文件夹）
#     - label_set: 选择的标签子集，例如 ['CN', 'MCI']，仅加载这些类别的数据
#     - labeled: 是否使用标签（测试集可设为 False）
#     """
#
#     def __init__(self, root_dir, label_set, labeled=True):
#         self.root_dir = Path(root_dir)                     # 根目录路径对象
#         self.labeled = labeled                             # 是否使用标签（测试时可设为 False）
#         self.max_len = 246                                 # 每个 ROI 特征向量的最大长度
#         self.label_set = label_set                         # 用户指定加载的标签子集
#         self.class_map = {label: i for i, label in enumerate(label_set)}  # 为每个标签分配一个整数类标
#         self.samples = []                                  # 存储所有有效样本路径及标签索引
#
#         # 遍历指定的标签类别文件夹
#         for label in self.label_set:
#             label_dir = self.root_dir / label              # 具体标签的子目录路径
#             if label_dir.exists():
#                 for subj_dir in label_dir.iterdir():       # 遍历每个被试文件夹
#                     if subj_dir.is_dir():
#                         # 确保所有 8 个 roi.mat 文件存在
#                         mat_files = sorted(list(subj_dir.glob("*.mat")))
#                         if len(mat_files) == 8:  # 必须刚好 8 个
#                             self.samples.append((subj_dir, self.class_map[label]))
#
#     def __len__(self):
#         return len(self.samples)  # 返回样本数量
#
#
#     def __getitem__(self, idx):
#         sample_path, class_id = self.samples[idx]
#         mat_files = sorted(list(sample_path.glob("*.mat")))[:8]  # 最多8个
#         random.shuffle(mat_files)  # 这里打乱顺序
#         if not MRIDataset._shuffle_logged:
#             log_message(f"ROI顺序已打乱")
#             MRIDataset._shuffle_logged = True
#         roi_matrix = np.zeros((8, self.max_len), dtype=np.float32)
#
#         for i, mat_path in enumerate(mat_files):
#             mat = scipy.io.loadmat(mat_path)
#             key = next(k for k in mat.keys() if not k.startswith('__'))
#             vec = mat[key].squeeze().astype(np.float32)
#             if vec.max() > vec.min():
#                 vec = (vec - vec.min()) / (vec.max() - vec.min())
#             roi_matrix[i, :len(vec)] = vec
#
#         x = torch.tensor(roi_matrix)
#         y = torch.tensor(class_id if self.labeled else -1, dtype=torch.long)
#         return x, y, str(sample_path)
# # # import random
# # # from config import cfg
# # # #
# # # def log_message(message):
# # #     with open(cfg.LOG_SAVE_PATH, 'a') as log_file:
# # #         log_file.write(message + "\n")
# # #     print(message, flush=True)
# # #
# # # classification MRIDataset(Dataset):
# # #     """
# # #     MRI ROI 特征数据集类。
# # #     每个样本目录包含 8 个 .mat 文件（roi1.mat ~ roi8.mat），
# # #     按标签文件夹划分为 CN, MCI, AD。
# # #
# # #     参数：
# # #     - root_dir: 数据根目录（包含 CN, MCI, AD 文件夹）
# # #     - label_set: 选择的标签子集，例如 ['CN', 'MCI']，仅加载这些类别的数据
# # #     - labeled: 是否使用标签（测试集可设为 False）
# # #     """
# # #
# # #     def __init__(self, root_dir, label_set, labeled=True):
# # #         self.root_dir = Path(root_dir)                     # 根目录路径对象
# # #         self.labeled = labeled                             # 是否使用标签（测试时可设为 False）
# # #         self.max_len = 246                                 # 每个 ROI 特征向量的最大长度
# # #         self.label_set = label_set                         # 用户指定加载的标签子集
# # #         self.class_map = {label: i for i, label in enumerate(label_set)}  # 为每个标签分配一个整数类标
# # #         self.samples = []                                  # 存储所有有效样本路径及标签索引
# # #
# # #         # 遍历指定的标签类别文件夹
# # #         for label in self.label_set:
# # #             label_dir = self.root_dir / label              # 具体标签的子目录路径
# # #             if label_dir.exists():
# # #                 for subj_dir in label_dir.iterdir():       # 遍历每个被试文件夹
# # #                     if subj_dir.is_dir():
# # #                         # 确保所有 8 个 roi.mat 文件存在
# # #                         mat_files = sorted(list(subj_dir.glob("*.mat")))
# # #                         if len(mat_files) == 8:  # 必须刚好 8 个
# # #                             self.samples.append((subj_dir, self.class_map[label]))
# # #
# # #     def __len__(self):
# # #         return len(self.samples)  # 返回样本数量
# # #
# # #     def __getitem__(self, idx):
# # #         sample_path, class_id = self.samples[idx]
# # #         mat_files = sorted(list(sample_path.glob("*.mat")))[:8]  # 最多8个
# # #         random.shuffle(mat_files)  # 这里打乱顺序
# # #         log_message(f"打乱")
# # #
# # #
# # #         roi_matrix = np.zeros((8, self.max_len), dtype=np.float32)
# # #         for i, mat_path in enumerate(mat_files):
# # #             mat = scipy.io.loadmat(mat_path)
# # #             key = next(k for k in mat.keys() if not k.startswith('__'))
# # #             vec = mat[key].squeeze().astype(np.float32)
# # #             if vec.max() > vec.min():
# # #                 vec = (vec - vec.min()) / (vec.max() - vec.min())
# # #             roi_matrix[i, :len(vec)] = vec
# # #
# # #         x = torch.tensor(roi_matrix)
# # #         y = torch.tensor(class_id if self.labeled else -1, dtype=torch.long)
# # #         return x, y, str(sample_path)
# #
# #
#
#
# # import torch
# # from torch.utils.data import Dataset
# # from pathlib import Path
# # import numpy as np
# # import scipy.io
# # import random
# # from config import cfg
# #
# # def log_message(message):
# #     with open(cfg.LOG_SAVE_PATH, 'a') as log_file:
# #         log_file.write(message + "\n")
# #     print(message, flush=True)
# #
# # classification MRIDataset(Dataset):
# #     """
# #     MRI ROI 特征数据集类。
# #     每个样本目录包含 8 个 .mat 文件（文件名可以不同，无需顺序）。
# #     支持所有样本采用同一个乱序索引。
# #     """
# #     def __init__(self, root_dir, label_set, labeled=True, shuffle_roi=True, fixed_order=None):
# #         self.root_dir = Path(root_dir)
# #         self.labeled = labeled
# #         self.max_len = 246
# #         self.label_set = label_set
# #         self.class_map = {label: i for i, label in enumerate(label_set)}
# #         self.samples = []      # [(subj_dir, class_id)]
# #         self.shuffle_roi = shuffle_roi
# #
# #         # 1. 生成一个固定的顺序，所有人都用一样的（指定或随机一次）
# #         if fixed_order is not None:
# #             assert len(fixed_order) == 8, "fixed_order长度必须为8"
# #             self.fixed_order = fixed_order
# #         else:
# #             self.fixed_order = list(range(8))
# #             if self.shuffle_roi:
# #                 random.shuffle(self.fixed_order)
# #
# #         # 2. 收集样本
# #         for label in self.label_set:
# #             label_dir = self.root_dir / label
# #             if label_dir.exists():
# #                 for subj_dir in label_dir.iterdir():
# #                     if subj_dir.is_dir():
# #                         mat_files = list(subj_dir.glob("*.mat"))
# #                         if len(mat_files) == 8:
# #                             self.samples.append((subj_dir, self.class_map[label]))
# #
# #         self._shuffle_logged = False
# #
# #     def __len__(self):
# #         return len(self.samples)
# #
# #     def __getitem__(self, idx):
# #         sample_path, class_id = self.samples[idx]
# #         mat_files = list(sample_path.glob("*.mat"))  # 顺序不重要
# #
# #         # 3. 按全局唯一乱序索引排列
# #         mat_files = [mat_files[i] for i in self.fixed_order]
# #
# #         if not self._shuffle_logged and self.shuffle_roi:
# #             print(f"[INFO] 所有样本ROI顺序采用同一个随机打乱: {self.fixed_order}")
# #             self._shuffle_logged = True
# #
# #         roi_matrix = np.zeros((8, self.max_len), dtype=np.float32)
# #         for i, mat_path in enumerate(mat_files):
# #             mat = scipy.io.loadmat(mat_path)
# #             key = next(k for k in mat.keys() if not k.startswith('__'))
# #             vec = mat[key].squeeze().astype(np.float32)
# #             if vec.max() > vec.min():
# #                 vec = (vec - vec.min()) / (vec.max() - vec.min())
# #             roi_matrix[i, :len(vec)] = vec
# #
# #         x = torch.tensor(roi_matrix)
# #         y = torch.tensor(class_id if self.labeled else -1, dtype=torch.long)
# #         return x, y, str(sample_path)



"""
    MRI ROI 特征数据集类：用于加载每个病人基于 8 个脑区模板生成的 ROI 向量数据。

    每个样本应为一个文件夹，包含如下文件：
      - roi1.mat ~ roi8.mat：表示 8 个脑区模板下提取的灰质平均体素值（ROI 向量）

    SRC1_ROOT = "./data/domain1"
    SRC2_ROOT = "./data/domain2"
    TGT_ROOT  = "./data/target"

    样本结构示例：
    ./data/domain1/AD/sub001/roi1.mat ~ roi8.mat
    ./data/domain2/CN/sub003/roi1.mat ~ roi8.mat
    ./data/target/MCI/sub009/roi1.mat ~ roi8.mat

    功能说明：
    - 每个 ROI 向量进行 min-max 归一化；
    - 若长度不足 246，则右侧补零至 246；
    - 将所有 8 个向量组合成一个 (8, 246) 的二维矩阵；
    - 标签由自身所在路径的类别文件夹决定；
    - 每个数据集（domain1、domain2、target）是完全独立的，标签不混合。
"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
import scipy.io

class MRIDataset(Dataset):
    """
    MRI ROI 特征数据集类。
    每个样本目录包含 8 个 .mat 文件（roi1.mat ~ roi8.mat），
    按标签文件夹划分为 CN, MCI, AD。

    参数：
    - root_dir: 数据根目录（包含 CN, MCI, AD 文件夹）
    - label_set: 选择的标签子集，例如 ['CN', 'MCI']，仅加载这些类别的数据
    - labeled: 是否使用标签（测试集可设为 False）
    """

    def __init__(self, root_dir, label_set, labeled=True):
        self.root_dir = Path(root_dir)                     # 根目录路径对象
        self.labeled = labeled                             # 是否使用标签（测试时可设为 False）
        self.max_len = 246                                 # 每个 ROI 特征向量的最大长度
        self.label_set = label_set                         # 用户指定加载的标签子集
        self.class_map = {label: i for i, label in enumerate(label_set)}  # 为每个标签分配一个整数类标
        self.samples = []                                  # 存储所有有效样本路径及标签索引

        # 遍历指定的标签类别文件夹
        for label in self.label_set:
            label_dir = self.root_dir / label              # 具体标签的子目录路径
            if label_dir.exists():
                for subj_dir in label_dir.iterdir():       # 遍历每个被试文件夹
                    if subj_dir.is_dir():
                        # 确保所有 8 个 roi.mat 文件存在
                        mat_files = sorted(list(subj_dir.glob("*.mat")))
                        if len(mat_files) == 8:  # 必须刚好 8 个
                            self.samples.append((subj_dir, self.class_map[label]))

    def __len__(self):
        return len(self.samples)  # 返回样本数量

    def __getitem__(self, idx):
        sample_path, class_id = self.samples[idx]
        mat_files = sorted(list(sample_path.glob("*.mat")))[:8]  # 最多8个
        roi_matrix = np.zeros((8, self.max_len), dtype=np.float32)

        for i, mat_path in enumerate(mat_files):
            mat = scipy.io.loadmat(mat_path)
            key = next(k for k in mat.keys() if not k.startswith('__'))
            vec = mat[key].squeeze().astype(np.float32)
            if vec.max() > vec.min():
                vec = (vec - vec.min()) / (vec.max() - vec.min())
            roi_matrix[i, :len(vec)] = vec

        x = torch.tensor(roi_matrix)
        y = torch.tensor(class_id if self.labeled else -1, dtype=torch.long)
        return x, y, str(sample_path)


