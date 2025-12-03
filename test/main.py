


from style_class import train_style_alignment
from class_test import train_class_alignment
import torch
from datasets import MRIDataset
from config import cfg

# ========== 数据集划分==========
from torch.utils.data import random_split

# def log_message(message):
#     with open(cfg.LOG_SAVE_PATH, 'a') as log_file:
#         log_file.write(message + "\n")
#     print(message, flush=True)
def prepare_datasets():

    # ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['MCI', 'AD'], labeled=True)
    # ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['MCI', 'AD'], labeled=True)
    # ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['MCI', 'AD'], labeled=True)


    # ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['NC', 'AD'], labeled=True)
    # ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['NC', 'AD'], labeled=True)
    # ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['NC', 'AD'], labeled=True)


    ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['NC', 'MCI'], labeled=True)
    ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['NC', 'MCI'], labeled=True)
    ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['NC', 'MCI'], labeled=True)

    # 源域直接全部train
    ds_a_train = ds_a_full
    ds_b_train = ds_b_full

    generator = torch.Generator().manual_seed(20)
    total_c = len(ds_c_full)
    train_len_c = total_c // 2
    val_len_c = total_c - train_len_c
    ds_c_train, ds_c_val = random_split(ds_c_full, [train_len_c, val_len_c], generator=generator)

    return ds_a_train, ds_b_train, ds_c_train, ds_c_val



if __name__ == "__main__":
    (ds_a_train,
     ds_b_train,
     ds_c_train, ds_c_val) = prepare_datasets()


    pth_style = 'C:/Users/JZY/Desktop/代码总结/UG-FedDA/OASIS/checkpoints_OASIS_CN_VS_MCI第五次/style_alignment.pth'
    pth_class = 'C:/Users/JZY/Desktop/代码总结/UG-FedDA/OASIS/checkpoints_OASIS_CN_VS_MCI第五次/class_alignment_best.pth'
    feat_dict = train_style_alignment(pth_style,ds_a_train, ds_b_train, ds_c_train, ds_c_val)
    model_dict = train_class_alignment(pth_class,feat_dict, ds_c_val)