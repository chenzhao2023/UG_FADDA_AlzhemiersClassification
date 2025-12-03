


from style.train_style import train_style_alignment
from classification.train_class import train_class_alignment
import torch
from datasets import MRIDataset
from config import cfg

# ========== 数据集划分==========
from torch.utils.data import random_split

def log_message(message):
    with open(cfg.LOG_SAVE_PATH, 'a') as log_file:
        log_file.write(message + "\n")
    print(message, flush=True)
def prepare_datasets():

    ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['MCI', 'AD'], labeled=True)
    ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['MCI', 'AD'], labeled=True)
    ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['MCI', 'AD'], labeled=True)


    # ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['NC', 'AD'], labeled=True)
    # ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['NC', 'AD'], labeled=True)
    # ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['NC', 'AD'], labeled=True)


    # ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['NC', 'MCI'], labeled=True)
    # ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['NC', 'MCI'], labeled=True)
    # ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['NC', 'MCI'], labeled=True)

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

    log_message(f"CNVSMCI")
    log_message(f"{cfg.TGT_ROOT}")
    log_message(f"{cfg.SAVE_DIR}")
    log_message(f"Dropout:{cfg.DROPOUT_P}")
    log_message(f"Dropout:{cfg.BATCH_SIZE}")


    feat_dict, model_template = train_style_alignment(ds_a_train, ds_b_train, ds_c_train, ds_c_val)
    model_dict = train_class_alignment(feat_dict, ds_a_train,ds_b_train,ds_c_train, ds_c_val)