import os
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from config import cfg
import copy
from model_class import DomainNet
from classification.class_a import train_one_epoch_a
from classification.class_b import train_one_epoch_b
from classification.class_c import train_one_epoch_c,val_one_epoch_c

def train_class_alignment(pth_class,feat_dict, ds_c_val):
    model = DomainNet(input_dim=246, embed_dim=128, num_classes=cfg.NUM_CLASSES, dropout_p=cfg.DROPOUT_P).to(cfg.DEVICE)
    model_path = pth_class
    state_dict = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()

    loader_cfg = dict(batch_size=cfg.BATCH_SIZE, shuffle=True)
    loader_val_c = DataLoader(ds_c_val, **loader_cfg)
    val_one_epoch_c(model, loader_val_c, feat_dict)
