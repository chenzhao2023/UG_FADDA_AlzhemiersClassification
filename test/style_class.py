
import os
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from model_StyleFeature import StyleFeatureExtractor
from config import cfg
import copy
from loss import KL_style_loss
from style.style_a import extract_style_mean_and_uncertainty_a,get_feat_a
from style.style_b import extract_style_mean_and_uncertainty_b,get_feat_b
from style.style_c import extract_style_mean_and_uncertainty_c,get_feat_c,get_feat_c_val

def train_style_alignment(pth_style,ds_a_train, ds_b_train, ds_c_train, ds_c_val):
    model_path = pth_style
    # model = StyleFeatureExtractor(246, 128, cfg.DROPOUT_P).to(cfg.DEVICE)
    state_dict  = torch.load(model_path, map_location='cpu')
    # model.load_state_dict(state_dict)
    #
    # # 4. 按你的需要决定要不要 eval()
    # # 如果只是普通验证 / 不需要MC Dropout：
    # model.eval()
    # model.eval()
    loader_cfg = dict(batch_size=cfg.BATCH_SIZE, shuffle=True)
    loader_a = DataLoader(ds_a_train, **loader_cfg)
    loader_b = DataLoader(ds_b_train, **loader_cfg)
    loader_c = DataLoader(ds_c_train, **loader_cfg)
    feat_dict = {
        'a_train': get_feat_a(state_dict, ds_a_train, 'A-Train'),
        'b_train': get_feat_b(state_dict, ds_b_train, 'B-Train'),
        'c_train': get_feat_c(state_dict, ds_c_train, 'C-Train'),
        'c_val': get_feat_c_val(state_dict, ds_c_val, 'C-Val')
    }

    return feat_dict