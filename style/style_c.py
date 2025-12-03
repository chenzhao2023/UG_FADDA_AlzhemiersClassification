# =========================
# 联邦风格对齐训练（使用论文中不确定性加权策略，2 个模型：a-c 与 b-c）
# =========================

import torch
from torch.utils.data import DataLoader
from model_StyleFeature import StyleFeatureExtractor
from config import cfg



# ========== 可调参数 ==========
GAMMA = 5
TAU_FEAT = 0.6
#
# def log_message(message):
#     with open(cfg.LOG_SAVE_PATH, 'a') as log_file:
#         log_file.write(message + "\n")
#     print(message, flush=True)

# ========== MC Dropout 提取均值和不确定性 ==========
def extract_style_mean_and_uncertainty_c(model, loader, mc_times=10):
    mc_feats = []
    for _ in range(mc_times):
        feats = []
        for x, _, _ in loader:
            if x.size(0) == 1:
                continue
            x = x.to(cfg.DEVICE)
            f = model(x, mc_dropout=True)
            feats.append(f)
        feats = torch.cat(feats, dim=0)
        mc_feats.append(feats.mean(dim=0, keepdim=True))
    feat_mean = torch.stack(mc_feats).mean(dim=0)
    feat_var = torch.stack(mc_feats).var(dim=0).mean()
    return feat_mean, feat_var


def extract_style_mean_and_uncertainty_val(model, loader, mc_times=10):
    model.eval()
    mc_feats = []
    with torch.no_grad():
        for _ in range(mc_times):
            feats = []
            for x, _, _ in loader:
                if x.size(0) == 1:
                    continue
                x = x.to(cfg.DEVICE)
                f = model(x, mc_dropout=True)
                feats.append(f)
            feats = torch.cat(feats, dim=0)
            mc_feats.append(feats.mean(dim=0, keepdim=True))
    feat_mean = torch.stack(mc_feats).mean(dim=0)
    feat_var = torch.stack(mc_feats).var(dim=0).mean()
    return feat_mean, feat_var

def get_feat_c(model_dict,dataset, name):
    model = StyleFeatureExtractor(246, 128, cfg.DROPOUT_P).to(cfg.DEVICE)
    model.load_state_dict(model_dict)
    model.eval()
    loader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=False)
    feat_mean, _ = extract_style_mean_and_uncertainty_val(model, loader)
    print(f"✅ 提取{name}风格向量完成")
    return feat_mean

def get_feat_c_val(model_dict,dataset, name):
    model = StyleFeatureExtractor(246, 128, cfg.DROPOUT_P).to(cfg.DEVICE)
    model.load_state_dict(model_dict)
    model.eval()
    loader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=False)
    feat_mean, _ = extract_style_mean_and_uncertainty_val(model, loader)
    print(f"✅ 提取{name}风格向量完成")
    return feat_mean