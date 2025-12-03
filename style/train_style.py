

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

GAMMA = 5
TAU_FEAT = 0.6

def log_message(message):
    with open(cfg.LOG_SAVE_PATH, 'a') as log_file:
        log_file.write(message + "\n")
    print(message, flush=True)

# ========== 单轮风格训练 a-c ==========
def train_one_style_epoch_ac(model, loader_a, loader_c, optimizer):
    model.train()
    μ_a, u_a = extract_style_mean_and_uncertainty_a(model, loader_a)
    μ_c, u_c = extract_style_mean_and_uncertainty_c(model, loader_c)

    loss_kl = KL_style_loss(μ_a, μ_c, u_a, u_c)

    optimizer.zero_grad()
    loss_kl.backward()
    optimizer.step()
    return copy.deepcopy(model.state_dict()), (u_a + u_c) / 2, loss_kl

# ========== 单轮风格训练 b-c ==========
def train_one_style_epoch_bc(model, loader_b, loader_c, optimizer):
    model.train()
    μ_b, u_b = extract_style_mean_and_uncertainty_b(model, loader_b)
    μ_c, u_c = extract_style_mean_and_uncertainty_c(model, loader_c)

    loss_kl = KL_style_loss(μ_b, μ_c, u_b, u_c)

    optimizer.zero_grad()
    loss_kl.backward()
    optimizer.step()
    return copy.deepcopy(model.state_dict()), (u_b + u_c) / 2, loss_kl


def aggregate_uncertainty_weighted(models, uncertainties, sample_counts):
    total = sum(sample_counts)
    w_avg = [n / total for n in sample_counts]
    weights = []
    for i, uk in enumerate(uncertainties):
        delta = torch.tensor(uk - TAU_FEAT, dtype=torch.float32)
        w_k = w_avg[i] / (1 + torch.exp(-GAMMA * delta))
        weights.append(w_k)
    weight_sum = sum(weights)
    agg_state = {}
    keys = models[0].keys()
    for k in keys:
        agg_state[k] = sum(w * m[k] for w, m in zip(weights, models)) / weight_sum
    return agg_state


# ========== 联邦主训练流程 ==========
def train_style_alignment(ds_a_train, ds_b_train, ds_c_train, ds_c_val):
    model = StyleFeatureExtractor(246, 128, cfg.DROPOUT_P).to(cfg.DEVICE)
    model.eval()
    model_dict = model.state_dict()
    opt = AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(opt, T_max=cfg.EPOCHS_WARMUP, eta_min=1e-6)
    sample_counts = [len(ds_a_train) + len(ds_c_train), len(ds_b_train) + len(ds_c_train)]

    for epoch in range(cfg.EPOCHS_WARMUP):
        log_message(f"[联邦风格训练 Round {epoch+1}/{cfg.EPOCHS_WARMUP}]")

        model.load_state_dict(model_dict)
        model.train()
        # 创建 DataLoader
        loader_cfg = dict(batch_size=cfg.BATCH_SIZE, shuffle=True)
        loader_a = DataLoader(ds_a_train, **loader_cfg)
        loader_b = DataLoader(ds_b_train, **loader_cfg)
        loader_c = DataLoader(ds_c_train, **loader_cfg)

        local_state_ac, u_mean_ac, loss_ac = train_one_style_epoch_ac(model, loader_a, loader_c, opt)
        local_state_bc, u_mean_bc, loss_bc = train_one_style_epoch_bc(model, loader_b, loader_c, opt)


        model_dict = aggregate_uncertainty_weighted(
            [local_state_ac, local_state_bc], [u_mean_ac, u_mean_bc], sample_counts
        )


        log_message(f"[Epoch {epoch}] train_ac_loss={loss_ac:.4f}, ")
        log_message(f"[Epoch {epoch}] train_bc_loss={loss_bc:.4f}, ")
        log_message(f"✅ 已完成 Round {epoch+1} 聚合")
        scheduler.step()

    os.makedirs(cfg.SAVE_DIR, exist_ok=True)
    torch.save(model_dict, os.path.join(cfg.SAVE_DIR, "style_alignment.pth"))
    log_message("✅ 联邦风格提取器模型已保存")


    feat_dict = {
        'a_train': get_feat_a(model_dict,ds_a_train, 'A-Train'),
        'b_train': get_feat_b(model_dict,ds_b_train, 'B-Train'),
        'c_train': get_feat_c(model_dict,ds_c_train, 'C-Train'),
        'c_val': get_feat_c_val(model_dict,ds_c_val, 'C-Val')
    }


    return feat_dict, model


