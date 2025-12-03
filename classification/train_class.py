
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
# ========== 可调参数 ==========
GAMMA = 5
TAU_FEAT = 0.6
def log_message(message):
    with open(cfg.LOG_SAVE_PATH, 'a') as log_file:
        log_file.write(message + "\n")
    print(message, flush=True)

# ========== 不确定性加权参数聚合（论文公式） ==========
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



def train_class_alignment(feat_dict, ds_a_train, ds_b_train, ds_c_train, ds_c_val):
    model = DomainNet(input_dim=246, embed_dim=128, num_classes=cfg.NUM_CLASSES, dropout_p=cfg.DROPOUT_P).to(cfg.DEVICE)
    model_dict = model.state_dict()
    sample_counts = [len(ds_a_train), len(ds_b_train), len(ds_c_train)]
    opt = AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(opt, T_max=cfg.EPOCHS_TOTAL, eta_min=1e-6)

    best_acc = -1.0
    best_model_dict = None
    best_metrics = dict(acc=0, auc=0, loss=0, u=0)


    for epoch in range(cfg.EPOCHS_TOTAL):
        log_message(f"[分类训练 Round {epoch+1}/{cfg.EPOCHS_TOTAL}]")

        model.load_state_dict(model_dict)
        model.train()

        # 创建 DataLoader
        loader_cfg = dict(batch_size=cfg.BATCH_SIZE, shuffle=True)
        loader_a = DataLoader(ds_a_train, **loader_cfg)
        loader_b = DataLoader(ds_b_train, **loader_cfg)
        loader_c = DataLoader(ds_c_train, **loader_cfg)

        loader_val_c = DataLoader(ds_c_val, **loader_cfg)

        local_state_a, acc_a, loss_a, u_mean_a = train_one_epoch_a(model, loader_a, opt, feat_dict)
        local_state_b, acc_b, loss_b, u_mean_b = train_one_epoch_b(model, loader_b, opt, feat_dict)
        local_state_c, acc_c, loss_c, u_mean_c = train_one_epoch_c(model, loader_c, opt, feat_dict)

        model_dict = aggregate_uncertainty_weighted(
                [local_state_a, local_state_b, local_state_c],
                [u_mean_a, u_mean_b, u_mean_c],
                [len(ds_a_train), len(ds_b_train), len(ds_c_train)]
            )
        model.eval()
        model_new = DomainNet(input_dim=246, embed_dim=128, num_classes=cfg.NUM_CLASSES,
                                  dropout_p=cfg.DROPOUT_P).to(
                cfg.DEVICE)
        model_new.load_state_dict(model_dict)

        acc_c_val, val_loss_c, val_u_c = val_one_epoch_c(model_new, loader_val_c, feat_dict)

        auc = 0
        if acc_c_val > best_acc:
            best_acc = acc_c_val
            best_model_dict = copy.deepcopy(model_dict)
            best_metrics = dict(acc=acc_c_val, auc=auc, loss=val_loss_c, u=val_u_c)

        # 保存最终最优模型
    os.makedirs(cfg.SAVE_DIR, exist_ok=True)
    torch.save(best_model_dict, os.path.join(cfg.SAVE_DIR, "class_alignment_best.pth"))
    print("class_alignment_best.pth")

    print("最佳验证集表现:")
    print(f"ACC = {best_metrics['acc']:.2f}%, "
              f"LOSS = {best_metrics['loss']:.4f}, UNCERTAINTY = {best_metrics['u']:.4f}")
    return model_dict
