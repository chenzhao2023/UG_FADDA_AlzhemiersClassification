
import torch
import torch.nn.functional as F
from config import cfg
import copy
from loss import uce_loss,mse_consistency_loss
from sklearn.metrics import recall_score, roc_auc_score
from classification.mc_forward import mc_forward,mc_forward_val,safe_extend_uncertainty

# def log_message(message):
#     with open(cfg.LOG_SAVE_PATH, 'a') as log_file:
#         log_file.write(message + "\n")
#     print(message, flush=True)
# ========== 分类训练 c ==========
def train_one_epoch_c(model, loader_c, optimizer, feat_dict, class_weights=None):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    prev_feat_mean = None
    all_preds, all_labels = [], []
    all_probs = []
    all_uncertainties = []

    for x, y, _ in loader_c:
        if x.size(0) == 1:
            continue
        x, y = x.to(cfg.DEVICE), y.to(cfg.DEVICE)

        feat_a = feat_dict['a_train'].repeat(x.size(0), 1).to(cfg.DEVICE)
        feat_b = feat_dict['b_train'].repeat(x.size(0), 1).to(cfg.DEVICE)
        feat_c = feat_dict['c_train'].repeat(x.size(0), 1).to(cfg.DEVICE)

        probs, alpha, U, f_feat = mc_forward(model, x, feat_a, feat_b, feat_c)
        alpha = alpha * cfg.NUM_CLASSES / alpha.sum(dim=1, keepdim=True)

        y_true = F.one_hot(y, cfg.NUM_CLASSES).float()
        loss_uce_val = uce_loss(alpha, y_true, class_weights=class_weights)

        f_mean = f_feat.mean(dim=0, keepdim=True)
        loss_cons = mse_consistency_loss(prev_feat_mean, f_mean) if prev_feat_mean is not None else 0.
        prev_feat_mean = f_mean.detach()

        loss = cfg.LAMBDA_UCE * loss_uce_val + cfg.LAMBDA_CONSISTENCY * loss_cons

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(probs, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.append(probs.detach().cpu())  # 保存softmax概率
        safe_extend_uncertainty(U, all_uncertainties)

    acc = correct / total * 100
    sen = recall_score(all_labels, all_preds) * 100
    probs_np = torch.cat(all_probs, dim=0).numpy()
    labels_np = F.one_hot(torch.tensor(all_labels), cfg.NUM_CLASSES).numpy()
    auc = roc_auc_score(labels_np, probs_np, average='macro') * 100
    avg_loss = total_loss / len(loader_c)
    avg_u = sum(all_uncertainties) / len(all_uncertainties)

    print(
        f"✅ [train_one_epoch_c] ACC={acc:.4f}%, SEN={sen:.4f}%, AUC={auc:.4f}%, LOSS={avg_loss:.4f}, UNCERTAINTY={avg_u:.4f}")
    return copy.deepcopy(model.state_dict()), acc, avg_loss, avg_u


# ========== 验证 c ==========
def val_one_epoch_c(model, loader_val_c, feat_dict):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds, all_labels = [], []
    all_probs = []
    all_uncertainties = []

    with torch.no_grad():
        for x, y, _ in loader_val_c:
            if x.size(0) == 1:
                continue
            x, y = x.to(cfg.DEVICE), y.to(cfg.DEVICE)

            feat_a = feat_dict['a_train'].repeat(x.size(0), 1).to(cfg.DEVICE)
            feat_b = feat_dict['b_train'].repeat(x.size(0), 1).to(cfg.DEVICE)
            feat_c = feat_dict['c_val'].repeat(x.size(0), 1).to(cfg.DEVICE)

            probs, alpha, U, _ = mc_forward_val(model, x, feat_a, feat_b, feat_c, T=10)
            alpha = alpha * cfg.NUM_CLASSES / alpha.sum(dim=1, keepdim=True)


            preds = torch.argmax(probs, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.append(probs.cpu())  # 保存softmax概率
            safe_extend_uncertainty(U, all_uncertainties)

    acc = correct / total * 100
    sen = recall_score(all_labels, all_preds) * 100
    probs_np = torch.cat(all_probs, dim=0).numpy()
    labels_np = F.one_hot(torch.tensor(all_labels), cfg.NUM_CLASSES).numpy()
    auc = roc_auc_score(labels_np, probs_np, average='macro') * 100
    avg_u = sum(all_uncertainties) / len(all_uncertainties)

    print(
        f"✅ [val_one_epoch_c] ACC={acc:.2f}%, SEN={sen:.2f}%, AUC={auc:.2f}%")
    return acc, avg_u