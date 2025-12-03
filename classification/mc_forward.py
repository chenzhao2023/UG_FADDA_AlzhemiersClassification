
import torch



def mc_forward_val(model, x, feat_a, feat_b, feat_c, T=10):
    prob_list, alpha_list, uncertainty_list, feat_list = [], [], [], []
    with torch.no_grad():  # ✅ 避免不必要的计算图构建
        for _ in range(T):
            (probs, alpha, U), f_feat = model(x, feat_a, feat_b, feat_c, mc_dropout=True)
            prob_list.append(probs)
            alpha_list.append(alpha)
            uncertainty_list.append(U)
            feat_list.append(f_feat)
    probs = torch.stack(prob_list).mean(dim=0)
    alpha = torch.stack(alpha_list).mean(dim=0)
    uncertainty = torch.stack(uncertainty_list).mean(dim=0)
    f_feat = torch.stack(feat_list).mean(dim=0)
    return probs, alpha, uncertainty, f_feat


def mc_forward(model, x, feat_a, feat_b, feat_c,T=10):
    # 单次前向推理（有 Dropout）
    prob_list, alpha_list, uncertainty_list, feat_list = [], [], [], []
    for _ in range(T):
        (probs, alpha, U), f_feat = model(x, feat_a, feat_b, feat_c, mc_dropout=True)
        prob_list.append(probs)
        alpha_list.append(alpha)
        uncertainty_list.append(U)
        feat_list.append(f_feat)
    probs = torch.stack(prob_list).mean(dim=0)
    alpha = torch.stack(alpha_list).mean(dim=0)
    uncertainty = torch.stack(uncertainty_list).mean(dim=0)
    f_feat = torch.stack(feat_list).mean(dim=0)
    return probs, alpha, uncertainty, f_feat


def safe_extend_uncertainty(U_tensor, uncertainty_list):
    U_arr = U_tensor.detach().cpu().numpy().squeeze()
    if U_arr.ndim == 0:
        uncertainty_list.append(U_arr.item())
    else:
        uncertainty_list.extend(U_arr.tolist())