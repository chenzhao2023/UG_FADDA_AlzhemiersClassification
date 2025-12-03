
import torch
import torch.nn.functional as F
import torch




def KL_style_loss(Fs, Ft, Us, Ut, eps: float = 1e-6) -> torch.Tensor:
    """
    KL 散度风格对齐损失，带 ε 限幅：
    Fs: 源域风格向量，形状 [d]
    Ft: 目标域风格向量，形状 [d]
    Us: 源域不确定性（方差或其他度量标量），形状 [1] 或 [d]
    Ut: 目标域不确定性，形状 同 Us
    eps: 下限，避免除零或 log(0)
    """
    # 对不确定性做下限截断
    Us = torch.clamp(Us, min=eps)
    Ut = torch.clamp(Ut, min=eps)

    # 计算两项
    term1 = (Us / Ut) * (Ft - Fs).pow(2)       # 均值差异加权
    term2 = torch.log(Ut / Us)                # 方差比的对数
    # 最终取平均
    loss = 0.5 * torch.mean(term1 + term2)
    return loss



def uce_loss(alpha, y_true, class_weights=None):
    """
    UCE 损失（基于 Dirichlet 分布的不确定性感知交叉熵）
    alpha: 模型输出的 Dirichlet 参数
    y_true: one-hot 标签向量
    class_weights: 类别权重张量 (num_classes,)
    """
    S = torch.sum(alpha, dim=1, keepdim=True)
    loglikelihood = torch.sum(y_true * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)
    if class_weights is not None:
        weights = torch.sum(y_true * class_weights.view(1, -1), dim=1, keepdim=True)
        loglikelihood = loglikelihood * weights
    return torch.mean(loglikelihood)



def mse_consistency_loss(prev_feat_mean, curr_feat_mean):
    """
    全局一致性损失（上一个 epoch 均值与当前均值之间的 MSE）
    """
    if prev_feat_mean is None:
        return torch.tensor(0.0, device=curr_feat_mean.device)
    return torch.mean((prev_feat_mean - curr_feat_mean).pow(2))