import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_block_1d import TransformerBlock1D


# Patch Merging block
def patch_merging(x):
    B, L, C = x.shape
    assert L % 2 == 0, "Patch Merging expects even sequence length"
    x0 = x[:, 0::2, :]  # even positions
    x1 = x[:, 1::2, :]  # odd positions
    x_cat = torch.cat([x0, x1], dim=-1)  # [B, L//2, 2C]
    return x_cat

# -------- MLP Block --------
class MLPBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# -------- Swin Transformer Block（简化）--------
class SwinBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = MLPBlock(dim)

    def forward(self, x):
        identity = x
        x = self.ln1(x)
        x, _ = self.attn(x, x, x)
        x = x + identity
        identity = x
        x = self.ln2(x)
        x = self.mlp(x)
        return x + identity

# -------- CNN Block（提取融合信息）--------
class CNNBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.seq(x)

# -------- 初始 Conv Block + MaxPooling --------
class ConvBlock1D(nn.Module):
    """
    输入形状：(B, 8, 246)，在通道维做 1D 卷积 + 池化
    输出：(B, 4, 128)
    """
    def __init__(self, in_dim=246, out_dim=128):
        super().__init__()
        self.conv = nn.Conv1d(in_channels=in_dim, out_channels=out_dim, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(out_dim)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)  # 模板数减半（8→4）

    def forward(self, x):
        x = x.transpose(1, 2)        # (B, 8, 246) → (B, 246, 8)
        x = self.conv(x)             # → (B, 128, 8)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)             # → (B, 128, 4)
        return x.transpose(1, 2)     # → (B, 4, 128)

class FeatureExtractor(nn.Module):
    def __init__(self, input_dim=246, embed_dim=128, dropout_p=0.1):
        super().__init__()
        self.conv_block = ConvBlock1D(input_dim, embed_dim)

        # Stage 1: Swin Block ×2
        self.stage1_block1 = TransformerBlock1D(dim=embed_dim, window_size=2, num_heads=4)
        self.stage1_block2 = TransformerBlock1D(dim=embed_dim, window_size=2, num_heads=4)

        self.patch_merging_linear = nn.Linear(embed_dim * 2, embed_dim * 2)

        # Stage 2: Swin Block ×2
        self.stage2_block1 = TransformerBlock1D(dim=embed_dim * 2, window_size=2, num_heads=4)
        self.stage2_block2 = TransformerBlock1D(dim=embed_dim * 2, window_size=2, num_heads=4)

        self.cnn = CNNBlock(embed_dim * 2, embed_dim * 2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x, mc_dropout=True):
        x = self.conv_block(x)         # (B, 4, 128)
        x = self.stage1_block1(x)
        x = self.stage1_block2(x)

        x = patch_merging(x)  # [B, 2, 256]
        x = self.patch_merging_linear(x)  # Linear projection

        x = self.stage2_block1(x)
        x = self.stage2_block2(x)
        x = x.transpose(1, 2)          # (B, 256, 2)
        x = self.gap(x).squeeze(-1)    # (B, 256)
        x = self.cnn(x)                # (B, 256)
        if mc_dropout:
            x = F.dropout(x, p=self.dropout.p, training=True)  # Force Dropout during inference

        return x
                   # 返回风格向量


class EvidentialClassifier(torch.nn.Module):
    def __init__(self, in_dim, num_classes, dropout_p=0.1):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_dim, in_dim)
        self.fc2 = torch.nn.Linear(in_dim, in_dim // 2)
        self.fc3 = torch.nn.Linear(in_dim // 2, num_classes)
        self.dropout = torch.nn.Dropout(p=dropout_p)
        self.num_classes = num_classes

    def forward(self, x, mc_dropout=True):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        if mc_dropout:
            x = self.dropout(x)
        evidence = F.softplus(self.fc3(x))     # 证据值 ≥0
        alpha = evidence + 1.0                 # Dirichlet α
        probs = alpha / alpha.sum(dim=1, keepdim=True)     # 类别概率
        uncertainty = self.num_classes / alpha.sum(dim=1, keepdim=True)  # 不确定性
        return probs, alpha, uncertainty



class DomainNet(nn.Module):
    def __init__(self, input_dim=246, embed_dim=128, num_classes=2, dropout_p=0.1):
        super().__init__()
        self.feature_extractor = FeatureExtractor(input_dim, embed_dim, dropout_p)
        self.classifier = EvidentialClassifier(in_dim=256 * 4, num_classes=num_classes, dropout_p=dropout_p)

    def forward(self, x, feat_a, feat_b, feat_c, mc_dropout=True):
        f_feat = self.feature_extractor(x, mc_dropout)
        f_cat = torch.cat([f_feat, feat_a, feat_b, feat_c], dim=1)
        return self.classifier(f_cat, mc_dropout), f_feat