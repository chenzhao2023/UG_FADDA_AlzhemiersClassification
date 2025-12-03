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

class StyleFeatureExtractor(nn.Module):
    def __init__(self, input_dim=246, embed_dim=128, dropout_p=0.1):
        super().__init__()
        self.conv_block = ConvBlock1D(input_dim, embed_dim)
        self.dropout = nn.Dropout(p=dropout_p)

        # Stage 1: Swin ×2
        self.stage1_block1 = TransformerBlock1D(dim=embed_dim, window_size=2, num_heads=4)
        self.stage1_block2 = TransformerBlock1D(dim=embed_dim, window_size=2, num_heads=4)

        # Merge & expand
        self.patch_merging_linear = nn.Linear(embed_dim * 2, embed_dim * 2)

        # Stage 2: Swin ×2
        self.stage2_block1 = TransformerBlock1D(dim=embed_dim * 2, window_size=2, num_heads=4)
        self.stage2_block2 = TransformerBlock1D(dim=embed_dim * 2, window_size=2, num_heads=4)

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.cnn = CNNBlock(embed_dim * 2, embed_dim * 2)

    def forward(self, x, mc_dropout=True):
        # conv + pool
        x = self.conv_block(x)
        if mc_dropout:
            x = self.dropout(x)

        # 1st Swin stage
        x = self.stage1_block1(x)
        if mc_dropout:
            x = self.dropout(x)
        x = self.stage1_block2(x)
        if mc_dropout:
            x = self.dropout(x)

        # Patch merging
        x = patch_merging(x)
        x = self.patch_merging_linear(x)
        if mc_dropout:
            x = self.dropout(x)

        # 2nd Swin stage
        x = self.stage2_block1(x)
        if mc_dropout:
            x = self.dropout(x)
        x = self.stage2_block2(x)
        if mc_dropout:
            x = self.dropout(x)

        # Pool and final CNN
        x = x.transpose(1, 2)
        x = self.gap(x).squeeze(-1)
        x = self.cnn(x)
        if mc_dropout:
            x = self.dropout(x)

        return x  # 风格向量
                   # 返回风格向量

