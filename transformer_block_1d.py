
import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

class WindowAttention1D(nn.Module):
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.window_size = window_size
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        B, L, C = x.shape
        assert L % self.window_size == 0, "Length must be divisible by window size"
        x = x.view(B, L // self.window_size, self.window_size, C).reshape(-1, self.window_size, C)
        x, _ = self.attn(x, x, x)
        return x.reshape(B, L, C)

class TransformerBlock1D(nn.Module):
    def __init__(self, dim, window_size=4, num_heads=4, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = WindowAttention1D(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp1 = MLP(dim, int(dim * mlp_ratio))

        self.norm3 = nn.LayerNorm(dim)
        self.attn2 = WindowAttention1D(dim, window_size, num_heads)  # Shifted window attention
        self.norm4 = nn.LayerNorm(dim)
        self.mlp2 = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x):
        # First block: W-MSA + MLP
        x1 = x + self.attn1(self.norm1(x))
        x1 = x1 + self.mlp1(self.norm2(x1))

        x2 = x1 + self.attn2(self.norm3(x1))
        x2 = x2 + self.mlp2(self.norm4(x2))
        return x2
