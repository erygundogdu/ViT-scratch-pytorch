import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Embedding(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.patch_size = 8
        self.shape = 32
        self.c = 3
        self.n = (self.shape // self.patch_size) ** 2
        self.layer = nn.Linear(self.patch_size**2 * self.c, d)
        self.pos = nn.Parameter(torch.randn(self.n + 1, d))
        self.cls = nn.Parameter(torch.randn(1, d))

    def positions(self, rows, cols):
        # Resize only the patch grid, keeping the class token's position intact.
        side = self.shape // self.patch_size
        if (rows, cols) == (side, side):
            return self.pos
        grid = self.pos[1:].T.reshape(1, -1, side, side)
        grid = F.interpolate(grid, (rows, cols), mode="bicubic", align_corners=False)
        return torch.cat((self.pos[:1], grid.flatten(2)[0].T), dim=0)

    def forward(self, x):
        if x.ndim != 4 or x.size(1) != self.c:
            raise ValueError(f"Expected [batch, {self.c}, height, width], got {tuple(x.shape)}")
        batch, _, height, width = x.shape
        p = self.patch_size
        if min(height, width) < p or height % p or width % p:
            raise ValueError(f"Height and width must be positive multiples of {p}")
        rows, cols = height // p, width // p
        patches = x.unfold(2, p, p).unfold(3, p, p)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(batch, rows * cols, self.c * p * p)
        cls_tokens = self.cls.unsqueeze(0).expand(batch, -1, -1)
        tokens = torch.cat((cls_tokens, self.layer(patches)), dim=1)
        return tokens + self.positions(rows, cols)


class SA(nn.Module):
    def __init__(self, d, num_heads):
        super().__init__()
        self.dim = d // num_heads
        self.layer = nn.Linear(d, 3 * self.dim)
        self.softm = nn.Softmax(dim=-1)
        self.scale = math.sqrt(self.dim)

    def forward(self, x):
        q, k, v = self.layer(x).split(self.dim, dim=-1)
        attn = self.softm((q @ k.transpose(-2, -1)) / self.scale)
        return attn @ v


class MSA(nn.Module):
    def __init__(self, num_heads, d):
        super().__init__()
        if num_heads <= 0 or d % num_heads:
            raise ValueError("num_heads must be positive and divide the embedding dimension")
        self.layer = nn.Linear(d, d)
        self.msa = nn.ModuleList([SA(d, num_heads) for _ in range(num_heads)])

    def forward(self, x):
        return self.layer(torch.cat([head(x) for head in self.msa], dim=-1))


class EncoderBlock(nn.Module):
    def __init__(self, d, num_heads):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(d)
        self.layernorm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))
        self.msa = MSA(num_heads, d)

    def forward(self, x):
        z = self.msa(self.layernorm1(x)) + x
        return self.mlp(self.layernorm2(z)) + z


class Encoder(nn.Module):
    def __init__(self, l, d, num_heads):
        super().__init__()
        self.encoder = nn.ModuleList([EncoderBlock(d, num_heads) for _ in range(l)])
        self.embedding = Embedding(d)

    def forward(self, x):
        z = self.embedding(x)
        for block in self.encoder:
            z = block(z)
        return z


class Head(nn.Module):
    def __init__(self, d, num_cls):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, num_cls))
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        return self.mlp(self.norm(x))


class ViTClassifier(nn.Module):
    def __init__(self, l, d, num_heads, cls):
        super().__init__()
        self.encoder = Encoder(l, d, num_heads=num_heads)
        self.head = Head(d, cls)

    def forward(self, x):
        tokens = self.encoder(x)
        return self.head(tokens[:, 0, :])
