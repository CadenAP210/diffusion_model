"""Noise-prediction networks: an MLP for 2-D points and a small U-Net for 8x8 images.

Both take the (possibly fractional) timestep through a sinusoidal embedding, and optionally a
class label. Label `num_classes` is the "no label" token used for classifier-free guidance.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim, max_period=10000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


class Conditioning(nn.Module):
    """Time embedding, plus a learned class embedding when the model is conditional."""

    def __init__(self, dim, num_classes=None):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim * 4))
        self.num_classes = num_classes
        if num_classes is not None:
            self.label = nn.Embedding(num_classes + 1, dim * 4)  # +1: the null label

    def forward(self, t, y=None):
        e = self.mlp(timestep_embedding(t, self.dim))
        if self.num_classes is not None:
            if y is None:
                y = torch.full((t.shape[0],), self.num_classes, device=t.device, dtype=torch.long)
            e = e + self.label(y)
        return e


class MLPDenoiser(nn.Module):
    def __init__(self, dim=2, hidden=256, depth=4, emb=64):
        super().__init__()
        self.cond = Conditioning(emb)
        self.inp = nn.Linear(dim, hidden)
        self.blocks = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(depth))
        self.embs = nn.ModuleList(nn.Linear(emb * 4, hidden) for _ in range(depth))
        self.out = nn.Linear(hidden, dim)

    def forward(self, x, t, y=None):
        e = self.cond(t)
        h = self.inp(x)
        for block, proj in zip(self.blocks, self.embs):
            h = h + block(F.silu(h + proj(e)))
        return self.out(F.silu(h))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, cout * 2)  # scale and shift
        self.norm2 = nn.GroupNorm(8, cout)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(e))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.drop(F.silu(h)))
        return self.skip(x) + h


class SelfAttention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        s = self.norm(x).flatten(2).transpose(1, 2)
        out, _ = self.attn(s, s, s, need_weights=False)
        return x + out.transpose(1, 2).reshape(b, c, h, w)


class UNet(nn.Module):
    """8x8 -> 4x4 -> 2x2 and back, two residual blocks per level, attention at 4x4 and 2x2."""

    def __init__(self, channels=1, base=64, mults=(1, 2, 2), num_classes=None, dropout=0.1):
        super().__init__()
        emb = base * 4
        chans = [base * m for m in mults]
        self.cond = Conditioning(base, num_classes)
        self.inp = nn.Conv2d(channels, base, 3, padding=1)

        # encoder; `skips` records the channel count of every activation saved for the decoder
        self.down = nn.ModuleList()
        skips = [base]
        c = base
        for i, co in enumerate(chans):
            level = nn.ModuleList([ResBlock(c, co, emb, dropout), ResBlock(co, co, emb, dropout)])
            if i > 0:
                level.append(SelfAttention(co))
            self.down.append(level)
            c = co
            skips += [co, co]
            if i < len(chans) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                skips.append(c)

        self.mid = nn.ModuleList([ResBlock(c, c, emb, dropout), SelfAttention(c), ResBlock(c, c, emb, dropout)])

        # decoder: three blocks per level, each taking one saved activation
        self.up = nn.ModuleList()
        self.attn_up = nn.ModuleDict()
        self.upsample = nn.ModuleList()
        for i in reversed(range(len(chans))):
            co = chans[i]
            blocks = nn.ModuleList()
            for _ in range(3):
                blocks.append(ResBlock(c + skips.pop(), co, emb, dropout))
                c = co
            self.up.append(blocks)
            if i > 0:
                self.attn_up[str(i)] = SelfAttention(co)
                self.upsample.append(nn.Conv2d(co, co, 3, padding=1))
        assert not skips

        self.out_norm = nn.GroupNorm(8, base)
        self.out = nn.Conv2d(base, channels, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, y=None):
        e = self.cond(t, y)
        h = self.inp(x)
        hs = [h]
        for level in self.down:
            if len(level) == 1 and isinstance(level[0], nn.Conv2d):  # downsample
                h = level[0](h)
                hs.append(h)
                continue
            for layer in level:
                if isinstance(layer, ResBlock):
                    h = layer(h, e)
                    hs.append(h)
                else:
                    h = layer(h)
                    hs[-1] = h
        for layer in self.mid:
            h = layer(h, e) if isinstance(layer, ResBlock) else layer(h)
        n = len(self.up)
        for k, blocks in enumerate(self.up):
            i = n - 1 - k
            for block in blocks:
                h = block(torch.cat([h, hs.pop()], dim=1), e)
            if i > 0:
                h = self.attn_up[str(i)](h)
                h = F.interpolate(h, scale_factor=2, mode="nearest")
                h = self.upsample[k](h)
        return self.out(F.silu(self.out_norm(h)))
