"""CATNet-inspired attention, residual, fusion, and refinement blocks."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class ChannelFocusedSelfAttention(nn.Module):
    """CATNet-style global channel attention with a local depthwise branch."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.local_qkv = nn.Conv2d(
            channels * 3, channels * 3, 3, padding=1,
            groups=channels * 3, bias=False,
        )
        self.local = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels, bias=False
        )
        self.project = nn.Conv2d(channels, channels, 1, bias=False)
        self.temperature = nn.Parameter(torch.ones(1, 1, 1))

    def forward(self, x):
        residual = x
        normalized = self.norm(x)
        q, k, v = self.local_qkv(self.qkv(normalized)).chunk(3, dim=1)
        q = F.normalize(q.flatten(2), dim=-1)
        k = F.normalize(k.flatten(2), dim=-1)
        attention = (q @ k.transpose(-2, -1) * self.temperature).softmax(-1)
        global_feature = (attention @ v.flatten(2)).view_as(v)
        return residual + self.project(global_feature) + self.local(normalized)


class ContentFocusedFeedForward(nn.Module):
    """CATNet CFFN: gated depthwise feed-forward content refinement."""

    def __init__(self, channels, expansion=2):
        super().__init__()
        hidden = channels * expansion
        self.norm = nn.GroupNorm(1, channels)
        self.expand = nn.Conv2d(channels, hidden * 2, 1)
        self.depthwise = nn.Conv2d(
            hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2
        )
        self.project = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        a, b = self.depthwise(self.expand(self.norm(x))).chunk(2, dim=1)
        return x + self.project(F.gelu(a) * b)


class CATBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attention = ChannelFocusedSelfAttention(channels)
        self.feed_forward = ContentFocusedFeedForward(channels)

    def forward(self, x):
        return self.feed_forward(self.attention(x))


class KeyedFeatureFusion(nn.Module):
    """Original-code FFPM/FFDM idea with protected dynamic alpha."""

    def __init__(self, channels):
        super().__init__()
        self.feature_transform = ResBlock(channels)
        self.key_transform = ResBlock(channels)
        self.alpha = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )
        self.protect = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )

    @staticmethod
    def _signed(key):
        return key * 2 - 1

    def encrypt(self, feature, key):
        key = self._signed(key)
        f = self.feature_transform(feature)
        k = self.key_transform(key)
        alpha = 0.10 + 0.85 * self.alpha(torch.cat([f, k], dim=1))
        fused = alpha * feature + (1 - alpha) * key
        return fused, alpha + self.protect(key)

    def decrypt(self, fused, key, protected_alpha):
        key = self._signed(key)
        alpha = (protected_alpha - self.protect(key)).clamp(0.05, 0.99)
        return (fused - (1 - alpha) * key) / alpha


class PostNet(nn.Module):
    def __init__(self, channels=32, blocks=3):
        super().__init__()
        self.entry = nn.Conv2d(1, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.exit = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, image):
        return (image + self.exit(self.blocks(self.entry(image)))).clamp(-1, 1)
