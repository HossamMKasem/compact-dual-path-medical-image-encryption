"""Smart preprocessing and explicit CASNet-style adaptive compressed sensing."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import CATBlock, ResBlock


class SmartPreprocessor(nn.Module):
    """Saliency detector + patch transformer producing block importance."""

    def __init__(self, block_size, channels, heads, depth, normalize_importance=False):
        super().__init__()
        self.block_size = block_size
        self.normalize_importance = normalize_importance
        self.saliency = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.GELU(),
            ResBlock(32),
            ResBlock(32),
            nn.Conv2d(32, 1, 3, padding=1),
        )
        self.patch_embed = nn.Conv2d(1, channels, block_size, stride=block_size)
        layer = nn.TransformerEncoderLayer(
            channels, heads, channels * 2, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, depth)
        self.patch_score = nn.Linear(channels, 1)

    def forward(self, image):
        saliency = self.saliency(image).flatten(1).softmax(-1).view_as(image)
        saliency_blocks = F.avg_pool2d(
            saliency, self.block_size, self.block_size
        )
        tokens = self.patch_embed(image).flatten(2).transpose(1, 2)
        scores = self.patch_score(self.transformer(tokens)).squeeze(-1)
        gh, gw = saliency_blocks.shape[-2:]
        transformer_blocks = scores.softmax(-1).view(-1, 1, gh, gw)
        if self.normalize_importance:
            # Without this, saliency blocks average 1/(H*W) and transformer blocks 1/(gh*gw):
            # a (block_size**2)-fold imbalance, so saliency barely affects the allocation.
            def unit_mean(x):
                return x / x.mean((2, 3), keepdim=True).clamp_min(1e-12)
            importance = 0.5 * (unit_mean(saliency_blocks) + unit_mean(transformer_blocks))
        else:
            importance = saliency_blocks + transformer_blocks
        importance = importance / importance.mean((2, 3), keepdim=True).clamp_min(1e-6)
        return saliency, importance


class AdaptiveSensing(nn.Module):
    """
    CASNet BRA plus an ordered learnable generating matrix.

    Measurements are padded to N values per block, with inactive values zeroed.
    `counts` records the true variable number of measurements in each block.
    """

    def __init__(self, block_size, min_ratio, max_ratio):
        super().__init__()
        self.block_size = block_size
        self.n = block_size * block_size
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        # Feasible integer bounds: every block's realized ratio counts/n stays in [min_ratio, max_ratio].
        self.min_count = math.ceil(min_ratio * self.n - 1e-9)
        self.max_count = math.floor(max_ratio * self.n + 1e-9)
        matrix = torch.empty(self.n, self.n)
        nn.init.orthogonal_(matrix)
        self.phi = nn.Parameter(matrix)
        self.register_buffer(
            "row_index", torch.arange(self.n).view(1, 1, self.n),
            persistent=False,
        )

    def allocate(self, importance, target_ratio):
        batch, _, gh, gw = importance.shape
        target = torch.as_tensor(
            target_ratio, device=importance.device, dtype=importance.dtype
        )
        if target.ndim == 0:
            target = target.repeat(batch)
        target = target.clamp(self.min_ratio, self.max_ratio).view(batch, 1, 1, 1)
        raw = importance * target
        for _ in range(5):
            raw = raw.clamp(self.min_ratio, self.max_ratio)
            raw = raw * target / raw.mean((2, 3), keepdim=True).clamp_min(1e-6)
        ratio_map = raw.clamp(self.min_ratio, self.max_ratio)
        lo, hi = self.min_count, self.max_count
        counts = (ratio_map.flatten(1) * self.n).round().clamp(lo, hi).long()
        # The bounds take precedence: when blocks * lo exceeds the requested budget
        # (rho = min_ratio with non-integer min_ratio * n), the realized rho rises slightly.
        budget = (target.flatten() * gh * gw * self.n).round().long().clamp(gh * gw * lo, gh * gw * hi)
        # Deterministic BRA correction preserves the (feasible) global budget.
        for b in range(batch):
            delta = int(budget[b] - counts[b].sum())
            # stable=True: equal importances are visited in block order on every platform.
            order = torch.argsort(importance[b].flatten(), descending=delta > 0, stable=True).tolist()
            # Plain Python integers: per-element tensor access is very slow on a GPU.
            corrected = counts[b].tolist()
            cursor = 0
            while delta:
                index = order[cursor % len(order)]
                step = 1 if delta > 0 else -1
                candidate = corrected[index] + step
                if lo <= candidate <= hi:
                    corrected[index] = candidate
                    delta -= step
                cursor += 1
            counts[b] = torch.tensor(corrected, device=counts.device, dtype=counts.dtype)
        return ratio_map, counts

    def mask(self, counts):
        return (self.row_index.to(counts.device) < counts.unsqueeze(-1)).to(self.phi.dtype)

    def sample(self, image, counts):
        patches = F.unfold(
            image, self.block_size, stride=self.block_size
        ).transpose(1, 2)
        phi = F.normalize(self.phi, dim=1)
        measurements = torch.einsum("mn,bln->blm", phi, patches)
        return measurements * self.mask(counts)

    def backproject(self, measurements, counts, output_size):
        phi = F.normalize(self.phi, dim=1)
        patches = torch.einsum(
            "nm,blm->bln", phi.transpose(0, 1), measurements * self.mask(counts)
        )
        return F.fold(
            patches.transpose(1, 2), output_size=output_size,
            kernel_size=self.block_size, stride=self.block_size,
        )

    def forward(self, image, importance, target_ratio):
        ratio_map, counts = self.allocate(importance, target_ratio)
        measurements = self.sample(image, counts)
        initial = self.backproject(measurements, counts, image.shape[-2:])
        return measurements, counts, ratio_map, initial


class ReconstructionPhase(nn.Module):
    """Optimization-inspired CS phase guided by CATNet feature blocks."""

    def __init__(self, channels=32):
        super().__init__()
        self.step = nn.Parameter(torch.tensor(0.5))
        self.entry = nn.Conv2d(2, channels, 3, padding=1)
        self.cat = CATBlock(channels)
        self.residual = nn.Sequential(ResBlock(channels), nn.Conv2d(channels, 1, 3, padding=1))

    def forward(self, estimate, gradient, ratio_image):
        estimate = estimate - self.step.sigmoid() * gradient
        feature = self.cat(self.entry(torch.cat([estimate, ratio_image], dim=1)))
        return estimate + self.residual(feature)


class RecNet(nn.Module):
    def __init__(self, sensing, phases=4):
        super().__init__()
        self.sensing = sensing
        self.phases = nn.ModuleList([ReconstructionPhase() for _ in range(phases)])

    def forward(self, measurements, counts, ratio_map, output_size):
        estimate = self.sensing.backproject(measurements, counts, output_size)
        ratio_image = F.interpolate(ratio_map, output_size, mode="nearest")
        for phase in self.phases:
            predicted = self.sensing.sample(estimate, counts)
            error = predicted - measurements
            gradient = self.sensing.backproject(error, counts, output_size)
            estimate = phase(estimate, gradient, ratio_image)
        return estimate.clamp(-1, 1)
