"""Dataset-level reconstruction, compression, and encryption metrics."""

import math

import torch
import torch.nn.functional as F


def psnr(reference, estimate):
    mse = F.mse_loss(estimate, reference).item()
    return 100.0 if mse == 0 else 10.0 * math.log10(4.0 / mse)


def ssim(reference, estimate, window=7):
    """Mean local SSIM for tensors normalized to [-1, 1]."""
    x = (reference + 1.0) * 0.5
    y = (estimate + 1.0) * 0.5
    padding = window // 2
    mu_x = F.avg_pool2d(x, window, stride=1, padding=padding)
    mu_y = F.avg_pool2d(y, window, stride=1, padding=padding)
    sigma_x = F.avg_pool2d(x * x, window, 1, padding) - mu_x.square()
    sigma_y = F.avg_pool2d(y * y, window, 1, padding) - mu_y.square()
    sigma_xy = F.avg_pool2d(x * y, window, 1, padding) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    )
    return float(score.mean().item())


def mae(reference, estimate):
    return float(F.l1_loss(estimate, reference).item())


def _uint8(value):
    return ((value.detach().flatten().cpu().clamp(-1, 1) + 1) * 127.5).round().to(torch.int64)


def entropy(value):
    quantized = _uint8(value)
    probabilities = torch.bincount(quantized, minlength=256).double()
    probabilities = probabilities[probabilities > 0] / probabilities.sum()
    return float(-(probabilities * probabilities.log2()).sum().item())


def adjacent_correlation(value):
    flat = _uint8(value).double()
    if flat.numel() < 2:
        return 0.0
    x, y = flat[:-1], flat[1:]
    x, y = x - x.mean(), y - y.mean()
    denominator = torch.sqrt(x.square().mean() * y.square().mean()).clamp_min(1e-12)
    return float(((x * y).mean() / denominator).item())


def npcr(first, second):
    return float((_uint8(first) != _uint8(second)).float().mean().item() * 100.0)


def uaci(first, second):
    a, b = _uint8(first).double(), _uint8(second).double()
    return float((a - b).abs().mean().item() / 255.0 * 100.0)


def effective_measurement_ratio(counts, image):
    return float(counts.sum().item() / image.numel())


def total_packet_ratio(measurement_cipher, feature_cipher, image):
    """Stored scalar elements relative to the original image scalar count."""
    return float((measurement_cipher.numel() + feature_cipher.numel()) / image.numel())
