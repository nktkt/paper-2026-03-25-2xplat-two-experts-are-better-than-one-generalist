"""Evaluation metrics for novel view synthesis and pose estimation."""

from __future__ import annotations

import math

import torch


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute Peak Signal-to-Noise Ratio.

    Args:
        pred: (B, 3, H, W) predicted image in [0, 1]
        target: (B, 3, H, W) ground truth image in [0, 1]

    Returns:
        Mean PSNR in dB
    """
    mse = ((pred - target) ** 2).mean(dim=[1, 2, 3])
    return (-10 * torch.log10(mse.clamp(min=1e-10))).mean()


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    C1: float = 0.01**2,
    C2: float = 0.03**2,
) -> torch.Tensor:
    """Compute Structural Similarity Index.

    Args:
        pred: (B, 3, H, W) predicted image in [0, 1]
        target: (B, 3, H, W) ground truth image in [0, 1]

    Returns:
        Mean SSIM
    """
    # Create Gaussian window
    sigma = 1.5
    coords = torch.arange(window_size, dtype=torch.float32, device=pred.device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    window = (g.unsqueeze(0) * g.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
    window = window / window.sum()
    window = window.expand(3, 1, -1, -1)

    pad = window_size // 2

    mu1 = torch.nn.functional.conv2d(pred, window, padding=pad, groups=3)
    mu2 = torch.nn.functional.conv2d(target, window, padding=pad, groups=3)

    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = torch.nn.functional.conv2d(pred**2, window, padding=pad, groups=3) - mu1_sq
    sigma2_sq = torch.nn.functional.conv2d(target**2, window, padding=pad, groups=3) - mu2_sq
    sigma12 = torch.nn.functional.conv2d(pred * target, window, padding=pad, groups=3) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return ssim_map.mean()


def pose_angular_error(R_pred: torch.Tensor, R_gt: torch.Tensor) -> torch.Tensor:
    """Compute angular error between rotation matrices.

    Args:
        R_pred: (..., 3, 3) predicted rotations
        R_gt: (..., 3, 3) ground truth rotations

    Returns:
        Angular errors in degrees (...)
    """
    R_diff = R_gt.transpose(-1, -2) @ R_pred
    trace = R_diff.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cos_angle = ((trace - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    return torch.arccos(cos_angle) * 180 / math.pi


def pose_auc(errors: torch.Tensor, thresholds: list[float] | None = None) -> dict[str, float]:
    """Compute AUC of cumulative angular error curve.

    Args:
        errors: (N,) angular errors in degrees
        thresholds: List of thresholds (default: [5, 10, 20])

    Returns:
        Dict with AUC at each threshold
    """
    if thresholds is None:
        thresholds = [5.0, 10.0, 20.0]

    results = {}
    for thresh in thresholds:
        fraction = (errors <= thresh).float().mean().item()
        results[f"AUC@{thresh}deg"] = fraction

    return results
