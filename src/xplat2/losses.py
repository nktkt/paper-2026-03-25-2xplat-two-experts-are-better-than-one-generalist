"""Loss functions for 2Xplat training.

Implements:
- Rendering loss (Eq. 5): L_MSE + lambda_perc * L_perc
- Camera loss (Eq. 8): relative rotation + translation + intrinsic losses
- Overall loss (Eq. 4): L_render + L_cam
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from xplat2.utils import compose_extrinsic, relative_pose


def rendering_loss(
    rendered: torch.Tensor,
    target: torch.Tensor,
    lambda_perc: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Compute rendering loss (Eq. 5).

    Args:
        rendered: (B, 3, H, W) rendered image
        target: (B, 3, H, W) ground truth image
        lambda_perc: Weight for perceptual loss

    Returns:
        Dict with "total", "mse", and "perceptual" losses
    """
    mse_loss = F.mse_loss(rendered, target)

    # Simplified perceptual loss: multi-scale patch-based L1
    # (placeholder for VGG-based LPIPS)
    perc_loss = torch.tensor(0.0, device=rendered.device)
    for scale in [1, 2, 4]:
        if rendered.shape[-1] // scale >= 4:
            r_down = F.avg_pool2d(rendered, scale) if scale > 1 else rendered
            t_down = F.avg_pool2d(target, scale) if scale > 1 else target
            perc_loss = perc_loss + F.l1_loss(r_down, t_down)
    perc_loss = perc_loss / 3.0

    total = mse_loss + lambda_perc * perc_loss

    return {"total": total, "mse": mse_loss, "perceptual": perc_loss}


def rotation_loss(R_pred: torch.Tensor, R_gt: torch.Tensor) -> torch.Tensor:
    """Compute relative rotation angular error (Eq. 7).

    L_R(i,j) = arccos((tr(R_gt^T @ R_pred) - 1) / 2)

    Args:
        R_pred: (..., 3, 3) predicted relative rotation
        R_gt: (..., 3, 3) ground truth relative rotation

    Returns:
        Angular error in radians (scalar)
    """
    R_diff = R_gt.transpose(-1, -2) @ R_pred
    trace = R_diff.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    # Clamp for numerical stability
    cos_angle = ((trace - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    return torch.arccos(cos_angle).mean()


def translation_loss(
    t_pred: torch.Tensor, t_gt: torch.Tensor, delta: float = 1.0
) -> torch.Tensor:
    """Compute relative translation Huber loss (Eq. 7).

    Args:
        t_pred: (..., 3) predicted relative translation
        t_gt: (..., 3) ground truth relative translation
        delta: Huber loss threshold

    Returns:
        Huber loss (scalar)
    """
    return F.huber_loss(t_pred, t_gt, delta=delta)


def intrinsic_loss(K_pred: torch.Tensor, K_gt: torch.Tensor) -> torch.Tensor:
    """Compute intrinsic L2 loss.

    Args:
        K_pred: (B, N, 3, 3) predicted intrinsics
        K_gt: (B, N, 3, 3) ground truth intrinsics

    Returns:
        L2 loss (scalar)
    """
    return F.mse_loss(K_pred, K_gt)


def camera_loss(
    R_pred: torch.Tensor,
    t_pred: torch.Tensor,
    K_pred: torch.Tensor,
    R_gt: torch.Tensor,
    t_gt: torch.Tensor,
    K_gt: torch.Tensor,
    lambda_R: float = 0.1,
    lambda_t: float = 10.0,
    lambda_K: float = 0.5,
    huber_delta: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute camera supervision loss (Eq. 8).

    Uses relative pose loss over all view pairs to handle global frame
    ambiguity.

    Args:
        R_pred: (B, N, 3, 3) predicted rotations
        t_pred: (B, N, 3) predicted translations
        K_pred: (B, N, 3, 3) predicted intrinsics
        R_gt: (B, N, 3, 3) ground truth rotations
        t_gt: (B, N, 3) ground truth translations
        K_gt: (B, N, 3, 3) ground truth intrinsics
        lambda_R, lambda_t, lambda_K: loss weights

    Returns:
        Dict with "total", "rotation", "translation", "intrinsic" losses
    """
    B, N = R_pred.shape[:2]

    # Compute relative poses for all pairs
    rot_losses = []
    trans_losses = []

    for i in range(N):
        for j in range(N):
            if i == j:
                continue

            # Predicted relative pose
            T_pred_i = compose_extrinsic(R_pred[:, i], t_pred[:, i])
            T_pred_j = compose_extrinsic(R_pred[:, j], t_pred[:, j])
            T_rel_pred = relative_pose(T_pred_i, T_pred_j)

            # GT relative pose
            T_gt_i = compose_extrinsic(R_gt[:, i], t_gt[:, i])
            T_gt_j = compose_extrinsic(R_gt[:, j], t_gt[:, j])
            T_rel_gt = relative_pose(T_gt_i, T_gt_j)

            R_rel_pred = T_rel_pred[:, :3, :3]
            R_rel_gt = T_rel_gt[:, :3, :3]
            t_rel_pred = T_rel_pred[:, :3, 3]
            t_rel_gt = T_rel_gt[:, :3, 3]

            rot_losses.append(rotation_loss(R_rel_pred, R_rel_gt))
            trans_losses.append(translation_loss(t_rel_pred, t_rel_gt, huber_delta))

    if rot_losses:
        avg_rot = torch.stack(rot_losses).mean()
        avg_trans = torch.stack(trans_losses).mean()
    else:
        avg_rot = torch.tensor(0.0, device=R_pred.device)
        avg_trans = torch.tensor(0.0, device=R_pred.device)

    k_loss = intrinsic_loss(K_pred, K_gt)

    total = lambda_R * avg_rot + lambda_t * avg_trans + lambda_K * k_loss

    return {
        "total": total,
        "rotation": avg_rot,
        "translation": avg_trans,
        "intrinsic": k_loss,
    }
