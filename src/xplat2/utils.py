"""Camera and rotation utility functions."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def quaternion_to_rotation_matrix(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion (w, x, y, z) to 3x3 rotation matrix.

    Args:
        q: (..., 4) quaternion tensor

    Returns:
        (..., 3, 3) rotation matrix
    """
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)

    R = torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )
    return R.reshape(*q.shape[:-1], 3, 3)


def rotation_matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """Convert 3x3 rotation matrix to unit quaternion (w, x, y, z).

    Args:
        R: (..., 3, 3) rotation matrix

    Returns:
        (..., 4) quaternion
    """
    batch_shape = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

    q = torch.zeros(R.shape[0], 4, device=R.device, dtype=R.dtype)

    s = torch.sqrt(torch.clamp(trace + 1.0, min=1e-10)) * 2
    q[:, 0] = 0.25 * s
    q[:, 1] = (R[:, 2, 1] - R[:, 1, 2]) / s
    q[:, 2] = (R[:, 0, 2] - R[:, 2, 0]) / s
    q[:, 3] = (R[:, 1, 0] - R[:, 0, 1]) / s

    return F.normalize(q, dim=-1).reshape(*batch_shape, 4)


def make_intrinsic_matrix(fx: torch.Tensor, fy: torch.Tensor,
                          cx: torch.Tensor, cy: torch.Tensor) -> torch.Tensor:
    """Build 3x3 intrinsic matrix from focal lengths and principal point.

    Args:
        fx, fy, cx, cy: (...,) scalars

    Returns:
        (..., 3, 3) intrinsic matrix
    """
    batch_shape = fx.shape
    K = torch.zeros(*batch_shape, 3, 3, device=fx.device, dtype=fx.dtype)
    K[..., 0, 0] = fx
    K[..., 1, 1] = fy
    K[..., 0, 2] = cx
    K[..., 1, 2] = cy
    K[..., 2, 2] = 1.0
    return K


def compose_extrinsic(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Compose 4x4 extrinsic matrix [R|t; 0 1].

    Args:
        R: (..., 3, 3) rotation
        t: (..., 3) translation

    Returns:
        (..., 4, 4) extrinsic matrix
    """
    batch_shape = R.shape[:-2]
    T = torch.eye(4, device=R.device, dtype=R.dtype).expand(*batch_shape, 4, 4).clone()
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    return T


def relative_pose(T_i: torch.Tensor, T_j: torch.Tensor) -> torch.Tensor:
    """Compute relative pose T_{i<-j} = T_i^{-1} @ T_j.

    Args:
        T_i, T_j: (..., 4, 4) extrinsic matrices

    Returns:
        (..., 4, 4) relative transform
    """
    T_i_inv = torch.linalg.inv(T_i)
    return T_i_inv @ T_j


def normalize_translations(translations: torch.Tensor) -> torch.Tensor:
    """Normalize translations by dividing by max magnitude.

    Args:
        translations: (N, 3) or (B, N, 3)

    Returns:
        Normalized translations with same shape
    """
    if translations.dim() == 2:
        max_norm = translations.norm(dim=-1).max().clamp(min=1e-6)
        return translations / max_norm
    elif translations.dim() == 3:
        max_norm = translations.norm(dim=-1).amax(dim=-1, keepdim=True).clamp(min=1e-6)
        return translations / max_norm.unsqueeze(-1)
    return translations


def compute_rays(
    K: torch.Tensor, R: torch.Tensor, t: torch.Tensor, H: int, W: int
) -> torch.Tensor:
    """Compute camera ray directions for each pixel.

    Args:
        K: (B, 3, 3) intrinsic matrix
        R: (B, 3, 3) rotation (world-to-camera)
        t: (B, 3) translation
        H, W: image dimensions

    Returns:
        (B, H, W, 3) world-space ray directions (normalized)
    """
    B = K.shape[0]
    device = K.device

    v, u = torch.meshgrid(
        torch.arange(H, device=device, dtype=K.dtype),
        torch.arange(W, device=device, dtype=K.dtype),
        indexing="ij",
    )
    ones = torch.ones_like(u)
    pixels = torch.stack([u + 0.5, v + 0.5, ones], dim=-1)  # (H, W, 3)
    pixels = pixels.unsqueeze(0).expand(B, -1, -1, -1)

    K_inv = torch.linalg.inv(K)
    rays_cam = torch.einsum("bij,bhwj->bhwi", K_inv, pixels)

    R_inv = R.transpose(-1, -2)
    rays_world = torch.einsum("bij,bhwj->bhwi", R_inv, rays_cam)
    rays_world = F.normalize(rays_world, dim=-1)

    return rays_world
