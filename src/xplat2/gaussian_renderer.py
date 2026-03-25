"""Differentiable Gaussian Splatting Renderer.

Simplified implementation using alpha compositing of projected Gaussians.
The full 3DGS renderer uses tile-based rasterization with CUDA kernels;
this is a pure-PyTorch approximation for structural completeness.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def project_gaussians(
    means_3d: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    opacities: torch.Tensor,
    sh_coeffs: torch.Tensor,
    K: torch.Tensor,
    R: torch.Tensor,
    t: torch.Tensor,
    H: int,
    W: int,
) -> dict[str, torch.Tensor]:
    """Project 3D Gaussians to 2D for rendering.

    Args:
        means_3d: (B, G, 3) Gaussian centers in world space
        scales: (B, G, 3) Gaussian scales
        rotations: (B, G, 4) Gaussian rotations as quaternions
        opacities: (B, G, 1) Gaussian opacities
        sh_coeffs: (B, G, 3, num_sh) SH coefficients
        K: (B, 3, 3) target camera intrinsics
        R: (B, 3, 3) target camera rotation
        t: (B, 3) target camera translation
        H, W: target image dimensions

    Returns:
        Dict with projected 2D properties
    """
    B, G = means_3d.shape[:2]

    # Transform to camera space
    means_cam = torch.einsum("bij,bgj->bgi", R, means_3d) + t.unsqueeze(1)

    # Depth (z in camera space)
    depth = means_cam[..., 2:3]  # (B, G, 1)

    # Project to image plane
    means_2d_h = torch.einsum("bij,bgj->bgi", K, means_cam)
    means_2d = means_2d_h[..., :2] / means_2d_h[..., 2:3].clamp(min=1e-6)

    # Compute 2D covariance (simplified: use diagonal approximation)
    # Full 3DGS computes J * W * Sigma * W^T * J^T
    # Simplified: project scale along viewing direction
    focal_x = K[:, 0, 0].unsqueeze(1)  # (B, 1)
    focal_y = K[:, 1, 1].unsqueeze(1)
    z = depth.squeeze(-1).clamp(min=1e-6)  # (B, G)

    # Approximate 2D radius from 3D scale
    scale_2d_x = scales[..., 0] * focal_x / z
    scale_2d_y = scales[..., 1] * focal_y / z
    radius_2d = torch.stack([scale_2d_x, scale_2d_y], dim=-1)  # (B, G, 2)

    # Evaluate SH for color (use 0th order = DC component for simplicity)
    colors = sh_coeffs[..., 0] * 0.2820947917 + 0.5  # (B, G, 3) DC term
    colors = colors.clamp(0, 1)

    # Visibility mask: in front of camera and within image bounds
    valid = (depth.squeeze(-1) > 0.1)
    valid = valid & (means_2d[..., 0] > -W * 0.5) & (means_2d[..., 0] < W * 1.5)
    valid = valid & (means_2d[..., 1] > -H * 0.5) & (means_2d[..., 1] < H * 1.5)

    return {
        "means_2d": means_2d,
        "radius_2d": radius_2d,
        "depth": depth.squeeze(-1),
        "opacities": opacities.squeeze(-1),
        "colors": colors,
        "valid": valid,
    }


def render_gaussians(
    means_2d: torch.Tensor,
    radius_2d: torch.Tensor,
    depth: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    valid: torch.Tensor,
    H: int,
    W: int,
    num_samples: int = 0,
) -> torch.Tensor:
    """Render 2D Gaussians via alpha compositing.

    This is a simplified renderer that evaluates each Gaussian's contribution
    to each pixel using alpha compositing sorted by depth.

    Args:
        means_2d: (B, G, 2) projected centers
        radius_2d: (B, G, 2) projected radii (x, y)
        depth: (B, G) depth values
        opacities: (B, G) opacity values
        colors: (B, G, 3) colors
        valid: (B, G) validity mask
        H, W: image dimensions
        num_samples: If > 0, subsample Gaussians for efficiency

    Returns:
        (B, 3, H, W) rendered image in [0, 1]
    """
    B, G = means_2d.shape[:2]
    device = means_2d.device

    # For efficiency, use a grid-based approach
    # Create pixel coordinate grid
    gy = torch.arange(H, device=device, dtype=torch.float32) + 0.5
    gx = torch.arange(W, device=device, dtype=torch.float32) + 0.5
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)

    # Sort by depth (front to back)
    depth_masked = depth.clone()
    depth_masked[~valid] = 1e10
    sort_idx = depth_masked.argsort(dim=1)

    # Gather sorted properties
    means_sorted = torch.gather(means_2d, 1, sort_idx.unsqueeze(-1).expand(-1, -1, 2))
    radius_sorted = torch.gather(radius_2d, 1, sort_idx.unsqueeze(-1).expand(-1, -1, 2))
    opacity_sorted = torch.gather(opacities, 1, sort_idx)
    colors_sorted = torch.gather(colors, 1, sort_idx.unsqueeze(-1).expand(-1, -1, 3))
    valid_sorted = torch.gather(valid, 1, sort_idx)

    # Subsample for efficiency if needed
    if num_samples > 0 and G > num_samples:
        means_sorted = means_sorted[:, :num_samples]
        radius_sorted = radius_sorted[:, :num_samples]
        opacity_sorted = opacity_sorted[:, :num_samples]
        colors_sorted = colors_sorted[:, :num_samples]
        valid_sorted = valid_sorted[:, :num_samples]
        G_eff = num_samples
    else:
        G_eff = G

    # Alpha compositing
    # For memory efficiency, process in chunks
    image = torch.zeros(B, 3, H, W, device=device)
    transmittance = torch.ones(B, 1, H, W, device=device)

    for g_idx in range(G_eff):
        mu = means_sorted[:, g_idx]  # (B, 2)
        sigma = radius_sorted[:, g_idx].clamp(min=0.5)  # (B, 2)
        alpha_raw = opacity_sorted[:, g_idx]  # (B,)
        color = colors_sorted[:, g_idx]  # (B, 3)
        mask = valid_sorted[:, g_idx]  # (B,)

        # Gaussian evaluation at each pixel
        dx = grid[None, :, :, 0] - mu[:, 0:1, None]  # (B, H, W)
        dy = grid[None, :, :, 1] - mu[:, 1:2, None]
        gauss = torch.exp(
            -0.5 * (dx**2 / sigma[:, 0:1, None] ** 2 + dy**2 / sigma[:, 1:2, None] ** 2)
        )  # (B, H, W)

        alpha = gauss * alpha_raw[:, None, None] * mask[:, None, None].float()
        alpha = alpha.clamp(0, 0.99)

        # Accumulate color
        weighted = alpha.unsqueeze(1) * transmittance * color[:, :, None, None]
        image = image + weighted
        transmittance = transmittance * (1 - alpha.unsqueeze(1))

    # Background (white)
    image = image + transmittance

    return image.clamp(0, 1)


class GaussianRenderer(nn.Module):
    """Differentiable Gaussian Splatting renderer module."""

    def __init__(self, max_gaussians_per_render: int = 512) -> None:
        super().__init__()
        self.max_gaussians = max_gaussians_per_render

    def forward(
        self,
        gaussian_attrs: dict[str, torch.Tensor],
        K_target: torch.Tensor,
        R_target: torch.Tensor,
        t_target: torch.Tensor,
        H: int,
        W: int,
        pixel_coords: torch.Tensor | None = None,
        context_K: torch.Tensor | None = None,
        context_R: torch.Tensor | None = None,
        context_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Render target view from predicted Gaussians.

        Args:
            gaussian_attrs: Dict from AppearanceExpert with per-pixel Gaussians
                for context views. Keys: xyz_offset, opacity, scale, rotation,
                sh_coeffs. Each has shape (B, Nc, H, W, ...).
            K_target: (B, 3, 3) target intrinsics
            R_target: (B, 3, 3) target rotation
            t_target: (B, 3) target translation
            H, W: target image dimensions
            pixel_coords: Optional (B, Nc, H, W, 2) pixel coordinates
            context_K, context_R, context_t: context view cameras for
                unprojecting pixel-aligned Gaussians

        Returns:
            (B, 3, H, W) rendered image
        """
        B = K_target.shape[0]
        device = K_target.device

        # Collect Gaussians from all context views
        xyz_offset = gaussian_attrs["xyz_offset"]  # (B, Nc, H, W, 3)
        opacity = gaussian_attrs["opacity"]  # (B, Nc, H, W, 1)
        scale = gaussian_attrs["scale"]  # (B, Nc, H, W, 3)
        rotation = gaussian_attrs["rotation"]  # (B, Nc, H, W, 4)
        sh_coeffs = gaussian_attrs["sh_coeffs"]  # (B, Nc, H, W, 3, num_sh)

        Nc = xyz_offset.shape[1]
        H_ctx, W_ctx = xyz_offset.shape[2], xyz_offset.shape[3]

        # Create pixel grid for unprojection
        gy = torch.arange(H_ctx, device=device, dtype=torch.float32)
        gx = torch.arange(W_ctx, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")

        all_means = []
        all_scales = []
        all_rotations = []
        all_opacities = []
        all_sh = []

        for v in range(Nc):
            # Unproject pixel to 3D using context camera
            if context_K is not None:
                K_ctx = context_K[:, v]
                R_ctx = context_R[:, v]
                t_ctx = context_t[:, v]

                # Assume depth = 1 + offset as a proxy
                depth_proxy = 1.0 + xyz_offset[:, v, :, :, 2]

                pixels = torch.stack(
                    [grid_x.expand(B, -1, -1), grid_y.expand(B, -1, -1),
                     torch.ones(B, H_ctx, W_ctx, device=device)],
                    dim=-1,
                )
                K_inv = torch.linalg.inv(K_ctx)
                rays = torch.einsum("bij,bhwj->bhwi", K_inv, pixels)
                pts_cam = rays * depth_proxy.unsqueeze(-1)

                # Add xy offset
                pts_cam[..., :2] = pts_cam[..., :2] + xyz_offset[:, v, :, :, :2]

                # Transform to world space
                R_inv = R_ctx.transpose(-1, -2)
                pts_world = torch.einsum("bij,bhwj->bhwi", R_inv, pts_cam - t_ctx[:, None, None])
            else:
                # Fallback: use offsets as positions directly
                pts_world = xyz_offset[:, v]

            # Flatten spatial dimensions
            G_per_view = H_ctx * W_ctx
            all_means.append(pts_world.reshape(B, G_per_view, 3))
            all_scales.append(scale[:, v].reshape(B, G_per_view, 3))
            all_rotations.append(rotation[:, v].reshape(B, G_per_view, 4))
            all_opacities.append(opacity[:, v].reshape(B, G_per_view, 1))
            all_sh.append(sh_coeffs[:, v].reshape(B, G_per_view, 3, -1))

        # Concatenate all Gaussians
        means_3d = torch.cat(all_means, dim=1)
        scales_all = torch.cat(all_scales, dim=1)
        rots_all = torch.cat(all_rotations, dim=1)
        opacs_all = torch.cat(all_opacities, dim=1)
        sh_all = torch.cat(all_sh, dim=1)

        # Subsample for memory efficiency
        total_G = means_3d.shape[1]
        if total_G > self.max_gaussians:
            idx = torch.randperm(total_G, device=device)[:self.max_gaussians]
            means_3d = means_3d[:, idx]
            scales_all = scales_all[:, idx]
            rots_all = rots_all[:, idx]
            opacs_all = opacs_all[:, idx]
            sh_all = sh_all[:, idx]

        # Project and render
        proj = project_gaussians(
            means_3d, scales_all, rots_all, opacs_all, sh_all,
            K_target, R_target, t_target, H, W,
        )

        rendered = render_gaussians(
            proj["means_2d"], proj["radius_2d"], proj["depth"],
            proj["opacities"], proj["colors"], proj["valid"], H, W,
        )

        return rendered
