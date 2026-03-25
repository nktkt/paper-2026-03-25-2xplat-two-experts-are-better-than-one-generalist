"""2Xplat: Two-Expert framework for pose-free feed-forward 3DGS.

Combines a Geometry Expert (F_pose) and an Appearance Expert (F_3dgs)
in an end-to-end trainable pipeline:

    {p_hat_i} = F_pose({I_i})           -- Eq. 2
    {G_i}     = F_3dgs({I_i}, {p_hat_i}) -- Eq. 3
    L = L_render + L_cam                 -- Eq. 4
"""

from __future__ import annotations

import torch
import torch.nn as nn

from xplat2.appearance_expert import AppearanceExpert
from xplat2.gaussian_renderer import GaussianRenderer
from xplat2.geometry_expert import GeometryExpert


class TwoXplat(nn.Module):
    """2Xplat: Two Experts Are Better Than One Generalist.

    End-to-end pose-free feed-forward 3DGS pipeline:
    1. Geometry expert estimates camera poses from all views
    2. Appearance expert generates Gaussians from context views + predicted poses
    3. Differentiable renderer produces target view images
    """

    def __init__(
        self,
        geo_embed_dim: int = 256,
        geo_num_heads: int = 8,
        geo_num_layers: int = 6,
        app_embed_dim: int = 256,
        app_num_heads: int = 8,
        app_num_layers: int = 6,
        patch_size: int = 16,
        num_sh_coeffs: int = 9,
        max_gaussians_per_render: int = 512,
    ) -> None:
        super().__init__()

        self.geometry_expert = GeometryExpert(
            embed_dim=geo_embed_dim,
            num_heads=geo_num_heads,
            num_layers=geo_num_layers,
            patch_size=patch_size,
        )

        self.appearance_expert = AppearanceExpert(
            embed_dim=app_embed_dim,
            num_heads=app_num_heads,
            num_layers=app_num_layers,
            patch_size=patch_size,
            num_sh_coeffs=num_sh_coeffs,
        )

        self.renderer = GaussianRenderer(max_gaussians_per_render)

    def freeze_geometry(self) -> None:
        """Freeze geometry expert parameters."""
        for param in self.geometry_expert.parameters():
            param.requires_grad = False

    def unfreeze_geometry(self) -> None:
        """Unfreeze geometry expert parameters."""
        for param in self.geometry_expert.parameters():
            param.requires_grad = True

    def forward(
        self,
        images: torch.Tensor,
        num_context: int,
        gt_poses: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor | dict]:
        """
        Args:
            images: (B, N, 3, H, W) all input images (context + target)
            num_context: N_c, number of context views
            gt_poses: If provided, bypass geometry expert (posed setting).
                Dict with "R" (B,N,3,3), "t" (B,N,3), "K" (B,N,3,3).

        Returns:
            Dict with:
                "rendered_targets": list of (B, 3, H, W) rendered target views
                "poses": {"R", "t", "K"} predicted camera parameters
                "gaussians": Gaussian attributes from appearance expert
        """
        B, N, C, H, W = images.shape
        Nc = num_context
        Nt = N - Nc

        # Stage 1: Geometry Expert (Eq. 2)
        if gt_poses is not None:
            poses = gt_poses
        else:
            poses = self.geometry_expert(images)

        R_all = poses["R"]  # (B, N, 3, 3)
        t_all = poses["t"]  # (B, N, 3)
        K_all = poses["K"]  # (B, N, 3, 3)

        # Split context and target
        context_images = images[:, :Nc]
        R_ctx = R_all[:, :Nc]
        t_ctx = t_all[:, :Nc]
        K_ctx = K_all[:, :Nc]

        # Stage 2: Appearance Expert (Eq. 3)
        gaussians = self.appearance_expert(context_images, K_ctx, R_ctx, t_ctx)

        # Stage 3: Render target views
        rendered_targets = []
        for t_idx in range(Nt):
            view_idx = Nc + t_idx
            rendered = self.renderer(
                gaussians,
                K_target=K_all[:, view_idx],
                R_target=R_all[:, view_idx],
                t_target=t_all[:, view_idx],
                H=H,
                W=W,
                context_K=K_ctx,
                context_R=R_ctx,
                context_t=t_ctx,
            )
            rendered_targets.append(rendered)

        return {
            "rendered_targets": rendered_targets,
            "poses": poses,
            "gaussians": gaussians,
        }
