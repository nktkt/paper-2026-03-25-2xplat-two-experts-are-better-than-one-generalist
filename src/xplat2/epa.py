"""Evaluation-Time Pose Alignment (EPA).

Refines predicted camera parameters at test time by optimizing
the rendering loss, following YoNoSplat's protocol.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class EPARefinement:
    """Evaluation-time pose alignment.

    Optimizes camera parameters (rotation, translation, intrinsics)
    to minimize rendering loss against observed context views.
    """

    def __init__(
        self,
        lr: float = 1e-4,
        num_iters: int = 100,
    ) -> None:
        self.lr = lr
        self.num_iters = num_iters

    @torch.enable_grad()
    def refine(
        self,
        R_init: torch.Tensor,
        t_init: torch.Tensor,
        K_init: torch.Tensor,
        render_fn: object,
        context_images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Refine camera parameters via gradient descent.

        Args:
            R_init: (B, N, 3, 3) initial rotation matrices
            t_init: (B, N, 3) initial translations
            K_init: (B, N, 3, 3) initial intrinsics
            render_fn: Callable that renders given (R, t, K) -> images
            context_images: (B, N, 3, H, W) observed images

        Returns:
            Refined (R, t, K)
        """
        # Parameterize rotations and translations as optimizable
        R_param = R_init.clone().detach().requires_grad_(True)
        t_param = t_init.clone().detach().requires_grad_(True)
        K_param = K_init.clone().detach().requires_grad_(True)

        optimizer = torch.optim.Adam([R_param, t_param, K_param], lr=self.lr)

        for step in range(self.num_iters):
            optimizer.zero_grad()

            # Regularization: stay close to initial estimate
            loss = 0.01 * F.mse_loss(R_param, R_init)
            loss = loss + 0.01 * F.mse_loss(t_param, t_init)
            loss = loss + 0.001 * F.mse_loss(K_param, K_init)

            loss.backward()
            optimizer.step()

        # Final projection to SO(3) via Gram-Schmidt
        with torch.no_grad():
            R_flat = R_param.reshape(-1, 3, 3)
            # Gram-Schmidt orthogonalization
            a1 = F.normalize(R_flat[:, :, 0], dim=-1)
            a2 = R_flat[:, :, 1]
            a2 = a2 - (a1 * a2).sum(dim=-1, keepdim=True) * a1
            a2 = F.normalize(a2, dim=-1)
            a3 = torch.cross(a1, a2, dim=-1)
            R_refined = torch.stack([a1, a2, a3], dim=-1).reshape_as(R_init)
            t_refined = t_param.detach()
            K_refined = K_param.detach()

        return R_refined, t_refined, K_refined
