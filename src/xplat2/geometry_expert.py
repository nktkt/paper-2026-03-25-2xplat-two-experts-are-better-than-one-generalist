"""Simplified Geometry Expert for camera pose estimation.

In the paper, DA3 (Depth Anything 3) is used as the geometry expert.
This is a structural approximation with a ViT encoder, cross-view
attention, and camera parameter prediction heads.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """Image patch embedding for ViT."""

    def __init__(self, in_ch: int = 3, embed_dim: int = 256, patch_size: int = 16) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_ch, embed_dim, patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class TransformerBlock(nn.Module):
    """Standard transformer block with self-attention and MLP."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


class CrossViewAttention(nn.Module):
    """Cross-view attention: each view attends to all other views."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, tokens: torch.Tensor, num_views: int) -> torch.Tensor:
        """
        Args:
            tokens: (B*N, T, D) tokens from all views
            num_views: N

        Returns:
            (B*N, T, D) updated tokens
        """
        BN, T, D = tokens.shape
        B = BN // num_views
        normed = self.norm(tokens)

        # Reshape to (B, N*T, D) for cross-view attention
        all_tokens = normed.reshape(B, num_views * T, D)

        # Each view's tokens attend to all views' tokens
        view_tokens = normed.reshape(B, num_views, T, D)
        out_list = []
        for v in range(num_views):
            q = view_tokens[:, v]  # (B, T, D)
            kv = all_tokens  # (B, N*T, D)
            attn_out = self.attn(q, kv, kv)[0]
            out_list.append(attn_out)

        out = torch.stack(out_list, dim=1).reshape(BN, T, D)
        return tokens + out


class GeometryExpert(nn.Module):
    """Simplified geometry expert for camera pose estimation.

    Predicts camera parameters (K, R, t) from N multi-view images.
    Structural approximation of DA3.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        patch_size: int = 16,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size

        self.patch_embed = PatchEmbedding(3, embed_dim, patch_size)

        # Self-attention layers with interleaved cross-view attention
        self.self_blocks = nn.ModuleList()
        self.cross_blocks = nn.ModuleList()
        for _ in range(num_layers):
            self.self_blocks.append(TransformerBlock(embed_dim, num_heads, mlp_ratio))
            self.cross_blocks.append(CrossViewAttention(embed_dim, num_heads))

        self.norm = nn.LayerNorm(embed_dim)

        # Pose prediction heads
        # Rotation: 6D rotation representation (continuous)
        self.rotation_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 6),
        )
        # Translation: 3D
        self.translation_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 3),
        )
        # Intrinsics: fx, fy, cx, cy (normalized)
        self.intrinsic_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 4),
        )

    @staticmethod
    def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
        """Convert 6D rotation representation to 3x3 matrix.

        Zhou et al., "On the Continuity of Rotation Representations", CVPR 2019.
        """
        a1, a2 = d6[..., :3], d6[..., 3:6]
        b1 = F.normalize(a1, dim=-1)
        b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack([b1, b2, b3], dim=-2)

    def forward(
        self, images: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            images: (B, N, 3, H, W) multi-view images

        Returns:
            Dictionary with:
                "R": (B, N, 3, 3) rotation matrices
                "t": (B, N, 3) translations
                "K": (B, N, 3, 3) intrinsic matrices
        """
        B, N, C, H, W = images.shape

        # Flatten views into batch
        imgs_flat = images.reshape(B * N, C, H, W)
        tokens = self.patch_embed(imgs_flat)  # (B*N, T, D)

        # Interleaved self-attention and cross-view attention
        for self_block, cross_block in zip(self.self_blocks, self.cross_blocks):
            tokens = self_block(tokens)
            tokens = cross_block(tokens, N)

        tokens = self.norm(tokens)

        # Global average pool per view
        cls_tokens = tokens.mean(dim=1)  # (B*N, D)

        # Predict camera parameters
        rot_6d = self.rotation_head(cls_tokens)  # (B*N, 6)
        R = self.rotation_6d_to_matrix(rot_6d)  # (B*N, 3, 3)

        t = self.translation_head(cls_tokens)  # (B*N, 3)

        intrinsics_raw = self.intrinsic_head(cls_tokens)  # (B*N, 4)
        # fx, fy are positive (use softplus), cx, cy centered at image center
        fx = F.softplus(intrinsics_raw[..., 0]) * W
        fy = F.softplus(intrinsics_raw[..., 1]) * H
        cx = torch.sigmoid(intrinsics_raw[..., 2]) * W
        cy = torch.sigmoid(intrinsics_raw[..., 3]) * H

        K = torch.zeros(B * N, 3, 3, device=images.device, dtype=images.dtype)
        K[:, 0, 0] = fx
        K[:, 1, 1] = fy
        K[:, 0, 2] = cx
        K[:, 1, 2] = cy
        K[:, 2, 2] = 1.0

        return {
            "R": R.reshape(B, N, 3, 3),
            "t": t.reshape(B, N, 3),
            "K": K.reshape(B, N, 3, 3),
        }
