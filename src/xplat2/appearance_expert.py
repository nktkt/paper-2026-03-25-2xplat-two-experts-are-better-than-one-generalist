"""Simplified Appearance Expert for 3D Gaussian generation.

In the paper, MVP (Multi-view Pyramid Transformer) is used with PRoPE
pose conditioning. This is a structural approximation implementing the
key ideas: pose-conditioned transformer with Gaussian attribute prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PRoPE(nn.Module):
    """Projected Rotary Position Embedding (PRoPE).

    Encodes camera ray directions into rotary position embeddings,
    enabling the transformer to be aware of 3D spatial relationships.

    Reference: Li et al., "PRoPE: Projected Rotary Position Embedding"
    """

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Learnable frequency parameters
        self.freq_proj = nn.Linear(3, self.head_dim // 2, bias=False)

    def compute_rope(self, rays: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute rotary embeddings from ray directions.

        Args:
            rays: (B, T, 3) ray directions

        Returns:
            (cos_emb, sin_emb) each (B, 1, T, head_dim) for applying to Q/K
        """
        # Project ray directions to frequencies
        freqs = self.freq_proj(rays)  # (B, T, head_dim//2)
        freqs = freqs.unsqueeze(1)  # (B, 1, T, head_dim//2)

        cos_emb = torch.cos(freqs).repeat(1, 1, 1, 2)  # (B, 1, T, head_dim)
        sin_emb = torch.sin(freqs).repeat(1, 1, 1, 2)  # (B, 1, T, head_dim)

        return cos_emb, sin_emb

    @staticmethod
    def apply_rope(
        x: torch.Tensor, cos_emb: torch.Tensor, sin_emb: torch.Tensor
    ) -> torch.Tensor:
        """Apply rotary embedding to input tensor.

        Args:
            x: (B, H, T, D) query or key tensor
            cos_emb: (B, 1, T, D)
            sin_emb: (B, 1, T, D)

        Returns:
            Rotated tensor (B, H, T, D)
        """
        d = x.shape[-1]
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        rotated = torch.cat([-x2, x1], dim=-1)
        return x * cos_emb + rotated * sin_emb


class PoseConditionedAttention(nn.Module):
    """Multi-head attention with PRoPE camera pose conditioning."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rope = PRoPE(dim, num_heads)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, x: torch.Tensor, rays: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T, D) input tokens
            rays: (B, T, 3) ray directions for PRoPE, or None

        Returns:
            (B, T, D) updated tokens
        """
        B, T, D = x.shape
        normed = self.norm(x)

        qkv = self.qkv(normed).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Apply PRoPE if ray directions are available
        if rays is not None:
            cos_emb, sin_emb = self.rope.compute_rope(rays)
            q = self.rope.apply_rope(q, cos_emb, sin_emb)
            k = self.rope.apply_rope(k, cos_emb, sin_emb)

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
        return x + self.proj(attn_out)


class CrossViewPoseAttention(nn.Module):
    """Cross-view attention: each view attends to all views with PRoPE."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rope = PRoPE(dim, num_heads)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)

    def forward(
        self,
        tokens: torch.Tensor,
        num_views: int,
        rays: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            tokens: (B*N, T, D)
            num_views: N
            rays: (B*N, T, 3) ray directions per view

        Returns:
            (B*N, T, D) updated tokens
        """
        BN, T, D = tokens.shape
        B = BN // num_views

        normed = self.norm_q(tokens)

        # Reshape for cross-view
        all_normed = self.norm_kv(tokens).reshape(B, num_views * T, D)
        all_rays = None
        if rays is not None:
            all_rays = rays.reshape(B, num_views * T, 3)

        view_tokens = normed.reshape(B, num_views, T, D)
        view_rays = rays.reshape(B, num_views, T, 3) if rays is not None else None

        out_list = []
        for v_idx in range(num_views):
            q = self.q_proj(view_tokens[:, v_idx])  # (B, T, D)
            q = q.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)

            kv = self.kv_proj(all_normed)  # (B, N*T, 2*D)
            kv = kv.reshape(B, num_views * T, 2, self.num_heads, self.head_dim)
            kv = kv.permute(2, 0, 3, 1, 4)
            k, v_val = kv[0], kv[1]

            # Apply PRoPE
            if view_rays is not None and all_rays is not None:
                cos_q, sin_q = self.rope.compute_rope(view_rays[:, v_idx])
                cos_k, sin_k = self.rope.compute_rope(all_rays)
                q = self.rope.apply_rope(q, cos_q, sin_q)
                k = self.rope.apply_rope(k, cos_k, sin_k)

            attn_out = F.scaled_dot_product_attention(q, k, v_val)
            attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
            out_list.append(attn_out)

        out = torch.stack(out_list, dim=1).reshape(BN, T, D)
        return tokens + self.proj(out)


class AppearanceBlock(nn.Module):
    """Alternating self-attention and cross-view attention block."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.self_attn = PoseConditionedAttention(dim, num_heads)
        self.cross_attn = CrossViewPoseAttention(dim, num_heads)
        self.norm = nn.LayerNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim)
        )

    def forward(
        self, tokens: torch.Tensor, num_views: int, rays: torch.Tensor | None = None
    ) -> torch.Tensor:
        tokens = self.self_attn(tokens, rays)
        tokens = self.cross_attn(tokens, num_views, rays)
        tokens = tokens + self.mlp(self.norm(tokens))
        return tokens


class GaussianHead(nn.Module):
    """Predict per-pixel 3D Gaussian attributes.

    Outputs per token: xyz_offset(3) + opacity(1) + scale(3) + rotation(4)
    + SH_coefficients(3 * num_sh_bands^2) = 38 for 3rd order SH (9 bands)
    """

    def __init__(self, in_dim: int, num_sh_coeffs: int = 9) -> None:
        super().__init__()
        self.num_sh_coeffs = num_sh_coeffs
        out_dim = 3 + 1 + 3 + 4 + 3 * num_sh_coeffs  # 38 for 9 SH
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
        )

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            tokens: (B, T, D) per-pixel tokens

        Returns:
            Dict with Gaussian attributes, each (B, T, ...)
        """
        raw = self.head(tokens)
        idx = 0

        xyz_offset = raw[..., idx : idx + 3]
        idx += 3

        opacity = torch.sigmoid(raw[..., idx : idx + 1])
        idx += 1

        scale = F.softplus(raw[..., idx : idx + 3])
        idx += 3

        rotation = F.normalize(raw[..., idx : idx + 4], dim=-1)
        idx += 4

        sh_coeffs = raw[..., idx : idx + 3 * self.num_sh_coeffs]
        sh_coeffs = sh_coeffs.reshape(*raw.shape[:-1], 3, self.num_sh_coeffs)

        return {
            "xyz_offset": xyz_offset,
            "opacity": opacity,
            "scale": scale,
            "rotation": rotation,
            "sh_coeffs": sh_coeffs,
        }


class AppearanceExpert(nn.Module):
    """Simplified appearance expert for 3D Gaussian generation.

    Takes context images and predicted camera poses, generates per-pixel
    3D Gaussian attributes using PRoPE-conditioned transformers.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        patch_size: int = 16,
        mlp_ratio: float = 4.0,
        num_sh_coeffs: int = 9,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size

        self.patch_embed = nn.Conv2d(3, embed_dim, patch_size, stride=patch_size)

        self.blocks = nn.ModuleList(
            [AppearanceBlock(embed_dim, num_heads, mlp_ratio) for _ in range(num_layers)]
        )

        self.norm = nn.LayerNorm(embed_dim)

        # Upsample from patch tokens to pixel-level predictions
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim // 2, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(embed_dim // 2, embed_dim // 4, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(embed_dim // 4, embed_dim // 4, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(embed_dim // 4, embed_dim // 4, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim // 4, embed_dim // 4, 3, padding=1),
        )

        self.gaussian_head = GaussianHead(embed_dim // 4, num_sh_coeffs)

    def forward(
        self,
        images: torch.Tensor,
        K: torch.Tensor,
        R: torch.Tensor,
        t: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            images: (B, N_c, 3, H, W) context view images
            K: (B, N_c, 3, 3) intrinsic matrices
            R: (B, N_c, 3, 3) rotation matrices
            t: (B, N_c, 3) translations

        Returns:
            Dict with per-pixel Gaussian attributes for each context view
        """
        B, Nc, C, H, W = images.shape
        device = images.device

        # Patch embedding
        imgs_flat = images.reshape(B * Nc, C, H, W)
        patch_tokens = self.patch_embed(imgs_flat)  # (B*Nc, D, h, w)
        _, D, h_tok, w_tok = patch_tokens.shape
        tokens = patch_tokens.flatten(2).transpose(1, 2)  # (B*Nc, T, D)
        T = tokens.shape[1]

        # Compute ray directions for PRoPE
        K_flat = K.reshape(B * Nc, 3, 3)
        R_flat = R.reshape(B * Nc, 3, 3)

        # Ray directions at patch centers
        v_coords, u_coords = torch.meshgrid(
            torch.arange(h_tok, device=device, dtype=torch.float32),
            torch.arange(w_tok, device=device, dtype=torch.float32),
            indexing="ij",
        )
        ps = self.patch_size
        pixel_u = (u_coords + 0.5) * ps
        pixel_v = (v_coords + 0.5) * ps
        ones = torch.ones_like(pixel_u)
        pixels = torch.stack([pixel_u, pixel_v, ones], dim=-1).reshape(1, T, 3)
        pixels = pixels.expand(B * Nc, -1, -1)

        K_inv = torch.linalg.inv(K_flat)
        rays_cam = torch.einsum("bij,btj->bti", K_inv, pixels)
        R_inv = R_flat.transpose(-1, -2)
        rays_world = torch.einsum("bij,btj->bti", R_inv, rays_cam)
        rays = F.normalize(rays_world, dim=-1)

        # Transformer blocks with PRoPE
        for block in self.blocks:
            tokens = block(tokens, Nc, rays)

        tokens = self.norm(tokens)

        # Reshape to spatial and upsample
        spatial = tokens.transpose(1, 2).reshape(B * Nc, D, h_tok, w_tok)
        upsampled = self.upsample(spatial)  # (B*Nc, D', H', W')

        # Ensure output matches input resolution
        if upsampled.shape[-2:] != (H, W):
            upsampled = F.interpolate(upsampled, size=(H, W), mode="bilinear", align_corners=False)

        # Predict Gaussian attributes per pixel
        up_dim = upsampled.shape[1]
        pixel_tokens = upsampled.permute(0, 2, 3, 1).reshape(B * Nc, H * W, up_dim)
        gaussians = self.gaussian_head(pixel_tokens)

        # Reshape all outputs
        result = {}
        for key, val in gaussians.items():
            shape = val.shape[1:]  # (H*W, ...) part
            result[key] = val.reshape(B, Nc, H, W, *shape[1:])

        return result
