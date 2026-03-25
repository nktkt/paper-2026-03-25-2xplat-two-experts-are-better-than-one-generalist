"""Tests for the appearance expert."""

import pytest
import torch

from xplat2.appearance_expert import AppearanceExpert


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def small_expert(device):
    return AppearanceExpert(
        embed_dim=64, num_heads=4, num_layers=2, patch_size=16, num_sh_coeffs=4,
    ).to(device)


class TestAppearanceExpert:
    def test_output_shapes(self, small_expert, device):
        B, Nc, H, W = 1, 2, 64, 64
        images = torch.rand(B, Nc, 3, H, W, device=device)
        K = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, Nc, -1, -1).clone()
        K[:, :, 0, 0] = W
        K[:, :, 1, 1] = H
        K[:, :, 0, 2] = W / 2
        K[:, :, 1, 2] = H / 2
        R = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, Nc, -1, -1)
        t = torch.zeros(B, Nc, 3, device=device)

        out = small_expert(images, K, R, t)

        assert out["xyz_offset"].shape == (B, Nc, H, W, 3)
        assert out["opacity"].shape == (B, Nc, H, W, 1)
        assert out["scale"].shape == (B, Nc, H, W, 3)
        assert out["rotation"].shape == (B, Nc, H, W, 4)
        assert out["sh_coeffs"].shape == (B, Nc, H, W, 3, 4)

    def test_opacity_range(self, small_expert, device):
        images = torch.rand(1, 1, 3, 64, 64, device=device)
        K = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0)
        K[0, 0, 0, 0] = 64
        K[0, 0, 1, 1] = 64
        K[0, 0, 0, 2] = 32
        K[0, 0, 1, 2] = 32
        R = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0)
        t = torch.zeros(1, 1, 3, device=device)

        out = small_expert(images, K, R, t)
        assert out["opacity"].min() >= 0.0
        assert out["opacity"].max() <= 1.0

    def test_rotation_normalized(self, small_expert, device):
        images = torch.rand(1, 1, 3, 64, 64, device=device)
        K = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0)
        K[0, 0, 0, 0] = 64
        K[0, 0, 1, 1] = 64
        K[0, 0, 0, 2] = 32
        K[0, 0, 1, 2] = 32
        R = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0)
        t = torch.zeros(1, 1, 3, device=device)

        out = small_expert(images, K, R, t)
        norms = out["rotation"].norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
