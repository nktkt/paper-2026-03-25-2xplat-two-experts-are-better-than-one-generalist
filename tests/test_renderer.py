"""Tests for the Gaussian renderer."""

import pytest
import torch

from xplat2.gaussian_renderer import GaussianRenderer, project_gaussians, render_gaussians


@pytest.fixture
def device():
    return torch.device("cpu")


class TestProjectGaussians:
    def test_output_shapes(self, device):
        B, G = 1, 10
        H, W = 32, 32
        means = torch.randn(B, G, 3, device=device)
        means[..., 2] = means[..., 2].abs() + 1.0  # positive depth
        scales = torch.ones(B, G, 3, device=device) * 0.1
        rots = torch.zeros(B, G, 4, device=device)
        rots[..., 0] = 1.0  # identity quaternion
        opacities = torch.ones(B, G, 1, device=device) * 0.5
        sh = torch.randn(B, G, 3, 9, device=device)

        K = torch.eye(3, device=device).unsqueeze(0)
        K[0, 0, 0] = W
        K[0, 1, 1] = H
        K[0, 0, 2] = W / 2
        K[0, 1, 2] = H / 2
        R = torch.eye(3, device=device).unsqueeze(0)
        t = torch.zeros(1, 3, device=device)

        proj = project_gaussians(means, scales, rots, opacities, sh, K, R, t, H, W)

        assert proj["means_2d"].shape == (B, G, 2)
        assert proj["depth"].shape == (B, G)
        assert proj["colors"].shape == (B, G, 3)
        assert proj["valid"].shape == (B, G)


class TestRenderGaussians:
    def test_output_shape(self, device):
        B, G = 1, 5
        H, W = 16, 16
        means_2d = torch.rand(B, G, 2, device=device) * W
        radius_2d = torch.ones(B, G, 2, device=device) * 3.0
        depth = torch.arange(1, G + 1, device=device, dtype=torch.float32).unsqueeze(0)
        opacities = torch.ones(B, G, device=device) * 0.5
        colors = torch.rand(B, G, 3, device=device)
        valid = torch.ones(B, G, device=device, dtype=torch.bool)

        img = render_gaussians(means_2d, radius_2d, depth, opacities, colors, valid, H, W)

        assert img.shape == (B, 3, H, W)
        assert img.min() >= 0.0
        assert img.max() <= 1.0

    def test_white_background(self, device):
        """With no Gaussians visible, should render white."""
        B, G = 1, 3
        H, W = 8, 8
        means_2d = torch.tensor([[[1000.0, 1000.0]] * G], device=device)  # far offscreen
        radius_2d = torch.ones(B, G, 2, device=device)
        depth = torch.ones(B, G, device=device)
        opacities = torch.ones(B, G, device=device)
        colors = torch.zeros(B, G, 3, device=device)
        valid = torch.ones(B, G, device=device, dtype=torch.bool)

        img = render_gaussians(means_2d, radius_2d, depth, opacities, colors, valid, H, W)

        # Should be close to white (background)
        assert img.mean().item() > 0.95


class TestGaussianRenderer:
    def test_forward(self, device):
        renderer = GaussianRenderer(max_gaussians_per_render=64)

        B, Nc, H, W = 1, 2, 32, 32
        gaussians = {
            "xyz_offset": torch.randn(B, Nc, H, W, 3, device=device) * 0.1,
            "opacity": torch.sigmoid(torch.randn(B, Nc, H, W, 1, device=device)),
            "scale": torch.ones(B, Nc, H, W, 3, device=device) * 0.01,
            "rotation": torch.zeros(B, Nc, H, W, 4, device=device),
            "sh_coeffs": torch.randn(B, Nc, H, W, 3, 4, device=device),
        }
        gaussians["rotation"][..., 0] = 1.0

        K = torch.eye(3, device=device).unsqueeze(0)
        K[0, 0, 0] = W
        K[0, 1, 1] = H
        K[0, 0, 2] = W / 2
        K[0, 1, 2] = H / 2
        R = torch.eye(3, device=device).unsqueeze(0)
        t = torch.zeros(1, 3, device=device)

        K_ctx = K.unsqueeze(1).expand(B, Nc, 3, 3)
        R_ctx = R.unsqueeze(1).expand(B, Nc, 3, 3)
        t_ctx = t.unsqueeze(1).expand(B, Nc, 3)

        img = renderer(gaussians, K, R, t, H, W, context_K=K_ctx, context_R=R_ctx, context_t=t_ctx)

        assert img.shape == (B, 3, H, W)
        assert img.min() >= 0.0
        assert img.max() <= 1.0
