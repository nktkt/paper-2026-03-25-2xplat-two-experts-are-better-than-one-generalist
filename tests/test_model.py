"""Integration tests for the full 2Xplat model."""

import pytest
import torch

from xplat2.losses import rendering_loss
from xplat2.model import TwoXplat


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def small_model(device):
    return TwoXplat(
        geo_embed_dim=64, geo_num_heads=4, geo_num_layers=2,
        app_embed_dim=64, app_num_heads=4, app_num_layers=2,
        patch_size=16, num_sh_coeffs=4, max_gaussians_per_render=64,
    ).to(device)


class TestTwoXplatForward:
    def test_output_structure(self, small_model, device):
        B, N, H, W = 1, 4, 64, 64
        images = torch.rand(B, N, 3, H, W, device=device)

        output = small_model(images, num_context=3)

        assert "rendered_targets" in output
        assert "poses" in output
        assert "gaussians" in output
        assert len(output["rendered_targets"]) == 1  # 1 target view

    def test_rendered_shape(self, small_model, device):
        images = torch.rand(1, 4, 3, 64, 64, device=device)
        output = small_model(images, num_context=3)
        rendered = output["rendered_targets"][0]
        assert rendered.shape == (1, 3, 64, 64)

    def test_poses_shape(self, small_model, device):
        images = torch.rand(1, 5, 3, 64, 64, device=device)
        output = small_model(images, num_context=3)
        assert output["poses"]["R"].shape == (1, 5, 3, 3)
        assert output["poses"]["t"].shape == (1, 5, 3)
        assert output["poses"]["K"].shape == (1, 5, 3, 3)

    def test_gt_poses_bypass(self, small_model, device):
        """When GT poses are provided, geometry expert is bypassed."""
        B, N = 1, 4
        images = torch.rand(B, N, 3, 64, 64, device=device)
        gt_poses = {
            "R": torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1),
            "t": torch.zeros(B, N, 3, device=device),
            "K": torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1).clone(),
        }
        gt_poses["K"][:, :, 0, 0] = 64
        gt_poses["K"][:, :, 1, 1] = 64
        gt_poses["K"][:, :, 0, 2] = 32
        gt_poses["K"][:, :, 1, 2] = 32

        output = small_model(images, num_context=3, gt_poses=gt_poses)
        # Poses should be the GT ones
        assert torch.allclose(output["poses"]["t"], gt_poses["t"])


class TestTwoXplatGradients:
    def test_end_to_end_gradient(self, small_model, device):
        """Verify gradients flow through both experts."""
        small_model.train()
        images = torch.rand(1, 4, 3, 64, 64, device=device)
        gt_target = torch.rand(1, 3, 64, 64, device=device)

        output = small_model(images, num_context=3)
        loss = rendering_loss(output["rendered_targets"][0], gt_target)["total"]
        loss.backward()

        # Geometry expert should have gradients
        geo_has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in small_model.geometry_expert.parameters()
        )
        assert geo_has_grad, "Geometry expert should receive gradients"

        # Appearance expert should have gradients
        app_has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in small_model.appearance_expert.parameters()
        )
        assert app_has_grad, "Appearance expert should receive gradients"


class TestTwoXplatFreeze:
    def test_freeze_geometry(self, small_model):
        small_model.freeze_geometry()
        for p in small_model.geometry_expert.parameters():
            assert not p.requires_grad
        small_model.unfreeze_geometry()
        for p in small_model.geometry_expert.parameters():
            assert p.requires_grad
