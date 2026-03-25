"""Tests for the geometry expert."""

import pytest
import torch

from xplat2.geometry_expert import GeometryExpert


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def small_expert(device):
    return GeometryExpert(embed_dim=64, num_heads=4, num_layers=2, patch_size=16).to(device)


class TestGeometryExpert:
    def test_output_shapes(self, small_expert, device):
        B, N, H, W = 1, 3, 64, 64
        images = torch.rand(B, N, 3, H, W, device=device)
        out = small_expert(images)

        assert out["R"].shape == (B, N, 3, 3)
        assert out["t"].shape == (B, N, 3)
        assert out["K"].shape == (B, N, 3, 3)

    def test_valid_rotation(self, small_expert, device):
        images = torch.rand(1, 2, 3, 64, 64, device=device)
        out = small_expert(images)
        R = out["R"][0, 0]

        # Check R^T @ R ≈ I
        eye = R.T @ R
        assert torch.allclose(eye, torch.eye(3, device=device), atol=1e-4)

        # Check det(R) ≈ 1
        det = torch.linalg.det(R)
        assert abs(det.item() - 1.0) < 1e-4

    def test_positive_intrinsics(self, small_expert, device):
        images = torch.rand(1, 2, 3, 64, 64, device=device)
        out = small_expert(images)
        K = out["K"][0, 0]

        assert K[0, 0] > 0  # fx > 0
        assert K[1, 1] > 0  # fy > 0
        assert K[2, 2] == 1.0

    def test_batch_size(self, small_expert, device):
        B = 2
        images = torch.rand(B, 4, 3, 64, 64, device=device)
        out = small_expert(images)
        assert out["R"].shape[0] == B
