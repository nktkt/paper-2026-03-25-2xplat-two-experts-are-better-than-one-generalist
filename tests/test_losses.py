"""Tests for loss functions."""

import pytest
import torch

from xplat2.losses import (
    camera_loss,
    rendering_loss,
    rotation_loss,
    translation_loss,
)


@pytest.fixture
def device():
    return torch.device("cpu")


class TestRenderingLoss:
    def test_zero_loss(self, device):
        img = torch.rand(2, 3, 32, 32, device=device)
        losses = rendering_loss(img, img)
        assert losses["mse"].item() < 1e-6

    def test_positive_loss(self, device):
        pred = torch.zeros(1, 3, 32, 32, device=device)
        target = torch.ones(1, 3, 32, 32, device=device)
        losses = rendering_loss(pred, target)
        assert losses["total"].item() > 0


class TestRotationLoss:
    def test_identity(self, device):
        R = torch.eye(3, device=device, dtype=torch.float64).unsqueeze(0)
        loss = rotation_loss(R, R)
        assert loss.item() < 1e-3

    def test_nonzero(self, device):
        R1 = torch.eye(3, device=device).unsqueeze(0)
        R2 = torch.tensor([[[0, -1, 0], [1, 0, 0], [0, 0, 1]]], dtype=torch.float32, device=device)
        loss = rotation_loss(R1, R2)
        assert loss.item() > 0.1


class TestTranslationLoss:
    def test_zero(self, device):
        t = torch.randn(2, 3, device=device)
        loss = translation_loss(t, t)
        assert loss.item() < 1e-6

    def test_positive(self, device):
        loss = translation_loss(
            torch.zeros(1, 3, device=device),
            torch.ones(1, 3, device=device),
        )
        assert loss.item() > 0


class TestCameraLoss:
    def test_perfect_poses(self, device):
        B, N = 1, 3
        R = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1)
        t = torch.randn(B, N, 3, device=device)
        K = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1)

        losses = camera_loss(R, t, K, R, t, K)
        assert losses["rotation"].item() < 1e-2  # arccos numerical precision
        assert losses["translation"].item() < 1e-5
        assert losses["intrinsic"].item() < 1e-5
