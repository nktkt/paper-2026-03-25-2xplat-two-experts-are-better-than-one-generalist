"""Tests for evaluation-time pose alignment."""

import pytest
import torch

from xplat2.epa import EPARefinement


@pytest.fixture
def device():
    return torch.device("cpu")


class TestEPA:
    def test_output_shapes(self, device):
        B, N = 1, 3
        R = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1).clone()
        t = torch.randn(B, N, 3, device=device)
        K = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1).clone()

        epa = EPARefinement(lr=1e-3, num_iters=5)
        R_ref, t_ref, K_ref = epa.refine(R, t, K, render_fn=None, context_images=None)

        assert R_ref.shape == R.shape
        assert t_ref.shape == t.shape
        assert K_ref.shape == K.shape

    def test_stays_close(self, device):
        """With regularization, refined poses should stay close to initial."""
        B, N = 1, 2
        R = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1).clone()
        t = torch.randn(B, N, 3, device=device)
        K = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1).clone()

        epa = EPARefinement(lr=1e-4, num_iters=10)
        R_ref, t_ref, K_ref = epa.refine(R, t, K, render_fn=None, context_images=None)

        # Should not diverge too far
        assert (R_ref - R).abs().max() < 0.5
        assert (t_ref - t).abs().max() < 0.5
