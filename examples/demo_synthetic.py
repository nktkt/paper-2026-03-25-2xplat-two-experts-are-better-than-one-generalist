"""Demo: End-to-end 2Xplat pipeline with synthetic data."""

from __future__ import annotations

import torch

from xplat2.metrics import psnr, ssim
from xplat2.model import TwoXplat


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = TwoXplat(
        geo_embed_dim=64, geo_num_heads=4, geo_num_layers=2,
        app_embed_dim=64, app_num_heads=4, app_num_layers=2,
        patch_size=16, max_gaussians_per_render=128,
    ).to(device)

    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params:,} ({params / 1e6:.2f}M)")

    model.eval()

    # Synthetic multi-view data: 3 context + 1 target
    B, N, H, W = 1, 4, 64, 64
    images = torch.rand(B, N, 3, H, W, device=device)

    with torch.no_grad():
        output = model(images, num_context=3)

    rendered = output["rendered_targets"][0]
    target = images[:, -1]

    print(f"Input: {list(images.shape)}")
    print(f"Rendered: {list(rendered.shape)}")
    print(f"PSNR: {psnr(rendered, target).item():.2f} dB")
    print(f"SSIM: {ssim(rendered, target).item():.4f}")

    poses = output["poses"]
    print(f"Poses R: {list(poses['R'].shape)}")
    print(f"Poses t: {list(poses['t'].shape)}")
    print(f"Poses K: {list(poses['K'].shape)}")

    # Gaussian attributes
    gaussians = output["gaussians"]
    for key, val in gaussians.items():
        print(f"Gaussian '{key}': {list(val.shape)}")

    print("\nDemo complete. Without pretrained weights, outputs are not meaningful.")
    print("This verifies the full pipeline runs end-to-end.")


if __name__ == "__main__":
    main()
