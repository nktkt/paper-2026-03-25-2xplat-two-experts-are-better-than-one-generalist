"""Inference script for 2Xplat."""

from __future__ import annotations

import argparse
import logging

import torch

from xplat2.metrics import psnr, ssim
from xplat2.model import TwoXplat

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="2Xplat Inference")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--num-context", type=int, default=3)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--max-gaussians", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    model = TwoXplat(
        geo_embed_dim=args.embed_dim,
        geo_num_heads=args.num_heads,
        geo_num_layers=args.num_layers,
        app_embed_dim=args.embed_dim,
        app_num_heads=args.num_heads,
        app_num_layers=args.num_layers,
        patch_size=args.patch_size,
        max_gaussians_per_render=args.max_gaussians,
    ).to(device)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info("Loaded checkpoint from %s", args.checkpoint)

    model.eval()

    H = W = args.image_size
    N = args.num_context + 1
    images = torch.rand(1, N, 3, H, W, device=device)

    with torch.no_grad():
        output = model(images, num_context=args.num_context)

    rendered = output["rendered_targets"][0]
    target = images[:, -1]

    logger.info("Rendered shape: %s", list(rendered.shape))
    logger.info("PSNR: %.2f dB", psnr(rendered, target).item())
    logger.info("SSIM: %.4f", ssim(rendered, target).item())

    poses = output["poses"]
    logger.info("Predicted R shape: %s", list(poses["R"].shape))
    logger.info("Predicted t shape: %s", list(poses["t"].shape))
    logger.info("Predicted K shape: %s", list(poses["K"].shape))

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
