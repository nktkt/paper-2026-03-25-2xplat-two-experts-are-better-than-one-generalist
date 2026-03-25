"""Training script for 2Xplat.

Demonstrates end-to-end joint training of geometry and appearance experts
with rendering loss and camera supervision loss.
"""

from __future__ import annotations

import argparse
import logging
import math

import torch
import torch.optim as optim

from xplat2.losses import camera_loss, rendering_loss
from xplat2.metrics import psnr
from xplat2.model import TwoXplat
from xplat2.utils import normalize_translations

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def generate_synthetic_scene(
    batch_size: int,
    num_views: int,
    H: int,
    W: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Generate synthetic multi-view images with known camera poses.

    Returns:
        (images, gt_poses) where images is (B, N, 3, H, W) and
        gt_poses has R (B,N,3,3), t (B,N,3), K (B,N,3,3)
    """
    B, N = batch_size, num_views

    # Random images (placeholder for real data)
    images = torch.rand(B, N, 3, H, W, device=device)

    # Generate camera poses (looking at origin from a sphere)
    R = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1).clone()
    t = torch.zeros(B, N, 3, device=device)

    for b in range(B):
        for n in range(N):
            # Random rotation
            angle = torch.randn(3, device=device) * 0.3
            Rx = torch.tensor(
                [[1, 0, 0], [0, math.cos(angle[0]), -math.sin(angle[0])],
                 [0, math.sin(angle[0]), math.cos(angle[0])]],
                device=device, dtype=torch.float32,
            )
            Ry = torch.tensor(
                [[math.cos(angle[1]), 0, math.sin(angle[1])], [0, 1, 0],
                 [-math.sin(angle[1]), 0, math.cos(angle[1])]],
                device=device, dtype=torch.float32,
            )
            R[b, n] = Rx @ Ry
            t[b, n] = torch.randn(3, device=device) * 0.5

    # Intrinsics
    focal = float(W)
    K = torch.zeros(B, N, 3, 3, device=device)
    K[:, :, 0, 0] = focal
    K[:, :, 1, 1] = focal
    K[:, :, 0, 2] = W / 2
    K[:, :, 1, 2] = H / 2
    K[:, :, 2, 2] = 1.0

    # Normalize translations
    t = normalize_translations(t.reshape(B * N, 3)).reshape(B, N, 3)

    return images, {"R": R, "t": t, "K": K}


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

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

    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Total parameters: %d (%.2fM)", total_params, total_params / 1e6)

    optimizer = optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.05
    )

    model.train()
    for step in range(1, args.num_steps + 1):
        N_total = args.num_context + args.num_target
        images, gt_poses = generate_synthetic_scene(
            args.batch_size, N_total, args.image_size, args.image_size, device
        )

        output = model(images, num_context=args.num_context)

        # Rendering loss (Eq. 5)
        target_images = images[:, args.num_context :]
        render_losses = []
        for t_idx, rendered in enumerate(output["rendered_targets"]):
            rl = rendering_loss(rendered, target_images[:, t_idx], lambda_perc=0.5)
            render_losses.append(rl["total"])
        avg_render_loss = torch.stack(render_losses).mean()

        # Camera loss (Eq. 8)
        cam_losses = camera_loss(
            output["poses"]["R"], output["poses"]["t"], output["poses"]["K"],
            gt_poses["R"], gt_poses["t"], gt_poses["K"],
            lambda_R=0.1, lambda_t=10.0, lambda_K=0.5,
        )

        # Total loss (Eq. 4)
        loss = avg_render_loss + cam_losses["total"]

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % args.log_interval == 0:
            with torch.no_grad():
                p = psnr(output["rendered_targets"][-1], target_images[:, -1])
            logger.info(
                "Step %d/%d | Loss: %.4f | Render: %.4f | Cam: %.4f | PSNR: %.2f",
                step, args.num_steps, loss.item(),
                avg_render_loss.item(), cam_losses["total"].item(), p.item(),
            )

    if args.save_path:
        torch.save({"model_state_dict": model.state_dict(), "step": args.num_steps}, args.save_path)
        logger.info("Saved checkpoint to %s", args.save_path)

    logger.info("Training complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2Xplat")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--num-context", type=int, default=3)
    parser.add_argument("--num-target", type=int, default=1)
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--max-gaussians", type=int, default=256)
    parser.add_argument("--save-path", type=str, default="")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
