# 2Xplat: Implementation Plan

## Summary

2Xplat is a pose-free feed-forward 3D Gaussian Splatting (3DGS) framework
that decomposes the problem into two specialized experts:

1. **Geometry Expert** (F_pose): Estimates camera poses (intrinsics K,
   rotation R, translation t) from uncalibrated multi-view images. The paper
   uses Depth Anything 3 (DA3).

2. **Appearance Expert** (F_3dgs): Generates pixel-aligned 3D Gaussians
   conditioned on predicted poses and context images. The paper uses Multi-view
   Pyramid Transformer (MVP) with PRoPE pose conditioning.

The key insight is that separating geometry estimation from appearance synthesis
allows each expert to specialize, resulting in better performance than
monolithic architectures that entangle both tasks. The framework is end-to-end
trainable, allowing the appearance expert to become robust to pose estimation
errors through joint optimization.

## MVP Scope

### Included

1. **Simplified Geometry Expert** - A transformer-based model that predicts
   camera poses (K, R, t) from multi-view images.
2. **Simplified Appearance Expert** - A transformer-based model that generates
   per-pixel 3D Gaussian attributes conditioned on images and predicted poses,
   including PRoPE-based pose conditioning.
3. **Differentiable Gaussian Splatting Renderer** - Renders novel views from
   predicted 3D Gaussians using differentiable rasterization.
4. **Loss Functions** - All losses from the paper:
   - Rendering loss (MSE + perceptual)
   - Relative pose loss (rotation angular error + Huber translation)
   - Intrinsic loss (L2)
5. **Evaluation-Time Pose Alignment (EPA)** - Pose refinement at test time.
6. **Training & Inference scripts** with synthetic data.
7. **Metrics** - PSNR, SSIM, LPIPS for NVS; AUC for pose estimation.
8. **Unit and integration tests**.

### Intentionally Omitted (Non-Goals)

1. **Pretrained DA3 and MVP weights** - These are large foundation models;
   we use structurally simplified versions.
2. **RealEstate10K / DL3DV / ScanNet++ datasets** - Large-scale datasets.
3. **Multi-GPU distributed training** - MVP targets single-GPU or CPU.
4. **Full benchmark evaluation** - Requires dataset downloads.
5. **Exact architecture reproduction** - DA3 and MVP have complex,
   undisclosed internal designs; we implement the key principles.

## Architecture

```
Input: {I_i}_{i=1}^N  -- N uncalibrated multi-view images

  Stage 1: Geometry Expert
  ┌──────────────────────────────┐
  │ Image Encoder (ViT backbone) │
  │        ↓                     │
  │ Cross-view Attention         │
  │        ↓                     │
  │ Pose Head → {K_i, R_i, t_i} │
  └──────────────────────────────┘
          ↓ predicted poses

  Stage 2: Appearance Expert
  ┌──────────────────────────────────────┐
  │ Image Encoder + PRoPE conditioning   │
  │        ↓                             │
  │ Multi-view Transformer               │
  │   (alternating self/cross attention) │
  │        ↓                             │
  │ Gaussian Head → per-pixel 3DGS       │
  │   (xyz offset, opacity, scale,       │
  │    rotation quat, SH coefficients)   │
  └──────────────────────────────────────┘
          ↓ pixel-aligned Gaussians

  Stage 3: Differentiable Rendering
  ┌──────────────────────────┐
  │ Gaussian Splatting Render │
  │   using target view pose  │
  │        ↓                  │
  │ Rendered image I_hat      │
  └──────────────────────────┘

  Loss = L_render(I_hat, I_gt) + L_cam(p_hat, p_gt)
```

## File Plan

```
src/xplat2/
  __init__.py              Package init
  geometry_expert.py       Simplified geometry expert (pose estimation)
  appearance_expert.py     Appearance expert with PRoPE conditioning
  gaussian_renderer.py     Differentiable Gaussian splatting renderer
  model.py                 Full 2Xplat pipeline
  losses.py                All loss functions
  metrics.py               PSNR, SSIM, LPIPS, pose AUC
  epa.py                   Evaluation-time pose alignment
  utils.py                 Camera utilities, rotation conversions

train.py                   Training script
inference.py               Inference/demo script

tests/
  test_geometry_expert.py
  test_appearance_expert.py
  test_renderer.py
  test_losses.py
  test_model.py
  test_epa.py

examples/
  demo_synthetic.py

docs/
  plan.md
  assumptions.md
  review.md
```

## Test Plan

1. **Unit tests**: Each module tested for correct output shapes.
2. **Geometry expert**: Verify pose output format (K, R, t) and valid rotation.
3. **Appearance expert**: Verify Gaussian attribute dimensions.
4. **Renderer**: Verify rendering produces valid images.
5. **Loss tests**: Verify each loss component computes correctly.
6. **Integration test**: Full forward pass through 2Xplat.
7. **EPA test**: Verify pose refinement converges.
8. **Gradient test**: Verify end-to-end gradient flow.

## Risks

1. **Gaussian splatting renderer** - A full differentiable Gaussian splatting
   renderer is complex. We implement a simplified version using alpha compositing.
2. **PRoPE mechanism** - Exact implementation details not fully specified;
   we implement based on the referenced paper's description.
3. **Performance** - Without pretrained weights, the model won't produce
   meaningful 3D reconstructions.

## Explicit Non-Goals

- Reproducing exact numerical results from the paper
- Training to convergence on any benchmark
- Supporting real-time rendering
- Implementing DA3 or MVP in full detail
