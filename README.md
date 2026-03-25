# 2Xplat: Two Experts Are Better Than One Generalist

Unofficial implementation of **2Xplat** ([arXiv 2603.21064](https://arxiv.org/abs/2603.21064)), a two-expert framework for pose-free feed-forward 3D Gaussian Splatting that decomposes camera pose estimation and appearance synthesis into specialized experts.

> **Disclaimer**: This is an independent reimplementation for educational and research purposes. It is **not** the official code from the authors. Results will differ from the paper due to simplified expert architectures without pretrained foundation model weights.

## What This Project Implements

The full two-expert pipeline of 2Xplat as described in the paper:

- **Geometry Expert** (Sec 3.3): Transformer-based pose estimation from multi-view images with cross-view attention, predicting camera intrinsics (K), rotation (R via 6D representation), and translation (t) for all input views.
- **Appearance Expert** (Sec 3.4): Pose-conditioned transformer that generates per-pixel 3D Gaussian attributes (position offset, opacity, scale, rotation quaternion, SH coefficients) using **PRoPE** (Projected Rotary Position Embedding) for camera-aware feature processing.
- **Differentiable Gaussian Splatting Renderer**: Renders novel target views from predicted 3D Gaussians via alpha compositing.
- **All Loss Functions** (Sec 3.5):
  - Rendering loss: MSE + perceptual (Eq. 5)
  - Relative pose loss: angular rotation error + Huber translation + intrinsic L2 (Eq. 7-8)
  - Overall joint training objective (Eq. 4)
- **Evaluation-Time Pose Alignment (EPA)**: Test-time pose refinement.
- **Metrics**: PSNR, SSIM, pose angular error, and AUC at standard thresholds.
- **Both operational modes**: Pose-free (geometry expert predicts poses) and posed (ground-truth poses bypass geometry expert).

## What Is Intentionally Omitted

- **DA3 (Depth Anything 3)** pretrained weights and full architecture
- **MVP (Multi-view Pyramid Transformer)** pretrained weights and full architecture
- **RealEstate10K / DL3DV / ScanNet++** dataset support
- **VGG-based LPIPS** perceptual loss (uses multi-scale L1 proxy)
- **Tile-based CUDA Gaussian rasterizer** (uses pure-PyTorch alpha compositing)
- **Multi-GPU distributed training**

## Project Structure

```
src/xplat2/
  __init__.py              Package init
  geometry_expert.py       Geometry expert (pose estimation)
  appearance_expert.py     Appearance expert with PRoPE conditioning
  gaussian_renderer.py     Differentiable Gaussian splatting renderer
  model.py                 Full 2Xplat two-expert pipeline
  losses.py                Rendering + camera supervision losses
  metrics.py               PSNR, SSIM, pose AUC metrics
  epa.py                   Evaluation-time pose alignment
  utils.py                 Camera/rotation utilities

train.py                   Training script
inference.py               Inference script
examples/
  demo_synthetic.py        End-to-end demo with synthetic data
tests/                     26 unit and integration tests
docs/
  plan.md                  Implementation plan
  assumptions.md           Assumptions and limitations
  review.md                Quality review
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.0

## Installation

```bash
python -m venv .venv
source .venv/bin/activate

# PyTorch (CPU)
pip install torch --index-url https://download.pytorch.org/whl/cpu
# Or PyTorch (CUDA)
pip install torch

pip install -e ".[dev]"
```

## Usage

### Demo

```bash
python examples/demo_synthetic.py
```

### Training

```bash
# Quick demo training with synthetic data
python train.py --num-steps 50 --batch-size 1 --image-size 64

# Larger configuration
python train.py \
  --num-steps 5000 \
  --batch-size 2 \
  --image-size 128 \
  --num-context 6 \
  --num-target 2 \
  --embed-dim 256 \
  --num-heads 8 \
  --num-layers 6 \
  --lr 2e-5 \
  --save-path checkpoint.pt
```

### Inference

```bash
python inference.py --image-size 64 --num-context 3
python inference.py --checkpoint checkpoint.pt
```

## Testing

```bash
pytest tests/ -v
```

## Example Output

```
Model parameters: 431,875 (0.43M)
Input: [1, 4, 3, 64, 64]
Rendered: [1, 3, 64, 64]
Poses R: [1, 4, 3, 3]
Gaussian 'xyz_offset': [1, 3, 64, 64, 3]
Gaussian 'opacity': [1, 3, 64, 64, 1]
Gaussian 'sh_coeffs': [1, 3, 64, 64, 3, 9]
```

## Limitations

1. **No pretrained foundation models**: Both experts (DA3, MVP) are randomly initialized. The paper's results require large pretrained models.
2. **Simplified renderer**: Pure-PyTorch alpha compositing vs. optimized CUDA tile-based rasterization.
3. **Simplified perceptual loss**: Multi-scale L1 proxy instead of VGG-based LPIPS.
4. **EPA is a placeholder**: Uses regularization only, not full re-rendering.
5. **No benchmark results**: Cannot reproduce PSNR/SSIM numbers without real datasets.

## Future Work

- Integrate pretrained DA3 and MVP weights
- Add CUDA-based Gaussian splatting renderer (e.g., gsplat)
- Implement VGG-based LPIPS perceptual loss
- Add RealEstate10K and DL3DV dataset loaders
- Full EPA with Gaussian re-rendering
- Benchmark evaluation on DL3DV, RE10K, ScanNet++

## Citation

```bibtex
@article{jeong2026xplat,
  title={2Xplat: Two Experts Are Better Than One Generalist},
  author={Jeong, Hwasik and Lee, Seungryong and Kang, Gyeongjin and Yang, Seungkwon and Sun, Xiangyu and Nam, Seungtae and Park, Eunbyung},
  journal={arXiv preprint arXiv:2603.21064},
  year={2026}
}
```

## License

MIT
