# 2Xplat: Assumptions and Limitations

## Assumptions

### Architecture

1. **Geometry Expert**: The paper uses Depth Anything 3 (DA3) which is a
   large ViT-based model trained on depth, pointmaps, ray maps, and pose.
   Our simplified version uses a small ViT encoder with cross-view attention
   and a pose prediction head.

2. **Appearance Expert**: The paper uses MVP (Multi-view Pyramid Transformer)
   with PRoPE pose conditioning, register tokens, and alternating attention.
   Our simplified version implements the key components: ViT encoder with
   PRoPE-based camera pose conditioning and a Gaussian prediction head.

3. **PRoPE conditioning**: We implement Projected Rotary Position Embedding
   as described in the referenced Li et al. paper - encoding 3D ray
   directions into rotary position embeddings for the transformer.

4. **Gaussian attributes**: Each pixel produces d_g dimensional Gaussian
   attributes: 3 (xyz offset) + 1 (opacity) + 3 (scale) + 4 (rotation
   quaternion) + 27 (3rd-order SH for RGB) = 38 dimensions.

5. **Differentiable renderer**: We implement a simplified differentiable
   Gaussian splatting renderer using alpha compositing of sorted splats,
   not the full tile-based rasterizer from Kerbl et al.

6. **Camera parameterization**: We assume a pinhole camera model with
   focal lengths (fx, fy) and principal point (cx, cy) as intrinsics.

### Training

7. **Two pretrained experts**: The paper initializes from pretrained DA3 and
   MVP. Our MVP starts from random initialization for both.

8. **Loss weights**: We use the paper's specified weights:
   λ_perc=0.5, λ_R=0.1, λ_t=10, λ_K=0.5, Huber δ=1.0.

9. **Scale normalization**: Both predicted and GT poses are normalized by
   dividing translations by the maximum translation magnitude.

10. **Context vs target views**: N = N_c + N_t. Context views are used for
    3DGS generation; target views are used for rendering loss evaluation.

## Limitations

1. **No pretrained foundation models**: Both experts are randomly initialized.
   The paper's key advantage comes from leveraging pretrained DA3 and MVP.

2. **Simplified renderer**: Our Gaussian renderer is a basic alpha-compositing
   implementation, not the optimized CUDA tile-based rasterizer.

3. **No real data evaluation**: Without RE10K/DL3DV datasets, we cannot
   reproduce quantitative results.

4. **Reduced model capacity**: Our experts use fewer layers and smaller
   dimensions to keep the MVP runnable on modest hardware.

5. **No perceptual loss model**: We include a placeholder for LPIPS/VGG
   perceptual loss but use a simplified version without pretrained VGG.

## What This Implementation IS

- A faithful **structural reproduction** of the 2Xplat two-expert framework
- A working **end-to-end differentiable pipeline** from multi-view images to
  novel view synthesis
- A **reference implementation** of all loss functions and evaluation metrics
- An implementation of the **PRoPE pose conditioning** mechanism

## What This Implementation IS NOT

- A reproduction of the paper's quantitative results
- A replacement for the authors' official implementation
- A production-ready 3D reconstruction system
