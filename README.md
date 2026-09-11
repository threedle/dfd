# Deep Feature Deformation Weights (CVPR 2026 Highlight)

<a href="https://arxiv.org/abs/2601.12527"><img src="https://img.shields.io/badge/arXiv-2601.12527-b31b1b.svg" height="22"></a>
<a href="https://threedle.github.io/dfd"><img src="https://img.shields.io/badge/Project-Page-blue.svg" height="22"></a>

<img src="assets/teaser.png" width="100%">

Official implementation of CVPR 2026 paper "Deep Feature Deformation Weights".

**We have distillation and deformation support for implicit representations.** Please see the [Implicit Shape Representations](#implicit-shape-representations) section.

<img src="assets/spot/implicit_deforms.png" width="60%">

## Prerequisites

- Python 3.10
- CUDA 12.8
- Node.js ≥ 18 (required only for GLB mesh simplification via `--reduction`)

### Installation

```bash
conda env create -f environment.yml
conda activate dfd
uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128 --prerelease=allow
uv pip install ninja
uv pip install git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation
npm install -g @gltf-transform/cli
```

`distillation.py` supports distillation for the following image models: dino2, dino3, radio, sam, sam2, clip.

The user is responsible for installing any prerequisite libraries or weights associated with use of these models. 

**Make sure to set -H, -W to an appropriate multiple of the patch size otherwise feature extraction will fail.**

SAM2 installation is also required for using sam-based feature refinement during distillation (see below).

## Barycentric Feature Distillation

You can call `barycentric_distillation()` in `distillation.py` to perform feature distillation, which distills per-pixel image features into a feature field via barycentric sampling. The script can be called directly using the example asset as follows:

```bash
python distillation.py assets/crab/crab.glb outputs/crab/dinov2_vitg14_reg --model dino2 --arch dinov2_vitg14_reg -H 518 -W 518
```

Outputs are saved to `outputs/crab/dinov2_vitg14_reg`, including the trained MLP (`final_encoder.pth`), features sampled on mesh vertices (`crab.pt`), and PCA-colored screenshots.

<img src="assets/pca1.png" width="40%"><img src="assets/pca3.png" width="40%">

### Command Line Arguments
Objs with texture coordinates can be rendered with texture using the `--texturedir` kwarg.

High resolution meshes (>5m vertices) should be first downsampled before rendering by using the `--reduction` kwarg (0.9 or higher is recommended). This calls either GLTF-transform (for GLBs) or QEM decimation (other formats) under the hood. The distillation should take at most a few minutes for any choice of encoder/mesh, but for high resolution shapes the rendering can run into memory issues.

`--use_sam` will refine the render feature maps by using SAM segmentation to identify areas where patch-level features "bleed" into other parts of the shape and fix them. This will improve distilled feature quality but will increase runtime (~2 min longer).

| Argument | Default | Description |
|---|---|---|
| `--texturedir` | `None` | Path to texture image for textured OBJ rendering. GLB models will automatically have their textures extracted using trimesh. |
| `--saveto` | `vertices` | Saves output feature tensor sampled either over vertices (`vertices`) or face centroids (`faces`). |
| `--no_cache` | `False` | Skip writing cached intermediates to disk (saves disk space). |
| `--reduction` | `0` | Fraction of edges to collapse for mesh simplification before processing. |
| `--viewradius` | `2.8` | Camera distance from the mesh center when sampling views. |

**Image model parameters**

| Argument | Default | Description |
|---|---|---|
| `--model` | `dino2` | Feature extractor: `dino2`, `dino3`, `clip`, `sam`, `sam2`, `radio`. |
| `--arch` | `None` | Architecture name for the model (e.g. `dinov2_vitg14_reg`). |
| `--checkpoint` | `None` | Path to local model checkpoint weights. |
| `--repodir` | `None` | Path to local repository source for the model. |
| `--model_cfg` | `None` | Path to model config file (only relevant for `sam2`). |
| `--sam2_hr` | `False` | Concatenate high-resolution SAM2 features. |

**Training parameters**

| Argument | Default | Description |
|---|---|---|
| `-H` / `--imgh` | `512` | Render image height. Must be a multiple of the model's patch size. |
| `-W` / `--imgw` | `512` | Render image width. Must be a multiple of the model's patch size. |
| `--nviews` | `24` | Total views to render (should be a multiple of 3 for default viewtype). |
| `--viewtype` | `default` | View sampling strategy: `default` or `fib` (fibonacci). |
| `--batchsize` | `10000` | Number of (flattened) training points sampled per MLP optimization step. |
| `--subsetepoch` | `0.1` | Fraction of all training points to randomly sample per epoch. Set to `0` to use the full training set every epoch. |
| `--viewbatchsize` | `16` | Number of views to batch for rendering. |
| `--featurebatchsize` | `2` | Number of views to batch for feature extraction. |
| `--lr` | `1e-3` | Learning rate. |
| `--iters` | `20` | Training iterations/epochs. |

**Gaussian blurring**

| Argument | Default | Description |
|---|---|---|
| `--noiseradius` | `0.05` | Maximum radius for sampling noisy positions about each training position. |
| `--noisen` | `0` | Number of noise samples per position sample (disabled by default). |

**SAM feature reassignment**

| Argument | Default | Description |
|---|---|---|
| `--use_sam` | `0` | If > 0, uses SAM masks to refine per-pixel features and reduce feature bleeding. Value determines the outlier threshold (L2 distance). Value of 1 is recommended. |

**MLP parameters**

| Argument | Default | Description |
|---|---|---|
| `--nlayers` | `4` | Number of MLP layers. |
| `--width` | `256` | Hidden layer width. |
| `--positional_encoding` | `False` | Use Fourier features for positional encoding. |
| `--sigma` | `5.0` | Sigma for Fourier features. |

## Interactive Deformation GUI

`interactive_affine.py` launches a [Polyscope](https://polyscope.run/)-based GUI for real-time handle-based mesh deformation using the distilled feature weights.

Click anywhere on the mesh to place a handle and visualize its influence weights over the surface. Then use the translation, rotation, and scale sliders to deform the mesh.

### Capabilities

<table>
<tr>
<td align="center"><video src="https://github.com/user-attachments/assets/1aa412b5-566d-42e5-8b77-c9eed976e91a" width="100%"></video>Mesh with topological defects.</td>
<td align="center"><video src="https://github.com/user-attachments/assets/ff1c21c2-1b88-4c46-b633-26083ca4e4e6" width="100%"></video>Symmetry, feature anchors, locality weighting.</td>
</tr>
</table>

### Example

Run the interactive GUI using the weights distilled above:

```bash
python interactive_affine.py assets/crab/crab.glb --weightsdir outputs/crab/dinov2_vitg14_reg/final_encoder.pth
```

## Implicit Shape Representations

Our underlying feature field is 3D-representation agnostic, and thus we can distill over implicit shapes as well. We supply a separate distillation script for 3D GS, NeRFs, and point clouds.

| Script | Input | Extra dependency |
|---|---|---|
| `distillation.py` | mesh (`.obj`, `.ply`, `.off`, `.glb`) | — |
| `distillation_gs.py` | 3D Gaussian Splat `.ply` | `gsplat` |
| `distillation_pc.py` | point cloud `.ply` | — |
| `distillation_nerf.py` | nerfstudio `config.yml` | nerfstudio |

`gsplat` and `plyfile` are in `requirements.txt`, so the splat and point-cloud paths work in the base `dfd` environment. Only NeRF needs nerfstudio — see [NeRF](#nerf) below.

### How features are baked onto each representation

Distillation relies on a closed-form mapping from pixel to 3D points. This mapping differes by representation.

| | Forward render | Feature bake |
|---|---|---|
| point cloud | one point wins each pixel | pixel feature → that point, weight 1 |
| gaussians | density-weighted composite, `C = Σⱼ wᵢⱼ cⱼ` | `fⱼ = Σᵢ wᵢⱼ Fᵢ / Σᵢ wᵢⱼ` |
| NeRF | density-weighted ray integral, `C = Σᵢ Tᵢαᵢ cᵢ` | every ray sample `xᵢ` gets `F`, weighted by `wᵢ = Tᵢαᵢ` |

Example versions of the spot asset ship in `assets/spot/` so every entry point can be run as-is:

| File | Representation | Run with |
|---|---|---|
| `assets/spot/spot.obj` (+ `spot_texture.png`) | mesh | `distillation.py` |
| `assets/spot/spot_gs.ply` | Gaussian splat, cube-normalized and floater-pruned | `distillation_gs.py --no_normalize` |
| `assets/spot/spot_pc.ply` | 200k-point colored cloud, cube-normalized | `distillation_pc.py --no_normalize` |
| `assets/spot/nerf/config.yml` | trained nerfacto checkpoint | `distillation_nerf.py` |
| `assets/spot/train_views/` | 100 posed renders + masks + `transforms.json` | `ns-train nerfacto`, to retrain the NeRF from scratch |
| `assets/spot/handles_example.json` | two deformation handles (leg pull + head scale) | `deform_asset.py` |

### Gaussian splats

```bash
python distillation_gs.py assets/spot/spot_gs.ply outputs/spot/gs_radio \
    --model radio -H 512 -W 512 --no_normalize
```

Reads the standard INRIA/3DGS `.ply` that every splat trainer exports (`ns-export gaussian-splat` included). Writes `final_encoder.pth` / `final_encoder.json` in exactly the same layout as `distillation.py`.

<img src="assets/spot/gs_pca.png" width="80%">

*Top: a splat rendered from its `.ply`. Bottom: the distilled feature field queried at the gaussian centers, PCA-colored.*

**Framing.** The feature field lives in the cube-normalized frame, so the splat is fitted into the unit cube on load and the transform saved to `rep_transform.json` (apply it to other geometry with `gsply.apply_transform`). Gaussians are binned into a coarse grid weighted by `opacity / size`, and only the dense voxels are used in normalization.

| Argument | Default | Description |
|---|---|---|
| `--prune_bound X,Y,Z` | `None` | After normalization, keep only gaussians with \|mean\| ≤ bound per axis. Pruning also re-fits the framing on what survives, so the object ends up filling the cube. |
| `--min_opacity` | `0` | Drop gaussians below this activated opacity before rendering. |
| `--min_weight` | `1e-3` | Drop gaussians whose total accumulated weight is below this — never visible, so their baked feature is meaningless. |
| `--chanbatch` | `32` | Feature channels rasterized per bake pass. Lower it if the bake runs out of memory. |
| `--no_normalize` | `False` | The splat is already in the unit cube; skip auto-framing. |

### Point clouds

```bash
python distillation_pc.py assets/spot/spot_pc.ply outputs/spot/pc_radio --model radio -H 512 -W 512 --no_normalize
```

Any `.ply` with positions and (optionally) per-point color `--radius` sets the point radius and thus pixel occupancy (`1` → 3×3).

### NeRF

NeRF has no universal interchange format, so this reads a nerfstudio checkpoint:

```bash
python distillation_nerf.py assets/spot/nerf/config.yml outputs/spot/nerf_radio --model radio -H 512 -W 512
```

nerfstudio installs into the `dfd` environment without touching its torch (its requirement is `>=1.13.1`, uncapped), with two fixups:

```bash
uv pip install nerfstudio
uv pip install "timm>=1.0"      # nerfstudio pins an old timm it never imports; RADIO needs a modern one

# below: only if your checkpoint was trained with tinycudann (fused hash grids — the usual nerfacto setup):
uv pip install "setuptools<81"  # tiny-cuda-nn's build still needs pkg_resources
uv pip install --no-build-isolation "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
```

| Argument | Default | Description |
|---|---|---|
| `--samples_per_ray` | `4` | Highest-weight samples kept per ray. |
| `--max_rays` | `200000` | Total rays sampled across all views for the bake. |
| `--acc_thresh` | `0.5` | Only bake from pixels where the NeRF actually renders content. |
| `--min_weight` | `1e-3` | Drop baked samples below this weight. |

We cannot rescale a NeRF into a unit cube, so **make sure it was trained with cube-normalization**.

### Shared arguments

All three take the same model, MLP, and training arguments as `distillation.py` (`--model`, `--arch`, `-H`, `-W`, `--nviews`, `--iters`, `--lr`, `--nlayers`, `--width`, …). As with the mesh path, **`-H`/`-W` must be a multiple of the image model's patch size** or feature extraction fails. Every run writes a few renders to `{savedir}/cache/renders/`.

## Deforming an asset

`deform_asset.py` deforms an implicit asset with the distilled feature field, bakes the result into a new asset, and renders it. Handles are **exact 3D points** in the cube-normalized frame plus **full affine transforms**, listed in a JSON file:

```json
[
  {"point": [-0.19, -0.98, 0.27], "translate": [0, -0.3, 0]},
  {"point": [-0.45, 0.70, 0.55],  "scale": [1, 1, 1.6]}
]
```

Each handle needs `"point"` and exactly one of `"affine"` (full 3×4 or 4×4 row-major matrix), `"translate"`, `"scale"`, or `"rotate_deg"` (XYZ Euler; scale/rotation act about the cube origin).

```bash
python deform_asset.py assets/spot/spot_gs.ply outputs/spot/gs_radio/final_encoder.pth \
    assets/spot/handles_example.json outputs/spot/gs_deformed
```

Rest and deformed views land in `{outdir}/rest/` and `{outdir}/deformed/`.

The encoder can be **any** feature field of the same shape in the same cube-normalized frame — it does not have to be the one distilled into that asset. Weight-field sharpness sets deformation quality: a noisy field tears thin structures (detached hooves, torn ears) because the weight jumps along them. RADIO gives noticeably sharper weights than DINOv2, and a mesh-distilled field is cleaner than one distilled from fuzzier NeRF/splat renders — so when a mesh version of the shape exists, distill from it and deform every representation with that one field (that is what the figure below does).

<img src="assets/spot/implicit_deforms.png" width="80%">

Applying a deformation is purely analytic — nothing is re-optimized:

| Representation | How it deforms | Baked output |
|---|---|---|
| point cloud (`.ply`) | points forward-warped | `{outdir}/deformed.ply` |
| gaussians (`.ply`) | centers forward-warped; covariances transformed by the warp's local Jacobian, `Σ' = JΣJᵀ` with `J = Π((1−w)I + wM)` | `{outdir}/deformed.ply` |
| NeRF (`config.yml`) | every volumetric sample query backward-warped into the rest field | renders only — a NeRF cannot be re-baked without retraining |

A NeRF view warps ~10⁸ ray-sample positions, so the inverse warp is baked once onto a voxel grid (`--warp_grid`, default 192³) and answered by trilinear lookup — rendering a deformed view then costs the same as an undeformed one. `--warp_grid 0` switches to exact per-query warping.

The script prints each handle's weight statistics up front and warns if a handle moves almost nothing.

## Citation

```bibtex
@InProceedings{DFD_Liu_2026_CVPR,
      author = {Liu, Richard and Lang, Itai and Hanocka, Rana},
      title = {Deep Feature Deformation Weights},
      booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
      month = {June},
      year = {2026}
    }
```
