"""
Distill a feature field into an existing **3D Gaussian Splat** (`.ply`).

    python distillation_gs.py splat.ply outputs/myasset/gs_dino2 --model dino2 -H 518 -W 518

A splat renders a pixel as a density-weighted composite of the gaussians along
that ray, ``C_pixel = sum_j w_ij c_j`` with ``w_ij = T_ij * alpha_ij``. Features
are baked back onto the gaussians with those same weights:

    f_j = ( sum_i w_ij F_i ) / ( sum_i w_ij )

so a gaussian's feature is the contribution-weighted average of the pixel
features it actually painted, and ``sum_i w_ij`` becomes its weight in the MLP
fit — a barely-visible floater cannot outvote a gaussian on the real surface.

The numerator is the transpose of the splatting operator. Rather than
reimplement gsplat's tile compositing to get ``w_ij`` explicitly, it is obtained
in one pass per view: for ``R = sum_j w_ij c_j``, the derivative of
``sum_i <R_i, F_i>`` with respect to ``c_j`` is exactly ``sum_i w_ij F_i``. No
optimization happens here — this is one backward pass used as a linear transpose.

Only needs gsplat, never nerfstudio.
"""
import os
import json
import argparse
import numpy as np
import torch

import gsply
import repdistill


@torch.no_grad()
def render_rgb(g, w2c_cv, K, H, W, device="cuda", batch=8):
    """Render the splat's RGB and alpha from every camera. Returns (V,H,W,3), (V,H,W)."""
    rgb, alpha = [], []
    for i in range(0, len(w2c_cv), batch):
        r, a = gsply.rasterize(g, w2c_cv[i:i + batch], K[i:i + batch], H, W,
                               device=device, background=1.0)
        rgb.append(r.clamp(0, 1).cpu())
        alpha.append(a[..., 0].cpu())
    return torch.cat(rgb), torch.cat(alpha)


def prune(g, prune_bound=None, min_opacity=0.0):
    """Drop out-of-bounds / near-transparent gaussians (background floaters)."""
    keep = torch.ones(g["means"].shape[0], dtype=torch.bool)
    if prune_bound:
        b = torch.tensor([float(v) for v in prune_bound.split(",")])
        keep &= (g["means"].abs() <= b[None]).all(dim=1)
    if min_opacity > 0:
        keep &= torch.sigmoid(g["opacities"]) >= min_opacity
    if bool(keep.all()):
        return g
    out = {k: (v[keep] if torch.is_tensor(v) else v) for k, v in g.items() if v is not None}
    print(f"pruned gaussians: {len(keep)} -> {int(keep.sum())}")
    return out


def bake_features(g, view_features, w2c_cv, K, H, W, device="cuda", chanbatch=32):
    """Accumulate per-gaussian features and weights over all views.

    Returns (num (N,C), den (N,)) with num = sum_i w_ij F_i and den = sum_i w_ij.
    Feature channels are processed in chunks because the rasterized buffer is
    (H, W, C) and C is typically >= 1024.
    """
    import gsplat

    means = g["means"].to(device)
    quats = g["quats"].to(device)
    scales = torch.exp(g["scales"].to(device))
    opac = torch.sigmoid(g["opacities"].to(device))
    N = means.shape[0]
    C = view_features[0].shape[-1]

    num = torch.zeros(N, C, device=device)
    den = torch.zeros(N, device=device)

    # Walk the chunked feature list, keeping track of which view each entry is.
    view_of = []
    for ci, chunk in enumerate(view_features):
        view_of.extend([(ci, k) for k in range(chunk.shape[0])])
    assert len(view_of) == len(w2c_cv), (
        f"{len(view_of)} feature views vs {len(w2c_cv)} cameras")

    ph, pw = repdistill.patch_size(view_features, H, W)
    for v, (ci, k) in enumerate(view_of):
        # Features arrive at patch resolution; replicate each patch across the
        # pixels it covers so it lines up with the rasterized buffer.
        F = view_features[ci][k].to(device).float()               # (H/ph, W/pw, C)
        F = F.repeat_interleave(ph, dim=0).repeat_interleave(pw, dim=1)
        F = F[:H, :W]                                             # (H,W,C)
        vm = torch.as_tensor(w2c_cv[v:v + 1], dtype=torch.float32, device=device)
        Kv = torch.as_tensor(K[v:v + 1], dtype=torch.float32, device=device)

        # Denominator: splat a constant 1 and read the transpose -> sum_i w_ij.
        ones = torch.zeros(N, 1, device=device, requires_grad=True)
        r, _, _ = gsplat.rasterization(means=means, quats=quats, scales=scales,
                                       opacities=opac, colors=ones, viewmats=vm,
                                       Ks=Kv, width=W, height=H)
        (r.sum()).backward()
        den += ones.grad[:, 0].detach()

        # Numerator, one channel chunk at a time.
        for c0 in range(0, C, chanbatch):
            c1 = min(c0 + chanbatch, C)
            col = torch.zeros(N, c1 - c0, device=device, requires_grad=True)
            r, _, _ = gsplat.rasterization(means=means, quats=quats, scales=scales,
                                           opacities=opac, colors=col, viewmats=vm,
                                           Ks=Kv, width=W, height=H)
            (r[0] * F[..., c0:c1]).sum().backward()
            num[:, c0:c1] += col.grad.detach()
        del F
        if (v + 1) % 8 == 0 or v == len(view_of) - 1:
            print(f"  baked view {v + 1}/{len(view_of)}", flush=True)

    return num, den


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plypath", type=str, help="3D Gaussian Splat .ply")
    repdistill.add_common_args(ap)
    ap.add_argument("--min_weight", type=float, default=1e-3,
                    help="drop gaussians whose total accumulated weight is below this "
                         "(never visible in any view, so their feature is meaningless)")
    ap.add_argument("--chanbatch", type=int, default=32,
                    help="feature channels rasterized per bake pass")
    ap.add_argument("--no_normalize", action="store_true",
                    help="the splat is already in the unit cube; skip auto-normalization")
    ap.add_argument("--prune_bound", type=str, default=None, metavar="X,Y,Z",
                    help="after normalization, keep only gaussians with |mean| <= bound "
                         "per axis. Trained splats are usually wrapped in a shell of "
                         "background floaters that would otherwise occlude the object in "
                         "every render; check cache/renders/ and set this if they do.")
    ap.add_argument("--min_opacity", type=float, default=0.0,
                    help="drop gaussians below this activated opacity before rendering")
    args = ap.parse_args()

    device = "cuda"
    os.makedirs(args.savedir, exist_ok=True)
    H, W = args.imgh, args.imgw

    # ---- load + put into the cube-normalized frame the feature field lives in ----
    identity = {"center": [0.0, 0.0, 0.0], "scale": 1.0}
    g = gsply.load_ply(args.plypath)
    transform = identity if args.no_normalize else gsply.cube_normalize_gaussians(g)

    n_before = g["means"].shape[0]
    g = prune(g, args.prune_bound, args.min_opacity)
    if g["means"].shape[0] != n_before and not args.no_normalize:
        # Pruning removed the floaters that were inflating the extent; re-fit on
        # what is left so the object actually fills the cube the cameras frame.
        transform = gsply.compose_transforms(transform, gsply.cube_normalize_gaussians(g))

    with open(os.path.join(args.savedir, "rep_transform.json"), "w") as f:
        json.dump(transform, f, indent=2)

    # ---- cameras (OpenGL in this repo; gsplat wants OpenCV) ----
    eyes, w2c_gl = repdistill.cameras(args.nviews, args.viewtype, args.viewradius)
    w2c_cv = gsply.gl_to_cv(w2c_gl)
    K = gsply.intrinsics_matrix(*_focal(H, W), n=len(w2c_cv))

    # ---- render, extract image features, bake them onto the gaussians ----
    rgb, alpha = render_rgb(g, w2c_cv, K, H, W, device=device)
    print(f"rendered {rgb.shape[0]} views; mean coverage "
          f"{float((alpha > 0.5).float().mean()):.3f}")
    repdistill.save_renders(rgb, args.savedir)

    view_features = repdistill.extract_features(
        rgb, args.model, device, arch=args.arch, checkpoint=args.checkpoint,
        repodir=args.repodir, model_cfg=args.model_cfg, sam2_hr=args.sam2_hr,
        featurebatchsize=args.featurebatchsize, debug=args.debug)

    print("baking pixel features onto gaussians with their compositing weights ...")
    num, den = bake_features(g, view_features, w2c_cv, K, H, W, device=device,
                             chanbatch=args.chanbatch)

    keep = den > args.min_weight
    print(f"gaussians with usable weight: {int(keep.sum())} / {den.numel()} "
          f"(den max={float(den.max()):.2f})")
    feats = num[keep] / den[keep][:, None]
    feats = torch.nn.functional.normalize(feats, dim=-1)   # image features are unit-norm
    xyz = g["means"].to(device)[keep]

    repdistill.fit_direct(xyz.cpu(), feats.cpu(), args.savedir, args,
                          weights=den[keep].cpu(), device=device,
                          **repdistill.fit_kwargs(args))


def _focal(H, W, fov_y_deg=60.0):
    """Pinhole focal/principal point matching the repo's 60 deg vertical FOV."""
    import math
    fl = 0.5 * H / math.tan(0.5 * math.radians(fov_y_deg))
    return fl, fl, W / 2.0, H / 2.0


if __name__ == "__main__":
    main()
