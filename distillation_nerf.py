"""
Distill a feature field into an existing **NeRF** (a nerfstudio checkpoint).

    python distillation_nerf.py run/config.yml outputs/myasset/nerf_dino2 \
        --model dino2 -H 518 -W 518

Requires nerfstudio (optional extra — the GS and point-cloud entry points do
not). NeRF has no universal interchange format, so this reads a nerfstudio
``config.yml``; nerfacto and its relatives are supported.

A NeRF renders a pixel as a density-weighted integral along the ray,
``C_pixel = sum_i T_i alpha_i c_i``. Features are baked back onto the ray
samples with those same weights: every sample ``x_i`` along a ray receives that
pixel's feature carrying weight ``w_i = T_i alpha_i``, so samples in empty space
contribute nothing and samples at the surface dominate. Keeping the top
contributors per ray (``--samples_per_ray``) drops the long tail of
near-zero-weight samples that would only bloat the training set.
"""
import os
import json
import argparse
import numpy as np
import torch

import repdistill

_HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def ray_samples_and_weights(model, cameras, view, coords):
    """Positions and volumetric weights for the given pixels of one view.

    Returns (positions (R,S,3), weights (R,S)) using the model's own proposal
    sampler and density field — the same path its RGB render takes.
    """
    from nerfstudio.field_components.field_heads import FieldHeadNames

    ray_bundle = cameras.generate_rays(camera_indices=view, coords=coords)
    ray_bundle = ray_bundle.reshape((coords.shape[0],))
    if getattr(model, "collider", None) is not None:
        ray_bundle = model.collider(ray_bundle)

    ray_samples, _, _ = model.proposal_sampler(ray_bundle, density_fns=model.density_fns)
    field_outputs = model.field.forward(ray_samples, compute_normals=False)
    weights = ray_samples.get_weights(field_outputs[FieldHeadNames.DENSITY])
    return ray_samples.frustums.get_positions(), weights[..., 0]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=str, help="nerfstudio run/config.yml")
    repdistill.add_common_args(ap)
    ap.add_argument("--samples_per_ray", type=int, default=4,
                    help="highest-weight samples kept per ray")
    ap.add_argument("--max_rays", type=int, default=200000,
                    help="total rays sampled across all views for the bake")
    ap.add_argument("--acc_thresh", type=float, default=0.5,
                    help="only bake from pixels the NeRF actually renders content at")
    ap.add_argument("--min_weight", type=float, default=1e-3,
                    help="drop baked samples below this volumetric weight")
    ap.add_argument("--raybatch", type=int, default=4096)
    args = ap.parse_args()

    device = "cuda"
    os.makedirs(args.savedir, exist_ok=True)
    H, W = args.imgh, args.imgw

    import sys
    sys.path.insert(0, os.path.join(_HERE, "scripts", "reptransfer"))
    from nsload import load_model_only          # noqa: E402
    from nerfstudio.cameras.cameras import Cameras, CameraType  # noqa: E402

    model = load_model_only(args.config, device=device)

    # The NeRF is already in whatever frame it was trained in; the feature field
    # must live in the cube-normalized frame, so cameras are placed there and the
    # transform recorded. A nerfstudio scene trained from this repo's
    # transforms.json is already cube-normalized (scale 1).
    transform = {"center": [0.0, 0.0, 0.0], "scale": 1.0}
    with open(os.path.join(args.savedir, "rep_transform.json"), "w") as f:
        json.dump(transform, f, indent=2)

    eyes, w2c_gl = repdistill.cameras(args.nviews, args.viewtype, args.viewradius)
    c2w = np.stack([np.linalg.inv(m) for m in w2c_gl])
    fl, _, cx, cy = _focal(H, W)
    cameras = Cameras(
        camera_to_worlds=torch.from_numpy(c2w[:, :3, :]).float(),
        fx=fl, fy=fl, cx=cx, cy=cy, width=W, height=H,
        camera_type=CameraType.PERSPECTIVE,
    ).to(device)

    # ---- render RGB + accumulation for every view ----
    renders, accs = [], []
    for i in range(len(c2w)):
        with torch.no_grad():
            out = model.get_outputs_for_camera(cameras[i:i + 1])
        acc = out["accumulation"].detach().cpu().numpy()[..., 0]
        rgb = np.clip(out["rgb"].detach().cpu().numpy() + (1.0 - acc[..., None]), 0, 1)
        renders.append(rgb)
        accs.append(acc)
        print(f"  rendered view {i + 1}/{len(c2w)}", flush=True)
    renders = torch.from_numpy(np.stack(renders)).float()
    accs = np.stack(accs)
    print(f"rendered {len(renders)} views; mean coverage "
          f"{float((accs > args.acc_thresh).mean()):.3f}")
    repdistill.save_renders(renders, args.savedir)

    # ---- image features ----
    view_features = repdistill.extract_features(
        renders, args.model, device, arch=args.arch, checkpoint=args.checkpoint,
        repodir=args.repodir, model_cfg=args.model_cfg, sam2_hr=args.sam2_hr,
        featurebatchsize=args.featurebatchsize, debug=args.debug)

    # ---- bake: each ray's feature onto its samples, weighted by T_i * alpha_i ----
    rng = np.random.default_rng(0)
    b_all, h_all, w_all = np.nonzero(accs > args.acc_thresh)
    if len(b_all) > args.max_rays:
        sel = rng.choice(len(b_all), args.max_rays, replace=False)
        b_all, h_all, w_all = b_all[sel], h_all[sel], w_all[sel]
    print(f"baking from {len(b_all)} rays, top-{args.samples_per_ray} samples each")

    feats = repdistill.gather_pixel_features(view_features, b_all, h_all, w_all, H, W)  # (R,C)

    xyz_out, w_out, idx_out = [], [], []
    for start in range(0, len(b_all), args.raybatch):
        end = min(start + args.raybatch, len(b_all))
        bb = b_all[start:end]
        for v in np.unique(bb):
            m = bb == v
            coords = torch.from_numpy(
                np.stack([h_all[start:end][m], w_all[start:end][m]], axis=1)).float().to(device)
            pos, wts = ray_samples_and_weights(model, cameras, int(v), coords)
            k = min(args.samples_per_ray, wts.shape[1])
            topw, topi = torch.topk(wts, k, dim=1)                    # (r,k)
            toppos = torch.gather(pos, 1, topi[..., None].expand(-1, -1, 3))
            xyz_out.append(toppos.reshape(-1, 3).cpu())
            w_out.append(topw.reshape(-1).cpu())
            idx_out.append(torch.from_numpy(np.nonzero(m)[0] + start).repeat_interleave(k))
        print(f"  baked rays {end}/{len(b_all)}", flush=True)

    xyz = torch.cat(xyz_out)
    weights = torch.cat(w_out)
    feat_idx = torch.cat(idx_out)
    keep = weights > args.min_weight
    xyz, weights, feat_idx = xyz[keep], weights[keep], feat_idx[keep]
    print(f"baked samples: {len(xyz)} (weight > {args.min_weight})")

    repdistill.fit_direct(xyz, feats[feat_idx].float(), args.savedir, args,
                          weights=weights, device=device, **repdistill.fit_kwargs(args))


def _focal(H, W, fov_y_deg=60.0):
    import math
    fl = 0.5 * H / math.tan(0.5 * math.radians(fov_y_deg))
    return fl, fl, W / 2.0, H / 2.0


if __name__ == "__main__":
    main()
