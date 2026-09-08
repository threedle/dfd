"""
Distill a feature field into an existing **point cloud** (`.ply`).

    python distillation_pc.py cloud.ply outputs/myasset/pc_dino2 --model dino2 -H 518 -W 518

Unlike a splat or a NeRF, a point cloud rasterizes as a hard surface: the pixel
is painted by exactly one point, the nearest one along the ray. So a pixel's
feature is baked onto that single winning point with weight 1 — no density
weighting, because there is no density in the forward render either.

Points seen from several views accumulate an average of the features they were
painted with, weighted by how many pixels each view gave them.
"""
import os
import json
import argparse
import numpy as np
import torch

import gsply
import repdistill


def rasterize_index(points, w2c, fl_x, fl_y, cx, cy, H, W, radius=1):
    """Z-buffered point rasterization returning the winning point index per pixel.

    Mirrors ``scripts/reptransfer/pointrender.render_points`` but keeps the index
    of the point that wins each pixel, which is what the feature bake needs.
    Returns (index (H,W) int64, -1 where empty).
    """
    pts = np.asarray(points, dtype=np.float64)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    pc = hom @ np.asarray(w2c).T
    x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]

    front = z < -1e-6
    inv = -z                                    # positive depth in front of camera
    u0 = np.round(fl_x * (x / inv) + cx)
    v0 = np.round(cy - fl_y * (y / inv))        # image y down, camera y up
    ids = np.arange(len(pts))

    us, vs, ds, ii = [], [], [], []
    for du in range(-radius, radius + 1):
        for dv in range(-radius, radius + 1):
            us.append(u0 + du); vs.append(v0 + dv); ds.append(inv); ii.append(ids)
    uu = np.concatenate(us).astype(np.int64)
    vv = np.concatenate(vs).astype(np.int64)
    dd = np.concatenate(ds)
    ii = np.concatenate(ii)
    ff = np.tile(front, (2 * radius + 1) ** 2)

    ok = ff & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
    uu, vv, dd, ii = uu[ok], vv[ok], dd[ok], ii[ok]

    index = np.full(H * W, -1, dtype=np.int64)
    order = np.argsort(-dd)                     # far -> near; nearest written last
    index[vv[order] * W + uu[order]] = ii[order]
    return index.reshape(H, W)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plypath", type=str, help="point cloud .ply (xyz, optionally rgb)")
    repdistill.add_common_args(ap)
    ap.add_argument("--radius", type=int, default=1,
                    help="splat half-size in pixels when rasterizing (1 -> 3x3)")
    ap.add_argument("--no_normalize", action="store_true",
                    help="the cloud is already in the unit cube; skip auto-normalization")
    args = ap.parse_args()

    device = "cuda"
    os.makedirs(args.savedir, exist_ok=True)
    H, W = args.imgh, args.imgw

    # ---- load + put into the cube-normalized frame the feature field lives in ----
    import trimesh
    pc = trimesh.load(args.plypath, process=False)
    points = np.asarray(pc.vertices, dtype=np.float64)
    try:
        colors = np.asarray(pc.colors)[:, :3].astype(np.float64) / 255.0
        assert colors.shape[0] == points.shape[0]
    except Exception:
        print("no per-point color in the ply; rendering flat grey")
        colors = np.full_like(points, 0.7)
    print(f"loaded {len(points)} points from {args.plypath}")

    if args.no_normalize:
        transform = {"center": [0.0, 0.0, 0.0], "scale": 1.0}
    else:
        # A point cloud has no opacity/size, so density is just point count.
        center, half = gsply.robust_center_extent(
            torch.as_tensor(points, dtype=torch.float32), torch.ones(len(points)))
        transform = {"center": center.tolist(), "scale": float(1.0 / half)}
        points = (points - np.asarray(transform["center"])) * transform["scale"]
        print(f"cube-normalized cloud -> bbox {points.min(0).round(3)} .. {points.max(0).round(3)}")
    with open(os.path.join(args.savedir, "rep_transform.json"), "w") as f:
        json.dump(transform, f, indent=2)

    # ---- render every view, keeping the winning point index per pixel ----
    # The index *is* the render: colouring it gives the image, and it is exactly
    # the pixel -> point map the bake needs, so there is only one rasterization.
    eyes, w2c = repdistill.cameras(args.nviews, args.viewtype, args.viewradius)
    fl, _, cx, cy = _focal(H, W)

    renders, indices = [], []
    for i in range(len(w2c)):
        idx = rasterize_index(points, w2c[i], fl, fl, cx, cy, H, W, args.radius)
        img = np.ones((H, W, 3), dtype=np.float64)          # white background
        hit = idx >= 0
        img[hit] = colors[idx[hit]]
        renders.append(img)
        indices.append(idx)
    renders = torch.from_numpy(np.stack(renders)).float()
    indices = np.stack(indices)
    print(f"rendered {len(renders)} views; mean coverage "
          f"{float((indices >= 0).mean()):.3f}")
    repdistill.save_renders(renders, args.savedir)

    # ---- extract features and bake each pixel onto the point that painted it ----
    view_features = repdistill.extract_features(
        renders, args.model, device, arch=args.arch, checkpoint=args.checkpoint,
        repodir=args.repodir, model_cfg=args.model_cfg, sam2_hr=args.sam2_hr,
        featurebatchsize=args.featurebatchsize, debug=args.debug)

    b, h, w = np.nonzero(indices >= 0)
    pt_idx = torch.from_numpy(indices[b, h, w])
    feats = repdistill.gather_pixel_features(view_features, b, h, w, H, W)   # (P, C)
    print(f"baking {len(pt_idx)} pixel features onto {len(points)} points")

    C = feats.shape[1]
    num = torch.zeros(len(points), C).index_add_(0, pt_idx, feats.float())
    cnt = torch.zeros(len(points)).index_add_(0, pt_idx, torch.ones(len(pt_idx)))

    seen = cnt > 0
    baked = torch.nn.functional.normalize(num[seen] / cnt[seen][:, None], dim=-1)
    xyz = torch.from_numpy(points).float()[seen]
    print(f"points visible in at least one view: {int(seen.sum())} / {len(points)}")

    repdistill.fit_direct(xyz, baked, args.savedir, args, weights=cnt[seen],
                          device=device, **repdistill.fit_kwargs(args))


def _focal(H, W, fov_y_deg=60.0):
    import math
    fl = 0.5 * H / math.tan(0.5 * math.radians(fov_y_deg))
    return fl, fl, W / 2.0, H / 2.0


if __name__ == "__main__":
    main()
