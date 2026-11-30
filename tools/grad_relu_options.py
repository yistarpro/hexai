"""Gradient-ReLU options: overflow and map fidelity of p(sigma g) under different gradient scales.

The stage-2 Layer-CAM maps lose fidelity because one per-channel scale sigma_k, set by the largest
gradient over all images and findings, leaves a typical request's gradients near 0, where the
polynomial ReLU is least accurate. Options, all calibrated in the polynomial network on the export's
1024 training images at margin 1.5:
  shared      sigma_jk = 1 / (1.5 max_c G_cjk)                the export (option 1)
  head-row    sigma_cjk = lambda_c sigma_jk, lambda_c = min_jk max_c' G_c'jk / G_cjk: row c of the
              classification head scaled by lambda_c, so the server's mask product selects it without
              learning c (free: no level, no extra operation)
  per-finding sigma_cjk = 1 / (1.5 G_cjk): a separate scale per finding and channel (upper bound;
              the server would have to select a hidden table, which costs a level per block input)
with G_cjk the max |g| of finding c at channel k of block input j. Each is evaluated with the plain
interpolant p and with p - p(0), which removes its constant offset at 0 (a plaintext constant, free).

Overflow is scored on the stored range sweep (2000 test images x 14 findings, polynomial-network
gradients); fidelity on the 984 (box image, box finding) pairs as in tools/fidelity_sweep.py.

Usage (from the repository root):
    python tools/grad_relu_options.py --ckpt $HEXAI_CKPT/resnet32_cifar_stride2_s128_cxr14.pth \
        --weights $HEXAI_WEIGHTS/weights_r32 --margin 1.6 \
        --sweep xai_out/range_sweep/r32.npz --out xai_out/grad_relu/r32_m16
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet20_train import ResNet20
from export_s128_weights import load_image, xai_blocks, PolyReLU, clenshaw
from range_sweep import train_paths, DATA
from fidelity_sweep import box_pairs, grads, fuse, corr

MARGIN = 1.5    # set by --margin


def per_finding_maxima(m, taps, paths, act, dev):
    """G[j]: [14, C] max |g| per finding and channel at block input j, over the images."""
    G = {}
    for i in range(0, len(paths), 16):
        x = torch.stack([load_image(p) for p in paths[i:i + 16]]).double().to(dev)
        for c in range(14):
            cls = torch.full((len(x),), c, device=dev)
            _, g = grads(m, x, cls, act, taps)
            for j, (_, gj) in g.items():
                v = gj.abs().amax((0, 2, 3)).cpu().numpy()
                if j not in G:
                    G[j] = np.zeros((14, len(v)))
                G[j][c] = np.maximum(G[j][c], v)
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", required=True, help="exported weight folder (scales.npz: forward scales)")
    ap.add_argument("--sweep", required=True, help="range sweep of the same network (range_sweep.py)")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--degree", type=int, default=119)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, help="smoke test: only the first LIMIT pairs (and calibration images)")
    ap.add_argument("--margin", type=float, default=1.5, help="margin of the gradient scales")
    args = ap.parse_args()
    global MARGIN
    MARGIN = args.margin
    torch.set_default_dtype(torch.float64)
    dev = torch.device(args.device)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    n = ck["config"]["stage_blocks"][0]
    m = ResNet20(14, "stride2", n)
    m.load_state_dict(ck["state_dict"])
    m = m.double().eval().to(dev)
    for prm in m.parameters():
        prm.requires_grad_(False)
    sc = np.load(f"{args.weights}/scales.npz")
    stop = int(sc["stop"])
    taps = [j for j, _, _ in xai_blocks(m, n, stop)]
    PolyReLU.set_degree(args.degree)
    p0 = clenshaw(PolyReLU.coef, torch.zeros(1)).item()
    S = [torch.from_numpy(sc[f"S{k}"]).view(1, -1, 1, 1).to(dev) for k in range(6 * n + 1)]
    poly = lambda k, z: PolyReLU.apply(S[k] * z) / S[k]
    exact = lambda k, z: torch.relu(z)

    t0 = time.time()
    G = per_finding_maxima(m, taps, train_paths()[:args.limit or None], poly, dev)
    shared = {j: 1.0 / (MARGIN * G[j].max(0)) for j in taps}                          # [C]
    lam = np.min(np.stack([(G[j].max(0)[None] / np.maximum(G[j], 1e-30)).min(1) for j in taps]), 0)   # [14]
    scales = {
        "shared": {j: np.tile(shared[j], (14, 1)) for j in taps},
        "head-row": {j: lam[:, None] * shared[j][None] for j in taps},
        "per-finding": {j: 1.0 / (MARGIN * np.maximum(G[j], 1e-30)) for j in taps},
    }
    print(f"ResNet-{6 * n + 2}: per-finding calibration took {time.time() - t0:.0f} s; p(0) = {p0:.2e}; "
          f"head-row factors lambda_c " + " ".join(f"{v:.2f}" for v in lam), flush=True)

    # overflow on the range sweep: ratio = sigma_cjk * max |g| per (image, finding)
    sw = np.load(args.sweep)
    print("  overflow on the range sweep (2000 test images x 14 findings): worst ratio, pairs over 1")
    for o, sg in scales.items():
        r = np.stack([(sg[j][None] * sw[f"grad{j}"]).max(2) for j in taps], 2).max(2)          # [I, 14]
        print(f"    {o:12s} {r.max():.3f}  {int((r > 1).sum())}/{r.size}")

    # fidelity on the box pairs
    pairs = box_pairs()[:args.limit or None]
    keys = ["lcam3"] + [f"in{j}" for j in taps]
    variants = [(o, z) for o in scales for z in (False, True)]
    name = lambda o, z: f"{o}{' -p(0)' if z else ''}"
    cor = {name(o, z): {k: [] for k in keys + ["fused"]} for o, z in variants}
    fused = {name(o, z): [] for o, z in variants}
    w = m.fc.weight
    t0 = time.time()
    for i in range(0, len(pairs), args.batch):
        chunk = pairs[i:i + args.batch]
        x = torch.stack([load_image(f"{DATA}/images/{p[0]}") for p in chunk]).double().to(dev)
        cls = torch.tensor([p[1] for p in chunk], device=dev)
        A3e, ge = grads(m, x, cls, exact, taps)
        A3p, gp = grads(m, x, cls, poly, taps)
        wr = torch.relu(w[cls])[:, :, None, None]
        me = {"lcam3": (wr * A3e).sum(1)}
        me.update({f"in{j}": (torch.relu(g) * A).sum(1) for j, (A, g) in ge.items()})
        fe = fuse([me[k] for k in keys])
        for o, z in variants:
            nm = name(o, z)
            ms = {"lcam3": (wr * A3p).sum(1)}
            for j, (A, g) in gp.items():
                s = torch.from_numpy(scales[o][j]).to(dev)[cls][:, :, None, None]
                ms[f"in{j}"] = ((clenshaw(PolyReLU.coef, s * g) - (p0 if z else 0.0)) / s * A).sum(1)
            for k in keys:
                cor[nm][k].append(corr(torch.relu(ms[k]).flatten(1), torch.relu(me[k]).flatten(1)).cpu())
            fs = fuse([ms[k] for k in keys])
            cor[nm]["fused"].append(corr(fs.flatten(1), fe.flatten(1)).cpu())
            fused[nm].append(fs.flatten(1).float().cpu())

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out = {"lambda": lam, "p0": p0, "taps": np.array(taps), "n": n}
    for nm in cor:
        out[f"fused_{nm}"] = torch.cat(fused[nm]).numpy()
        for k in keys + ["fused"]:
            out[f"corr_{nm}_{k}"] = torch.cat(cor[nm][k]).numpy()
    np.savez_compressed(f"{args.out}.npz", **out)

    s2 = [f"in{j}" for j in taps if (j - 1) // n < 2]                                      # stage-2 taps
    print(f"  fidelity on {len(pairs)} box pairs, corr(sim, exact): median / 5th percentile (pairs below 0.9)")
    for nm in cor:
        c = {k: np.nan_to_num(torch.cat(cor[nm][k]).numpy(), nan=-1.0) for k in keys + ["fused"]}
        worst = min(s2, key=lambda k: np.percentile(c[k], 5))
        print(f"    {nm:20s} fused {np.median(c['fused']):.4f} / {np.percentile(c['fused'], 5):.4f} "
              f"({int((c['fused'] < 0.9).sum())})   worst stage-2 map {worst} "
              f"{np.median(c[worst]):.4f} / {np.percentile(c[worst], 5):.4f}")
    print(f"wrote {args.out}.npz ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
