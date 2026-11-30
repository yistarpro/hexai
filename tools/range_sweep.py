"""Range sweep: does every polynomial the server evaluates see inputs in [-1, 1] on unseen images?

The encrypted pipeline evaluates three polynomials, all on [-1, 1]:
  forward ReLU           p(S_k z)        S_k the exported per-channel scale of ReLU k
  ReLU-derivative mask   p'(S_k z)       same input as the forward ReLU
  gradient ReLU          p(sigma_j g)    g = HW dy_c / dA at the input of block j, any finding c
Outside [-1, 1] a degree-119 Chebyshev interpolant grows like T_119, so a single overflow corrupts the
result. The encrypted maps equal the plaintext simulation of the polynomial network to CKKS error, so
the ranges are measured in that simulation: activations p(S z) / S, the backward pass through the
exact derivative of the polynomial, and the gradient at every block input the backward pass crosses.

Per image it stores, unscaled and per channel,
  fwd[k]   max |z| at ReLU k (over positions)                     -> ratio S_k * fwd[k]
  grad[j]  max |g| at the input of block j, for each finding      -> ratio sigma_j * grad[j]
so any scale or margin can be evaluated afterwards without rerunning. The gradient scales are evaluated
two ways: as exported (scales.npz) and recalibrated the way the export calibrates the forward scales,
on its 1024-image training sample (export_s128_weights.gradient_maxima, margin 1.5), once in the exact
network and once in the polynomial network (the export default since --xai-calib-degree).

Usage (from the repository root):
    python tools/range_sweep.py --ckpt $HEXAI_CKPT/resnet32_cifar_stride2_s128_cxr14.pth \
        --weights $HEXAI_WEIGHTS/weights_r32 --out xai_out/range_sweep/r32
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet20_train import ResNet20, PATHOLOGIES
from export_s128_weights import load_image, gradient_maxima, xai_blocks, PolyReLU

from paths import CXR14 as DATA


def eval_paths(n_extra, seed):
    """The 880 annotated test images, then n_extra further test images drawn at random."""
    boxed = sorted({r[0] for r in csv.reader(open(f"{DATA}/BBox_List_2017.csv")) if r and r[0].endswith(".png")})
    rest = sorted({l.strip() for l in open(f"{DATA}/test_list.txt") if l.strip()} - set(boxed))
    rng = np.random.default_rng(seed)
    extra = [rest[i] for i in sorted(rng.choice(len(rest), size=n_extra, replace=False))]
    return [f"{DATA}/images/{p}" for p in boxed + extra], len(boxed)


def train_paths(n=1024, seed=0):
    """The export's default calibration sample (export_s128_weights.calibration_paths)."""
    names = [l.strip() for l in open(f"{DATA}/train_val_list.txt") if l.strip()]
    pick = np.random.default_rng(seed).choice(len(names), size=min(n, len(names)), replace=False)
    return [f"{DATA}/images/{names[i]}" for i in sorted(pick)]


def sweep_batch(m, x, S, taps):
    """Per-channel max |z| of every ReLU input and max |g| at every tap for all 14 findings."""
    fwd = []

    def act(k, z):
        fwd.append(z.detach().abs().amax((2, 3)))
        return PolyReLU.apply(S[k] * z) / S[k]

    k = 0
    h = act(k, m.bn1(m.conv1(x)))
    k += 1
    ins = {}
    j = 0
    for stage in (m.layer1, m.layer2, m.layer3):
        for blk in stage:
            j += 1
            if j in taps:
                if not h.requires_grad:
                    h.requires_grad_(True)
                ins[j] = h
            idn = h if blk.downsample is None else blk.downsample(h)
            a = act(k, blk.bn1(blk.conv1(h)))
            h = act(k + 1, blk.bn2(blk.conv2(a)) + idn)
            k += 2
    y = m.fc(h.mean((2, 3)))
    hw = h.shape[2] * h.shape[3]
    keys = sorted(ins)
    grad = {j: [] for j in keys}
    for c in range(y.shape[1]):
        gs = torch.autograd.grad(y[:, c].sum() * hw, [ins[j] for j in keys], retain_graph=c < y.shape[1] - 1)
        for j, g in zip(keys, gs):
            grad[j].append(g.abs().amax((2, 3)))
    return ([f.cpu().numpy() for f in fwd],
            {j: torch.stack(v, 1).cpu().numpy() for j, v in grad.items()})   # [B, 14, C]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", required=True, help="exported weight folder (scales.npz)")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--degree", type=int, default=119)
    ap.add_argument("--n-extra", type=int, default=1120, help="unannotated test images added to the 880")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, help="smoke test: only the first LIMIT images (and calibration images)")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    dev = torch.device(args.device)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    n = ck["config"]["stage_blocks"][0]
    m = ResNet20(14, "stride2", n)
    m.load_state_dict(ck["state_dict"])
    m = m.double().eval()
    for prm in m.parameters():
        prm.requires_grad_(False)
    sc = np.load(f"{args.weights}/scales.npz")
    stop = int(sc["stop"])
    taps = [j for j in range(1, 3 * n + 1) if (j - 1) // n >= stop]

    # recalibrated gradient scales, the export's method on its training sample: in the exact network
    # (gcal) and in the polynomial network the server evaluates (gcalp, the export default)
    t0 = time.time()
    cal = train_paths()[:args.limit or None]
    blocks = xai_blocks(m, n, stop)
    gcal = gradient_maxima(m.float(), blocks, cal, args.device)
    gcalp = gradient_maxima(m.float(), blocks, cal, args.device, [sc[f"S{k}"] for k in range(6 * n + 1)],
                            args.degree)
    PolyReLU.set_degree(args.degree)
    m = m.double().to(dev)
    for prm in m.parameters():
        prm.requires_grad_(False)
    print(f"ResNet-{6 * n + 2}: gradient calibration on 1024 training images took {time.time() - t0:.0f} s",
          flush=True)

    S = [torch.from_numpy(sc[f"S{k}"]).view(1, -1, 1, 1).to(dev) for k in range(6 * n + 1)]
    paths, n_boxed = eval_paths(args.n_extra, args.seed)
    paths = paths[:args.limit or None]
    fwd_all, grad_all = None, {j: [] for j in taps}
    t0 = time.time()
    for i in range(0, len(paths), args.batch):
        x = torch.stack([load_image(p) for p in paths[i:i + args.batch]]).double().to(dev)
        f, g = sweep_batch(m, x, S, taps)
        fwd_all = [[a] for a in f] if fwd_all is None else [l + [a] for l, a in zip(fwd_all, f)]
        for j in taps:
            grad_all[j].append(g[j].astype(np.float32))
        if i // args.batch % 10 == 0:
            print(f"  {i + len(x)}/{len(paths)} images, {time.time() - t0:.0f} s", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(
        f"{args.out}.npz", paths=np.array(paths), n_boxed=n_boxed, n=n, stop=stop, taps=np.array(taps),
        **{f"fwd{k}": np.concatenate(v) for k, v in enumerate(fwd_all)},
        **{f"S{k}": sc[f"S{k}"] for k in range(6 * n + 1)},
        **{f"grad{j}": np.concatenate(grad_all[j]) for j in taps},
        **{f"sigma_exp{j}": sc[f"sigma_in{j}"] for j in taps},
        **{f"gcal{j}": gcal[j] for j in taps},
        **{f"gcalp{j}": gcalp[j] for j in taps})
    print(f"wrote {args.out}.npz ({len(paths)} images, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
