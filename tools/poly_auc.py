"""Classification under the polynomial network the server evaluates, on the official ChestX-ray14 test set.

The encrypted logits equal the plaintext simulation of the polynomial network to CKKS error (verified on
the encrypted runs), so the classification cost of the encryption is measured in that simulation: every
ReLU k is replaced by p(S_k z) / S_k with the exported per-channel scales S_k and the degree-119
interpolant. For each network it reports, against the exact network with the same preprocessing,
  macro-AUC (and per finding)          exact vs polynomial
  logit difference                     mean / max |y_poly - y_exact|
  decision agreement                   sign of the logit, per (image, finding)
  forward range                        max over images and channels of S_k |z| (polynomial valid <= 1)

Usage (from the repository root):
    python tools/poly_auc.py --depths 20 32 44 56 --device cuda:0 --out xai_out/poly_auc
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet20_train import ResNet20, PATHOLOGIES
from export_s128_weights import load_image, PolyReLU
from paths import CXR14 as DATA, CKPT, WEIGHTS


def test_set():
    """Official test images and their 14-finding label vectors."""
    names = sorted(l.strip() for l in open(f"{DATA}/test_list.txt") if l.strip())
    df = pd.read_csv(f"{DATA}/Data_Entry_2017_v2020.csv").set_index("Image Index")
    y = np.zeros((len(names), len(PATHOLOGIES)), dtype=np.int8)
    for i, n in enumerate(names):
        labs = df.loc[n, "Finding Labels"]
        for lab in labs.split("|"):
            lab = lab.strip().replace(" ", "_")
            if lab in PATHOLOGIES:
                y[i, PATHOLOGIES.index(lab)] = 1
    return names, y


def load_all(names, workers=32):
    """All test images as uint8 [n, 3, 128, 128], with the preprocessing of the FHE input."""
    def one(n):
        return (load_image(f"{DATA}/images/{n}") * 255).round().to(torch.uint8)
    with ThreadPoolExecutor(workers) as ex:
        return torch.stack(list(ex.map(one, names)))


def forward(m, x, S=None):
    """Logits of the exact network (S None) or of the polynomial network; max S_k|z| per image."""
    rmax = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)

    def act(k, z):
        nonlocal rmax
        if S is None:
            return torch.relu(z)
        u = S[k] * z
        rmax = torch.maximum(rmax, u.abs().amax((1, 2, 3)))
        return PolyReLU.apply(u) / S[k]

    k = 0
    h = act(k, m.bn1(m.conv1(x)))
    k += 1
    for stage in (m.layer1, m.layer2, m.layer3):
        for blk in stage:
            idn = h if blk.downsample is None else blk.downsample(h)
            a = act(k, blk.bn1(blk.conv1(h)))
            h = act(k + 1, blk.bn2(blk.conv2(a)) + idn)
            k += 2
    return m.fc(h.mean((2, 3))), rmax


def macro_auc(y, s):
    per = np.array([roc_auc_score(y[:, c], s[:, c]) for c in range(y.shape[1])])
    return per.mean(), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", type=int, nargs="+", default=[20, 32, 44, 56])
    ap.add_argument("--degree", type=int, default=119)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, help="smoke test: only the first LIMIT test images")
    ap.add_argument("--out", required=True, help="output prefix")
    args = ap.parse_args()
    dev = torch.device(args.device)
    PolyReLU.set_degree(args.degree)

    t0 = time.time()
    names, y = test_set()
    names, y = names[:args.limit or None], y[:args.limit or None]
    X = load_all(names)
    print(f"{len(names)} test images loaded in {time.time() - t0:.0f} s", flush=True)

    res = {"names": np.array(names), "y": y}
    for d in args.depths:
        t0 = time.time()
        ck = torch.load(CKPT.format(d=d), map_location="cpu", weights_only=False)
        n = ck["config"]["stage_blocks"][0]
        m = ResNet20(14, "stride2", n)
        m.load_state_dict(ck["state_dict"])
        m = m.double().eval().to(dev)
        sc = np.load(WEIGHTS.format(d=d) + "/scales.npz")
        S = [torch.from_numpy(sc[f"S{k}"]).view(1, -1, 1, 1).double().to(dev) for k in range(6 * n + 1)]

        ye, yp, rm = [], [], []
        with torch.no_grad():
            for i in range(0, len(names), args.batch):
                x = (X[i:i + args.batch].double() / 255.).to(dev)
                ye.append(forward(m, x)[0].cpu())
                lp, r = forward(m, x, S)
                yp.append(lp.cpu())
                rm.append(r.cpu())
        ye, yp, rm = torch.cat(ye).numpy(), torch.cat(yp).numpy(), torch.cat(rm).numpy()

        # an input outside [-1, 1] makes the interpolant diverge; such images are counted and excluded
        over = (rm > 1) | ~np.isfinite(yp).all(1)
        ok = ~over
        ae, pe = macro_auc(y[ok], ye[ok])
        ap_, pp = macro_auc(y[ok], yp[ok])
        ae_all, _ = macro_auc(y, ye)
        diff = np.abs(yp[ok] - ye[ok])
        agree = ((yp[ok] > 0) == (ye[ok] > 0)).mean()
        fin = rm[np.isfinite(rm)]
        print(f"ResNet-{d}: images with a forward input outside [-1, 1]: {over.sum()} of {len(rm)} "
              f"(range quantiles 99.9% {np.quantile(fin, 0.999):.3f}, max {fin.max():.3g}); "
              f"exact macro-AUC on all images {ae_all:.4f}", flush=True)
        print(f"  on the other images: macro-AUC exact {ae:.4f}  polynomial {ap_:.4f}  (diff {ap_ - ae:+.4f}); "
              f"|logit diff| mean {diff.mean():.4f} max {diff.max():.3f}; decision agreement {agree:.4%}  "
              f"[{time.time() - t0:.0f} s]", flush=True)
        print("  overflowing images: " + " ".join(np.array(names)[over][:20]), flush=True)
        print("  per finding (exact / polynomial): " + "  ".join(
            f"{PATHOLOGIES[c][:6]} {pe[c]:.3f}/{pp[c]:.3f}" for c in range(len(PATHOLOGIES))), flush=True)
        res.update({f"r{d}_exact": ye, f"r{d}_poly": yp, f"r{d}_range": rm})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out + ".npz", **res)
    print(f"wrote {args.out}.npz")


if __name__ == "__main__":
    main()
