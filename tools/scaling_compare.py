"""Per-channel vs uniform ReLU scaling, on the official ChestX-ray14 test set.

Every scale is computed here from the same 1024 calibration images the export uses (train_val list,
seed 0), so no re-export is needed. A scheme is a granularity and a margin mu:
  channel   s_{k,c} = 1 / (mu max|z_{k,c}|)     one factor per channel of every ReLU (the paper)
  layer     s_k     = 1 / (mu max_c max|z_{k,c}|) one factor per ReLU
  network   s       = 1 / (mu max_k max|z_k|)     one factor for the whole network
For each network and scheme it reports, against the exact network,
  failure rate   test images with some ReLU input outside [-1, 1] (their logits are lost)
  accuracy       macro-AUC of the polynomial network on the other images, and its change
  noise          |y_poly - y_exact| mean / 99th percentile / max, and decision (sign) agreement

Usage (from the repository root; --mimic for the MIMIC-CXR test split):
    python tools/scaling_compare.py --depths 20 32 44 56 --device cuda:0 --out xai_out/scaling_compare
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet20_train import ResNet20
from export_s128_weights import PolyReLU, calibration_paths, load_image, relu_input_maxima
from poly_auc import CKPT, forward, load_all, test_set
from paths import CXR14, WEIGHTS

SCHEMES = [
    ("channel", 1.5),
    ("channel", 1.6),
    ("channel", 1.7),
    ("layer", 1.0),
    ("layer", 1.2),
    ("layer", 1.5),
    ("layer", 1.6),
    ("network", 1.0),
    ("network", 1.5),
]


def calibration_maxima(m):
    """Per-channel max |z| of every ReLU input over the export's calibration images."""
    paths = calibration_paths(SimpleNamespace(
        calib_images=None,
        calib_list=f"{CXR14}/train_val_list.txt",
        calib_dir=f"{CXR14}/images",
        calib_n=1024,
        calib_seed=0,
    ))
    maxima = None
    for i in range(0, len(paths), 64):
        x = torch.stack([load_image(p) for p in paths[i:i + 64]])
        mx = relu_input_maxima(m, x)
        maxima = mx if maxima is None else [np.maximum(a, b) for a, b in zip(maxima, mx)]
    return maxima


def mimic_set():
    """MIMIC-CXR frontal test images (tools/mimic_convert.py) as uint8 [n, 3, 128, 128] and [n, 14] labels,
    nan where a finding is not shared with ChestX-ray14 or its label is uncertain."""
    from mimic_eval import PNG, SHARED, labels
    from resnet20_train import PATHOLOGIES
    t = pd.read_csv(f"{PNG}/test_frontal.csv")
    y = np.full((len(t), 14), np.nan)
    y[:, [PATHOLOGIES.index(k) for k in SHARED]] = labels(t)
    X = torch.stack([(load_image(f"{PNG}/test/{d}.png") * 255).round().to(torch.uint8) for d in t.dicom_id])
    return list(t.dicom_id), y, X


def val_set():
    """The trainer's validation split (train_resnet.official_split: 10% of the train_val patients,
    seed 0), without the calibration images that fall in it, as uint8 images and 14 labels."""
    from train_resnet import official_split
    from resnet20_train import PATHOLOGIES
    data = CXR14
    df = pd.read_csv(f"{data}/Data_Entry_2017_v2020.csv")
    _, va, _ = official_split(df, data, val_frac=0.10, seed=0)
    cal = {os.path.basename(p) for p in calibration_paths(SimpleNamespace(
        calib_images=None, calib_list=f"{data}/train_val_list.txt", calib_dir=f"{data}/images",
        calib_n=1024, calib_seed=0))}
    va = va[~va["Image Index"].isin(cal)].sort_values("Image Index")
    names = list(va["Image Index"])
    y = np.zeros((len(va), 14))
    for i, labs in enumerate(va["Finding Labels"]):
        for lab in labs.split("|"):
            lab = lab.strip().replace(" ", "_")
            if lab in PATHOLOGIES:
                y[i, PATHOLOGIES.index(lab)] = 1
    return names, y, load_all(names)


def macro_auc(y, s):
    """Macro-AUC over the findings with labels (nan entries excluded per finding)."""
    per = []
    for c in range(y.shape[1]):
        ok = ~np.isnan(y[:, c])
        if 0 < y[ok, c].sum() < ok.sum():
            per.append(roc_auc_score(y[ok, c], s[ok, c]))
    return np.mean(per), np.array(per)


def scales(maxima, kind, mu):
    if kind == "channel":
        v = maxima
    elif kind == "layer":
        v = [np.full_like(a, a.max()) for a in maxima]
    else:
        top = max(a.max() for a in maxima)
        v = [np.full_like(a, top) for a in maxima]
    return [1.0 / (mu * np.maximum(a, 1e-6)) for a in v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", type=int, nargs="+", default=[20, 32, 44, 56])
    ap.add_argument("--degree", type=int, default=119)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, help="smoke test: only the first LIMIT test images")
    ap.add_argument("--mimic", action="store_true",
                    help="the MIMIC-CXR frontal test split instead (7 shared findings; scales still from ChestX-ray14)")
    ap.add_argument("--val", action="store_true",
                    help="the ChestX-ray14 validation split instead (without the calibration images)")
    ap.add_argument("--out", required=True, help="output prefix")
    args = ap.parse_args()
    dev = torch.device(args.device)
    PolyReLU.set_degree(args.degree)

    t0 = time.time()
    if args.mimic:
        names, y, X = mimic_set()
    elif args.val:
        names, y, X = val_set()
    else:
        names, y = test_set()
        names, y = names[:args.limit or None], y[:args.limit or None]
        X = load_all(names)
    names, y, X = names[:args.limit or None], y[:args.limit or None], X[:args.limit or None]
    print(f"{len(names)} test images loaded in {time.time() - t0:.0f} s", flush=True)

    res = {}
    for d in args.depths:
        ck = torch.load(CKPT.format(d=d), map_location="cpu", weights_only=False)
        n = ck["config"]["stage_blocks"][0]
        m = ResNet20(14, "stride2", n)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        maxima = calibration_maxima(m)   # float32 on the CPU, as in the export
        m = m.double()
        # the stored export must match the channel / 1.6 scales computed here
        sc = np.load(WEIGHTS.format(d=d) + "/scales.npz")
        ref = scales(maxima, "channel", 1.6)
        dev_rel = max(np.abs(sc[f"S{k}"] / ref[k] - 1).max() for k in range(len(ref)))
        m = m.to(dev)

        with torch.no_grad():
            ye = torch.cat([
                forward(m, (X[i:i + args.batch].double() / 255.).to(dev))[0].cpu()
                for i in range(0, len(names), args.batch)
            ]).numpy()
        ae, _ = macro_auc(y, ye)
        print(f"ResNet-{d}: exact macro-AUC {ae:.4f}; exported scales vs recomputed: "
              f"max rel. diff {dev_rel:.1e}", flush=True)

        for kind, mu in SCHEMES:
            t1 = time.time()
            S = [torch.from_numpy(s).view(1, -1, 1, 1).double().to(dev) for s in scales(maxima, kind, mu)]
            yp, rm = [], []
            with torch.no_grad():
                for i in range(0, len(names), args.batch):
                    lp, r = forward(m, (X[i:i + args.batch].double() / 255.).to(dev), S)
                    yp.append(lp.cpu())
                    rm.append(r.cpu())
            yp, rm = torch.cat(yp).numpy(), torch.cat(rm).numpy()
            over = (rm > 1) | ~np.isfinite(yp).all(1)
            ok = ~over
            a_ok, _ = macro_auc(y[ok], ye[ok])
            ap_, _ = macro_auc(y[ok], yp[ok])
            diff = np.abs(yp[ok] - ye[ok])
            agree = ((yp[ok] > 0) == (ye[ok] > 0)).mean()
            fin = rm[np.isfinite(rm)]
            print(f"  {kind:<7} mu {mu:.1f}: failures {int(over.sum()):5d} / {len(rm)}  "
                  f"range max {fin.max():.3f} (99.9% {np.quantile(fin, 0.999):.3f})  "
                  f"AUC {ap_:.4f} ({ap_ - a_ok:+.4f})  "
                  f"|dy| mean {diff.mean():.4f} p99 {np.quantile(diff, 0.99):.4f} max {diff.max():.3f}  "
                  f"agree {agree:.4%}  [{time.time() - t1:.0f} s]", flush=True)
            key = f"r{d}_{kind}_{mu:.1f}"
            res.update({f"{key}_poly": yp, f"{key}_range": rm})
        res[f"r{d}_exact"] = ye

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out + ".npz", names=np.array(names), y=y, **res)
    print(f"wrote {args.out}.npz")


if __name__ == "__main__":
    main()
