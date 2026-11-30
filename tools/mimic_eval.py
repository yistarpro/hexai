"""Distribution shift: the ChestX-ray14 networks and their exported scales on the MIMIC-CXR test split.

The scales stay those calibrated on ChestX-ray14 training images; MIMIC-CXR (another hospital,
mostly portable AP films) tests whether every polynomial input stays in [-1, 1] on images the
calibration never saw the like of. Inputs are the 3403 frontal test images converted by
tools/mimic_convert.py. Per network it reports
  forward range     images with some ReLU input S_k |z| > 1 (their logits are lost); quantiles
  gradient range    (image, finding) pairs with some gradient-ReLU input lambda_c sigma_j |g| / K > 1,
                    all 14 findings, every block input the backward pass crosses
  classification    on the 7 findings both label sets share, exact vs polynomial network:
                    macro-AUC with the CheXpert labels (uncertain -1 excluded per finding) and with
                    the radiologist labels of the 687-study test subset; |logit diff|; sign agreement

Usage (from the repository root):
    python tools/mimic_eval.py --depths 20 32 44 56 --device cuda:0 --out xai_out/mimic/eval
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet20_train import ResNet20, PATHOLOGIES
from export_s128_weights import load_image, PolyReLU
from poly_auc import CKPT, forward
from range_sweep import sweep_batch
from paths import MIMIC_PNG as PNG, MIMIC_JPG, WEIGHTS
RAD = f"{MIMIC_JPG}/mimic-cxr-2.1.0-test-set-labeled.csv"
SHARED = {   # ChestX-ray14 name -> MIMIC-CXR (CheXpert) name
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Effusion": "Pleural Effusion",
    "Pneumonia": "Pneumonia",
    "Pneumothorax": "Pneumothorax",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
}


def labels(t):
    """[n, 7] labels: 1 positive, 0 negative or not mentioned, nan uncertain (-1, excluded)."""
    y = np.zeros((len(t), len(SHARED)))
    for i, name in enumerate(SHARED.values()):
        v = t[name].to_numpy(dtype=float)
        y[:, i] = np.where(v == 1, 1.0, np.where(v == -1, np.nan, 0.0))
    return y


def auc(y, s):
    per = []
    for c in range(y.shape[1]):
        ok = ~np.isnan(y[:, c])
        per.append(roc_auc_score(y[ok, c], s[ok, c]) if 0 < y[ok, c].sum() < ok.sum() else np.nan)
    per = np.array(per)
    return np.nanmean(per), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", type=int, nargs="+", default=[20, 32, 44, 56])
    ap.add_argument("--weights", default=WEIGHTS, help="exported weight folder, {d} = depth")
    ap.add_argument("--degree", type=int, default=119)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, help="smoke test: only the first LIMIT images")
    ap.add_argument("--out", required=True, help="output prefix")
    args = ap.parse_args()
    dev = torch.device(args.device)
    PolyReLU.set_degree(args.degree)

    t = pd.read_csv(f"{PNG}/test_frontal.csv")[:args.limit or None]
    rad = pd.read_csv(RAD)
    rad_t = t[["study_id"]].merge(rad, on="study_id", how="left")
    in_rad = t.study_id.isin(rad.study_id).to_numpy()
    y_cx = labels(t)
    y_rad = labels(rad_t)[in_rad]
    cols = [PATHOLOGIES.index(k) for k in SHARED]
    X = torch.stack([load_image(f"{PNG}/test/{d}.png") for d in t.dicom_id])
    print(f"{len(t)} MIMIC-CXR frontal test images ({in_rad.sum()} in the radiologist-labelled studies)",
          flush=True)

    res = {"dicom_id": t.dicom_id.to_numpy()}
    for d in args.depths:
        t0 = time.time()
        ck = torch.load(CKPT.format(d=d), map_location="cpu", weights_only=False)
        n = ck["config"]["stage_blocks"][0]
        m = ResNet20(14, "stride2", n)
        m.load_state_dict(ck["state_dict"])
        m = m.double().eval().to(dev)
        for prm in m.parameters():
            prm.requires_grad_(False)
        sc = np.load(f"{args.weights.format(d=d)}/scales.npz")
        stop = int(sc["stop"])
        taps = [j for j in range(1, 3 * n + 1) if (j - 1) // n >= stop]
        S = [torch.from_numpy(sc[f"S{k}"]).view(1, -1, 1, 1).double().to(dev) for k in range(6 * n + 1)]
        lam, K = sc["head_lambda"], float(sc["seed_div"])

        ye, yp, rf, rg = [], [], [], []
        for i in range(0, len(t), args.batch):
            x = X[i:i + args.batch].double().to(dev)
            with torch.no_grad():
                ye.append(forward(m, x)[0].cpu().numpy())
                lp, r = forward(m, x, S)
                yp.append(lp.cpu().numpy())
                rf.append(r.cpu().numpy())
            _, g = sweep_batch(m, x, S, taps)
            # gradient-ReLU input of finding c at block j: lambda_c sigma_j g / K, max over channels
            rg.append(np.stack([
                (lam[None, :, None] * sc[f"sigma_in{j}"][None, None] * g[j] / K).max(2) for j in taps
            ], 2).max(2))
        ye, yp, rf, rg = map(np.concatenate, (ye, yp, rf, rg))

        over = (rf > 1) | ~np.isfinite(yp).all(1)
        ok = ~over
        fin = rf[np.isfinite(rf)]
        ae, pe = auc(y_cx[ok], ye[ok][:, cols])
        ap_, pp = auc(y_cx[ok], yp[ok][:, cols])
        okr = ok[in_rad]
        are, _ = auc(y_rad[okr], ye[in_rad][okr][:, cols])
        arp, _ = auc(y_rad[okr], yp[in_rad][okr][:, cols])
        diff = np.abs(yp[ok] - ye[ok])
        agree = ((yp[ok] > 0) == (ye[ok] > 0)).mean()
        gfin = rg[ok]
        print(f"ResNet-{d}: forward failures {int(over.sum())} / {len(t)}  range max {fin.max():.3f} "
              f"(99.9% {np.quantile(fin, 0.999):.3f}, 99% {np.quantile(fin, 0.99):.3f})", flush=True)
        print(f"  gradient: worst {gfin.max():.3f}  pairs over 1: {int((gfin > 1).sum())} / {gfin.size}  "
              f"(99.9% {np.quantile(gfin, 0.999):.3f})", flush=True)
        print(f"  7-finding macro-AUC CheXpert labels: exact {ae:.4f}  polynomial {ap_:.4f} ({ap_ - ae:+.4f}); "
              f"radiologist labels: exact {are:.4f}  polynomial {arp:.4f} ({arp - are:+.4f})", flush=True)
        print(f"  |logit diff| mean {diff.mean():.4f} p99 {np.quantile(diff, 0.99):.4f} max {diff.max():.3f}; "
              f"decision agreement {agree:.4%}  [{time.time() - t0:.0f} s]", flush=True)
        print("  per finding (exact / polynomial): " + "  ".join(
            f"{k[:7]} {a:.3f}/{b:.3f}" for k, a, b in zip(SHARED, pe, pp)), flush=True)
        if over.any():
            print("  failing images: " + " ".join(t.dicom_id[over][:20]), flush=True)
        res.update({f"r{d}_exact": ye, f"r{d}_poly": yp, f"r{d}_fwd": rf, f"r{d}_grad": rg})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out + ".npz", **res)
    print(f"wrote {args.out}.npz")


if __name__ == "__main__":
    main()
