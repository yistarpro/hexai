"""Scales-only folders for the uniform forward-scaling schemes, for the map sweeps.

Each folder holds a scales.npz whose forward scales S_k follow one scheme of tools/scaling_compare.py
(granularity and margin, from the export's 1024 calibration images); every other entry is copied from
the per-channel export at margin 1.6. The map sweeps (range_sweep.py, grad_relu_options.py) read only
S_k and the stop stage, and recalibrate the gradient scales in the polynomial network of that scheme,
the same procedure as for the per-channel design, so only the forward scales differ.

Usage (from the repository root):
    python tools/scheme_scales.py --depths 20 32 44 56
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet20_train import ResNet20
from poly_auc import CKPT
from scaling_compare import calibration_maxima, scales
from paths import SCHEMES as SCHEMES_DIR, WEIGHTS

SCHEMES = [("layer", 1.2), ("layer", 1.5), ("layer", 1.6), ("network", 1.0)]
BASE = WEIGHTS + "/scales.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", type=int, nargs="+", default=[20, 32, 44, 56])
    ap.add_argument("--out", default=SCHEMES_DIR)
    args = ap.parse_args()
    for d in args.depths:
        ck = torch.load(CKPT.format(d=d), map_location="cpu", weights_only=False)
        n = ck["config"]["stage_blocks"][0]
        m = ResNet20(14, "stride2", n)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        maxima = calibration_maxima(m)
        base = dict(np.load(BASE.format(d=d)))
        ref = scales(maxima, "channel", 1.6)
        dev = max(np.abs(base[f"S{k}"] / ref[k] - 1).max() for k in range(len(ref)))
        for kind, mu in SCHEMES:
            out = f"{args.out}/{kind}_{mu:.1f}_r{d}"
            os.makedirs(out, exist_ok=True)
            S = scales(maxima, kind, mu)
            np.savez(f"{out}/scales.npz", **{**base, **{f"S{k}": v for k, v in enumerate(S)}})
        print(f"ResNet-{d}: wrote {len(SCHEMES)} schemes (base vs recomputed channel 1.6: {dev:.1e})", flush=True)


if __name__ == "__main__":
    main()
