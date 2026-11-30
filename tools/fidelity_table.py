"""Numbers of the map-fidelity table from the outputs of tools/grad_relu_options.py.

For one variant (default: the design, head-row factors with p(0) removed) and each network:
  last layer     median correlation of the last-layer Layer-CAM map with the exact one
  block inputs   median / 5th percentile / minimum over all block-input maps of all pairs
  fused          median / 5th percentile / minimum of the fused map
and, for the ablation variants, the 5th percentile of the fused map and the pairs below 0.9.
The map-fidelity and gradient-overflow numbers of the uniform forward schemes are read the same way.

Usage (from the repository root):
    python tools/fidelity_table.py --dir xai_out/grad_relu
"""
import argparse
import os

import numpy as np

DESIGN = "head-row -p(0)"
ABLATION = [("no p(0)", "head-row"), ("no p(0), no lambda", "shared"), ("p(0), no lambda", "shared -p(0)"),
            ("per finding", "per-finding -p(0)")]


def stats(z, v):
    """Pairs whose image fails in the forward pass (non-finite maps) are excluded."""
    taps = [int(j) for j in z["taps"]]
    ok = np.isfinite(z[f"corr_{v}_fused"])
    blocks = np.concatenate([z[f"corr_{v}_in{j}"][ok] for j in taps])
    fused = z[f"corr_{v}_fused"][ok]
    return {
        "excluded": int((~ok).sum()),
        "last": np.median(z[f"corr_{v}_lcam3"][ok]),
        "block": (np.median(blocks), np.quantile(blocks, 0.05), blocks.min()),
        "fused": (np.median(fused), np.quantile(fused, 0.05), fused.min(), int((fused < 0.9).sum())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pattern", default="r{d}_m16.npz")
    ap.add_argument("--depths", type=int, nargs="+", default=[20, 32, 44, 56])
    args = ap.parse_args()
    for d in args.depths:
        p = os.path.join(args.dir, args.pattern.format(d=d))
        if not os.path.exists(p):
            print(f"ResNet-{d}: missing {p}")
            continue
        z = np.load(p, allow_pickle=True)
        s = stats(z, DESIGN)
        b, f = s["block"], s["fused"]
        print(f"ResNet-{d}: last {s['last']:.4f} | block {b[0]:.3f} / {b[1]:.3f} / {b[2]:.3f} | "
              f"fused {f[0]:.3f} / {f[1]:.3f} / {f[2]:.3f} ({f[3]} below 0.9)"
              + (f"; {s['excluded']} pairs excluded (forward failure)" if s["excluded"] else ""))
        print("    " + "  ".join(
            f"{name}: {stats(z, v)['fused'][1]:.3f} ({stats(z, v)['fused'][3]})" for name, v in ABLATION))


if __name__ == "__main__":
    main()
