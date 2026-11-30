"""Summarize range sweeps (tools/range_sweep.py): how often each polynomial input leaves [-1, 1].

Ratio = scale * max |input| over the positions of a channel; a ratio above 1 is an overflow. For each
depth it reports the forward ReLUs (exported scales) and the gradient ReLU under three gradient scales:
as exported and recalibrated on the 1024-image training sample in the exact and in the polynomial
network, all at margin 1.5. "Margin needed" is
the margin that would have kept the worst case at ratio 1 (the ratio scales as 1.5 / margin).

Usage (from the repository root):
    python tools/range_report.py xai_out/range_sweep/r20.npz xai_out/range_sweep/r32.npz ...
"""
import sys

import numpy as np

MARGIN = 1.5


def summarize(name, r, unit):
    """r: worst ratio per unit (image or image-finding pair)."""
    r = np.nan_to_num(r, nan=np.inf)
    over = int((r > 1).sum())
    return (f"  {name:28s} max {r.max():8.3f}  99.9% {np.percentile(r, 99.9):6.3f}  median {np.median(r):.3f}  "
            f"over 1: {over:4d}/{r.size} {unit}  margin needed {MARGIN * r.max():.2f}")


def main():
    for path in sys.argv[1:]:
        z = np.load(path)
        n, taps = int(z["n"]), [int(t) for t in z["taps"]]
        nimg = len(z["paths"])
        # forward: worst ratio per image, and the layer it occurs at
        fr = np.stack([(z[f"S{k}"][None] * z[f"fwd{k}"]).max(1) for k in range(6 * n + 1)], 1)   # [I, K]
        fwd = fr.max(1)
        print(f"ResNet-{6 * n + 2}: {nimg} test images ({int(z['n_boxed'])} with boxes), "
              f"{6 * n + 1} ReLUs, gradient ReLUs at {len(taps)} block inputs x 14 findings")
        print(summarize("forward ReLU (exported)", fwd, "images"))
        bad = fwd > 1
        if bad.any():
            ks = np.bincount(fr[bad].argmax(1), minlength=6 * n + 1)
            print(f"    worst layer of the overflowing images: "
                  + ", ".join(f"ReLU {k}: {c}" for k, c in enumerate(ks) if c))
        rows = [("exported", {j: z[f"sigma_exp{j}"] for j in taps}),
                ("1024 train, exact net", {j: 1.0 / (MARGIN * np.maximum(z[f"gcal{j}"], 1e-12)) for j in taps})]
        if f"gcalp{taps[0]}" in z:
            rows.append(("1024 train, poly net", {j: 1.0 / (MARGIN * np.maximum(z[f"gcalp{j}"], 1e-12))
                                                  for j in taps}))
        for label, sig in rows:
            gr = np.stack([(sig[j][None, None] * z[f"grad{j}"]).max(2) for j in taps], 2)        # [I, 14, T]
            pair = gr.max(2)
            print(summarize(f"gradient ReLU ({label})", pair.ravel(), "pairs"))
            ok = ~bad
            print(f"    images with any finding over 1: {int((pair.max(1) > 1).sum())}/{nimg}; "
                  f"among images with no forward overflow: {int((pair[ok].max(1) > 1).sum())}/{int(ok.sum())}; "
                  f"worst block input: in{taps[int(np.unravel_index(np.nanargmax(gr), gr.shape)[2])]}")
        print()


if __name__ == "__main__":
    main()
