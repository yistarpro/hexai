"""Localization of the fused Layer-CAM maps against the ChestX-ray14 boxes, exact network vs server.

Inputs are the fused 64x64 maps already computed for the 984 (image, finding) box pairs:
  exact   xai_out/fidelity/r{d}.npz        fused_exact (the trained network with exact ReLU)
  server  xai_out/grad_relu/r{d}_m16.npz   fused_head-row -p(0) (the final design: polynomial-network
                                           calibration, margin 1.6, head-row factors, p(0) removed),
                                           whose encrypted evaluation matches it to CKKS error
A map pixel covers 16x16 pixels of the 1024x1024 original, and the boxes are given in those pixels.
Per network and map it reports
  pointing game     the map's maximum lies inside a box of the finding
  energy in box     share of the (nonnegative) map inside the boxes
  chance            the box-area share, the expectation of both for a uniformly random map
and for the pair of maps, the pairs whose pointing outcome differs (with the exact McNemar test of
whether either map wins more of them) and whose maxima coincide.

Usage (from the repository root):
    python tools/localization.py --depths 20 32 44 56
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet20_train import PATHOLOGIES

SIDE, SCALE = 64, 1024 // 64


def box_mask(boxes):
    """Map pixels whose centre lies in any of the boxes (x, y, w, h in original pixels)."""
    c = (np.arange(SIDE) + 0.5) * SCALE
    m = np.zeros((SIDE, SIDE), bool)
    for x, y, w, h in boxes:
        m |= ((c[:, None] >= y) & (c[:, None] < y + h)) & ((c[None, :] >= x) & (c[None, :] < x + w))
    return m


def scores(maps, masks):
    maps = np.maximum(maps.reshape(-1, SIDE, SIDE), 0)
    flat = maps.reshape(len(maps), -1)
    arg = flat.argmax(1)
    hit = masks.reshape(len(masks), -1)[np.arange(len(arg)), arg]
    energy = (maps * masks).sum((1, 2)) / np.maximum(maps.sum((1, 2)), 1e-30)
    return hit, energy, arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", type=int, nargs="+", default=[20, 32, 44, 56])
    ap.add_argument("--server-key", default="fused_head-row -p(0)")
    ap.add_argument("--server", default="xai_out/grad_relu/r{d}_m16.npz",
                    help="server maps (grad_relu_options.py output), {d} = depth")
    ap.add_argument("--exact", default="xai_out/fidelity/r{d}.npz",
                    help="exact maps and boxes (fidelity_sweep.py output), {d} = depth")
    args = ap.parse_args()

    for d in args.depths:
        f = np.load(args.exact.format(d=d), allow_pickle=True)
        g = np.load(args.server.format(d=d), allow_pickle=True)
        masks = np.stack([box_mask(json.loads(str(b))) for b in f["boxes"]])   # stored as JSON text
        cls = f["cls"].astype(int)
        he, ee, ae = scores(f["fused_exact"], masks)
        hs, es, as_ = scores(g[args.server_key], masks)
        chance = masks.reshape(len(masks), -1).mean(1)
        print(f"ResNet-{d} ({len(cls)} pairs): pointing exact {he.mean():.3f}  server {hs.mean():.3f}  "
              f"(differ {int((he != hs).sum())}, same maximum {np.mean(ae == as_):.3f}); "
              f"energy in box exact {ee.mean():.3f}  server {es.mean():.3f}  "
              f"(max |diff| {np.abs(ee - es).max():.3f}); chance {chance.mean():.3f}")
        b, c_ = int((he & ~hs).sum()), int((~he & hs).sum())
        p = binomtest(b, b + c_, 0.5).pvalue if b + c_ else 1.0
        print(f"    McNemar: hit for exact only {b}, for server only {c_}, p = {p:.3f}")
        for c in sorted(set(cls)):
            s = cls == c
            print(f"    {PATHOLOGIES[c]:<13} n={s.sum():3d}  pointing {he[s].mean():.3f}/{hs[s].mean():.3f}  "
                  f"energy {ee[s].mean():.3f}/{es[s].mean():.3f}  chance {chance[s].mean():.3f}")


if __name__ == "__main__":
    main()
