"""Decrypted logits against the plaintext simulation of the polynomial network and the plain network.

Each log of scripts/encrypted.sh prints the input image and the 14 decrypted logits. For each run this
recomputes the logits of the simulation (exported per-channel scales, degree-119 interpolant) and of
the plain network on the same image, and reports the largest differences and the sign agreement.

Usage (from the repository root):
    python tools/enc_logits.py xai_out/encrypted/r*.log
"""
import argparse
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet20_train import ResNet20
from export_s128_weights import load_image, PolyReLU
from poly_auc import forward
from paths import CKPT, WEIGHTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--weights", default=WEIGHTS, help="exported weight folder, {d} = depth")
    args = ap.parse_args()
    PolyReLU.set_degree(119)
    for f in sorted(args.logs):
        log = re.sub(r"\x1b\[[0-9;]*m", "", open(f).read())
        head = re.search(r"encrypted ResNet-(\d+) on (\S+\.png)", log)
        d, img = int(head[1]), head[2]
        if img.startswith("../"):
            img = img[3:]    # the binary runs in build/
        enc = np.array([float(v) for v in re.search(r"^logits: (.*)$", log, re.M)[1].split()])

        ck = torch.load(CKPT.format(d=d), map_location="cpu", weights_only=False)
        n = ck["config"]["stage_blocks"][0]
        m = ResNet20(14, "stride2", n)
        m.load_state_dict(ck["state_dict"])
        m = m.double().eval()
        sc = np.load(args.weights.format(d=d) + "/scales.npz")
        S = [torch.from_numpy(sc[f"S{k}"]).view(1, -1, 1, 1).double() for k in range(6 * n + 1)]
        x = load_image(img)[None].double()
        with torch.no_grad():
            ye = forward(m, x)[0][0].numpy()
            yp = forward(m, x, S)[0][0].numpy()
        print(f"ResNet-{d} {os.path.basename(img):18s} max |enc - sim| {np.abs(enc - yp).max():.1e}  "
              f"max |sim - plain| {np.abs(yp - ye).max():.4f}  "
              f"sign enc = plain {int(((enc > 0) == (ye > 0)).sum())}/14")


if __name__ == "__main__":
    main()
