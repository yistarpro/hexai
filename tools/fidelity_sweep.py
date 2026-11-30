"""Fidelity sweep: how close the server's Layer-CAM maps stay to the exact network's, per gradient scale.

For every (image, finding) pair of the ChestX-ray14 box annotations (880 test images, 984 boxes, one
pair per distinct finding of an image) it computes the maps of tools/xai_reference.py,
  exact  the trained network with exact ReLU: sum_k ReLU(g_k) A_k at the input of every block the
         backward pass crosses, plus the last-layer Layer-CAM
  sim    the polynomial network the server evaluates: the gradient through the exact derivative of the
         polynomial, rectified as p(sigma_k g_k) / sigma_k, times the activations of that network
and reports corr(ReLU(sim), ReLU(exact)) per map and for the client-side fusion, under each choice of
the gradient scales sigma:
  exact-1.5   calibrated in the exact network on the 1024 training images, margin 1.5
  poly-1.5    calibrated in the polynomial network, margin 1.5 (the export default)
  exact-2.0   calibrated in the exact network, margin 2.0
The fused maps (64x64) are saved for the localization evaluation.

Usage (from the repository root):
    python tools/fidelity_sweep.py --ckpt $HEXAI_CKPT/resnet32_cifar_stride2_s128_cxr14.pth \
        --weights $HEXAI_WEIGHTS/weights_r32 --out xai_out/fidelity/r32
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
from export_s128_weights import load_image, gradient_maxima, xai_blocks, PolyReLU, clenshaw
from range_sweep import train_paths, DATA

BOX_NAME = {"Infiltrate": "Infiltration"}


def box_pairs():
    """(image, finding index, [boxes x, y, w, h in 1024-pixel coordinates]) per distinct finding."""
    pairs = {}
    for r in csv.reader(open(f"{DATA}/BBox_List_2017.csv")):
        if not r or not r[0].endswith(".png"):
            continue
        c = PATHOLOGIES.index(BOX_NAME.get(r[1], r[1]))
        pairs.setdefault((r[0], c), []).append([float(v) for v in r[2:6]])
    return [(img, c, boxes) for (img, c), boxes in sorted(pairs.items())]


def forward(m, x, act, taps):
    """Logits, stage-3 output and the input of every tap block (as in xai_reference.forward)."""
    h = act(0, m.bn1(m.conv1(x)))
    k = 1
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
    return m.fc(h.mean((2, 3))), h, ins


def grads(m, x, cls, act, taps):
    """Activations and gradients of HW * y_cls at every tap; cls is one finding per image."""
    y, A3, ins = forward(m, x, act, taps)
    hw = A3.shape[2] * A3.shape[3]
    keys = sorted(ins)
    sel = y.gather(1, cls[:, None]).sum() * hw
    gs = torch.autograd.grad(sel, [ins[j] for j in keys])
    return A3.detach(), {j: (ins[j].detach(), g) for j, g in zip(keys, gs)}


def fuse(ms, size=64):
    """Client-side fusion of a batch of maps: rectify, normalize each to [0, 1], upsample, average."""
    acc = []
    for v in ms:
        v = torch.relu(v)
        mx = v.flatten(1).amax(1).clamp_min(1e-30)[:, None, None]
        acc.append(torch.nn.functional.interpolate((v / mx)[:, None], size=(size, size), mode="bilinear",
                                                   align_corners=False)[:, 0])
    return torch.stack(acc).mean(0)


def corr(a, b):
    """Row-wise Pearson correlation of two [B, P] tensors, NaN where one side is constant."""
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", required=True, help="exported weight folder (scales.npz: forward scales)")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--degree", type=int, default=119)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, help="smoke test: only the first LIMIT pairs (and calibration images)")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    dev = torch.device(args.device)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    n = ck["config"]["stage_blocks"][0]
    m = ResNet20(14, "stride2", n)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    for prm in m.parameters():
        prm.requires_grad_(False)
    sc = np.load(f"{args.weights}/scales.npz")
    stop = int(sc["stop"])
    S_np = [sc[f"S{k}"] for k in range(6 * n + 1)]
    blocks = xai_blocks(m, n, stop)
    taps = [j for j, _, _ in blocks]

    t0 = time.time()
    cal = train_paths()[:args.limit or None]
    g_exact = gradient_maxima(m, blocks, cal, args.device)
    g_poly = gradient_maxima(m, blocks, cal, args.device, S_np, args.degree)
    options = {"exact-1.5": (g_exact, 1.5), "poly-1.5": (g_poly, 1.5), "exact-2.0": (g_exact, 2.0)}
    sigma = {o: {j: torch.from_numpy(1.0 / (mg * np.maximum(g[j], 1e-12))).view(1, -1, 1, 1).to(dev)
                 for j in taps} for o, (g, mg) in options.items()}
    print(f"ResNet-{6 * n + 2}: gradient calibrations took {time.time() - t0:.0f} s", flush=True)

    m = m.double().to(dev)
    for prm in m.parameters():
        prm.requires_grad_(False)
    PolyReLU.set_degree(args.degree)
    S = [torch.from_numpy(s).view(1, -1, 1, 1).to(dev) for s in S_np]
    poly = lambda k, z: PolyReLU.apply(S[k] * z) / S[k]
    exact = lambda k, z: torch.relu(z)
    w = m.fc.weight

    pairs = box_pairs()[:args.limit or None]
    keys = ["lcam3"] + [f"in{j}" for j in taps]
    cor = {o: {k: [] for k in keys + ["fused"]} for o in options}
    fused = {o: [] for o in options}
    fused_exact = []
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
        fused_exact.append(fe.flatten(1).float().cpu())
        for o in options:
            ms = {"lcam3": (wr * A3p).sum(1)}
            ms.update({f"in{j}": (clenshaw(PolyReLU.coef, sigma[o][j] * g) / sigma[o][j] * A).sum(1)
                       for j, (A, g) in gp.items()})
            for k in keys:
                cor[o][k].append(corr(torch.relu(ms[k]).flatten(1), torch.relu(me[k]).flatten(1)).cpu())
            fs = fuse([ms[k] for k in keys])
            cor[o]["fused"].append(corr(fs.flatten(1), fe.flatten(1)).cpu())
            fused[o].append(fs.flatten(1).float().cpu())
        if i // args.batch % 10 == 0:
            print(f"  {i + len(chunk)}/{len(pairs)} pairs, {time.time() - t0:.0f} s", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out = {"images": np.array([p[0] for p in pairs]), "cls": np.array([p[1] for p in pairs]),
           "boxes": np.array([str(p[2]) for p in pairs]), "n": n, "taps": np.array(taps),
           "fused_exact": torch.cat(fused_exact).numpy()}
    for o in options:
        out[f"fused_{o}"] = torch.cat(fused[o]).numpy()
        for k in keys + ["fused"]:
            out[f"corr_{o}_{k}"] = torch.cat(cor[o][k]).numpy()
    np.savez_compressed(f"{args.out}.npz", **out)

    print(f"ResNet-{6 * n + 2}: {len(pairs)} (image, finding) pairs; corr(sim, exact) median / 5th percentile / "
          f"minimum (pairs below 0.9)")
    for o in options:
        print(f"  {o}")
        for k in keys + ["fused"]:
            c = np.nan_to_num(out[f"corr_{o}_{k}"], nan=-1.0)
            print(f"    {k:6s} {np.median(c):.4f} / {np.percentile(c, 5):.4f} / {c.min():.4f}  ({int((c < 0.9).sum())})")
    print(f"wrote {args.out}.npz ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
