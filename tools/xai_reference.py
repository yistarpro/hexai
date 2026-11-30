"""Plaintext references for the encrypted explanation maps written by `... s128 xai C`.

For one image and finding c it computes the maps the encrypted pipeline returns,
  cam      CAM (= Grad-CAM at the last layer), 16x16        sum_k w_ck A3_k
  lcam3    Layer-CAM at the last layer, 16x16               sum_k ReLU(w_ck) A3_k
  in{j}    Layer-CAM at the input of block j, for every block the backward pass crosses
           sum_k ReLU(g_k) A_k with g = HW dy_c / dA at that input
and a client-side fusion (each map rectified, normalized to [0, 1], upsampled to 64x64, averaged),
two ways:
  exact  the trained network with exact ReLU (what the explanation means)
  sim    what the server computes: the polynomial ReLU at the exported per-channel scales, the
         backward pass through its exact derivative, seeded by the head row scaled by lambda_c / K
         (head_lambda, seed_div in scales.npz, if exported), the gradient ReLU p(sigma lambda_c g) - p(0) on
         sigma-scaled gradients (--uncentered: without - p(0), as the driver did before), and
         products with the scaled activations corrected by c
and compares them with the decrypted maps. The encrypted maps should match `sim` up to CKKS error;
their agreement with `exact` measures what the polynomial approximation costs.

Usage (from the repository root):
    python tools/xai_reference.py --ckpt $HEXAI_CKPT/resnet20_cifar_stride2_s128_cxr14.pth \
        --weights $HEXAI_WEIGHTS/weights_r20 --image inputs/cxr.png \
        --cls 2 --maps xai_out/r20_d119_c2
"""
import argparse
import os
import sys

import numpy as np
import torch
from numpy.polynomial import chebyshev as C

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet20_train import ResNet20, PATHOLOGIES
from export_s128_weights import load_image


def relu_poly(degree):
    """Chebyshev interpolant of ReLU on [-1, 1] as a differentiable torch function (Clenshaw)."""
    c = C.Chebyshev.interpolate(lambda t: np.maximum(t, 0.0), degree).coef.tolist()

    def p(u):
        b1 = torch.zeros_like(u)
        b2 = torch.zeros_like(u)
        for ck in reversed(c[1:]):
            b1, b2 = ck + 2 * u * b1 - b2, b1
        return c[0] + u * b1 - b2
    return p


def forward(m, x, act, taps):
    """Stem, the three stages and the head; act(k, z) is the k-th activation. Returns the logits, the
    stage-3 output, and the input of every block j in `taps` (1-based) as tensors that keep gradients."""
    k = 0
    h = act(k, m.bn1(m.conv1(x)))
    k += 1
    ins = {}
    j = 0
    for stage in (m.layer1, m.layer2, m.layer3):
        for blk in stage:
            j += 1
            if j in taps:
                ins[j] = h
            idn = h if blk.downsample is None else blk.downsample(h)
            a = act(k, blk.bn1(blk.conv1(h)))
            h = act(k + 1, blk.bn2(blk.conv2(a)) + idn)
            k += 2
    return m.fc(h.mean((2, 3))), h, ins


def maps(m, x, cls, act, taps, relu_g, a_scale):
    """CAM, last-layer Layer-CAM and Layer-CAM at each tap. relu_g(j, g) rectifies the gradient at the
    input of block j; a_scale(j) multiplies that activation (the server holds it scaled)."""
    logits, A3, ins = forward(m, x, act, taps)
    w = m.fc.weight[cls].detach()
    hw = A3.shape[2] * A3.shape[3]
    keys = sorted(ins)
    grads = torch.autograd.grad(logits[0, cls] * hw, [ins[j] for j in keys])
    out = {"cam": (w[:, None, None] * A3[0]).sum(0).detach(),
           "lcam3": (torch.relu(w)[:, None, None] * A3[0]).sum(0).detach()}
    for j, g in zip(keys, grads):
        out[f"in{j}"] = (relu_g(j, g[0]) * a_scale(j) * ins[j][0]).sum(0).detach()
    return out, logits.detach()


def fuse(ms, size=64):
    """Client-side fusion: rectify, normalize to [0, 1], upsample, average."""
    acc = []
    for v in ms:
        v = np.maximum(np.asarray(v, dtype=np.float64), 0)
        side = int(round(np.sqrt(v.size)))
        v = v.reshape(side, side)
        v = v / v.max() if v.max() > 0 else v
        acc.append(torch.nn.functional.interpolate(torch.from_numpy(v)[None, None], size=(size, size),
                                                   mode="bilinear", align_corners=False)[0, 0].numpy())
    return np.mean(acc, 0).ravel()


def corr_relu(a, b):
    return np.corrcoef(np.maximum(a, 0), np.maximum(b, 0))[0, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", required=True, help="exported weight folder (scales.npz, net.txt)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--cls", type=int, required=True)
    ap.add_argument("--degree", type=int, default=119)
    ap.add_argument("--maps", help="prefix of the decrypted maps, e.g. xai_out/r20_d119_c2")
    ap.add_argument("--stop", type=int, help="override the export's stop stage (e.g. run with xaistop 2)")
    ap.add_argument("--uncentered", action="store_true",
                    help="gradient ReLU without the - p(0) correction (maps decrypted before it)")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    n = ck["config"]["stage_blocks"][0]
    m = ResNet20(14, "stride2", n)
    m.load_state_dict(ck["state_dict"])
    m = m.double().eval()
    sc = np.load(f"{args.weights}/scales.npz")
    S = [torch.from_numpy(sc[f"S{k}"]).view(1, -1, 1, 1) for k in range(6 * n + 1)]
    stop = int(sc["stop"]) if args.stop is None else args.stop
    taps = [j for j in range(1, 3 * n + 1) if (j - 1) // n >= stop]
    sig = {j: torch.from_numpy(sc[f"sigma_in{j}"]).view(-1, 1, 1) for j in taps}
    cor = {j: torch.from_numpy(sc[f"c_in{j}"]).view(-1, 1, 1) for j in taps}
    p = relu_poly(args.degree)
    x = load_image(args.image).double()[None]

    exact, logit_e = maps(m, x, args.cls, lambda k, z: torch.relu(z), taps,
                          lambda j, g: torch.relu(g), lambda j: 1.0)

    # the polynomial network as the server evaluates it: activations in true units, derivative masks
    # from autograd (the exact derivative of the polynomial), the gradient rectified as p(sigma g),
    # and the activation at the input of block j held as s * A, multiplied by c
    def act_poly(k, z):
        return p(S[k] * z) / S[k]
    lam = float(sc["head_lambda"][args.cls]) if "head_lambda" in sc else 1.0
    lam /= float(sc["seed_div"]) if "seed_div" in sc else 1.0       # sigma carries the factor back
    p0 = 0.0 if args.uncentered else p(torch.zeros(1)).item()
    sim, logit_p = maps(m, x, args.cls, act_poly, taps, lambda j, g: p(sig[j] * lam * g) - p0,
                        lambda j: S[2 * (j - 1)][0] * cor[j])

    print(f"finding {args.cls} ({PATHOLOGIES[args.cls]}), ResNet-{6 * n + 2}, ReLU degree {args.degree}, "
          f"backward to the output of stage {stop}, head factor {lam:.3f}, gradient ReLU "
          f"{'uncentered' if args.uncentered else 'centered (- p(0))'}")
    print("  logit (exact / polynomial): %.4f / %.4f" % (logit_e[0, args.cls], logit_p[0, args.cls]))
    enc = {}
    for key in ["cam", "lcam3"] + [f"in{j}" for j in taps]:
        e, s_ = exact[key].numpy().ravel(), sim[key].numpy().ravel()
        line = f"  {key:6s} {int(np.sqrt(e.size)):2d}x{int(np.sqrt(e.size)):<2d} sim vs exact {corr_relu(s_, e):.4f}"
        path = f"{args.maps}_{key}.txt" if args.maps else None
        if path and os.path.exists(path):
            enc[key] = np.loadtxt(path)[:s_.size]
            rel = np.abs(enc[key] - s_).max() / np.abs(s_).max()
            line += f" | encrypted vs sim: rel. max|diff| {rel:.1e}, encrypted vs exact {corr_relu(enc[key], e):.4f}"
        print(line)
    fused_keys = ["lcam3"] + [f"in{j}" for j in taps]
    fe, fs = fuse([exact[k].numpy() for k in fused_keys]), fuse([sim[k].numpy() for k in fused_keys])
    line = f"  fusion of {len(fused_keys)} Layer-CAM maps (mean, 64x64): sim vs exact {np.corrcoef(fs, fe)[0, 1]:.4f}"
    if all(k in enc for k in fused_keys):
        line += f" | encrypted vs exact {np.corrcoef(fuse([enc[k] for k in fused_keys]), fe)[0, 1]:.4f}"
    print(line)


if __name__ == "__main__":
    main()
