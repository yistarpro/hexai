"""Export a trained CIFAR-style ResNet (6n+2 layers: ResNet-20/32/44/56; stride-2 initial layer,
128x128 input, 14 findings) into the packed weight files ER20 reads at run time.

Usage (from the repository root):
    python tools/export_s128_weights.py --ckpt path/to/model.pth --out weights_r32

The number of blocks per stage n is read from the checkpoint ("stage_blocks"). Blocks are named
by their global index 1..3n, so the downsampling blocks are layer{n+1} and layer{2n+1}.

ReLU SCALES. The deg-59 ReLU is a polynomial on [-1, 1], so every ReLU input z is scaled into that
domain. Each channel c of each ReLU gets its own scale s[c] = 1 / (margin * max|z_c|), with z the
true ReLU input (for the second ReLU of a block that is bn2 + shortcut), maximised over a
calibration sample of training images. Because ReLU commutes with a positive scale,
relu(s*z) = s*relu(z), the scales cost nothing at run time: they are folded into the weights.
    convolution producing z :  output channel c multiplied by s[c]   (weights and bias)
    convolution consuming   :  input channel c divided by the scale its input carries
    identity shortcut       :  per-channel factor s_join[c] / s_in[c], written as
                               layer{i}-shortcut.bin (one plaintext multiply, as before)
    FC                      :  input channel c divided by the scale of the last ReLU
--per-layer gives every channel of a ReLU the same scale (the layer maximum), for comparison.

<out>/net.txt records the block count n, which is all the encrypted driver needs.

Every exported convolution is replayed in the packed format and compared with the PyTorch
convolution; the script reports the maximum difference per layer.

DECODED weight-file format (verified against the CIFAR weights, all rules CONFIRMED):

  w_file[J][ci] over the (H x W) block  =  scalar(J,ci) * border_mask(kh,kw) [* stride2_mask]

  scalar(J,ci) = W_true[perm(J,ci)][ci][kh][kw]        (BN-folded conv weight)
    regular conv (Cin==Cout):  perm(J,ci) = (ci - J) mod Cout
    downsample  (Cout==2*Cin): J = g*Cin+jj -> perm = g*Cin + ((ci - jj) mod Cin)
  border_mask(kh,kw)[r,c] = 1 iff 0 <= r+kh-1 < H and 0 <= c+kw-1 < W   (exact zero padding)
  stride2_mask[r,c]       = 1 iff r%2==0 and c%2==0                     (downsample layers only)
  bias: per-output-channel, broadcast over its block, [* stride2_mask]

The diagonal permutation matches the packed channel reduction
  finalsum[block b] = sum_j chsum[j][(b+j) mod C].
"""
import argparse
import os
import numpy as np
import torch
from resnet20_train import ResNet20
from paths import CXR14

CKPT = None    # set from --ckpt in main()
OUT = None     # set from --out in main()


def fold_bn(conv, bn, sin=None, sout=None):
    """BN-folded conv; with sin/sout, input channel ci divided by sin[ci], output c times sout[c]."""
    g = bn.weight.detach().numpy()
    b = bn.bias.detach().numpy()
    mu = bn.running_mean.detach().numpy()
    var = bn.running_var.detach().numpy()
    s = g / np.sqrt(var + bn.eps)
    W, bias = conv.weight.detach().numpy() * s[:, None, None, None], b - s * mu
    if sin is not None:
        W = W / np.asarray(sin)[None, :, None, None]
    if sout is not None:
        W, bias = W * np.asarray(sout)[:, None, None, None], bias * np.asarray(sout)
    return W, bias


def wcsv(path, arr):
    with open(path, "w") as f:
        f.write(",".join(repr(float(v)) for v in np.asarray(arr, dtype=np.float64).ravel()))


def border_mask(kh, kw, H, W):
    r, c = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    return ((r + kh - 1 >= 0) & (r + kh - 1 < H) &
            (c + kw - 1 >= 0) & (c + kw - 1 < W)).astype(np.float64)


def stride2_mask(H, W):
    r, c = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    return ((r % 2 == 0) & (c % 2 == 0)).astype(np.float64)


def export_conv(stem, conv, bn, H, W, down=False, is1x1=False, sin=None, sout=None):
    """Write one conv+BN in the packed format. H,W = INPUT spatial dims."""
    Wt, bt = fold_bn(conv, bn, sin, sout)
    return write_packed(stem, Wt, bt, H, W, down, is1x1)


def write_packed(stem, Wt, bt, H, W, down=False, is1x1=False):
    """Write a convolution given by its weights Wt [Cout, Cin, k, k] and bias bt in the packed format."""
    Cout, Cin = Wt.shape[0], Wt.shape[1]
    blk = H * W
    s2 = stride2_mask(H, W) if down else np.ones((H, W))
    grp = Cin if down else Cout          # permutation modulus

    # 1x1: single tap at kernel index (0,0), spatial offset 0 (centre), no border mask.
    taps = [(0, 0, 1)] if is1x1 else [(k // 3, k % 3, k + 1) for k in range(9)]
    for J in range(Cout):
        g, jj = (J // grp, J % grp) if down else (0, J)
        for kh, kw, kfile in taps:
            m = (border_mask(kh, kw, H, W) if not is1x1 else np.ones((H, W))) * s2
            vec = np.empty(Cin * blk)
            for ci in range(Cin):
                src = g * grp + ((ci - jj) % grp)
                vec[ci * blk:(ci + 1) * blk] = Wt[src, ci, kh, kw] * m.ravel()
            wcsv(f"{OUT}/{stem}-ch{J}-k{kfile}.bin", vec)

    if down:                              # two half-channel bias files
        for g in range(2):
            bv = np.concatenate([bt[g * grp + b] * s2.ravel() for b in range(grp)])
            wcsv(f"{OUT}/{stem}-bias{g + 1}.bin", bv)
    else:
        bv = np.concatenate([np.full(blk, bt[c]) for c in range(Cout)])
        wcsv(f"{OUT}/{stem}-bias.bin", bv)
    return Cout, Cin


# ---------------------------------------------------------------- validation
def rot(v, r):
    return np.roll(v, -r)


def fhe_conv(x, stem, Cin, Cout, H, W, down=False, is1x1=False):
    """Replay the packed FHE conv (convbn_par / convbn*sx) from the written files."""
    blk = H * W
    off = [(kh - 1) * W + (kw - 1) for kh in range(3) for kw in range(3)]
    r = [rot(x, o) for o in off] if not is1x1 else None
    grp = Cin if down else Cout
    outs = []
    for g in range(2 if down else 1):
        acc = np.zeros(Cin * blk)
        for jj in range(grp):
            J = g * grp + jj
            if is1x1:
                w = load(f"{OUT}/{stem}-ch{J}-k1.bin")
                s = x * w
            else:
                s = np.zeros(Cin * blk)
                for k in range(9):
                    s += r[k] * load(f"{OUT}/{stem}-ch{J}-k{k + 1}.bin")
            acc += rot(s, -blk * (grp - jj))
        bname = f"{OUT}/{stem}-bias{g + 1}.bin" if down else f"{OUT}/{stem}-bias.bin"
        outs.append(acc + load(bname))
    return outs


def load(f):
    return np.array([float(x) for x in open(f).read().replace("\n", ",").split(",") if x.strip()])


def ref_conv(x, conv, bn, H, W, stride, sin=None, sout=None):
    Wt, bt = fold_bn(conv, bn, sin, sout)
    Cout, Cin, kh, kw = Wt.shape
    p = 1 if kh == 3 else 0
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    Ho = H // stride
    y = np.zeros((Cout, Ho, Ho))
    for co in range(Cout):
        for i in range(Ho):
            for j in range(Ho):
                y[co, i, j] = np.sum(xp[:, i * stride:i * stride + kh, j * stride:j * stride + kw] * Wt[co]) + bt[co]
    return y


def check(name, conv, bn, H, W, Cin, Cout, down=False, is1x1=False, sin=None, sout=None):
    np.random.seed(7)
    inp = np.random.randn(Cin, H, W) * 0.3
    x = inp.reshape(-1)
    outs = fhe_conv(x, name, Cin, Cout, H, W, down, is1x1)
    ref = ref_conv(inp, conv, bn, H, W, 2 if down else 1, sin, sout)
    blk = H * W
    worst = 0.0
    grp = Cin if down else Cout
    for g, o in enumerate(outs):
        for b in range(grp):
            got = o[b * blk:(b + 1) * blk].reshape(H, W)
            exp = ref[g * grp + b]
            if down:
                got = got[::2, ::2]                 # kept (even,even) positions
            worst = max(worst, np.abs(got - exp).max())
    print(f"  {name:22s} {Cin:2d}->{Cout:2d} @{H:3d}  max|diff| = {worst:.2e}  {'OK' if worst < 1e-9 else 'FAIL'}")
    return worst < 1e-9


def export_stem(m, sout, Ho=64, C=16):
    """Stride-2 stem 3->16, 128->64, WITHOUT any new FHE op.

    The client packs the 128x128 input in POLYPHASE form (plaintext, client-side, free):
        block b = 4*ci + (2p+q)  holds  P[p][q][ci][i,j] = in[ci, 2i+p, 2j+q]   (64x64)
    (12 used blocks of 4096 + 4 zero = 65536 slots). Then out[co,i,j] = sum over the 3x3 taps of
    in[ci, 2i+dr-1, 2j+dc-1]: the row parity of 2i+dr-1 selects the phase and a shift, giving
        dr=1 -> p=0,si=0 ;  dr=2 -> p=1,si=0 ;  dr=0 -> p=1,si=-1      (same for dc/q/sj)
    so every tap is one polyphase block read at shift (si,sj) in {0,-1}^2 -- i.e. exactly the
    standard offsets {0,-1,-Ho,-Ho-1}. The stem is therefore a plain convbn_par(img_width=64,
    Cout=16, block=4096, nslots=65536) whose weight files are nonzero only on taps k=1,2,4,5.
    Validated against the PyTorch stride-2 conv to 1.8e-15.
    """
    Wt, bt = fold_bn(m.conv1, m.bn1, None, sout)     # [16,3,3,3]
    blk = Ho * Ho
    dr_of = {(0, 0): 1, (0, 1): 2, (-1, 1): 0}       # (si,p) -> dr   ((-1,0) invalid)
    dc_of = {(0, 0): 1, (0, 1): 2, (-1, 1): 0}       # (sj,q) -> dc

    def stem_border(dr, dc):
        mm = np.ones((Ho, Ho))
        if dr == 0:                                   # reads row 2i-1 -> invalid at i=0
            mm[0, :] = 0
        if dc == 0:
            mm[:, 0] = 0
        return mm                                     # dr/dc = 2 read 2i+1 <= 127: always valid

    for j in range(C):
        for k in range(9):
            kh, kw = divmod(k, 3)
            si, sj = kh - 1, kw - 1
            vec = np.zeros(C * blk)
            if si in (0, -1) and sj in (0, -1):
                for b in range(12):
                    ci, ph = divmod(b, 4)
                    p, q = divmod(ph, 2)
                    dr, dc = dr_of.get((si, p)), dc_of.get((sj, q))
                    if dr is None or dc is None:
                        continue
                    co = (b - j) % C                  # same diagonal permutation as convbn_par
                    vec[b * blk:(b + 1) * blk] = Wt[co, ci, dr, dc] * stem_border(dr, dc).ravel()
            wcsv(f"{OUT}/conv1bn1-ch{j}-k{k + 1}.bin", vec)
    wcsv(f"{OUT}/conv1bn1-bias.bin", np.concatenate([np.full(blk, bt[c]) for c in range(C)]))


def check_stem(m, sout, Ho=64, C=16):
    Wt, bt = fold_bn(m.conv1, m.bn1, None, sout)
    H = 2 * Ho
    blk = Ho * Ho
    np.random.seed(11)
    inp = np.random.rand(3, H, H)
    x = np.zeros(C * blk)
    for ci in range(3):
        for p in range(2):
            for q in range(2):
                x[(4 * ci + 2 * p + q) * blk:(4 * ci + 2 * p + q + 1) * blk] = inp[ci, p::2, q::2].ravel()
    off = [(kh - 1) * Ho + (kw - 1) for kh in range(3) for kw in range(3)]
    r = [rot(x, o) for o in off]
    acc = np.zeros(C * blk)
    for j in range(C):
        s = sum(r[k] * load(f"{OUT}/conv1bn1-ch{j}-k{k + 1}.bin") for k in range(9))
        acc += rot(s, -blk * (C - j))
    acc += load(f"{OUT}/conv1bn1-bias.bin")
    xp = np.pad(inp, ((0, 0), (1, 1), (1, 1)))
    ref = np.zeros((16, Ho, Ho))
    for co in range(16):
        for i in range(Ho):
            for j2 in range(Ho):
                ref[co, i, j2] = np.sum(xp[:, 2 * i:2 * i + 3, 2 * j2:2 * j2 + 3] * Wt[co]) + bt[co]
    got = np.stack([acc[c * blk:(c + 1) * blk].reshape(Ho, Ho) for c in range(16)])
    d = np.abs(got - ref).max()
    print(f"  {'conv1bn1 (stem)':22s}  3->16 @128->64  max|diff| = {d:.2e}  {'OK' if d < 1e-9 else 'FAIL'}")
    return d < 1e-9


def build_jobs(m, n, S):
    """(name, conv, bn, H, W, down, is1x1, sin, sout) for every convolution, blocks numbered 1..3n,
    plus (name, width, factor) for every identity shortcut. S[k] is the per-channel scale of the
    k-th ReLU: k = 0 the stem, then 2j+1 and 2j+2 for the two ReLUs of block j (0-based)."""
    stages = [(m.layer1, 64), (m.layer2, 64), (m.layer3, 32)]   # (stage, INPUT width of block 0)
    jobs, shortcuts = [], []
    for s, (stage, w_in) in enumerate(stages):
        for b, blk in enumerate(stage):
            j = s * n + b
            name = f"layer{j + 1}"
            t, s1, s2 = S[2 * j], S[2 * j + 1], S[2 * j + 2]     # block input, first ReLU, join
            if blk.downsample is not None:                      # first block of stages 2 and 3
                jobs += [(f"{name}-conv1bn1", blk.conv1, blk.bn1, w_in, w_in, True, False, t, s1),
                         (f"{name}dx-conv1bn1", blk.downsample[0], blk.downsample[1],
                          w_in, w_in, True, True, t, s2),
                         (f"{name}-conv2bn2", blk.conv2, blk.bn2, w_in // 2, w_in // 2, False, False,
                          s1, s2)]
            else:
                w = w_in // 2 if s > 0 else w_in
                jobs += [(f"{name}-conv1bn1", blk.conv1, blk.bn1, w, w, False, False, t, s1),
                         (f"{name}-conv2bn2", blk.conv2, blk.bn2, w, w, False, False, s1, s2)]
                shortcuts.append((name, w, s2 / t))
    return jobs, shortcuts


def load_image(path):
    """Same preprocessing as training: RGB, 128x128, [0, 1]."""
    from PIL import Image
    im = Image.open(path).convert("RGB").resize((128, 128))
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.).permute(2, 0, 1)


@torch.no_grad()
def relu_input_maxima(m, x):
    """Per-channel max|z| of every ReLU input over the batch x: the stem, then (z1, z2) per block."""
    chmax = lambda z: z.abs().amax((0, 2, 3)).numpy()
    stem = m.bn1(m.conv1(x))
    maxima = [chmax(stem)]
    h = torch.relu(stem)
    for stage in (m.layer1, m.layer2, m.layer3):
        for blk in stage:
            identity = h if blk.downsample is None else blk.downsample(h)
            z1 = blk.bn1(blk.conv1(h))
            z2 = blk.bn2(blk.conv2(torch.relu(z1))) + identity
            maxima += [chmax(z1), chmax(z2)]
            h = torch.relu(z2)
    return maxima


def calibration_paths(args):
    if args.calib_images:
        return args.calib_images
    names = [l.strip() for l in open(args.calib_list) if l.strip()]
    rng = np.random.default_rng(args.calib_seed)
    pick = rng.choice(len(names), size=min(args.calib_n, len(names)), replace=False)
    return [os.path.join(args.calib_dir, names[i]) for i in sorted(pick)]


def relu_scales(m, paths, margin, per_layer):
    """Per-channel scale of every ReLU input, from the calibration images."""
    maxima = None
    for i in range(0, len(paths), 64):
        x = torch.stack([load_image(p) for p in paths[i:i + 64]])
        mx = relu_input_maxima(m, x)
        maxima = mx if maxima is None else [np.maximum(a, b) for a, b in zip(maxima, mx)]
    if per_layer:
        maxima = [np.full_like(v, v.max()) for v in maxima]
    print(f"ReLU scales from {len(paths)} calibration images, margin {margin}, "
          f"{'per layer' if per_layer else 'per channel'}; largest ReLU input "
          f"{max(v.max() for v in maxima):.2f}")
    return [1.0 / (margin * np.maximum(v, 1e-6)) for v in maxima]


@torch.no_grad()
def check_folding(m, S, x):
    """Forward with the folded (scaled) weights, the shortcut factors and the unscaled FC, exactly as
    the encrypted circuit composes them but with an exact ReLU: must equal the trained network."""
    F = torch.nn.functional
    conv = lambda h, c, bn, sin, sout, stride, pad: F.conv2d(
        h, torch.from_numpy(fold_bn(c, bn, sin, sout)[0]).float(),
        torch.from_numpy(fold_bn(c, bn, sin, sout)[1]).float(), stride, pad)
    h = torch.relu(conv(x, m.conv1, m.bn1, None, S[0], 2, 1))
    j = 0
    for stage in (m.layer1, m.layer2, m.layer3):
        for blk in stage:
            t, s1, s2 = S[2 * j], S[2 * j + 1], S[2 * j + 2]
            st = 1 if blk.downsample is None else 2
            if blk.downsample is None:
                idn = h * torch.from_numpy(s2 / t).float()[None, :, None, None]
            else:
                idn = conv(h, blk.downsample[0], blk.downsample[1], t, s2, 2, 0)
            a = torch.relu(conv(h, blk.conv1, blk.bn1, t, s1, st, 1))
            h = torch.relu(conv(a, blk.conv2, blk.bn2, s1, s2, 1, 1) + idn)
            j += 1
    W = torch.from_numpy(m.fc.weight.detach().numpy() / S[-1][None, :]).float()
    got = h.mean((2, 3)) @ W.T + m.fc.bias
    d = float((got - m(x)).abs().max())
    print(f"  {'folded network':22s} end to end      max|logit diff| = {d:.2e}  {'OK' if d < 1e-4 else 'FAIL'}")
    return d < 1e-4


# ---------------------------------------------------------------- XAI (encrypted Grad-CAM / Layer-CAM)
# The encrypted backward pass runs from the head down to the input of the first block of stage
# `stop` + 1 (stop = 2: through stage 3; stop = 1: through stages 3 and 2), in true units: BN-folded,
# unscaled weights, scale-free ReLU-derivative masks, and the true FC weights as the seed. A transposed
# convolution is an ordinary packed convolution with the kernel flipped by 180 degrees and input and
# output channels exchanged, so it reuses convbn_par with these weight files (block j, stage geometry
# W x W with C channels; for a downsampling block, Cp = C/2 channels at Wp = 2W before it):
#   layer{j}-conv2T                 C -> C at W
#   layer{j}-conv1T                 identity block: C -> C at W
#   layer{j}-conv1T-h0, -h1         downsampling block: its stride-2 conv1 transposed per half of the C
#                                   input channels, Cp -> Cp at Wp, applied to the expanded gradient
#   layer{j}dxT                     its 1x1 shortcut transposed, C -> C at W (centre tap; output
#                                   channels Cp..C-1 zero), expanded afterwards
# Layer-CAM maps are taken at the input of every block the backward pass crosses. For the map at the
# input of block j the gradient is scaled per channel by sigma_k = 1 / (margin * max |g_k|)
# (xai-sigma-in{j}.bin), so the gradient ReLU sees inputs in [-1, 1] in every channel, and the stored
# activation, which carries the forward scale s_k, is multiplied by c_k = 1 / (sigma_k s_k) normalized
# to max 1 (xai-a-in{j}.bin): the map is then sum_k ReLU(g_k) A_k up to a common positive factor.
# A single factor shared by all channels squeezes most channels' gradients into the polynomial's
# inaccurate band (stage-2 Layer-CAM correlation 0.82 vs 0.98 per channel on ResNet-20).
GEOM = [(64, 16), (32, 32), (16, 64)]                      # (W, C) of stages 1..3


def transposed(Wt):
    """Kernel of the input gradient of a stride-1 'same' convolution: flip and exchange channels."""
    return np.ascontiguousarray(np.flip(Wt, axis=(2, 3)).transpose(1, 0, 2, 3))


def xai_blocks(m, n, stop):
    """(j, stage, block) for every block the backward pass crosses, j = 1-based global index."""
    out = []
    for s, stage in enumerate((m.layer1, m.layer2, m.layer3)):
        if s >= stop:
            for b, blk in enumerate(stage):
                out.append((s * n + b + 1, s, blk))
    return out


def clenshaw(c, u):
    """Chebyshev series sum_k c_k T_k(u) (numpy convention), elementwise."""
    b1 = torch.zeros_like(u)
    b2 = torch.zeros_like(u)
    for ck in reversed(c[1:]):
        b1, b2 = ck + 2 * u * b1 - b2, b1
    return c[0] + u * b1 - b2


class PolyReLU(torch.autograd.Function):
    """The encrypted ReLU: its Chebyshev interpolant p on [-1, 1] forward and the exact derivative p'
    backward (the derivative mask the server evaluates). Set the series with set_degree()."""
    coef = None
    dcoef = None

    @staticmethod
    def set_degree(degree):
        cheb = np.polynomial.chebyshev.Chebyshev.interpolate(lambda t: np.maximum(t, 0.0), degree)
        PolyReLU.coef = cheb.coef.tolist()
        PolyReLU.dcoef = cheb.deriv().coef.tolist()

    @staticmethod
    def forward(ctx, u):
        ctx.save_for_backward(u)
        return clenshaw(PolyReLU.coef, u)

    @staticmethod
    def backward(ctx, gout):
        (u,) = ctx.saved_tensors
        return gout * clenshaw(PolyReLU.dcoef, u)


def gradient_maxima(m, blocks, paths, device, S=None, degree=0, per_finding=False):
    """Per-channel max |g| at the input of every listed block, g = HW * dy_c / dA over the images and
    all findings (the gradient the encrypted backward pass carries); with per_finding, one row per
    finding instead ([14, C] per block). With degree > 0 the gradient is taken in the polynomial
    network the server evaluates, ReLU k replaced by p(S[k] z) / S[k], whose gradients exceed those of
    the exact network by up to ~20%; degree 0 uses the exact ReLU."""
    net = m.to(device).double()
    wanted = {j for j, _, _ in blocks}
    if degree > 0:
        PolyReLU.set_degree(degree)
        Sd = [torch.from_numpy(np.asarray(s, dtype=np.float64)).view(1, -1, 1, 1).to(device) for s in S]
        act = lambda k, z: PolyReLU.apply(Sd[k] * z) / Sd[k]
    else:
        act = lambda k, z: torch.relu(z)
    gmax = {}
    for i in range(0, len(paths), 32):
        x = torch.stack([load_image(p) for p in paths[i:i + 32]]).double().to(device)
        h = act(0, net.bn1(net.conv1(x)))
        k = 1
        ins = {}
        j = 0
        for stage in (net.layer1, net.layer2, net.layer3):
            for blk in stage:
                j += 1
                if j in wanted:
                    h.retain_grad() if h.requires_grad else h.requires_grad_(True)
                    ins[j] = h
                idn = h if blk.downsample is None else blk.downsample(h)
                a = act(k, blk.bn1(blk.conv1(h)))
                h = act(k + 1, blk.bn2(blk.conv2(a)) + idn)
                k += 2
        y = net.fc(h.mean((2, 3)))
        hw = h.shape[2] * h.shape[3]
        keys = sorted(ins)
        for c in range(y.shape[1]):
            grads = torch.autograd.grad(y[:, c].sum() * hw, [ins[k] for k in keys], retain_graph=True)
            for k, g in zip(keys, grads):
                gm = g.abs().amax((0, 2, 3)).cpu().numpy()
                if k not in gmax:
                    gmax[k] = np.zeros((y.shape[1], len(gm)))
                gmax[k][c] = np.maximum(gmax[k][c], gm)
    net.float().cpu()
    return gmax if per_finding else {k: v.max(0) for k, v in gmax.items()}


def export_xai(m, n, S, paths, margin, device, check, stop, degree):
    blocks = xai_blocks(m, n, stop)
    gfind = gradient_maxima(m, blocks, paths, device, S, degree, per_finding=True)
    gmax = {j: v.max(0) for j, v in gfind.items()}
    # head-row factors: row c of the backward seed is scaled by the largest lambda_c that keeps the
    # gradients of finding c within the shared bounds at every channel and block input, so a request's
    # gradients fill the polynomial's domain instead of sitting near 0; the mask product selects the
    # row, so the server applies lambda_c without learning c
    lam = np.min(np.stack([(gmax[j][None] / np.maximum(gfind[j], 1e-30)).min(1) for j in gfind]), 0)
    # seed divisor: the backward pass bootstraps the gradient in true units, and the s128 Meta-BTS keeps
    # a relative error ~2.5e-6 up to |m| = 256 but 1.8e-4 at 512 (BOOTTEST mode of main.cpp). Dividing the seed by K, a
    # power of 2 that brings the calibration maximum to at most 64, divides every gradient by K; sigma
    # is multiplied by K, so the gradient ReLU sees the same inputs and the map is unchanged
    gtop = max(v.max() for v in gmax.values())
    K = 2.0 ** max(0, int(np.ceil(np.log2(gtop / 64.0))))
    ok = True
    scales = {}
    for j, s, blk in blocks:
        name = f"layer{j}"
        W, C = GEOM[s]
        W1, _ = fold_bn(blk.conv1, blk.bn1)
        W2, _ = fold_bn(blk.conv2, blk.bn2)
        write_packed(f"{name}-conv2T", transposed(W2), np.zeros(C), W, W)
        if check:
            ok &= check_transposed(f"{name}-conv2T", W2, W)
        if blk.downsample is None:
            write_packed(f"{name}-conv1T", transposed(W1), np.zeros(C), W, W)
            if check:
                ok &= check_transposed(f"{name}-conv1T", W1, W)
            Win, Cin = W, C
        else:
            Wp, Cp = GEOM[s - 1]
            for h in range(2):                                # W1: [C out, Cp in, 3, 3], stride 2
                write_packed(f"{name}-conv1T-h{h}", transposed(W1[Cp * h:Cp * (h + 1)]), np.zeros(Cp), Wp, Wp)
            Wd, _ = fold_bn(blk.downsample[0], blk.downsample[1])            # [C, Cp, 1, 1]
            Q = np.zeros((C, C, 3, 3))
            Q[:Cp, :, 1, 1] = Wd[:, :, 0, 0].T
            write_packed(f"{name}dxT", Q, np.zeros(C), W, W)
            if check:
                ok &= check_down_transposed(name, W1, Wd, W, C)
            Win, Cin = Wp, Cp
        # Layer-CAM at the input of block j: gradient scale and activation correction
        sigma = K / (margin * np.maximum(gmax[j], 1e-12))
        c = 1.0 / (sigma * S[2 * (j - 1)])
        c = c / c.max()
        wcsv(f"{OUT}/xai-sigma-in{j}.bin", np.repeat(sigma, Win * Win))
        wcsv(f"{OUT}/xai-a-in{j}.bin", np.repeat(c, Win * Win))
        scales[f"sigma_in{j}"] = sigma
        scales[f"c_in{j}"] = c

    Wfc = m.fc.weight.detach().numpy()                      # [14, 64]
    NC, inf = Wfc.shape
    def flat(Wm):
        return np.array([Wm[c, i] for i in range(inf) for c in range(NC)])
    wcsv(f"{OUT}/fc-true.bin", flat(Wfc * lam[:, None] / K))   # backward seed (true units x lambda_c / K)
    wcsv(f"{OUT}/fc-relu.bin", flat(np.maximum(Wfc, 0) / S[-1][None, :]))   # last-layer Layer-CAM
    np.savez(f"{OUT}/scales.npz", **{f"S{k}": v for k, v in enumerate(S)}, **scales, stop=stop,
             head_lambda=lam, seed_div=K)
    with open(f"{OUT}/xai.txt", "w") as f:                  # read by the encrypted driver
        f.write(f"stop {stop}\n")
    print(f"XAI: transposed weights for {len(blocks)} blocks (backward to the output of stage {stop}), "
          f"gradient scales from {len(paths)} image(s), margin {margin}, "
          f"{'polynomial (deg ' + str(degree) + ')' if degree > 0 else 'exact'} network; head-row factors "
          + " ".join(f"{v:.2f}" for v in lam)
          + f"; seed divisor {K:g} (largest calibration gradient {gtop:.1f} -> {gtop / K:.1f})")
    return ok


def check_transposed(stem, Wt, H):
    """Packed replay of a transposed 3x3 convolution against torch.conv_transpose2d."""
    np.random.seed(5)
    C = Wt.shape[0]
    g = np.random.randn(C, H, H) * 0.3
    got = fhe_conv(g.reshape(-1), stem, C, C, H, H)[0].reshape(C, H, H)
    ref = torch.nn.functional.conv_transpose2d(torch.from_numpy(g)[None],
                                               torch.from_numpy(np.asarray(Wt, dtype=np.float64)),
                                               padding=1)[0].numpy()
    d = np.abs(got - ref).max()
    print(f"  {stem:22s} transposed      max|diff| = {d:.2e}  {'OK' if d < 1e-9 else 'FAIL'}")
    return d < 1e-9


def check_down_transposed(name, W1, Wd, W, C):
    """Replay of a downsampling block's transposed path: expand the WxW gradient into the even positions
    of 2Wx2W blocks, apply conv1T per half and add the expanded transposed shortcut."""
    np.random.seed(6)
    Cp, Wp = C // 2, 2 * W
    gz1 = np.random.randn(C, W, W) * 0.3
    gz2 = np.random.randn(C, W, W) * 0.3
    def expand(g):                                           # Cp channels of WxW -> 2Wx2W
        e = np.zeros((Cp, Wp, Wp)); e[:, ::2, ::2] = g
        return e.reshape(-1)
    got = np.zeros(Cp * Wp * Wp)
    for h in range(2):
        got += fhe_conv(expand(gz1[Cp * h:Cp * (h + 1)]), f"{name}-conv1T-h{h}", Cp, Cp, Wp, Wp)[0]
    q = fhe_conv(gz2.reshape(-1), f"{name}dxT", C, C, W, W)[0].reshape(C, W, W)
    got += expand(q[:Cp])
    T = torch.nn.functional.conv_transpose2d
    f64 = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float64))
    ref = (T(f64(gz1)[None], f64(W1), stride=2, padding=1, output_padding=1)
           + T(f64(gz2)[None], f64(Wd), stride=2, output_padding=1))[0].numpy()
    d = np.abs(got.reshape(Cp, Wp, Wp) - ref).max()
    print(f"  {name + ' (down) T':22s} stride-2 transposed max|diff| = {d:.2e}  {'OK' if d < 1e-9 else 'FAIL'}")
    return d < 1e-9


def main():
    global CKPT, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="PyTorch checkpoint with a 'state_dict' entry")
    ap.add_argument("--out", default="weights_s128", help="output directory for the weight files")
    ap.add_argument("--calib-dir", default=f"{CXR14}/images",
                    help="directory of the calibration images")
    ap.add_argument("--calib-list", default=f"{CXR14}/train_val_list.txt",
                    help="image names to sample from (training split only)")
    ap.add_argument("--calib-n", type=int, default=1024, help="number of calibration images")
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument("--calib-images", nargs="*", help="explicit calibration images (overrides the list)")
    ap.add_argument("--margin", type=float, default=1.6, help="scale = 1 / (margin * max|z|)")
    ap.add_argument("--per-layer", action="store_true", help="one scale per ReLU instead of per channel")
    ap.add_argument("--skip-check", action="store_true", help="do not replay the packed convolutions")
    ap.add_argument("--no-xai", action="store_true", help="skip the encrypted Grad-CAM / Layer-CAM weights")
    ap.add_argument("--xai-margin", type=float, default=1.6,
                    help="margin of the gradient scales (1.6: no overflow on 2000 test images x 14 findings)")
    ap.add_argument("--xai-stop", type=int, default=1, choices=(1, 2),
                    help="the backward pass reaches the output of this stage (1 also covers 2)")
    ap.add_argument("--xai-calib-images", nargs="*",
                    help="images for the gradient scales (default: the calibration sample)")
    ap.add_argument("--xai-calib-degree", type=int, default=119,
                    help="ReLU degree of the polynomial network the gradient scales are measured in "
                         "(the encrypted default, 119); 0 measures them in the exact network")
    args = ap.parse_args()
    CKPT, OUT = args.ckpt, args.out

    os.makedirs(OUT, exist_ok=True)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    n = ck.get("config", {}).get("stage_blocks", [3])[0]
    m = ResNet20(num_classes=14, stem="stride2", blocks=n)
    m.load_state_dict(ck["state_dict"])
    m.eval()

    S = relu_scales(m, calibration_paths(args), args.margin, args.per_layer)
    jobs, shortcuts = build_jobs(m, n, S)
    print(f"ResNet-{6 * n + 2}: generating {len(jobs)} convs into {OUT}/ ...")
    ok = True
    for stem, conv, bn, H, W, down, is1x1, sin, sout in jobs:
        Cout, Cin = export_conv(stem, conv, bn, H, W, down, is1x1, sin, sout)
        if not args.skip_check:
            ok &= check(stem, conv, bn, H, W, Cin, Cout, down, is1x1, sin, sout)
    for name, w, r in shortcuts:
        wcsv(f"{OUT}/{name}-shortcut.bin", np.repeat(r, w * w))

    W = m.fc.weight.detach().numpy() / S[-1][None, :]           # undo the last ReLU's scale
    NC, inf = W.shape
    flat = np.zeros(inf * NC)
    for i in range(inf):
        for c in range(NC):
            flat[i * NC + c] = W[c, i]
    wcsv(f"{OUT}/fc.bin", flat)
    wcsv(f"{OUT}/fc-bias.bin", m.fc.bias.detach().numpy())
    print(f"FC {inf}->{NC} written.")
    export_stem(m, S[0])
    if not args.skip_check:
        ok &= check_stem(m, S[0])
        ok &= check_folding(m, S, torch.stack([load_image(p) for p in calibration_paths(args)[:8]]))
        print(f"ALL {len(jobs) + 1} CONVS + FOLDING VALIDATED" if ok else "SOME CHECKS FAILED")

    if not args.no_xai:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        gpaths = args.xai_calib_images or calibration_paths(args)
        ok &= export_xai(m, n, S, gpaths, args.xai_margin, dev, not args.skip_check, args.xai_stop,
                         args.xai_calib_degree)
        print("XAI WEIGHTS VALIDATED" if ok else "SOME XAI CHECKS FAILED")

    with open(f"{OUT}/net.txt", "w") as f:
        f.write(f"blocks {n}\n")


if __name__ == "__main__":
    main()
