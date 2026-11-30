# Encrypted ResNet and Layer-CAM on 128x128 chest radiographs under CKKS

Encrypted classification and encrypted Layer-CAM explanations for ResNet-20, 32, 44, and 56 on
128x128 chest radiographs (ChestX-ray14, 14 findings) with the CKKS scheme in OpenFHE. The server
evaluates the network and the backward pass of the explanation on the encrypted image; the client
decrypts the logits and the class activation maps at the block inputs and fuses the maps.

The encrypted network extends [LowMemoryFHEResNet20](https://github.com/narger-ef/LowMemoryFHEResNet20)
by Lorenzo Rovida and Alberto Leporati (MIT License), which evaluates ResNet-20 on 32x32 CIFAR-10 images.

## What differs from the baseline

- **Larger inputs.** A 128x128 input with a stride-2 initial layer. The client packs the input in
  polyphase form (four components per channel by pixel parity), so the initial layer runs as an
  ordinary convolution at 64x64 with no masking or compaction.
- **Compaction before merge.** In a downsampling block whose stage fills more than half a
  ciphertext, the two halves of the convolution output are compacted before they are merged.
- **Conditional bootstrapping.** A depth check before each segment of the network refreshes the
  ciphertext only when the next segment would exhaust the remaining levels.
- **Scaling per channel.** The input of each ReLU is scaled into [-1, 1] by one factor per channel,
  1 / (1.6 max|z|) over 1024 training images, folded into the preceding weights.
- **Encrypted Layer-CAM.** A second round evaluates the backward pass from the logit of the
  requested finding to the output of stage 1, with the derivative of the polynomial ReLU, a
  polynomial rectification of the gradient with its own scales, and head-row factors, and returns
  the Layer-CAM map at the input of every block it crosses.

## Parameters

Ring dimension 2^17 (65536 slots), 47-bit scaling factor, 48-bit first modulus, multiplicative
depth 53, bootstrapping level budget {4,4} with two-round bootstrapping (Meta-BTS,
`EvalBootstrap(ct, 2, 10)`), hybrid key switching with three digits, sparse ternary secret,
degree-119 Chebyshev interpolant of ReLU. log2 QP = 3439.

## Requirements

- OpenFHE v1.2.3, installed (`find_package(OpenFHE)` must succeed)
- A C++17 compiler. Use the same compiler for every build that shares a `keys_er20/` folder:
  serialized keys written by one compiler's build may not load in another's.
- Python 3 with PyTorch, NumPy, pandas, scikit-learn, SciPy, Pillow, and pydicom (MIMIC-CXR only)
- Memory: the 143 rotation keys take 62 GB, and key generation peaks at
  154 GB of resident memory, so an encrypted run needs more than that; a GPU for training and the
  plaintext evaluations

## Data

- **ChestX-ray14** ([NIH](https://nihcc.app.box.com/v/ChestXray-NIHCC)): `images/` (all 112,120
  PNGs in one folder), `Data_Entry_2017_v2020.csv`, `BBox_List_2017.csv`, `train_val_list.txt`,
  `test_list.txt`.
- **MIMIC-CXR** ([PhysioNet](https://physionet.org/content/mimic-cxr/), DICOM) and **MIMIC-CXR-JPG**
  ([PhysioNet](https://physionet.org/content/mimic-cxr-jpg/), for the split, metadata, CheXpert labels,
  and the radiologist labels of the test set). Both require PhysioNet credentialed access. Only the
  test split is used.

Set the locations in `config/paths.sh` and source it before running anything:

```bash
source config/paths.sh
```

Unset variables fall back to `data/chestxray14`, `data/mimic-cxr/files`, `data/mimic-cxr-jpg`,
`data/mimic-cxr-png`, `data/checkpoints`, and `data/weights` in the repository root.

## Reproducing the experiments

All commands run from the repository root. `DEVICE` (default `cuda:0`) selects the GPU and
`DEPTHS` (default `20 32 44 56`) the networks.

```bash
# 1. Build
mkdir build && cd build && cmake .. && make -j && cd ..

# 2. Train the four networks with plain ReLU (writes $HEXAI_CKPT/resnet{d}_cifar_stride2_s128_cxr14.pth)
scripts/train.sh

# 3. Export the server's weights at margin 1.6 (writes $HEXAI_WEIGHTS/weights_r{d}/, several GB each)
scripts/export.sh

# 4. CKKS context and the public, secret, and multiplication keys (written to keys_er20/)
mkdir keys_er20 && (cd build && ./gen_er20_context)

# 5. Encrypted runs: classification and Layer-CAM, seven pairs of image and finding
scripts/encrypted.sh

# 6. Plaintext simulation of the polynomial network
scripts/eval_classification.sh   # classification, scaling granularity (test and validation)
scripts/eval_maps.sh             # map fidelity, ablations, localization, map sweeps per scaling scheme
scripts/eval_shift.sh            # MIMIC-CXR (converts the DICOMs on first use)
```

Rotation and bootstrapping keys are generated on the fly at the start of each encrypted run;
nothing beyond `keys_er20/` is serialized. A single run is

```bash
cd build && ./LowMemoryFHEResNet20 load_keys 5 s128 weights $HEXAI_WEIGHTS/weights_r20 input inputs/cxr.png xai 2
```

where `xai c` requests the explanation for finding index `c` (`xai top` for the highest logit).
Relative paths are taken from the repository root. Setting `DBG_S128=1` decrypts after every
convolution and activation and prints the largest slot value, which localizes a faulty layer; it
needs the secret key and slows the run, so leave it unset for timing.

The encrypted logits equal the plaintext simulation of the polynomial network to CKKS error
(`tools/enc_logits.py`), so the scripts of step 6 measure the approximation error of the polynomial
network on the full test sets in that simulation.

### Where each result comes from

All outputs go to `xai_out/`.

| Result in the paper | Script | Output |
|---|---|---|
| Encrypted ResNet: plain vs polynomial classification, failures | `eval_classification.sh` | `scaling_compare.log` (per channel, mu 1.6), `poly_auc.log` |
| Encrypted ResNet: encrypted vs simulated logits | `encrypted.sh` | `encrypted/logits.txt` |
| Encrypted ResNet and encrypted runs: bootstraps, runtime | `encrypted.sh` | `encrypted/SUMMARY.txt` |
| Encrypted runs: encrypted vs simulated maps, fused vs plain | `encrypted.sh` | `encrypted/SUMMARY.txt` |
| Map fidelity and ablations of the corrections | `eval_maps.sh` | `fidelity_table.txt` |
| Largest scaled gradient on 2,000 test images x 14 findings | `eval_maps.sh` | `grad_relu/r{d}_m16.log` |
| Localization (pointing game, energy in box, McNemar test) | `eval_maps.sh` | `localization.log` |
| Scaling granularity: failures, logit difference, sign agreement | `eval_classification.sh` | `scaling_compare.log`, `val_scaling_compare.log` |
| Scaling granularity and map fidelity | `eval_maps.sh` | `schemes/<scheme>/table.txt`, `schemes/<scheme>/grad_r{d}.log` |
| MIMIC-CXR | `eval_shift.sh` | `mimic/eval.log`, `mimic/scaling_compare.log` |

`tools/range_report.py` summarizes the stored range sweeps (`xai_out/range_sweep/r{d}.npz`) per
activation; it is a diagnostic and does not produce a number in the paper.

## Layout

```
src/       encrypted network (FHEController) and driver (main.cpp)
tools/     training, weight export, context generation, plaintext simulation and evaluation
scripts/   the steps above
config/    data locations
inputs/    the radiographs of the encrypted runs (ChestX-ray14) and the CIFAR-10 samples of the baseline
```

## License

MIT; see [LICENSE](LICENSE). The baseline code is copyright (c) 2023 Lorenzo Rovida.
