# Sourced by the other scripts: repository root, data locations, and the device for PyTorch.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CKPT=${HEXAI_CKPT:-data/checkpoints}
W=${HEXAI_WEIGHTS:-data/weights}
DEVICE=${DEVICE:-cuda:0}
DEPTHS=${DEPTHS:-"20 32 44 56"}
ckpt() { echo "$CKPT/resnet$1_cifar_stride2_s128_cxr14.pth"; }
