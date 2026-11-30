#!/bin/bash
# Train ResNet-20, 32, 44, and 56 with plain ReLU (one after another; each takes a few hours on one GPU).
source "$(dirname "$0")/common.sh"
mkdir -p "$CKPT" xai_out/train
[ -d "${HEXAI_CXR14:-data/chestxray14}/images_256" ] || python tools/resize_cxr14.py
for d in $DEPTHS; do
  python tools/train_resnet.py --depth $d --out "$(ckpt $d)" | tee xai_out/train/r$d.log
done
