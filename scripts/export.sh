#!/bin/bash
# Export the weights the server uses: packed convolutions, forward scales per channel at margin 1.6,
# and the weights of the encrypted Layer-CAM (gradient scales, head-row factors, seed divisor).
# Each export checks the packed layers against PyTorch and ends with "XAI WEIGHTS VALIDATED".
source "$(dirname "$0")/common.sh"
mkdir -p xai_out/export
for d in $DEPTHS; do
  python tools/export_s128_weights.py --ckpt "$(ckpt $d)" --out "$W/weights_r$d" --margin 1.6 \
    2>&1 | tee xai_out/export/r$d.log
done
