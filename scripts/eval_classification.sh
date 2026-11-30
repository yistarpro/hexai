#!/bin/bash
# Plaintext simulation of the polynomial network (its logits equal the decrypted ones to CKKS error):
# classification of the plain and the polynomial network on the ChestX-ray14 test set, and the
# comparison of scaling per channel, per layer, and per network on the test and validation sets.
source "$(dirname "$0")/common.sh"
mkdir -p xai_out
python tools/poly_auc.py --depths $DEPTHS --device $DEVICE --out xai_out/poly_auc | tee xai_out/poly_auc.log
python tools/scaling_compare.py --depths $DEPTHS --device $DEVICE --out xai_out/scaling_compare | tee xai_out/scaling_compare.log
python tools/scaling_compare.py --depths $DEPTHS --device $DEVICE --val --out xai_out/val_scaling_compare | tee xai_out/val_scaling_compare.log
