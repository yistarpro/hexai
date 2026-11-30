#!/bin/bash
# Plaintext simulation of the encrypted Layer-CAM: input ranges on 2,000 test images x 14 findings,
# fidelity to the plain network's maps on the 984 box pairs (with the ablations of the corrections),
# localization, and the same map sweeps for the coarser forward-scaling schemes.
source "$(dirname "$0")/common.sh"
mkdir -p xai_out/range_sweep xai_out/grad_relu xai_out/fidelity
for d in $DEPTHS; do
  python tools/range_sweep.py --ckpt "$(ckpt $d)" --weights "$W/weights_r$d" --device $DEVICE \
    --out xai_out/range_sweep/r$d > xai_out/range_sweep/r$d.log 2>&1
  python tools/grad_relu_options.py --ckpt "$(ckpt $d)" --weights "$W/weights_r$d" --device $DEVICE --margin 1.6 \
    --sweep xai_out/range_sweep/r$d.npz --out xai_out/grad_relu/r${d}_m16 > xai_out/grad_relu/r${d}_m16.log 2>&1
  python tools/fidelity_sweep.py --ckpt "$(ckpt $d)" --weights "$W/weights_r$d" --device $DEVICE \
    --out xai_out/fidelity/r$d > xai_out/fidelity/r$d.log 2>&1
done
python tools/fidelity_table.py --dir xai_out/grad_relu --depths $DEPTHS | tee xai_out/fidelity_table.txt
python tools/localization.py --depths $DEPTHS | tee xai_out/localization.log

# coarser forward scales (scales only; the gradient scales are recalibrated for each scheme)
python tools/scheme_scales.py --depths $DEPTHS --out "$W/schemes"
for s in layer_1.2 layer_1.5 layer_1.6 network_1.0; do
  O=xai_out/schemes/$s
  mkdir -p $O
  for d in $DEPTHS; do
    python tools/range_sweep.py --ckpt "$(ckpt $d)" --weights "$W/schemes/${s}_r$d" --device $DEVICE \
      --out $O/range_r$d > $O/range_r$d.log 2>&1
    python tools/grad_relu_options.py --ckpt "$(ckpt $d)" --weights "$W/schemes/${s}_r$d" --device $DEVICE --margin 1.6 \
      --sweep $O/range_r$d.npz --out $O/grad_r$d > $O/grad_r$d.log 2>&1
  done
  python tools/fidelity_table.py --dir $O --pattern "grad_r{d}.npz" --depths $DEPTHS | tee $O/table.txt
done
