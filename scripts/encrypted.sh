#!/bin/bash
# Encrypted classification and Layer-CAM, the seven runs of the paper (network:image:finding index).
# Needs the build (build/) and the context and keys (keys_er20/, see the README). Each run prints the
# bootstraps and runtime of both rounds and writes the decrypted maps to xai_out/; xai_reference.py
# then compares them with the plaintext simulation and the plain network.
source "$(dirname "$0")/common.sh"
JOBS=${JOBS:-"20:cxr:2 32:cxr:2 44:cxr:2 56:cxr:2 44:00022961_000:13 56:00005986_009:13 56:00004534_008:1"}
mkdir -p xai_out/encrypted
for job in $JOBS; do
  IFS=: read d img cls <<< "$job"
  log=xai_out/encrypted/r${d}_${img}_c$cls.log
  (cd build && ./LowMemoryFHEResNet20 load_keys 5 s128 weights "$W/weights_r$d" input inputs/$img.png xai $cls) > $log 2>&1
  {
    echo "== ResNet-$d $img finding $cls: $(sed 's/\x1b\[[0-9;]*m//g' $log | grep -E 'evaluation took|TOTAL BOOT|XAI round 2 took|XAI BOOTSTRAPS' | tr '\n' ' ')"
    python tools/xai_reference.py --ckpt "$(ckpt $d)" --weights "$W/weights_r$d" \
      --image inputs/$img.png --cls $cls --maps xai_out/r${d}_d119_c${cls}_$img 2>&1 | grep -v -i warn
  } | tee -a xai_out/encrypted/SUMMARY.txt
done
python tools/enc_logits.py xai_out/encrypted/r*.log 2>&1 | grep -v -i warn | tee xai_out/encrypted/logits.txt
