#!/bin/bash
# Distribution shift: the ChestX-ray14 networks and scales on the MIMIC-CXR test split.
source "$(dirname "$0")/common.sh"
mkdir -p xai_out/mimic
[ -f "${HEXAI_MIMIC_PNG:-data/mimic-cxr-png}/test_frontal.csv" ] || python tools/mimic_convert.py | tee xai_out/mimic/convert.log
python tools/mimic_eval.py --depths $DEPTHS --device $DEVICE --out xai_out/mimic/eval | tee xai_out/mimic/eval.log
python tools/scaling_compare.py --depths $DEPTHS --device $DEVICE --mimic --out xai_out/mimic/scaling_compare | tee xai_out/mimic/scaling_compare.log
