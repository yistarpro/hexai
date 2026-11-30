# Data, checkpoint, and weight locations. Edit, then `source config/paths.sh` before running anything.
# Unset variables fall back to folders under data/ in the repository root (tools/paths.py).

export HEXAI_CXR14=/path/to/chestxray14            # images/, Data_Entry_2017_v2020.csv, BBox_List_2017.csv, *_list.txt
export HEXAI_MIMIC_DICOM=/path/to/mimic-cxr/files  # MIMIC-CXR 2.x (DICOM), the files/ folder
export HEXAI_MIMIC_JPG=/path/to/mimic-cxr-jpg      # MIMIC-CXR-JPG 2.x metadata and label files
export HEXAI_MIMIC_PNG=/path/to/mimic-cxr-png      # written by tools/mimic_convert.py
export HEXAI_CKPT=/path/to/checkpoints             # resnet{20,32,44,56}_cifar_stride2_s128_cxr14.pth
export HEXAI_WEIGHTS=/path/to/weights              # weights_r{20,32,44,56}/ and schemes/, several GB each
