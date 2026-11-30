"""Data, checkpoint, and weight locations, read from the environment (see config/paths.sh).

Every tool imports its paths from here. A variable that is not set falls back to a folder under
data/ in the repository root.

  HEXAI_CXR14        ChestX-ray14: images/ (1024x1024 PNGs), images_256/ (tools/resize_cxr14.py),
                     Data_Entry_2017_v2020.csv, BBox_List_2017.csv, train_val_list.txt, test_list.txt
  HEXAI_MIMIC_DICOM  MIMIC-CXR (DICOM): the files/ folder
  HEXAI_MIMIC_JPG    MIMIC-CXR-JPG: split, metadata, CheXpert, and radiologist label files
  HEXAI_MIMIC_PNG    output of tools/mimic_convert.py
  HEXAI_CKPT         trained checkpoints, resnet{d}_cifar_stride2_s128_cxr14.pth
  HEXAI_WEIGHTS      exported weights, weights_r{d}/ and schemes/
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(name, default):
    return os.environ.get(name, os.path.join(ROOT, "data", default))


CXR14 = _env("HEXAI_CXR14", "chestxray14")
MIMIC_DICOM = _env("HEXAI_MIMIC_DICOM", "mimic-cxr/files")
MIMIC_JPG = _env("HEXAI_MIMIC_JPG", "mimic-cxr-jpg")
MIMIC_PNG = _env("HEXAI_MIMIC_PNG", "mimic-cxr-png")
CKPT_DIR = _env("HEXAI_CKPT", "checkpoints")
WEIGHTS_DIR = _env("HEXAI_WEIGHTS", "weights")

CKPT = os.path.join(CKPT_DIR, "resnet{d}_cifar_stride2_s128_cxr14.pth")
WEIGHTS = os.path.join(WEIGHTS_DIR, "weights_r{d}")
SCHEMES = os.path.join(WEIGHTS_DIR, "schemes")
