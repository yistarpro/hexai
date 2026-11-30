"""MIMIC-CXR test split: frontal DICOMs to 8-bit PNGs in the form of the ChestX-ray14 images.

Each DICOM is windowed with its VOI LUT (or window centre / width), inverted if MONOCHROME1, scaled to
0..255 and resized to 1024 x 1024 grayscale, the size of the ChestX-ray14 PNGs; load_image then gives
the same 128 x 128 [0, 1] input as for ChestX-ray14. Only frontal views (PA, AP) of the official test
split are converted. The list of converted images, with the CheXpert labels of their study, is written
to <out>/test_frontal.csv.

Usage (from the repository root):
    python tools/mimic_convert.py
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import MIMIC_DICOM as DICOM, MIMIC_JPG as META, MIMIC_PNG


def dicom_path(row):
    s, st = str(row.subject_id), str(row.study_id)
    return f"{DICOM}/p{s[:2]}/p{s}/s{st}/{row.dicom_id}.dcm"


def convert(args):
    src, dst = args
    if os.path.exists(dst):
        return dst, "cached"
    import pydicom
    from pydicom.pixels import apply_voi_lut
    from PIL import Image
    try:
        ds = pydicom.dcmread(src)
        x = apply_voi_lut(ds.pixel_array, ds).astype(np.float64)
        if ds.PhotometricInterpretation == "MONOCHROME1":
            x = x.max() - x
        x = (x - x.min()) / max(x.max() - x.min(), 1e-12)
        im = Image.fromarray((x * 255).round().astype(np.uint8), "L").resize((1024, 1024), Image.BICUBIC)
        im.save(dst)
        return dst, "ok"
    except Exception as e:
        return dst, f"error {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=MIMIC_PNG)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(f"{args.out}/test", exist_ok=True)

    split = pd.read_csv(f"{META}/mimic-cxr-2.0.0-split.csv.gz")
    meta = pd.read_csv(f"{META}/mimic-cxr-2.0.0-metadata.csv.gz", usecols=["dicom_id", "ViewPosition"])
    lab = pd.read_csv(f"{META}/mimic-cxr-2.0.0-chexpert.csv.gz")
    t = split[split.split == "test"].merge(meta, on="dicom_id")
    t = t[t.ViewPosition.isin(["PA", "AP"])].merge(lab, on=["subject_id", "study_id"], how="left")
    t = t.sort_values("dicom_id").reset_index(drop=True)

    jobs = [(dicom_path(r), f"{args.out}/test/{r.dicom_id}.png") for r in t.itertuples()]
    status = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (dst, st) in enumerate(ex.map(convert, jobs, chunksize=8)):
            status[os.path.basename(dst)[:-4]] = st
            if st.startswith("error"):
                print(dst, st, flush=True)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    t["status"] = t.dicom_id.map(status)
    t.to_csv(f"{args.out}/test_frontal.csv", index=False)
    print(f"{(t.status != 'cached').sum()} converted, {t.status.str.startswith('error').sum()} errors; "
          f"wrote {args.out}/test_frontal.csv ({len(t)} images)")


if __name__ == "__main__":
    main()
