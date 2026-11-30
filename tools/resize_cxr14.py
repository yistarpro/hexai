"""ChestX-ray14 training copy: every 1024x1024 PNG resized to 256x256 (PIL bilinear, grayscale).

Training reads this copy (images_256/), which makes data loading faster; the dataset class resizes
it further to 128x128. Evaluation reads the original images/ folder.

Usage (from the repository root):
    python tools/resize_cxr14.py
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import CXR14


def resize(args):
    src, dst = args
    if not os.path.exists(dst):
        Image.open(src).convert("L").resize((256, 256), Image.BILINEAR).save(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    src, dst = f"{CXR14}/images", f"{CXR14}/images_256"
    os.makedirs(dst, exist_ok=True)
    jobs = [(f"{src}/{n}", f"{dst}/{n}") for n in sorted(os.listdir(src)) if n.endswith(".png")]
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(resize, jobs, chunksize=256))
    print(f"{len(jobs)} images -> {dst}")


if __name__ == "__main__":
    main()
