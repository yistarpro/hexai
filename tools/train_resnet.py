"""Train ResNet-20, 32, 44, or 56 on ChestX-ray14 (14 findings, multi-label) for the encrypted pipeline.

The networks share the shape of tools/resnet20_train.py (stride-2 initial layer, three stages of
widths 16, 32, 64, 128x128 RGB input in [0, 1], no normalization) and differ only in the number of
residual blocks per stage, n = (depth - 2) / 6. They are trained with plain ReLU: binary
cross-entropy weighted by the positive rate of each finding, SGD with momentum 0.9, learning rate 0.1
on a cosine schedule over 20 epochs, batch size 64, weight decay 1e-4. The split is the official
patient-disjoint one, with 10% of the train_val patients held out for validation; the checkpoint with
the highest validation macro-AUC is kept and evaluated on the official test set.

Usage (from the repository root; images_256/ from tools/resize_cxr14.py):
    python tools/train_resnet.py --depth 20 --out $HEXAI_CKPT/resnet20_cifar_stride2_s128_cxr14.pth
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet20_train import (
    PATHOLOGIES, NUM_CLASSES, ResNet20, ChestXray14, patient_level_split,
    compute_pos_weight, run_epoch, filter_existing_images,
)
from paths import CXR14


def official_split(df, split_dir, val_frac=0.10, seed=0):
    """NIH's official train_val / test split (patient-disjoint by construction).
    NIH does not define a validation set, so a patient-level one is carved out of train_val.
    Returns (train_df, val_df, test_df)."""
    def read_list(name):
        with open(os.path.join(split_dir, name)) as f:
            return {ln.strip() for ln in f if ln.strip()}
    train_val_names = read_list("train_val_list.txt")
    test_names = read_list("test_list.txt")
    tv_df = df[df["Image Index"].isin(train_val_names)].copy()
    test_df = df[df["Image Index"].isin(test_names)].copy()
    train_df, val_df = patient_level_split(tv_df, val_frac=val_frac, seed=seed)
    return train_df, val_df, test_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, choices=[20, 32, 44, 56], required=True)
    ap.add_argument("--images_dir", default=f"{CXR14}/images_256")
    ap.add_argument("--data_csv", default=f"{CXR14}/Data_Entry_2017_v2020.csv")
    ap.add_argument("--split_dir", default=CXR14, help="holds train_val_list.txt and test_list.txt")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = filter_existing_images(pd.read_csv(args.data_csv), args.images_dir)
    train_df, val_df, test_df = official_split(df, args.split_dir, val_frac=args.val_frac, seed=args.seed)
    print(f"OFFICIAL split: train={len(train_df)} val={len(val_df)} test={len(test_df)}  model=resnet{args.depth}")

    def loader(d, train):
        return DataLoader(ChestXray14(d, args.images_dir, args.size, train, None),
                          batch_size=args.batch_size, shuffle=train,
                          num_workers=args.workers, pin_memory=True)
    train_ld, val_ld = loader(train_df, True), loader(val_df, False)

    n = (args.depth - 2) // 6
    model = ResNet20(num_classes=NUM_CLASSES, stem="stride2", blocks=n).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=compute_pos_weight(train_df).to(device))
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    config_path = args.out.replace(".pth", "_config.json")
    best = -1.0
    for epoch in range(args.epochs):
        tr_loss, tr_auc = run_epoch(model, train_ld, criterion, optimizer, device, True)
        va_loss, va_auc = run_epoch(model, val_ld, criterion, optimizer, device, False)
        scheduler.step()
        print(f"epoch {epoch:02d}  train {tr_loss:.4f}/{tr_auc:.4f}  val {va_loss:.4f}/{va_auc:.4f}")
        if va_auc > best:
            best = va_auc
            config = {
                "arch": f"resnet{args.depth}", "variant": "cifar",
                "pretrained": False, "num_classes": NUM_CLASSES,
                "pathologies": PATHOLOGIES, "input_size": args.size,
                "stem": "stride2",
                "block": "basic",
                "stage_blocks": [n, n, n],
                "split": "official",
                "stem_pool": "none",
                "val_auc": round(float(best), 4),
            }
            torch.save({"state_dict": model.state_dict(), "config": config}, args.out)
            with open(config_path, "w") as f:
                json.dump(config, f, indent=2)
            print(f"  saved {args.out} (val auc {best:.4f})")
    print(f"done. best val macro-AUC = {best:.4f}")

    ckpt = torch.load(args.out, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    _, test_auc = run_epoch(model, loader(test_df, False), criterion, None, device, False)
    print(f"TEST macro-AUC = {test_auc:.4f}  (official test set, n={len(test_df)})")
    ckpt["config"]["test_auc"] = round(float(test_auc), 4)
    torch.save(ckpt, args.out)
    with open(config_path, "w") as f:
        json.dump(ckpt["config"], f, indent=2)


if __name__ == "__main__":
    main()
