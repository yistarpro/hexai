"""
ResNet20 training for ChestX-ray14 (multi-label, 14 pathologies).

Design decisions locked in earlier in the project:
  * Multi-label head: 14 INDEPENDENT sigmoids -> BCEWithLogitsLoss (NOT softmax).
    This is what makes the FHE Grad-CAM selector-free: you choose which
    pathology to explain in plaintext, and its FC weight row is a fixed vector.
  * Input size configurable (default 128). 1024x1024 X-rays are downsampled.
  * Stem configurable via --stem {stride1,stride2}:
      stride2  -> halves spatial size immediately. Keeps every FHE layer inside
                  one ciphertext at N=2^17. Last-conv maps = 64 x (S/8) x (S/8).
      stride1  -> preserves size; sharper Grad-CAM but early layers overflow
                  one ciphertext (multi-ciphertext FHE work).
  * BatchNorm kept as normal nn.BatchNorm2d during training. The EXPORTER folds
    BN into the preceding conv (the repo's weight files are conv+BN merged).
  * Patient-level train/val split (ChestX-ray14 leaks badly under random split).
  * Class imbalance handled with pos_weight in BCEWithLogitsLoss.

This trains the PLAINTEXT source-of-truth model. resnet20_export.py converts
the saved checkpoint into the FHE circuit's weight format.

Expected data layout (NIH ChestX-ray14):
  --images_dir : folder containing all PNG images (images_*/images/*.png flattened)
  --data_csv   : Data_Entry_2017.csv  (columns incl. 'Image Index','Finding Labels','Patient ID')
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PATHOLOGIES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]
NUM_CLASSES = len(PATHOLOGIES)  # 14


# ----------------------------------------------------------------------
# Model: ResNet20 (CIFAR-style: 6n+2, n=3), parameterized stem + head.
# ----------------------------------------------------------------------
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = None
        if stride != 1 or in_planes != planes:
            # 1x1 conv on skip path to match dims (the "dx" right branch in the FHE repo)
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = torch.relu(out + identity)
        return out


class ResNet20(nn.Module):
    # `blocks` per stage gives the CIFAR 6n+2 family at the same 16/32/64 widths:
    # 3 -> ResNet20 (default), 5 -> ResNet32, 7 -> ResNet44, 9 -> ResNet56.
    def __init__(self, num_classes=NUM_CLASSES, stem="stride2", blocks=3):
        super().__init__()
        self.stem_mode = stem
        stem_stride = 2 if stem == "stride2" else 1
        # Stem: 3 -> 16. stride controls whether spatial size is halved up front.
        self.conv1 = nn.Conv2d(3, 16, 3, stride=stem_stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        self.layer1 = self._make_layer(16, 16, blocks=blocks, stride=1)
        self.layer2 = self._make_layer(16, 32, blocks=blocks, stride=2)
        self.layer3 = self._make_layer(32, 64, blocks=blocks, stride=2)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)   # 64 -> 14, one logit per pathology

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_planes, planes, blocks, stride):
        layers = [BasicBlock(in_planes, planes, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)            # <-- Grad-CAM target feature maps
        x = self.gap(x).flatten(1)
        return self.fc(x)             # raw logits (sigmoid applied in loss)


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------
class ChestXray14(Dataset):
    def __init__(self, df, images_dir, size, train=True, normalize=None):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.size = size
        self.train = train
        # normalize: optional (mean, std) 3-tuples for ImageNet-pretrained backbones.
        # The FHE-target models keep this None (raw [0,1] input, as the FHE circuit expects).
        self.normalize = None
        if normalize is not None:
            mean, std = normalize
            self.normalize = (torch.tensor(mean).view(3, 1, 1),
                              torch.tensor(std).view(3, 1, 1))

    def __len__(self):
        return len(self.df)

    def _label_vector(self, finding_labels):
        y = np.zeros(NUM_CLASSES, dtype=np.float32)
        if finding_labels and finding_labels != "No Finding":
            for lab in finding_labels.split("|"):
                lab = lab.strip().replace(" ", "_")
                if lab in PATHOLOGIES:
                    y[PATHOLOGIES.index(lab)] = 1.0
        return y

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = os.path.join(self.images_dir, row["Image Index"])
        img = Image.open(path).convert("RGB").resize((self.size, self.size))
        x = np.asarray(img, dtype=np.float32) / 255.0          # HWC in [0,1]
        x = torch.from_numpy(x).permute(2, 0, 1).contiguous()  # CHW
        if self.train and torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[2])                         # horizontal flip
        if self.normalize is not None:
            x = (x - self.normalize[0]) / self.normalize[1]
        y = torch.from_numpy(self._label_vector(row["Finding Labels"]))
        return x, y


def patient_level_split(df, val_frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    patients = df["Patient ID"].unique()
    rng.shuffle(patients)
    n_val = int(len(patients) * val_frac)
    val_patients = set(patients[:n_val])
    is_val = df["Patient ID"].isin(val_patients)
    return df[~is_val].copy(), df[is_val].copy()


def compute_pos_weight(df):
    """pos_weight[k] = (#neg / #pos) for pathology k -> upweights rare positives."""
    counts = np.zeros(NUM_CLASSES)
    n = len(df)
    for labels in df["Finding Labels"]:
        if labels and labels != "No Finding":
            for lab in labels.split("|"):
                lab = lab.strip().replace(" ", "_")
                if lab in PATHOLOGIES:
                    counts[PATHOLOGIES.index(lab)] += 1
    counts = np.clip(counts, 1, None)
    pos_weight = (n - counts) / counts
    return torch.tensor(pos_weight, dtype=torch.float32)


def filter_existing_images(df, images_dir):
    """Keep only rows whose image file is present on disk.
    Needed for partial downloads (the CSV lists all ~112k images, but you may
    have only fetched some of the 12 archives). Builds a set of on-disk names
    once (fast) instead of stat-ing every row."""
    import os
    present = {p for p in os.listdir(images_dir) if p.lower().endswith(".png")}
    before = len(df)
    df = df[df["Image Index"].isin(present)].reset_index(drop=True)
    after = len(df)
    print(f"image filter: {after}/{before} CSV rows have files on disk "
          f"({before - after} missing, dropped)")
    if after == 0:
        raise SystemExit(
            f"No CSV images found in {images_dir}. Check the path, or that the "
            f"download/resize step populated it.")
    return df


# ----------------------------------------------------------------------
# Train / eval
# ----------------------------------------------------------------------
def auc_macro(y_true, y_score):
    from sklearn.metrics import roc_auc_score
    aucs = []
    for k in range(NUM_CLASSES):
        if y_true[:, k].sum() > 0 and y_true[:, k].sum() < len(y_true):
            aucs.append(roc_auc_score(y_true[:, k], y_score[:, k]))
    return float(np.mean(aucs)) if aucs else float("nan")


def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train() if train else model.eval()
    total_loss, ys, ps = 0.0, [], []
    torch.set_grad_enabled(train)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * x.size(0)
        ys.append(y.detach().cpu().numpy())
        ps.append(torch.sigmoid(logits).detach().cpu().numpy())
    torch.set_grad_enabled(True)
    y_true = np.concatenate(ys)
    y_score = np.concatenate(ps)
    return total_loss / len(loader.dataset), auc_macro(y_true, y_score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--data_csv", required=True)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--stem", choices=["stride1", "stride2"], default="stride2")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="resnet20_chestxray14.pth")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(args.data_csv)
    df = filter_existing_images(df, args.images_dir)
    train_df, val_df = patient_level_split(df, seed=args.seed)
    print(f"train={len(train_df)}  val={len(val_df)}  "
          f"(patient-level, no overlap)")

    train_ds = ChestXray14(train_df, args.images_dir, args.size, train=True)
    val_ds = ChestXray14(val_df, args.images_dir, args.size, train=False)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, pin_memory=True)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    model = ResNet20(num_classes=NUM_CLASSES, stem=args.stem).to(device)
    pos_weight = compute_pos_weight(train_df).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    best_auc = -1.0
    for epoch in range(args.epochs):
        tr_loss, tr_auc = run_epoch(model, train_ld, criterion, optimizer, device, True)
        va_loss, va_auc = run_epoch(model, val_ld, criterion, optimizer, device, False)
        scheduler.step()
        print(f"epoch {epoch:02d}  train_loss {tr_loss:.4f} auc {tr_auc:.4f}  "
              f"| val_loss {va_loss:.4f} auc {va_auc:.4f}")
        if va_auc > best_auc:
            best_auc = va_auc
            # Save weights + the config the exporter needs to lay out files
            config = {
                "num_classes": NUM_CLASSES,
                "pathologies": PATHOLOGIES,
                "input_size": args.size,
                "stem": args.stem,
                "final_spatial": args.size // (8 if args.stem == "stride1" else 16),
                "final_channels": 64,
            }
            torch.save({"state_dict": model.state_dict(), "config": config}, args.out)
            with open(args.out.replace(".pth", "_config.json"), "w") as f:
                json.dump(config, f, indent=2)
            print(f"  saved {args.out} (val auc {best_auc:.4f})")

    print(f"done. best val macro-AUC = {best_auc:.4f}")


if __name__ == "__main__":
    main()
