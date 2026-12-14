"""Train Stage-1 MRI model: --model cnn_baseline | vit | swin.

Example:
  python train.py --data /path/to/MRI_Dataset --model vit --epochs 50 --out outputs/vit
  python train.py --data /path/to/MRI_Dataset --model cnn_baseline --epochs 30 --out outputs/cnn
Requires: ../requirements-full.txt (torch).
"""

from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from preprocessing import PreprocessConfig
from dataset import MRIDataset, discover_files, patient_split, save_splits
from baseline_cnn import BaselineCNN3D
from vit_model import build_model


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="vit", choices=["cnn_baseline", "vit", "swin"])
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--risk-map", default="",
                    help='JSON e.g. \'{"Class_1":"LOW","Class_2":"MODERATE","Class_3":"HIGH"}\'')
    return ap.parse_args()


def run_epoch(model, loader, crit, opt, device, train: bool):
    model.train(train)
    tot, correct, loss_sum = 0, 0, 0.0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = crit(logits, y)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        tot += len(y)
    return loss_sum / tot, correct / tot


def main():
    a = get_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    items, label_map = discover_files(a.data)
    splits = patient_split(items, seed=a.seed)
    risk_map = json.loads(a.risk_map) if a.risk_map else None
    save_splits(splits, label_map, out / "splits.json", risk_map)

    n_cls = len(label_map)
    tr_cfg = PreprocessConfig(target_shape=(a.size,) * 3, augment=True, seed=a.seed)
    ev_cfg = PreprocessConfig(target_shape=(a.size,) * 3, augment=False)
    loaders = {k: DataLoader(MRIDataset(v, tr_cfg if k == "train" else ev_cfg),
                             batch_size=a.batch, shuffle=(k == "train"),
                             num_workers=a.workers)
               for k, v in splits.items()}

    if a.model == "cnn_baseline":
        model = BaselineCNN3D(num_classes=n_cls)
    elif a.model == "vit":
        model = CompactViT = build_model("vit", img_size=a.size, num_classes=n_cls)
    else:
        model = build_model("swin", img_size=a.size, num_classes=n_cls)
    model.to(device)
    print(f"model={a.model} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M device={device}")

    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best, hist = 0.0, []
    for ep in range(1, a.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], crit, opt, device, True)
        va_loss, va_acc = run_epoch(model, loaders["val"], crit, opt, device, False)
        sched.step()
        hist.append({"epoch": ep, "train_loss": tr_loss, "train_acc": tr_acc,
                     "val_loss": va_loss, "val_acc": va_acc, "lr": sched.get_last_lr()[0]})
        if va_acc > best:
            best = va_acc
            torch.save({"model": a.model, "label_map": label_map, "risk_map": risk_map,
                        "size": a.size, "state": model.state_dict()},
                       out / "best.pt")
        if ep % 5 == 0 or ep == 1:
            print(f"ep {ep:3d}/{a.epochs} loss {tr_loss:.3f}/{va_loss:.3f} "
                  f"acc {tr_acc:.3f}/{va_acc:.3f} best {best:.3f}")
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    print(f"done. best val acc={best:.3f} -> {out/'best.pt'}")


if __name__ == "__main__":
    main()
