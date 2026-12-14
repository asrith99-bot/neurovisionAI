"""Train 2D-slice ViT on OASIS Kaggle mirrors (Colab Free friendly).

Slice-level training, PATIENT-level evaluation (mean-prob pooling over slices).

  # Layout A (provided train/test + metadata):
  python train_2d.py --data /path/to/oasis_root --use-provided-splits \
      --train-meta oasis_train_patients_metadata.csv --test-meta oasis_test_patients_metadata.csv \
      --epochs 10 --out outputs/vit2d

  # Layout B (flat class dirs, auto patient split):
  python train_2d.py --data /path/to/ImagesOASIS --epochs 10 --out outputs/vit2d

Requires: torch, torchvision, timm (requirements-full.txt). GPU strongly advised.
"""

from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset_2d import (SliceDataset, attach_patients, discover_slices,
                        patient_split, DEFAULT_RISK_MAP_4TO3)


def build_vit2d(num_classes, img_size=224, pretrained=True):
    # Prefer timm (better pretrained zoo), fall back to torchvision.
    try:
        import timm  # type: ignore[import-not-found]
        m = timm.create_model("vit_base_patch16_224", pretrained=pretrained,
                              num_classes=num_classes, img_size=img_size)
        print("backbone: timm vit_base_patch16_224, pretrained=", pretrained)
        return m
    except Exception as e:
        print(f"timm unavailable ({e}); trying torchvision…")
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    w = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    m = vit_b_16(weights=w)
    m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    print("backbone: torchvision vit_b_16, pretrained=", pretrained)
    return m


def run_epoch(model, loader, crit, opt, device, train):
    model.train(train)
    tot, correct, loss = 0, 0, 0.0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            logits = model(x)
            l = crit(logits, y)
            if train:
                opt.zero_grad(); l.backward(); opt.step()
        loss += l.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        tot += len(y)
    return loss / tot, correct / tot


@torch.no_grad()
def patient_predict(model, loader, device):
    """Return per-slice probs + patient-pooled prediction."""
    model.eval()
    probs, ys, pids = [], [], []
    for x, y, pid in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
        ys.append(y.numpy()); pids.extend(list(pid))
    probs, ys = np.concatenate(probs), np.concatenate(ys)
    # pool: mean prob per patient, true label = majority vote of slice labels
    per: dict[str, list[int]] = {}
    for i, pid in enumerate(pids):
        per.setdefault(pid, []).append(i)
    y_pat, p_pat, prob_pat, ids = [], [], [], []
    for pid, idx in per.items():
        mp = probs[idx].mean(0)
        y_pat.append(int(np.bincount(ys[idx]).argmax()))
        p_pat.append(int(mp.argmax())); prob_pat.append(mp); ids.append(pid)
    return {"slice": (ys, probs.argmax(1), probs),
            "patient": (np.array(y_pat), np.array(p_pat), np.array(prob_pat), ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/vit2d")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--use-provided-splits", action="store_true")
    ap.add_argument("--train-meta", default="")
    ap.add_argument("--test-meta", default="")
    ap.add_argument("--pid-pattern", default=r"^([A-Za-z0-9]+_[A-Za-z0-9]+)")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.use_provided_splits:
        tr_items, classes = discover_slices(a.data, "train")
        te_items, _ = discover_slices(a.data, "test")
        tr_items = attach_patients(tr_items, a.train_meta or None, a.pid_pattern)
        te_items = attach_patients(te_items, a.test_meta or None, a.pid_pattern)
        # carve val from train patients
        parts = patient_split(tr_items, seed=a.seed, ratios=(0.85, 0.15, 0.0))
        splits = {"train": parts["train"], "val": parts["val"], "test": te_items}
    else:
        items, classes = discover_slices(a.data)
        items = attach_patients(items, a.train_meta or None, a.pid_pattern)
        splits = patient_split(items, seed=a.seed)

    label_map = {c: i for i, c in enumerate(classes)}
    risk_map = {c: DEFAULT_RISK_MAP_4TO3.get(c, c) for c in classes}
    print("classes:", label_map, "\nrisk_map:", risk_map)
    (out / "splits.json").write_text(json.dumps(
        {"label_map": label_map, "risk_map": risk_map,
         "n": {k: len(v) for k, v in splits.items()}}, indent=2))

    loaders = {k: DataLoader(SliceDataset(v, train=(k == "train"), img_size=a.img_size),
                             batch_size=a.batch, shuffle=(k == "train"),
                             num_workers=a.workers, pin_memory=(device == "cuda"))
               for k, v in splits.items() if len(v)}

    model = build_vit2d(len(classes), a.img_size, pretrained=not a.no_pretrained).to(device)
    print(f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M device={device}")

    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best, hist = 0.0, []
    for ep in range(1, a.epochs + 1):
        tr = run_epoch(model, loaders["train"], crit, opt, device, True)
        va = run_epoch(model, loaders["val"], crit, opt, device, False) if "val" in loaders else (0, 0)
        sched.step()
        r = patient_predict(model, loaders["val" if "val" in loaders else "train"], device)
        pat_acc = float((r["patient"][0] == r["patient"][1]).mean())
        hist.append({"epoch": ep, "train_loss": tr[0], "train_acc": tr[1],
                     "val_loss": va[0], "val_acc_slice": va[1], "val_acc_patient": pat_acc})
        if pat_acc >= best:
            best = pat_acc
            torch.save({"model": "vit2d", "label_map": label_map, "risk_map": risk_map,
                        "img_size": a.img_size, "state": model.state_dict()}, out / "best.pt")
        print(f"ep {ep:2d}/{a.epochs} loss {tr[0]:.3f}/{va[0]:.3f} "
              f"slice-acc {tr[1]:.3f}/{va[1]:.3f} patient-acc {pat_acc:.3f} best {best:.3f}")
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    print(f"done. best patient val acc={best:.3f} -> {out/'best.pt'}")


if __name__ == "__main__":
    main()
