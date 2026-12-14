"""Evaluate a Stage-1 checkpoint: Accuracy, Precision, Recall, F1, ROC-AUC + confusion matrix.

  python evaluate.py --checkpoint outputs/vit/best.pt --data /path/to/MRI_Dataset --split outputs/vit/splits.json

Saves metrics.json + confusion_matrix.png + probabilities.csv next to the checkpoint.
Requires: torch, sklearn, matplotlib.
"""

from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay)

from preprocessing import PreprocessConfig
from dataset import MRIDataset
from baseline_cnn import BaselineCNN3D
from vit_model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True, help="only used if --split missing")
    ap.add_argument("--split", default="", help="splits.json from training")
    ap.add_argument("--which", default="test", choices=["val", "test"])
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    size = ckpt.get("size", 128)
    label_map, risk_map = ckpt.get("label_map", {}), ckpt.get("risk_map")
    name = ckpt.get("model", "vit")
    model = BaselineCNN3D(num_classes=len(label_map)) if name == "cnn_baseline" \
        else build_model("swin" if name == "swin" else "vit", img_size=size,
                         num_classes=len(label_map))
    model.load_state_dict(ckpt["state"]); model.eval()

    if args.split:
        splits = json.loads(Path(args.split).read_text())["splits"]
        items = splits[args.which]
    else:  # fallback: all files (not recommended — use saved splits)
        from dataset import discover_files
        items, _ = discover_files(args.data)

    loader = DataLoader(MRIDataset(items, PreprocessConfig(target_shape=(size,) * 3)),
                        batch_size=args.batch)
    ys, ps, probs = [], [], []
    with torch.no_grad():
        for x, y, _ in loader:
            p = torch.softmax(model(x), 1).numpy()
            probs.append(p); ps.append(p.argmax(1)); ys.append(y.numpy())
    y, p, prob = np.concatenate(ys), np.concatenate(ps), np.concatenate(probs)
    acc = accuracy_score(y, p)
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y, prob, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(y, p).tolist()

    out = Path(args.checkpoint).parent
    inv = {v: k for k, v in label_map.items()} if label_map else {}
    metrics = {"model": name, "n": len(y), "split": args.which,
               "accuracy": acc, "precision_macro": prec, "recall_macro": rec,
               "f1_macro": f1, "roc_auc_macro": auc,
               "confusion_matrix": cm, "label_map": label_map, "risk_map": risk_map}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [inv.get(i, str(i)) for i in range(len(label_map))] or None
    ConfusionMatrixDisplay(np.array(cm), display_labels=labels).plot(cmap="Blues")
    plt.title(f"{name} — {args.which} (acc {acc:.2f}, F1 {f1:.2f})")
    plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=120)

    import csv
    with open(out / "probabilities.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "true", "pred"] + [f"P({inv.get(i, i)})" for i in range(prob.shape[1])])
        for it, t, pr, row in zip(items, y, p, prob):
            w.writerow([it.get("subject_id", ""), t, pr, *np.round(row, 4)])

    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"},
                     indent=2, default=float))
    print("confusion matrix:"); print(np.array(cm))
    print(f"saved -> {out/'metrics.json'}, confusion_matrix.png, probabilities.csv")
    print("NOTE: screening only — not a medical diagnosis.")


if __name__ == "__main__":
    main()
