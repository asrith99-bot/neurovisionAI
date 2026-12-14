"""Evaluate a 2D checkpoint at SLICE + PATIENT level.

  python evaluate_2d.py --checkpoint outputs/vit2d/best.pt --data /path/to/oasis_root --split test

Saves metrics_2d.json + confusion_slice.png + confusion_patient.png + patient_probs.csv.
Requires: torch, sklearn, matplotlib.
"""

from __future__ import annotations

import argparse, csv, json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix)

from dataset_2d import SliceDataset, attach_patients, discover_slices
from train_2d import build_vit2d, patient_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--meta", default="")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    label_map, risk_map = ckpt["label_map"], ckpt.get("risk_map")
    model = build_vit2d(len(label_map), ckpt.get("img_size", 224), pretrained=False)
    model.load_state_dict(ckpt["state"]); model.eval()

    items, _ = discover_slices(args.data, args.split)
    items = attach_patients(items, args.meta or None)
    loader = DataLoader(SliceDataset(items, train=False, img_size=ckpt.get("img_size", 224)),
                        batch_size=args.batch)
    r = patient_predict(model, loader, "cpu")
    out = Path(args.checkpoint).parent
    res = {}
    for key, (yt, yp, pr) in (("slice", r["slice"]), ("patient", r["patient"][:3])):
        acc = accuracy_score(yt, yp)
        pr_, rc_, f1_, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        try:
            auc = roc_auc_score(yt, pr, multi_class="ovr", average="macro")
        except ValueError:
            auc = float("nan")
        res[key] = {"n": len(yt), "acc": acc, "f1": f1_, "auc": auc,
                    "cm": confusion_matrix(yt, yp).tolist()}
        print(f"{key}: n={len(yt)} acc={acc:.3f} F1={f1_:.3f} AUC={auc:.3f}")
    res.update({"label_map": label_map, "risk_map": risk_map})
    (out / "metrics_2d.json").write_text(json.dumps(res, indent=2, default=float))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for key, cmap in (("slice", "Blues"), ("patient", "Greens")):
        plt.figure()
        plt.matshow(np.array(res[key]["cm"]), cmap=cmap)
        plt.title(f"{key} (acc {res[key]['acc']:.2f}, F1 {res[key]['f1']:.2f})")
        plt.xlabel("pred"); plt.ylabel("true")
        for (rr, cc), v in np.ndenumerate(np.array(res[key]["cm"])):
            plt.text(cc, rr, str(v), ha="center", va="center")
        plt.savefig(out / f"confusion_{key}.png", dpi=120)
        plt.close()
    yp, pp, prp, ids = r["patient"]
    with open(out / "patient_probs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "true", "pred"] + [f"P({c})" for c in label_map])
        for i, pid in enumerate(ids):
            w.writerow([pid, yp[i], pp[i], *np.round(prp[i], 4)])
    print(f"saved -> metrics_2d.json, confusion_*.png, patient_probs.csv")
    print("Screening only — NOT a medical diagnosis.")


if __name__ == "__main__":
    main()
