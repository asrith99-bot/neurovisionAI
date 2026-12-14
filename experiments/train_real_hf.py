"""Experiment 3 (REAL data, CPU): CNN vs ViT on Falah/Alzheimer_MRI (HF mirror).

Dataset: 5,120 train + 1,280 test real brain-MRI slices, 4 classes
(Mild/Moderate/Non/VeryMild Demented). Trains the SAME SmallCNN vs TinyViT
harness as compare_2d.py and reports 4-class + risk-mapped (LOW/MOD/HIGH)
slice-level metrics.

CAVEATS (read before quoting numbers):
  1. No patient IDs in this mirror -> slice-level eval on the PROVIDED split
     (possible augmentation leakage across splits inflates absolute scores).
  2. Use for ARCHITECTURE COMPARISON (CNN vs ViT), not as final clinical numbers.
  3. Final numbers still require OASIS/ADNI with patient-level splits (Colab nb).

    python train_real_hf.py [--epochs 5] [--img 64] [--out real_out]

Requires: torch, datasets, pyarrow, PIL, sklearn, matplotlib.
"""

from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from compare_2d import SmallCNN, TinyViT

CLS4 = ["Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented"]
RISK_OF = {"Non_Demented": "LOW", "Very_Mild_Demented": "MODERATE",
           "Mild_Demented": "HIGH", "Moderate_Demented": "HIGH"}
RISK3 = ["LOW", "MODERATE", "HIGH"]


class HFSlices(Dataset):
    def __init__(self, hf_split, img_size=64, train=True):
        self.ds = hf_split
        self.img = img_size
        self.train = train
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        r = self.ds[i]
        img = r["image"].convert("RGB").resize((self.img, self.img))
        x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
        x = (x - self.mean) / self.std
        if self.train and np.random.rand() < 0.5:
            x = torch.flip(x, [2])
        return x, torch.tensor(r["label"], dtype=torch.long)


def train_model(make, n_cls, tr_ld, te_ld, epochs, lr=3e-4, seed=0, save_path=None, img=64):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make(n_cls=n_cls) if "n_cls" in make.__init__.__code__.co_varnames else make()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        tot, loss = 0, 0.0
        for x, y in tr_ld:
            opt.zero_grad()
            l = crit(model(x), y)
            l.backward(); opt.step()
            loss += l.item() * len(y); tot += len(y)
        print(f"      ep {ep+1}/{epochs} loss={loss/tot:.3f}", flush=True)
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for x, y in te_ld:
            probs.append(torch.softmax(model(x), 1).numpy())
            ys.append(y.numpy())
    if save_path:
        torch.save({"model": type(model).__name__, "n_cls": n_cls, "img": img,
                    "state": model.state_dict()}, save_path)
        print(f"      saved -> {save_path}", flush=True)
    return model, np.concatenate(ys), np.concatenate(probs)


def scores4(yt, prob, names):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, \
        roc_auc_score, confusion_matrix
    yp = prob.argmax(1)
    acc = accuracy_score(yt, yp)
    _, _, f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(yt, prob, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")
    return {"acc": float(acc), "f1": float(f1), "auc": float(auc),
            "cm": confusion_matrix(yt, yp).tolist(), "classes": names}


def to_risk(yt4, prob4):
    """Map 4-class -> 3-class risk by summing HIGH mass (Mild+Moderate)."""
    idx = {c: i for i, c in enumerate(CLS4)}
    prob3 = np.stack([prob4[:, idx["Non_Demented"]],
                      prob4[:, idx["Very_Mild_Demented"]],
                      prob4[:, idx["Mild_Demented"]] + prob4[:, idx["Moderate_Demented"]]], 1)
    yt3 = np.array([{"Non_Demented": 0, "Very_Mild_Demented": 1,
                     "Mild_Demented": 2, "Moderate_Demented": 2}[CLS4[t]] for t in yt4])
    return yt3, prob3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--img", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="real_out")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    print("[1/5] downloading Falah/Alzheimer_MRI (~28 MB)…")
    from datasets import load_dataset
    ds = load_dataset("Falah/Alzheimer_MRI")
    print(f"      train={len(ds['train'])} test={len(ds['test'])}")
    print(f"      sample: {ds['train'][0]['image'].size} mode={ds['train'][0]['image'].mode}")

    tr_ld = DataLoader(HFSlices(ds["train"], a.img, True), batch_size=a.batch, shuffle=True)
    te_ld = DataLoader(HFSlices(ds["test"], a.img, False), batch_size=a.batch)

    results = {}
    for name, make in (("cnn_baseline", SmallCNN), ("tiny_vit", TinyViT)):
        print(f"[2/5] training {name} ({a.epochs} epochs, CPU, img={a.img})…")
        n_params = sum(p.numel() for p in make(n_cls=4).parameters())
        _, yt, prob = train_model(make, 4, tr_ld, te_ld, a.epochs, a.lr,
                                   save_path=str(out / f"{name}.pt"), img=a.img)
        yt3, prob3 = to_risk(yt, prob)
        results[name] = {"params": n_params,
                         "slice_4class": scores4(yt, prob, CLS4),
                         "slice_risk_3class": scores4(yt3, prob3, RISK3)}
        r4, r3 = results[name]["slice_4class"], results[name]["slice_risk_3class"]
        print(f"      {name}: 4-class acc={r4['acc']:.3f} F1={r4['f1']:.3f} AUC={r4['auc']:.3f} | "
              f"RISK acc={r3['acc']:.3f} F1={r3['f1']:.3f} AUC={r3['auc']:.3f}")

    (out / "real_comparison.json").write_text(json.dumps(
        {"dataset": "Falah/Alzheimer_MRI (HF, 5120/1280, slice-level provided split)",
         "caveats": "no patient IDs; possible augmentation leakage; comparative use only",
         "risk_map": RISK_OF, "models": results}, indent=2))

    print("[3/5] plotting…")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(results)
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    for j, m in enumerate(("acc", "f1", "auc")):
        ax[0, j].bar(names, [results[n]["slice_4class"][m] for n in names],
                     color=["#4f6df5", "#2fbf71"])
        ax[0, j].set_title(f"4-class {m.upper()}"); ax[0, j].set_ylim(0, 1.05)
        ax[1, j].bar(names, [results[n]["slice_risk_3class"][m] for n in names],
                     color=["#4f6df5", "#2fbf71"])
        ax[1, j].set_title(f"RISK 3-class {m.upper()}"); ax[1, j].set_ylim(0, 1.05)
        for i, n in enumerate(names):
            ax[0, j].text(i, results[n]["slice_4class"][m] + 0.02,
                          f"{results[n]['slice_4class'][m]:.2f}", ha="center")
            ax[1, j].text(i, results[n]["slice_risk_3class"][m] + 0.02,
                          f"{results[n]['slice_risk_3class'][m]:.2f}", ha="center")
    plt.suptitle("CNN vs Tiny ViT — REAL MRI slices (Falah/Alzheimer_MRI, slice-level)")
    plt.tight_layout(); plt.savefig(out / "real_compare.png", dpi=120)

    # confusion matrices (risk level)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, n in enumerate(names):
        cm = np.array(results[n]["slice_risk_3class"]["cm"])
        ax[i].matshow(cm, cmap="Blues"); ax[i].set_title(f"{n} RISK cm")
        ax[i].set_xticks([0, 1, 2], RISK3); ax[i].set_yticks([0, 1, 2], RISK3)
        for (r_, c_), v_ in np.ndenumerate(cm):
            ax[i].text(c_, r_, str(v_), ha="center", va="center")
    plt.tight_layout(); plt.savefig(out / "real_confusion_risk.png", dpi=120)
    print(f"[4/5] saved -> real_comparison.json, real_compare.png, real_confusion_risk.png")
    print("[5/5] done. Screening only — NOT a medical diagnosis.")


if __name__ == "__main__":
    main()
