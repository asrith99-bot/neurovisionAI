"""Experiment 4 (PRODUCTION training, CPU): best-accuracy MRI classifier.

Fixes vs Experiment 3: bigger images (96px), bigger models, 12 epochs,
class-weighted loss (Moderate has only 49 images!), stronger augmentation,
stratified val split + best-by-F1 checkpointing, cosine schedule.

Saves: prod_out/best_cnn.pt, prod_out/best_vit.pt (full hparams in ckpt),
prod_comparison.json, prod_compare.png, per-class tables incl. Mild-vs-Moderate.

    python train_production.py [--epochs 12] [--img 96] [--out prod_out]
"""

from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from compare_2d import BigCNN, SmallCNN, TinyViT

CLS4 = ["Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented"]
RISK_OF = {"Non_Demented": 0, "Very_Mild_Demented": 1,
           "Mild_Demented": 2, "Moderate_Demented": 2}
RISK3 = ["LOW", "MODERATE", "HIGH"]


def BigViT(n_cls=4, img=96):
    return TinyViT(n_cls=n_cls, img=img, patch=16, dim=192, depth=6, heads=6)


class HFSlices(Dataset):
    def __init__(self, hf_split, idx, img_size=96, train=True):
        self.ds = hf_split
        self.idx = idx
        self.img = img_size
        self.train = train
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        from PIL import Image
        r = self.ds[int(self.idx[i])]
        img = r["image"].convert("RGB")
        if self.train:
            import random
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            ang = random.uniform(-10, 10)
            img = img.rotate(ang)
        img = img.resize((self.img, self.img))
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        x = (x - self.mean) / self.std
        if self.train:  # brightness/contrast jitter
            x = x * float(np.random.uniform(0.9, 1.1)) + float(np.random.uniform(-0.05, 0.05))
        return x, torch.tensor(r["label"], dtype=torch.long)


@torch.no_grad()
def infer(model, loader):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x), 1).numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def train_best(make, hparams, tr_ld, va_ld, te_ld, weights, epochs, lr, seed, out, name):
    from sklearn.metrics import f1_score
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(weight=weights)
    best_f1, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        tot, loss = 0, 0.0
        for x, y in tr_ld:
            opt.zero_grad()
            l = crit(model(x), y)
            l.backward()
            opt.step()
            loss += l.item() * len(y)
            tot += len(y)
        sched.step()
        yv, pv = infer(model, va_ld)
        f1 = f1_score(yv, pv.argmax(1), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"      ep {ep+1:2d}/{epochs} loss={loss/tot:.3f} valF1={f1:.3f} best={best_f1:.3f}",
              flush=True)
    model.load_state_dict(best_state)
    torch.save({"model": type(model).__name__, "n_cls": 4, **hparams,
                "state": best_state}, out / f"{name}.pt")
    print(f"      saved -> {out/name}.pt (valF1={best_f1:.3f})")
    return model


def scores(yt, prob, names):
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support, roc_auc_score)
    yp = prob.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(yt, yp, zero_division=0)
    try:
        auc = roc_auc_score(yt, prob, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")
    return {"acc": float(accuracy_score(yt, yp)),
            "f1_macro": float(np.mean(f1)), "auc": float(auc),
            "per_class": {n: {"precision": round(float(pr[i]), 3),
                             "recall": round(float(rc[i]), 3),
                             "f1": round(float(f1[i]), 3)} for i, n in enumerate(names)},
            "cm": confusion_matrix(yt, yp).tolist(), "classes": names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--img", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="prod_out")
    ap.add_argument("--only", default="both", choices=["both", "cnn", "vit"])
    ap.add_argument("--oversample", action="store_true",
                    help="rare-class oversampling instead of weighted loss")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print("[1/5] loading data + stratified val split…")
    from datasets import load_dataset
    from sklearn.model_selection import train_test_split
    ds = load_dataset("Falah/Alzheimer_MRI")
    ytr_all = np.array(ds["train"]["label"])
    itr, iva = train_test_split(np.arange(len(ytr_all)), test_size=0.1,
                                random_state=a.seed, stratify=ytr_all)
    counts = np.bincount(ytr_all[itr], minlength=4)
    w = (1.0 / np.sqrt(counts))
    w = torch.tensor(w / w.mean(), dtype=torch.float32)
    print(f"      train={len(itr)} val={len(iva)} test={len(ds['test'])}")
    tr_ds = HFSlices(ds["train"], itr, a.img, True)
    if a.oversample:  # rare-class oversampling instead of weighted loss
        from torch.utils.data import WeightedRandomSampler
        sw = 1.0 / counts.astype(float)
        sampler = WeightedRandomSampler(sw[ytr_all[itr]], len(itr), replacement=True)
        tr_ld = DataLoader(tr_ds, batch_size=a.batch, sampler=sampler)
        w = None
        print(f"      class counts(train): {counts.tolist()} -> OVERSAMPLING rare classes")
    else:
        tr_ld = DataLoader(tr_ds, batch_size=a.batch, shuffle=True)
        print(f"      class counts(train): {counts.tolist()} -> loss weights: "
              f"{[round(float(x), 2) for x in w]}")
    va_ld = DataLoader(HFSlices(ds["train"], iva, a.img, False), batch_size=a.batch)
    te_ld = DataLoader(HFSlices(ds["test"], np.arange(len(ds["test"])), a.img, False),
                       batch_size=a.batch)

    hp_cnn = {"img": a.img}
    hp_vit = {"img": a.img, "patch": 16, "dim": 192, "depth": 6, "heads": 6}
    jobs = [("best_cnn", lambda: BigCNN(4), hp_cnn),
            ("best_vit", lambda: BigViT(4, a.img), hp_vit)]
    if a.only != "both":
        jobs = [j for j in jobs if a.only in j[0]]
    prev = out / "prod_comparison.json"
    results = json.loads(prev.read_text())["models"] if prev.exists() else {}
    for name, make, hp in jobs:
        print(f"[2/5] training {name} ({a.epochs} epochs, img={a.img})…")
        n_params = sum(p.numel() for p in make().parameters())
        print(f"      params={n_params/1e6:.2f}M")
        model = train_best(make, hp, tr_ld, va_ld, te_ld, w, a.epochs, a.lr,
                           a.seed, out, name)
        yt, prob = infer(model, te_ld)
        r4 = scores(yt, prob, CLS4)
        # risk mapping
        idx = {c: i for i, c in enumerate(CLS4)}
        prob3 = np.stack([prob[:, idx["Non_Demented"]],
                          prob[:, idx["Very_Mild_Demented"]],
                          prob[:, idx["Mild_Demented"]] + prob[:, idx["Moderate_Demented"]]], 1)
        yt3 = np.array([RISK_OF[CLS4[t]] for t in yt])
        r3 = scores(yt3, prob3, RISK3)
        # Mild-vs-Moderate binary subset (the user's key question)
        m = (yt == 0) | (yt == 1)
        yb = (yt[m] == 1).astype(int)
        pb = prob[m][:, 1] / (prob[m][:, 0] + prob[m][:, 1] + 1e-12)
        from sklearn.metrics import accuracy_score, roc_auc_score
        rbin = {"n": int(m.sum()), "acc": float(accuracy_score(yb, pb > 0.5)),
                "auc": float(roc_auc_score(yb, pb))}
        results[name] = {"params": n_params, "slice_4class": r4,
                         "slice_risk_3class": r3, "mild_vs_moderate": rbin}
        print(f"      {name}: 4class acc={r4['acc']:.3f} F1={r4['f1_macro']:.3f} "
              f"AUC={r4['auc']:.3f} | RISK F1={r3['f1_macro']:.3f} | "
              f"MildvMod acc={rbin['acc']:.3f} AUC={rbin['auc']:.3f} (n={rbin['n']})")

    (out / "prod_comparison.json").write_text(json.dumps(
        {"dataset": "Falah/Alzheimer_MRI (5120 train/1280 test, slice-level)",
         "caveats": "no patient IDs; comparative use; final=OASIS patient-level",
         "models": results}, indent=2))

    print("[3/5] plotting…")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(results)
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    for j, m in enumerate(("acc", "f1_macro", "auc")):
        ax[0, j].bar(names, [results[n]["slice_4class"][m] for n in names],
                     color=["#4f6df5", "#2fbf71"])
        ax[0, j].set_title(f"4-class {m}"); ax[0, j].set_ylim(0, 1.05)
        ax[1, j].bar(names, [results[n]["slice_risk_3class"][m] for n in names],
                     color=["#4f6df5", "#2fbf71"])
        ax[1, j].set_title(f"RISK {m}"); ax[1, j].set_ylim(0, 1.05)
        for i, n in enumerate(names):
            ax[0, j].text(i, results[n]["slice_4class"][m] + 0.02,
                          f"{results[n]['slice_4class'][m]:.2f}", ha="center")
            ax[1, j].text(i, results[n]["slice_risk_3class"][m] + 0.02,
                          f"{results[n]['slice_risk_3class'][m]:.2f}", ha="center")
    plt.suptitle("PROD: BigCNN vs BigViT — REAL MRI slices (class-balanced)")
    plt.tight_layout()
    plt.savefig(out / "prod_compare.png", dpi=120)
    print(f"[4/5] saved -> prod_comparison.json, prod_compare.png, best_*.pt")
    print("[5/5] done. Screening only — NOT a medical diagnosis.")


if __name__ == "__main__":
    main()
