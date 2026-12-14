"""Experiment 1 (REAL training, CPU): small CNN vs tiny ViT on synthetic 2D slices.

Proves the comparison harness end-to-end: same patient-level splits, same eval
(slice + patient mean-pool), same metrics. Numbers here are SYNTHETIC (planted
signal) — rerun train_2d.py + a 2D CNN on real OASIS via the Colab notebook
for publishable numbers. Output: comparison.json + compare.png + per-model cm.

    python compare_2d.py [--epochs 6] [--out compare_out]

Requires: torch, torchvision, sklearn, matplotlib, PIL.
"""

from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent / "stage1_mri_vit"))
from demo_2d_synthetic import make_slice  # reuse the synthetic slice generator

CLASSES = ["NonDemented", "VeryMildDemented", "MildDemented"]


# ------------------------------------------------------------- tiny models (CPU)

class SmallCNN(nn.Module):
    def __init__(self, n_cls=3):
        super().__init__()
        def blk(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(3, 16), blk(16, 32), blk(32, 64),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.h = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
                               nn.Linear(64, n_cls))

    def forward(self, x):
        return self.h(self.f(x))


class TinyViT(nn.Module):
    def __init__(self, img=64, patch=16, dim=96, depth=3, heads=3, n_cls=3):
        super().__init__()
        assert img % patch == 0
        self.np = (img // patch) ** 2
        self.proj = nn.Conv2d(3, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 1 + self.np, dim))
        lyr = nn.TransformerEncoderLayer(dim, heads, dim * 4, 0.1, batch_first=True,
                                         activation="gelu")
        self.enc = nn.TransformerEncoder(lyr, depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_cls)

    def forward(self, x):
        t = self.proj(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(x), -1, -1), t], 1) + self.pos
        return self.head(self.norm(self.enc(t))[:, 0])


# ------------------------------------------------------------------ data / eval

class SliceTensors(Dataset):
    def __init__(self, X, y, pids, train=True):
        self.X = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
        # ImageNet-ish norm
        self.X = (self.X - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / \
                 torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.y = torch.tensor(y)
        self.pids = pids
        self.train = train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        if self.train and np.random.rand() < 0.5:
            x = torch.flip(x, [2])
        return x, self.y[i], self.pids[i]


def build_cohort(p_per_class=14, slices=6, size=64, seed=7):
    rng = np.random.default_rng(seed)
    pats = [(f"OAS1_{c:04d}{p:02d}", c) for c in range(3) for p in range(p_per_class)]
    rng.shuffle(pats)
    cut = int(len(pats) * 0.7)
    out = {}
    for name, rows in (("train", pats[:cut]), ("test", pats[cut:])):
        X, y, pids = [], [], []
        for pid, c in rows:
            for s in range(slices):
                img = make_slice(rng, c, size).astype(np.float32)
                # harder variant than the plumbing demo: extra noise so the
                # comparison differentiates instead of both saturating at 1.00
                img = np.clip(img + rng.normal(0, 28, img.shape), 0, 255).astype(np.uint8)
                X.append(img)
                y.append(c); pids.append(pid)
        out[name] = (np.stack(X), np.array(y), pids)
    return out


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    probs, ys, pids = [], [], []
    for x, y, pid in loader:
        probs.append(torch.softmax(model(x), 1).numpy())
        ys.append(y.numpy()); pids.extend(list(pid))
    probs, ys = np.concatenate(probs), np.concatenate(ys)
    per: dict[str, list[int]] = {}
    for i, pid in enumerate(pids):
        per.setdefault(pid, []).append(i)
    yp, pp, pr = [], [], []
    for pid, idx in per.items():
        m = probs[idx].mean(0)
        yp.append(int(np.bincount(ys[idx]).argmax())); pp.append(int(m.argmax())); pr.append(m)
    return (ys, probs.argmax(1), probs), (np.array(yp), np.array(pp), np.array(pr))


def train_model(model, tr_ld, te_ld, epochs, lr=3e-4, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        for x, y, _ in tr_ld:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward(); opt.step()
    return evaluate(model, te_ld)


def scores(yt, yp, pr):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, \
        roc_auc_score, confusion_matrix
    acc = accuracy_score(yt, yp)
    _, _, f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    auc = roc_auc_score(yt, pr, multi_class="ovr", average="macro")
    return {"acc": float(acc), "f1": float(f1), "auc": float(auc),
            "cm": confusion_matrix(yt, yp).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--ppc", type=int, default=14, help="patients per class")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="compare_out")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    print("[1/4] building synthetic cohort (patient-level split)…")
    cohort = build_cohort(p_per_class=a.ppc)
    tr = SliceTensors(*cohort["train"], train=True)
    te = SliceTensors(*cohort["test"], train=False)
    tr_ld = DataLoader(tr, batch_size=a.batch, shuffle=True)
    te_ld = DataLoader(te, batch_size=a.batch)
    print(f"      train slices={len(tr)} test slices={len(te)} "
          f"test patients={len(set(cohort['test'][2]))}")

    results = {}
    for name, make in (("cnn_baseline", SmallCNN), ("tiny_vit", TinyViT)):
        print(f"[2/4] training {name} ({a.epochs} epochs, CPU)…")
        n_params = sum(p.numel() for p in make().parameters())
        (ys, ps, prs), (yp, pp, prp) = train_model(make(), tr_ld, te_ld, a.epochs)
        results[name] = {"params": n_params, "slice": scores(ys, ps, prs),
                         "patient": scores(yp, pp, prp)}
        p_ = results[name]["patient"]
        print(f"      {name}: params={n_params/1e3:.0f}k "
              f"patient acc={p_['acc']:.3f} F1={p_['f1']:.3f} AUC={p_['auc']:.3f}")

    (out / "comparison.json").write_text(json.dumps(
        {"note": "SYNTHETIC data — same harness as real OASIS runs; rerun on OASIS for final numbers.",
         "risk_map": {"NonDemented": "LOW", "VeryMildDemented": "MODERATE",
                      "MildDemented": "HIGH"}, "models": results}, indent=2))

    print("[3/4] plotting…")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    names = list(results)
    for i, m in enumerate(("acc", "f1", "auc")):
        ax[i].bar(names, [results[n]["patient"][m] for n in names],
                  color=["#4f6df5", "#2fbf71"])
        ax[i].set_title(f"patient {m.upper()}"); ax[i].set_ylim(0, 1.05)
        for j, n in enumerate(names):
            ax[i].text(j, results[n]["patient"][m] + 0.02,
                       f"{results[n]['patient'][m]:.2f}", ha="center")
    plt.suptitle("CNN baseline vs Tiny ViT — patient-level (SYNTHETIC)")
    plt.tight_layout(); plt.savefig(out / "compare.png", dpi=120)
    print(f"[4/4] saved -> {out/'comparison.json'}, compare.png")
    print("Screening only — NOT a medical diagnosis.")


class BigCNN(nn.Module):  # deeper production CNN, still CPU-friendly
    def __init__(self, n_cls=4):
        super().__init__()

        def blk(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1),
                                 nn.BatchNorm2d(c_out), nn.ReLU(),
                                 nn.Conv2d(c_out, c_out, 3, padding=1),
                                 nn.BatchNorm2d(c_out), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.h = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3),
                               nn.Linear(128, n_cls))

    def forward(self, x):
        return self.h(self.f(x))


if __name__ == "__main__":
    main()
