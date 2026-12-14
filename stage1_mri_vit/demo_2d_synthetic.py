"""CPU-only 2D-slice demo — mimics OASIS Kaggle mirror layout, runs NOW.

Generates synthetic patients (3 risk classes x N patients x S slices),
stores them as PNGs in train/<class>/ + test/<class>/, builds mock slice
embeddings, trains a classifier, and reports SLICE-level + PATIENT-level
(mean-pool) Accuracy / F1 / ROC-AUC + confusion matrices.

    python demo_2d_synthetic.py [--patients 12] [--slices 8] [--out demo_2d_out]

Requires only: numpy, sklearn, matplotlib, PIL (requirements-demo.txt + pillow).
"""

from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix)

CLASSES = ["NonDemented", "VeryMildDemented", "MildDemented"]
RISK = {"NonDemented": "LOW", "VeryMildDemented": "MODERATE", "MildDemented": "HIGH"}


def make_slice(rng, cls, size=128):
    yy, xx = np.mgrid[0:size, 0:size]
    c = size / 2
    brain = np.exp(-(((xx - c) ** 2 + (yy - c) ** 2) / (2 * (size / 5) ** 2)))
    img = (brain * 200 + rng.normal(0, 12, (size, size))).astype(np.float32)
    s = 10 + cls * 8  # class signal block
    x0, y0 = 20 + cls * 10, size // 2
    img[y0 - s:y0 + s, x0 - s:x0 + s] += 60 + cls * 40
    img = np.clip(img, 0, 255).astype(np.uint8)
    return np.stack([img] * 3, -1)  # RGB PNG


def mock_embed(img, seed, dim=64):
    rng = np.random.default_rng(seed)
    small = img[::8, ::8, 0].astype(np.float32).ravel() / 255.0
    proj = rng.normal(0, 1 / np.sqrt(dim), (small.size, dim)).astype(np.float32)
    e = small @ proj
    return (e / (np.linalg.norm(e) + 1e-8)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=12, help="patients per class")
    ap.add_argument("--slices", type=int, default=8, help="slices per patient")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--out", default="demo_2d_out")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    from PIL import Image

    out = Path(a.out);
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    print(f"[1/5] generating {a.patients * 3} patients x {a.slices} slices …")
    all_rows = []  # (patient_id, cls)
    for cls, cname in enumerate(CLASSES):
        for p in range(a.patients):
            all_rows.append((f"OAS1_{cls:04d}{p:02d}", cls, cname))
    # patient-level split 70/30
    rng.shuffle(all_rows)
    n_tr = int(len(all_rows) * 0.7)
    splits = {"train": all_rows[:n_tr], "test": all_rows[n_tr:]}

    X, y, pids, split_of = [], [], [], []
    for split, rows in splits.items():
        for pid, cls, cname in rows:
            d = out / "slices" / split / cname;
            d.mkdir(parents=True, exist_ok=True)
            for s in range(a.slices):
                img = make_slice(rng, cls, a.size)
                Image.fromarray(img).save(d / f"{pid}_slice{s:03d}.png")
                X.append(mock_embed(img, seed=a.seed))
                y.append(cls); pids.append(pid); split_of.append(split)
    X, y = np.stack(X), np.array(y)
    print(f"      slices: train={sum(s=='train' for s in split_of)} "
          f"test={sum(s=='test' for s in split_of)} | emb {X.shape}")

    print("[2/5] training slice classifier…")
    tr = np.array([s == "train" for s in split_of])
    clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
    prob = clf.predict_proba(X[~tr]);
    pred = prob.argmax(1);
    yt = y[~tr];
    pids_te = np.array(pids)[~tr]

    def scores(yt_, yp_, pr_):
        acc = accuracy_score(yt_, yp_)
        pr, rc, f1, _ = precision_recall_fscore_support(yt_, yp_, average="macro", zero_division=0)
        auc = roc_auc_score(yt_, pr_, multi_class="ovr", average="macro")
        return acc, pr, rc, f1, auc

    print("[3/5] slice-level + patient-level (mean-pool) metrics…")
    s_acc, s_pr, s_rc, s_f1, s_auc = scores(yt, pred, prob)
    # patient pooling
    yp_pat, pr_pat, ids = [], [], []
    for pid in sorted(set(pids_te)):
        idx = np.where(pids_te == pid)[0]
        pr_pat.append(prob[idx].mean(0))
        yp_pat.append(int(np.bincount(yt[idx]).argmax())); ids.append(pid)
    pr_pat = np.array(pr_pat);
    p_pat = pr_pat.argmax(1);
    yp_pat = np.array(yp_pat)
    p_acc, p_pr, p_rc, p_f1, p_auc = scores(yp_pat, p_pat, pr_pat)
    cm_s, cm_p = confusion_matrix(yt, pred), confusion_matrix(yp_pat, p_pat)

    print(f"      SLICE   acc={s_acc:.3f} F1={s_f1:.3f} AUC={s_auc:.3f}")
    print(f"      PATIENT acc={p_acc:.3f} F1={p_f1:.3f} AUC={p_auc:.3f} (n={len(yp_pat)})")
    print("      patient confusion:\n      " + str(cm_p).replace("\n", "\n      "))
    print("      sample patient probs:")
    for i in range(min(4, len(ids))):
        r = {r_: round(float(pr_pat[i][j]), 3) for j, r_ in enumerate(["LOW", "MODERATE", "HIGH"])}
        print(f"        {ids[i]}: true={RISK[CLASSES[yp_pat[i]]]} {r} -> {max(r, key=r.get)}")

    (out / "metrics_2d.json").write_text(json.dumps(
        {"slice": {"acc": s_acc, "f1": s_f1, "auc": s_auc, "cm": cm_s.tolist()},
         "patient": {"acc": p_acc, "f1": p_f1, "auc": p_auc, "cm": cm_p.tolist()},
         "risk_map": RISK}, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(plt.imread(str(next((out / 'slices/train').rglob('*.png')))))
    ax[0].set_title("sample synthetic slice"); ax[0].axis("off")
    ax[1].matshow(cm_s, cmap="Blues"); ax[1].set_title(f"slice cm (F1 {s_f1:.2f})")
    ax[2].matshow(cm_p, cmap="Greens"); ax[2].set_title(f"patient cm (F1 {p_f1:.2f})")
    for axi, cm in ((ax[1], cm_s), (ax[2], cm_p)):
        for (r_, c_), v_ in np.ndenumerate(cm):
            axi.text(c_, r_, str(v_), ha="center", va="center")
    plt.tight_layout(); plt.savefig(out / "demo_2d_result.png", dpi=120)
    print(f"\nSaved: metrics_2d.json, demo_2d_result.png, slices/")
    print("Screening only — NOT a medical diagnosis.")


if __name__ == "__main__":
    main()
