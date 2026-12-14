"""CPU-only Stage-1 demo — runs NOW with zero downloads.

Generates synthetic 3D `.nii.gz` volumes for 3 classes (with planted class signal),
runs the FULL preprocessing pipeline, builds mock MRI embeddings, trains a tiny
classifier, and reports Accuracy / Precision / Recall / F1 / ROC-AUC + confusion
matrix + LOW/MOD/HIGH probabilities.

    python demo_synthetic.py [--n 30] [--shape 64] [--out demo_out]

Requires only: nibabel, numpy, sklearn, matplotlib (requirements-demo.txt).
"""

from __future__ import annotations

import argparse, json
from pathlib import Path

import nibabel as nib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split

from preprocessing import PreprocessConfig, preprocess_file

CLASSES = ["Class_1_Normal", "Class_2_MCI", "Class_3_AD"]
RISK = {"Class_1_Normal": "LOW", "Class_2_MCI": "MODERATE", "Class_3_AD": "HIGH"}


def make_volume(rng: np.random.Generator, cls: int, shape=(64, 64, 64)) -> np.ndarray:
    """Brain-ish blob + class-specific signal block (so the demo is learnable)."""
    zz, yy, xx = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    c = np.array(shape) / 2
    brain = np.exp(-(((xx - c[2]) ** 2 + (yy - c[1]) ** 2 + (zz - c[0]) ** 2) / (2 * 18 ** 2)))
    vol = (brain * 100 + rng.normal(0, 6, shape)).astype(np.float32)
    s = 8 + cls * 4  # class signal: brighter cube, size grows with class
    x0, y0, z0 = 12 + cls * 6, 14 + cls * 4, 32
    vol[z0 - s:z0 + s, y0 - s:y0 + s, x0 - s:x0 + s] += 25 + cls * 20
    return np.clip(vol, 0, None).astype(np.float32)


def write_dataset(root: Path, n_per_class: int, vol_shape, seed: int):
    rng = np.random.default_rng(seed)
    paths = []
    for cls, cname in enumerate(CLASSES):
        d = root / f"Class_{cls + 1}";
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            v = make_volume(rng, cls, vol_shape)
            p = d / f"subject{cls * 100 + i:03d}.nii.gz"
            nib.save(nib.Nifti1Image(v, np.eye(4)), str(p))
            paths.append((p, cls, cname))
    return paths


def mock_embedding(preprocessed: np.ndarray, seed: int, dim: int = 64) -> np.ndarray:
    """Stand-in for ViT.encode(): random projection of downsampled volume.

    Real training replaces this with vit_model.CompactViT3D.encode().
    Kept deterministic (fixed seed) so the demo is reproducible.
    """
    rng = np.random.default_rng(seed)
    small = preprocessed[0, ::4, ::4, ::4].ravel()  # e.g. 32^3/64 = 512 feats
    proj = rng.normal(0, 1 / np.sqrt(dim), (small.size, dim)).astype(np.float32)
    emb = small @ proj
    return (emb / (np.linalg.norm(emb) + 1e-8)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="subjects per class")
    ap.add_argument("--shape", type=int, default=64, help="preprocessed cube size")
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out);
    out.mkdir(parents=True, exist_ok=True)
    data_root = out / "MRI_Dataset"

    print(f"[1/5] generating {a.n * 3} synthetic .nii.gz volumes -> {data_root}")
    paths = write_dataset(data_root, a.n, (a.shape,) * 3, a.seed)

    print("[2/5] preprocessing (orient -> denoise -> mask -> resize -> normalize)…")
    cfg = PreprocessConfig(target_shape=(a.shape,) * 3, augment=False)
    X_vol, y, ids = [], [], []
    for p, cls, _ in paths:
        X_vol.append(preprocess_file(p, cfg))
        y.append(cls);
        ids.append(p.stem.split(".")[0])
    X_vol = np.stack(X_vol);
    y = np.array(y)
    print(f"      preprocessed tensor: {X_vol.shape} mean={X_vol.mean():.3f} std={X_vol.std():.3f}")

    print("[3/5] MRI embeddings (mock random-projection stand-in for ViT)…")
    X = np.stack([mock_embedding(v, seed=a.seed) for v in X_vol])
    print(f"      embedding matrix: {X.shape}  e.g. {np.round(X[0, :6], 3)} …")
    np.savez(out / "embeddings.npz", embeddings=X, labels=y, ids=np.array(ids))

    print("[4/5] train/test split (subject-level) + logistic classifier…")
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.3,
                                      random_state=a.seed, stratify=y)
    clf = LogisticRegression(max_iter=2000).fit(X[idx_tr], y[idx_tr])
    prob = clf.predict_proba(X[idx_te]);
    pred = prob.argmax(1);
    yt = y[idx_te]

    acc = accuracy_score(yt, pred)
    prec, rec, f1, _ = precision_recall_fscore_support(yt, pred, average="macro", zero_division=0)
    auc = roc_auc_score(yt, prob, multi_class="ovr", average="macro")
    cm = confusion_matrix(yt, pred)

    print("[5/5] results (RISK MAPPING: Normal->LOW, MCI->MODERATE, AD->HIGH)…")
    print(f"      Accuracy={acc:.3f} Precision={prec:.3f} Recall={rec:.3f} "
          f"F1={f1:.3f} ROC-AUC={auc:.3f}")
    print("      Confusion matrix (rows=true Normal/MCI/AD, cols=pred):")
    print("      " + str(cm).replace("\n", "\n      "))
    print("      Sample probabilities:")
    for i in range(min(5, len(yt))):
        r = {r_: round(float(prob[i][j]), 3) for j, r_ in enumerate(["LOW", "MODERATE", "HIGH"])}
        print(f"        {ids[idx_te[i]]}: true={CLASSES[yt[i]].split('_')[-1]} pred={r} "
              f"-> {max(r, key=r.get)}")

    (out / "metrics.json").write_text(json.dumps(
        {"accuracy": acc, "precision_macro": prec, "recall_macro": rec,
         "f1_macro": f1, "roc_auc_macro": auc, "confusion_matrix": cm.tolist(),
         "risk_map": {f"Class_{i + 1}": r for i, r in enumerate(["LOW", "MODERATE", "HIGH"])}},
        indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(X_vol[idx_te[0]][0, a.shape // 2], cmap="gray")
    ax[0].set_title(f"preprocessed mid-slice ({ids[idx_te[0]]})");
    ax[0].axis("off")
    ax[1].matshow(cm, cmap="Blues")
    ax[1].set_title(f"confusion (acc {acc:.2f}, F1 {f1:.2f})")
    ax[1].set_xlabel("pred"); ax[1].set_ylabel("true")
    for (r_, c_), v_ in np.ndenumerate(cm):
        ax[1].text(c_, r_, str(v_), ha="center", va="center")
    plt.tight_layout();
    plt.savefig(out / "demo_result.png", dpi=120)
    print(f"\nSaved: {out/'metrics.json'}, embeddings.npz, demo_result.png")
    print("NOTE: synthetic-data demo. Real evaluation needs OASIS/ADNI + ViT training.")
    print("Screening only — NOT a medical diagnosis.")


if __name__ == "__main__":
    main()
