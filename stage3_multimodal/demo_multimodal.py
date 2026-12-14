"""Experiment 2 (REAL training, CPU): unimodal vs multimodal fusion.

Synthetic paired cohort: each patient has an MRI embedding (64-d) and a
cognitive feature vector (10-d). Modalities are COMPLEMENTARY by design:
MRI separates AD cleanly but is noisy on Normal-vs-MCI; cognitive features
separate Normal-vs-MCI better but overlap on MCI-vs-AD. Fusion should win.

Trains: mri_only, cog_only, concat, cross_attn -> comparison table + plot +
per-patient probabilities + modality contributions (explainability preview).

    python demo_multimodal.py [--n 600] [--epochs 40] [--out fusion_out]
"""

from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, \
    roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split

from fusion_model import build_fusion

RISK = ["LOW", "MODERATE", "HIGH"]


def make_cohort(n=600, dm=64, dc=10, seed=3):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    # MRI embedding: class means on dims 0-7; heavy noise for classes 0/1 (hard Normal/MCI)
    M = rng.normal(0, 1, (n, dm)).astype(np.float32)
    M[:, :8] += (np.eye(3)[y][:, :3] * np.array([1.2, 1.2, 2.6])).mean(1, keepdims=False) \
        if False else 0  # (kept simple below)
    for c in range(3):
        M[y == c, :8] += [1.0, 1.15, 2.6][c]
    M[(y != 2), :8] += rng.normal(0, 0.9, ((y != 2).sum(), 8))  # Normal/MCI overlap
    # Cognitive features: ordered signal (memory/attention/recall decline), noisy MCI/AD edge
    C = np.zeros((n, dc), dtype=np.float32)
    base = np.array([0.85, 0.62, 0.45])  # mean score per class
    for j in range(dc):
        C[:, j] = base[y] + rng.normal(0, 0.13, n)
    C[y == 1, 5:] += rng.normal(0, 0.10, ((y == 1).sum(), dc - 5))  # blur MCI/AD
    C = np.clip(C, 0, 1.5)
    ids = np.array([f"SUBJ{i:04d}" for i in range(n)])
    return M, C, y, ids


def train_eval(name, Mtr, Ctr, ytr, Mte, Cte, yte, epochs=40, lr=3e-3, seed=0,
               save_path=None):
    torch.manual_seed(seed); np.random.seed(seed)
    m = build_fusion(name, dm=Mtr.shape[1], dc=Ctr.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    Xt = (torch.from_numpy(Mtr), torch.from_numpy(Ctr))
    yt = torch.from_numpy(ytr)
    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        crit(m(*Xt), yt).backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        prob = torch.softmax(m(torch.from_numpy(Mte), torch.from_numpy(Cte)), 1).numpy()
    pred = prob.argmax(1)
    acc = accuracy_score(yte, pred)
    _, _, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    auc = roc_auc_score(yte, prob, multi_class="ovr", average="macro")
    with torch.no_grad():
        wm, wc = m.modality_weights(torch.from_numpy(Mte[:256]), torch.from_numpy(Cte[:256]))
    if save_path:
        torch.save({"model": name, "dm": Mtr.shape[1], "dc": Ctr.shape[1],
                    "state": m.state_dict()}, save_path)
        print(f"      saved -> {save_path}")
    return {"acc": float(acc), "f1": float(f1), "auc": float(auc),
            "cm": confusion_matrix(yte, pred).tolist(),
            "mri_contrib": float(wm.mean()), "cog_contrib": float(wc.mean()),
            "prob": prob, "pred": pred}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out", default="fusion_out")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    print("[1/4] building synthetic paired cohort (MRI emb + cognitive feats)…")
    M, C, y, ids = make_cohort(a.n, seed=a.seed)
    idx_tr, idx_te = train_test_split(np.arange(a.n), test_size=0.3,
                                      random_state=a.seed, stratify=y)
    print(f"      train={len(idx_tr)} test={len(idx_te)} | M{M.shape} C{C.shape}")

    print("[2/4] training 4 models (CPU)…")
    res = {}
    for name in ("mri_only", "cog_only", "concat", "cross_attn"):
        r = train_eval(name, M[idx_tr], C[idx_tr], y[idx_tr],
                       M[idx_te], C[idx_te], y[idx_te], a.epochs,
                       save_path=str(out / f"{name}.pt"))
        res[name] = {k: v for k, v in r.items() if k not in ("prob", "pred")}
        res[name]["n_params"] = sum(p.numel() for p in build_fusion(name).parameters())
        print(f"      {name:10s} acc={r['acc']:.3f} F1={r['f1']:.3f} AUC={r['auc']:.3f} "
              f"| MRI {r['mri_contrib']:.0%} / Cog {r['cog_contrib']:.0%}")
        if name == "cross_attn":
            best_prob, best_pred = r["prob"], r["pred"]

    print("[3/4] patient report preview (cross-attention model)…")
    for i in range(3):
        p = {RISK[j]: round(float(best_prob[i][j]), 3) for j in range(3)}
        print(f"      {ids[idx_te[i]]}: true={RISK[y[idx_te[i]]]} {p} -> {max(p, key=p.get)}")

    (out / "fusion_comparison.json").write_text(json.dumps(
        {"note": "SYNTHETIC paired data — proves fusion harness; rerun on real MRI emb + real cog feats.",
         "risk": RISK, "models": res}, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(res)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    xs = np.arange(len(names))
    ax[0].bar(xs, [res[n]["f1"] for n in names], color=["#8b93b0", "#8b93b0", "#4f6df5", "#2fbf71"])
    ax[0].set_xticks(xs, names, rotation=15); ax[0].set_title("F1-macro (SYNTHETIC)")
    ax[0].set_ylim(0, 1.05)
    ax[1].bar(xs, [res[n]["mri_contrib"] for n in names], label="MRI", color="#4f6df5")
    ax[1].bar(xs, [res[n]["cog_contrib"] for n in names],
              bottom=[res[n]["mri_contrib"] for n in names], label="Cognitive", color="#ffd166")
    ax[1].set_xticks(xs, names, rotation=15); ax[1].set_title("Modality contribution")
    ax[1].legend()
    plt.tight_layout(); plt.savefig(out / "fusion.png", dpi=120)
    print(f"[4/4] saved -> {out/'fusion_comparison.json'}, fusion.png")
    print("Screening only — NOT a medical diagnosis.")


if __name__ == "__main__":
    main()
