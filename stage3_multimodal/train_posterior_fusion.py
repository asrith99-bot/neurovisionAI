"""Late-fusion head: [4-d MRI posteriors + 10-d cognitive feats] -> 3 RISK classes.

Why this exists: the real MRI classifier outputs 4-class probabilities while
Stage-2 cognitive tests output a 10-d feature vector. This head fuses those two
REAL interfaces. It is trained on SYNTHETIC paired data (Dirichlet MRI
posteriors with realistic confusion + the Stage-2-style cog generator) and must
be retrained on real paired data when available. Used by Stage 4 + backend.

Cognitive features are z-scored (mu/sd saved in the checkpoint) so large-scale
inputs (keyword counts) can't dominate 0–1 accuracies. Inference MUST apply
the same scaling (see stage4_explain/explain.py).

    python train_posterior_fusion.py [--n 3000] [--epochs 80] [--out .]
"""

from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, \
    roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from fusion_model import build_fusion
from demo_multimodal import make_cohort  # cog-style generator (M ignored here)

# 4-class order of the real MRI head: Mild, Moderate, Non, VeryMild
CLS4 = ["Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented"]
RISK = ["LOW", "MODERATE", "HIGH"]
# risk -> typical 4-class Dirichlet concentration (peaked + realistic confusion)
ALPHA = {  # softened (x0.55): flatter posteriors, heavier confusion, less saturation
    0: np.array([0.6, 0.3, 6.0, 1.6]) * 0.55,
    1: np.array([1.2, 0.4, 2.2, 4.5]) * 0.55,
    2: np.array([4.5, 1.8, 0.7, 1.0]) * 0.55,
}


def make_pairs(n=3000, seed=11):
    rng = np.random.default_rng(seed)
    _, C, y, ids = make_cohort(n, seed=seed)   # cog feats + risk labels
    C = np.clip(C + rng.normal(0, 0.09, C.shape), 0, 1.5).astype(np.float32)
    P = np.stack([rng.dirichlet(ALPHA[int(t)]) for t in y]).astype(np.float32)
    return P, C, y, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--out", default=".")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    P, C, y, ids = make_pairs(a.n, a.seed)
    mu, sd = C.mean(0).astype(np.float32), (C.std(0) + 1e-6).astype(np.float32)
    Cz = ((C - mu) / sd).astype(np.float32)
    itr, ite = train_test_split(np.arange(a.n), test_size=0.3, random_state=a.seed,
                                stratify=y)
    torch.manual_seed(a.seed)
    m = build_fusion("concat", dm=4, dc=10)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss()
    Ptr, Ctr = torch.from_numpy(P[itr]), torch.from_numpy(Cz[itr])
    ytr = torch.from_numpy(y[itr])
    m.train()
    for _ in range(a.epochs):
        opt.zero_grad(); crit(m(Ptr, Ctr), ytr).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        logits = m(torch.from_numpy(P[ite]), torch.from_numpy(Cz[ite])).numpy()
    yt = y[ite]
    # temperature scaling (fit on holdout): standard anti-overconfidence fix.
    # Refit on REAL paired data when available.
    def _nll(lg, T):
        e = np.exp((lg - lg.max(1, keepdims=True)) / T)
        p = e / e.sum(1, keepdims=True)
        return float(-np.log(p[np.arange(len(yt)), yt] + 1e-12).mean())
    T = min((round(t, 2) for t in np.arange(0.5, 5.01, 0.05)),
            key=lambda t: _nll(logits, t))
    e = np.exp((logits - logits.max(1, keepdims=True)) / T)
    prob = e / e.sum(1, keepdims=True)
    print(f"temperature T={T} (NLL {_nll(logits, T):.3f} vs unscaled {_nll(logits, 1.0):.3f})")
    pred = prob.argmax(1)
    acc = accuracy_score(yt, pred)
    _, _, f1, _ = precision_recall_fscore_support(yt, pred, average="macro", zero_division=0)
    auc = roc_auc_score(yt, prob, multi_class="ovr", average="macro")
    print(f"posterior fusion: acc={acc:.3f} F1={f1:.3f} AUC={auc:.3f}")
    print("cm:\n", confusion_matrix(yt, pred))

    torch.save({"model": "concat_posterior", "dm": 4, "dc": 10,
                "cls4": CLS4, "risk": RISK, "cog_mu": mu, "cog_sd": sd,
                "temp": T, "state": m.state_dict()}, out / "posterior_fusion.pt")
    (out / "posterior_fusion.json").write_text(json.dumps(
        {"acc": acc, "f1": f1, "auc": auc, "cog_mu": mu.tolist(), "cog_sd": sd.tolist(),
         "note": "trained on SYNTHETIC paired posteriors; retrain on real paired data"},
        indent=2))
    print(f"saved -> {out/'posterior_fusion.pt'} (with cog z-score params)")


if __name__ == "__main__":
    main()
