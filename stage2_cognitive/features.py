"""Stage 2 — feature extraction + encoder for cognitive results.

Reads the JSON downloaded from prototype/cognitive_tests.html and produces:
  feature vector (10-d, documented order) -> cognitive embedding (MLP encoder).

  python features.py --in cognitive_result.json --out cog_embedding.npz

Encoder here is a small NumPy MLP (random init, deterministic seed) — a stand-in
until you train it jointly in Stage 3. The interface (encode(vec)->embedding)
is what Stage 3 multimodal fusion will call.
"""

from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np

NAMES = ["memory_acc", "memory_prec", "memory_fa", "att_hit_rate", "att_fa_rate",
         "att_rt_mean_s", "att_rt_std_s", "att_misses", "recall_acc", "recall_keywords"]


def from_html_json(payload: dict) -> np.ndarray:
    if "feature_vector" in payload:  # already computed by the page
        return np.asarray(payload["feature_vector"], dtype=np.float32)
    m, a, r = payload["memory"], payload["attention"], payload["recall"]
    return np.array([m["tp"] / 8, m.get("precision", 0), m["fp"],
                     a["hits"] / max(a["n_targets"], 1),
                     a["false_alarms"] / max(a["trials"] - a["n_targets"], 1),
                     a["rt_mean_ms"] / 1000, a["rt_std_ms"] / 1000, a["misses"],
                     r["n_found"] / len(r.get("keywords", [1])), r["n_found"]],
                    dtype=np.float32)


class MLPEncoder:
    """2-layer MLP: 10 -> 64 -> emb_dim. Deterministic init for prototype."""

    def __init__(self, in_dim=10, hid=64, out_dim=64, seed=11):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / in_dim), (in_dim, hid)).astype(np.float32)
        self.b1 = np.zeros(hid, dtype=np.float32)
        self.w2 = rng.normal(0, np.sqrt(2 / hid), (hid, out_dim)).astype(np.float32)
        self.b2 = np.zeros(out_dim, dtype=np.float32)

    def encode(self, v: np.ndarray) -> np.ndarray:
        h = np.maximum(v @ self.w1 + self.b1, 0)
        e = h @ self.w2 + self.b2
        return (e / (np.linalg.norm(e) + 1e-8)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default="cog_embedding.npz")
    ap.add_argument("--dim", type=int, default=64)
    a = ap.parse_args()
    payload = json.loads(Path(a.inp).read_text())
    vec = from_html_json(payload)
    emb = MLPEncoder(out_dim=a.dim).encode(vec)
    np.savez(a.out, feature_vector=vec, embedding=emb, names=np.array(NAMES))
    print("feature_vector:", np.round(vec, 3).tolist())
    print("embedding[:8]:", np.round(emb[:8], 3).tolist(), f"(dim={a.dim})")
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
