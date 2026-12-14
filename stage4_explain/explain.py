"""Stage 4 — explainability primitives (all model-faithful, no decoration).

1. occlude_mri(): patch-occlusion importance on a REAL trained 2D classifier.
   Zero each grid cell, measure drop in predicted-RISK probability.
2. ablate_features(): drop-one-feature importance on the fusion head, for both
   the 4 MRI posteriors and the 10 cognitive features.
3. modality_weights(): MRI-vs-cognitive contribution from the fusion model.
4. build_explanation(): one structured dict consumed by report.py and the API.

Requires: torch, numpy (+ checkpoints from Experiments 2/3).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "stage3_multimodal"))
sys.path.insert(0, str(ROOT / "stage2_cognitive"))

from compare_2d import BigCNN, SmallCNN, TinyViT  # noqa: E402
from fusion_model import build_fusion  # noqa: E402

CLS4 = ["Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented"]
RISK = ["LOW", "MODERATE", "HIGH"]
RISK_IDX = {"Non_Demented": 0, "Very_Mild_Demented": 1,
            "Mild_Demented": 2, "Moderate_Demented": 2}
COG_NAMES = ["memory_acc", "memory_prec", "memory_fa", "att_hit_rate", "att_fa_rate",
             "att_rt_mean_s", "att_rt_std_s", "att_misses", "recall_acc", "recall_keywords"]

CELL_WORDS = {  # 4x4 grid -> human region words
    (0, 0): "upper-left", (0, 1): "upper-mid-left", (0, 2): "upper-mid-right", (0, 3): "upper-right",
    (1, 0): "mid-upper-left", (1, 1): "center-left", (1, 2): "center-right", (1, 3): "mid-upper-right",
    (2, 0): "mid-lower-left", (2, 1): "lower-center-left", (2, 2): "lower-center-right", (2, 3): "mid-lower-right",
    (3, 0): "lower-left", (3, 1): "lower-mid-left", (3, 2): "lower-mid-right", (3, 3): "lower-right",
}


# ------------------------------------------------------------------ loading

def load_mri_model(ckpt_path: str | Path):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    n_cls, img = ck.get("n_cls", 4), ck.get("img", 64)
    name = ck.get("model", "")
    if "BigCNN" in name:
        m = BigCNN(n_cls=n_cls)
    elif "ViT" in name:
        m = TinyViT(n_cls=n_cls, img=img, patch=ck.get("patch", 16),
                    dim=ck.get("dim", 96), depth=ck.get("depth", 3),
                    heads=ck.get("heads", 3))
    else:
        m = SmallCNN(n_cls=n_cls)
    m.load_state_dict(ck["state"]); m.eval()
    return m, {"img": img, "classes": CLS4, "backbone": name}


def load_fusion(ckpt_path: str | Path):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    m = build_fusion("concat", dm=ck.get("dm", 4), dc=ck.get("dc", 10))
    m.load_state_dict(ck["state"]); m.eval()
    meta = {"mu": np.asarray(ck.get("cog_mu", np.zeros(10)), dtype=np.float32),
            "sd": np.asarray(ck.get("cog_sd", np.ones(10)), dtype=np.float32),
            "temp": float(ck.get("temp", 1.0))}
    return m, meta


def scale_cog(cog: np.ndarray, meta: dict) -> np.ndarray:
    return ((cog - meta["mu"]) / meta["sd"]).astype(np.float32)


def probs4_to_risk(p4: np.ndarray) -> np.ndarray:
    i = {c: k for k, c in enumerate(CLS4)}
    return np.array([p4[i["Non_Demented"]], p4[i["Very_Mild_Demented"]],
                     p4[i["Mild_Demented"]] + p4[i["Moderate_Demented"]]])


# ------------------------------------------------------------------ MRI occlusion

@torch.no_grad()
def occlude_mri(model, img: torch.Tensor, grid: int = 4):
    """img: (1,3,H,W) normalized tensor. Returns (importance grid, top regions)."""
    base = torch.softmax(model(img), 1).numpy()[0]
    r0 = probs4_to_risk(base)
    pred_risk = int(r0.argmax())
    H, W = img.shape[2], img.shape[3]
    occs = []
    for r in range(grid):
        for c in range(grid):
            occ = img.clone()
            occ[:, :, r * H // grid:(r + 1) * H // grid,
                c * W // grid:(c + 1) * W // grid] = 0
            occs.append(occ)
    batch_probs = torch.softmax(model(torch.cat(occs, dim=0)), 1).numpy()
    imp = np.zeros((grid, grid), dtype=np.float32)
    for idx in range(grid * grid):
        r, c = divmod(idx, grid)
        p = probs4_to_risk(batch_probs[idx])
        imp[r, c] = max(0.0, float(r0[pred_risk] - p[pred_risk]))
    if imp.max() > 0:
        imp = imp / imp.max()
    order = np.dstack(np.unravel_index(np.argsort(-imp.ravel()),
                                       imp.shape))[0][:3]
    top = [{"region": CELL_WORDS.get((int(r), int(c)), f"cell {r},{c}"),
            "importance": round(float(imp[int(r), int(c)]), 3)}
           for r, c in order if imp[int(r), int(c)] > 0.01]
    return {"grid": imp, "top_regions": top, "pred_risk": pred_risk,
            "base_risk_probs": [round(float(x), 4) for x in r0],
            "base_4class": [round(float(x), 4) for x in base]}


# ------------------------------------------------------------------ ablations

@torch.no_grad()
def ablate_features(fusion, p4: np.ndarray, cog: np.ndarray, temp: float = 1.0):
    """Drop-one-input ablations -> per-input importance for the joint prediction."""
    tm, tc = torch.from_numpy(p4[None]).float(), torch.from_numpy(cog[None]).float()
    sm = lambda lg: torch.softmax(lg / temp, 1).numpy()[0]  # noqa: E731 (temperature-scaled)
    full = sm(fusion(tm, tc))
    pred = int(full.argmax())
    out = {"mri_posteriors": [], "cognitive": []}
    n_mri, n_cog = len(CLS4), len(COG_NAMES)
    tm_batch = tm.repeat(n_mri + n_cog, 1)
    tc_batch = tc.repeat(n_mri + n_cog, 1)
    for j in range(n_mri):
        tm_batch[j, j] = 0
    for j in range(n_cog):
        tc_batch[n_mri + j, j] = 0
    abl_probs = torch.softmax(fusion(tm_batch, tc_batch) / temp, 1).numpy()
    for j, name in enumerate(CLS4):
        p = abl_probs[j]
        out["mri_posteriors"].append({"input": f"P({name})",
                                      "drop": round(float(max(0, full[pred] - p[pred])), 4)})
    for j, name in enumerate(COG_NAMES):
        p = abl_probs[n_mri + j]
        out["cognitive"].append({"input": name,
                                 "drop": round(float(max(0, full[pred] - p[pred])), 4)})
    for k in out:
        out[k].sort(key=lambda d: -d["drop"])
    return out, [round(float(x), 4) for x in full], pred


@torch.no_grad()
def modality_split(fusion, p4: np.ndarray, cog: np.ndarray):
    tm = torch.from_numpy(p4[None]).float(); tc = torch.from_numpy(cog[None]).float()
    wm, wc = fusion.modality_weights(tm, tc)
    return round(float(wm.mean()), 3), round(float(wc.mean()), 3)


# ------------------------------------------------------------------ full explanation

RECOS = {
    "LOW": ["No elevated imaging/cognitive pattern detected in this screening.",
            "Maintain brain-healthy habits: exercise, sleep, social and mental activity.",
            "Repeat screening in 12 months or sooner if concerns arise."],
    "MODERATE": ["Some patterns warrant attention — consider a clinical follow-up.",
                 "Review vascular risks (blood pressure, diabetes) with your physician.",
                 "Repeat screening in 3–6 months to track change."],
    "HIGH": ["Screening shows an elevated-risk pattern — please consult a neurologist.",
             "Bring this report plus any prior scans to the appointment.",
             "Do not delay: early clinical evaluation matters most."],
}


def build_explanation(mri_model, fusion, fusion_meta, img, cog_vec, subject="SUBJ"):
    occ = occlude_mri(mri_model, img)
    p4 = np.array(occ["base_4class"])
    cog_z = scale_cog(np.asarray(cog_vec, dtype=np.float32), fusion_meta)
    temp = float(fusion_meta.get("temp", 1.0))
    abl, joint, pred = ablate_features(fusion, p4, cog_z, temp)
    wm, wc = modality_split(fusion, p4, cog_z)
    risk = RISK[pred]
    conf = float(joint[pred])
    margin = float(joint[pred] - sorted(joint)[-2])
    return {
        "subject": subject,
        "risk": risk,
        "confidence": round(conf, 4),
        "margin": round(margin, 4),
        "probabilities": {r: joint[i] for i, r in enumerate(RISK)},
        "mri": {"probs_4class": {c: occ["base_4class"][i] for i, c in enumerate(CLS4)},
                "risk_probs": {r: occ["base_risk_probs"][i] for i, r in enumerate(RISK)},
                "top_regions": occ["top_regions"], "grid": occ["grid"].tolist()},
        "cognitive": {"features": {n: round(float(v), 4)
                                   for n, v in zip(COG_NAMES, cog_vec)},
                      "top_indicators": abl["cognitive"][:4]},
        "fusion": {"mri_contribution": wm, "cognitive_contribution": wc,
                   "top_mri_inputs": abl["mri_posteriors"][:2]},
        "recommendations": RECOS[risk],
        "calibration_note": ("Fusion head trained on synthetic paired data: probabilities are "
                             "comparative, not calibrated. Refit on real paired data before "
                             "quoting confidence clinically."),
        "disclaimer": "AI-assisted screening only. Not a medical diagnosis.",
    }
