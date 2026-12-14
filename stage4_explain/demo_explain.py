"""Stage 4 end-to-end demo (CPU): real MRI slice + cognitive sample -> explanation + report.

  python demo_explain.py [--idx 0] [--out explain_out]

Loads tiny_vit.pt (real) + posterior_fusion.pt, explains one HF test slice with
occlusion, fuses with a cognitive sample, writes explanation.json + report.html.
"""

from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from explain import (COG_NAMES, build_explanation, load_fusion, load_mri_model)
from report import save_report

ROOT = Path(__file__).parent.parent


def load_slice(idx=0, img=64):
    from datasets import load_dataset
    ds = load_dataset("Falah/Alzheimer_MRI", split="test")
    r = ds[idx]
    pil_img = r["image"].convert("RGB").resize((img, img))
    arr = np.asarray(pil_img)
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / \
        torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return x, arr, r["label"]


def load_cog():
    """Prefer the real Stage-2 sample; else a documented synthetic stand-in."""
    p = ROOT / "stage2_cognitive" / "sample_result.json"
    if p.exists():
        sys.path.insert(0, str(ROOT / "stage2_cognitive"))
        from features import from_html_json
        return from_html_json(json.loads(p.read_text())), "stage2/sample_result.json"
    v = np.array([0.75, 0.86, 1.0, 0.80, 0.07, 0.51, 0.12, 2.0, 0.64, 7.0],
                 dtype=np.float32)
    return v, "synthetic stand-in (no stage2 sample found)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--out", default="explain_out")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    print("[1/4] loading models (tiny_vit.pt + posterior_fusion.pt)…")
    mri, _ = load_mri_model(ROOT / "experiments" / "real_out" / "tiny_vit.pt")
    fus, fmeta = load_fusion(ROOT / "stage3_multimodal" / "posterior_fusion.pt")

    print("[2/4] loading real MRI slice + cognitive vector…")
    x, arr, true4 = load_slice(a.idx)
    cog, src = load_cog()
    print(f"      slice test[{a.idx}] true4={true4} | cog from {src}")

    print("[3/4] explaining (occlusion + ablations)…")
    exp = build_explanation(mri, fus, fmeta, x, cog, subject=f"DEMO{a.idx:03d}")
    print(f"      RISK={exp['risk']} conf={exp['confidence']} probs={exp['probabilities']}")
    print(f"      MRI {exp['fusion']['mri_contribution']:.0%} / "
          f"Cog {exp['fusion']['cognitive_contribution']:.0%}")
    print(f"      regions={exp['mri']['top_regions']}")
    print(f"      indicators={exp['cognitive']['top_indicators'][:2]}")

    print("[4/4] rendering report…")
    save_report(exp, arr, out / "report.html")
    print(f"      saved -> {out/'report.html'} + report.json")
    print("Screening only — NOT a medical diagnosis.")


if __name__ == "__main__":
    main()
