# Experiments (run by the agent — real training, CPU)

| Script | What it trains | Output |
|--------|---------------|--------|
| `compare_2d.py` | Small CNN vs Tiny ViT on synthetic 2D slices (patient-level eval, harness check) | `compare_out/comparison.json`, `compare.png` |
| `train_real_hf.py` | Small CNN vs Tiny ViT on **REAL** MRI (Falah/Alzheimer_MRI, 5120/1280) | `real_out/real_comparison.json`, `real_compare.png`, `real_confusion_risk.png` |
| `../stage3_multimodal/demo_multimodal.py` | MRI-only vs Cog-only vs Concat vs Cross-attention fusion on synthetic paired data | `fusion_out/fusion_comparison.json`, `fusion.png` |
| `train_production.py` | **PRODUCTION**: BigCNN vs BigViT, 80px, class-balanced, val-best ckpts | `prod_out/best_*.pt`, `prod_comparison.json`, `prod_compare.png` |

## Results — PRODUCTION (80px, class-balanced, best-by-val-F1)

**REAL MRI 4-class:** BigCNN acc 0.58 / F1 **0.62** / AUC **0.82** vs BigViT 0.53 / 0.37 / 0.77
**Per-class (CNN):** Moderate P=1.00 R=0.87 (13/15) · Mild R=0.37 · Non F1=0.71 · VeryMild F1=0.44
**Mild-vs-Moderate subset:** CNN acc 0.99 / AUC **0.98** (n=187)
**Earlier smoke run (64px/5ep):** ViT won (RISK F1 0.51 vs 0.31) — superseded by tuned CNN.
**Fusion (synthetic paired):** MRI-only F1 0.59, Cog-only 0.89, Concat **0.91**, Cross-attn 0.74

⚠️ Slice-level eval (no patient IDs in HF mirror; possible augmentation leakage) — valid for
architecture comparison; final numbers need OASIS/ADNI + patient-level splits (Colab notebook).
