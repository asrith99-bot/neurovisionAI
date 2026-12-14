# NeuroVision AI — Software-Only Alzheimer's Risk Screening

> **MRI + Cognitive Assessment → Multimodal AI → LOW / MODERATE / HIGH risk**
>
> ⚠️ **Risk-screening system, NOT a medical diagnosis.** All outputs must carry this disclaimer.

## Target architecture

```
MRI (.nii/.nii.gz)                      Cognitive test (web)
        │                                        │
        ▼                                        ▼
MRI PREPROCESSING                        SCORE / FEATURES
        │                                        │
        ▼                                        ▼
VISION TRANSFORMER                       FEATURE ENCODER
        │                                        │
        ▼                                        ▼
  MRI EMBEDDING                        COGNITIVE EMBEDDING
        │                                        │
        └───────────────┬────────────────────────┘
                        ▼
                MULTIMODAL TRANSFORMER
                        ▼
                  RISK PREDICTION
                   LOW / MOD / HIGH
                        ▼
                EXPLAINABLE REPORT → USER DASHBOARD
```

## Repo layout

```
neurovision-ai/
├── README.md                  ← you are here
├── DEVELOPMENT_PLAN.md        ← your full 17-phase plan (verbatim)
├── DATASET_GUIDE.md           ← which MRI dataset to use + label mapping
├── requirements-demo.txt      ← CPU-only demo (runs now)
├── requirements-full.txt      ← full training (GPU / Colab)
├── stage1_mri_vit/            ← STAGE 1: MRI → ViT → embedding (START HERE)
│   ├── preprocessing.py
│   ├── dataset.py
│   ├── vit_model.py           ← PyTorch ViT (GPU training)
│   ├── baseline_cnn.py        ← baseline for comparison
│   ├── train.py
│   ├── evaluate.py
│   └── demo_synthetic.py      ← CPU demo with synthetic .nii (runs now)
├── stage2_cognitive/          ← Stage 2 placeholder
├── stage3_multimodal/         ← Stage 3 placeholder
├── backend/                   ← Stage 5 placeholder (FastAPI)
├── frontend/                  ← Stage 5 placeholder (React + Tailwind)
└── docker-compose.yml         ← Stage 6 placeholder
```

## Development order (do NOT build everything at once)

| Stage | Goal | Prove before moving on |
|-------|------|------------------------|
| **1 — AI Prototype** | MRI preprocessing + ViT embedding + evaluation | ViT extracts useful MRI representations (beats / matches CNN baseline) |
| 2 — Cognitive AI | Web tests → feature encoder | Cognitive embedding is stable & predictive |
| 3 — Multimodal AI | MRI emb + Cog emb → Multimodal Transformer → risk | Multimodal > MRI-only |
| 4 — Explainability | Attention viz + SHAP + report | Explanations are faithful, not decoration |
| 5 — Application | React + FastAPI + PostgreSQL | End-to-end flow works |
| 6 — Deployment | Docker | Reproducible deploy |

## Quickstart — run Stage 1 demo NOW (CPU, no dataset needed)

```bash
cd neurovision-ai/stage1_mri_vit
pip install -r ../requirements-demo.txt
python demo_synthetic.py
```

This generates synthetic `.nii` volumes, runs the full preprocessing pipeline,
produces mock embeddings, trains a tiny classifier, and prints:

- Accuracy / Precision / Recall / F1 / ROC-AUC
- Confusion matrix
- Probability outputs (LOW / MODERATE / HIGH)

## Quickstart — real training (GPU / Colab)

```bash
pip install -r requirements-full.txt
# 1. Download dataset (see DATASET_GUIDE.md)
# 2. Preprocess + train ViT:
python stage1_mri_vit/train.py --data /path/to/MRI_Dataset --model vit --epochs 50
# 3. Train baseline for comparison:
python stage1_mri_vit/train.py --data /path/to/MRI_Dataset --model cnn_baseline --epochs 50
# 4. Evaluate:
python stage1_mri_vit/evaluate.py --checkpoint outputs/vit_best.pt --data /path/to/MRI_Dataset
```

## Key design decisions (locked)

1. **One User Dashboard only.** No doctor dashboard, no roles.
2. **Embeddings, not early labels.** ViT → MRI embedding vector; cognitive → cognitive embedding vector; fuse late.
3. **Probabilities preserved.** Store `P(LOW), P(MOD), P(HIGH)`, not just argmax.
4. **Explainability required.** Modality contribution % + cognitive indicators + MRI attention regions.
5. **Baseline comparison required.** CNN vs ViT vs Multimodal table with Accuracy / F1 / ROC-AUC.
6. **Stack:** React + Tailwind, FastAPI, PostgreSQL, Docker.

## Documentation

- `DEVELOPMENT_PLAN.md` — full 17-phase plan
- `DATASET_GUIDE.md` — ADNI / OASIS / Kaggle comparison + label-mapping warning
- `stage1_mri_vit/README.md` — Stage 1 deep dive
