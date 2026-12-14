# NeuroVision AI — Complete Development Plan (source of truth)

> Software-only. One User Dashboard. CNN replaced by Vision Transformer + Multimodal AI Transformer.
> MRI + cognitive assessment, three-tier risk output: LOW / MODERATE / HIGH.
> **Risk-screening system, not a medical diagnosis.**

## Phase 1 — Define the AI Problem

Build: MRI + Cognitive Assessment → Multimodal AI → Alzheimer's Risk Screening.
Output: LOW / MODERATE / HIGH.

## Phase 2 — MRI Dataset

```
MRI_Dataset/
├── Class_1/  (subject001.nii, ...)
├── Class_2/  (subject101.nii, ...)
└── Class_3/  (subject201.nii, ...)
```

Understand labels first (e.g. Normal / MCI / Alzheimer's). Do NOT auto-rename to LOW/MODERATE/HIGH
unless the dataset supports that interpretation.

## Phase 3 — MRI Preprocessing

MRI (.nii/.nii.gz) → Load 3D volume → Orientation normalization → Noise/artifact handling
→ Brain extraction/segmentation → Resize → Intensity normalization → Data augmentation → Model input.

## Phase 4 — Vision Transformer (replaces CNN)

Preprocessed MRI → 3D patches → Patch Embedding → Positional info → Transformer blocks
→ Attention → MRI Embedding `[0.23, -0.17, 0.81, ...]`.
Start with 3D ViT / Swin Transformer, pretrained then fine-tuned. Output an embedding, not an early label.

## Phase 5 — Cognitive Assessment (in web app)

- Test 1 Memory: show objects/words, later ask which were seen. Score = correct/total.
- Test 2 Attention: press on '7'; record correct/incorrect + reaction time.
- Test 3 Recall: reproduce info after delay.
(PPT specifies memory, attention, recall.)

## Phase 6 — Cognitive Feature Encoder

Memory, Attention, Recall, Reaction Time, Accuracy, Errors → Feature Encoder → Cognitive Embedding
`[0.41, 0.72, -0.18, ...]`. Don't collapse to a single score of 72.

## Phase 7 — Multimodal AI Transformer (main innovation)

MRI Embedding + Cognitive Embedding → Multimodal Transformer → Joint Patient Representation → Risk.
Learns interactions; better than MRI prediction + cognitive score added naively.

## Phase 8 — Risk Prediction

Multimodal representation → classification head → LOW / MODERATE / HIGH.
Keep probabilities (e.g. LOW 0.12 / MOD 0.73 / HIGH 0.15) for the report.

## Phase 9 — Explainable AI

Show: risk + MRI contribution % + cognitive contribution % + cognitive indicators
(memory/attention/recall) + MRI attention regions. Tools: transformer attention viz,
SHAP for structured features, Grad-CAM where applicable.

## Phase 10 — Explainable Report

NEUROVISION AI report: risk level, MRI analysis, cognitive results (memory/attention/recall),
AI confidence %, general recommendations, disclaimer (screening only, not diagnosis).

## Phase 11 — User Dashboard (only one)

Upload MRI + Start cognitive test + Results (MRI result, cognitive result, risk level)
+ View Explanation + View Report. No doctor dashboard, no roles.

## Phase 12 — Backend (FastAPI)

`POST /upload-mri`, `POST /cognitive-test`, `POST /predict`, `GET /result/{id}`, `GET /report/{id}`.
Flow: upload → preprocessing → ViT → MRI embedding; cognitive → encoder; predict → multimodal → risk.

## Phase 13 — Database (PostgreSQL)

User (ID, name, basic profile); Assessment (MRI ref, cognitive scores, MRI pred, final pred,
confidence, timestamp); Report (risk, explanations, recommendations). No excess sensitive data.

## Phase 14 — Frontend (React.js + Tailwind CSS)

Home → User Dashboard → MRI Upload, Cognitive Test, Processing, Results, Report.

## Phase 15 — Model Evaluation

Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix. Analyze failures.

## Phase 16 — Old vs New comparison

CNN baseline vs Vision Transformer vs Multimodal Transformer table:
Model | Accuracy | F1 | ROC-AUC. Real research comparison, not claims.

## Phase 17 — Deployment (Docker)

Docker → React + FastAPI + PostgreSQL + AI Service (ViT + Multimodal Transformer).

## Final Development Order

1. AI Prototype (dataset → preprocessing → ViT → evaluate)
2. Cognitive AI (tests → features → encoder → evaluate)
3. Multimodal AI (embeddings → fusion → risk)
4. Explainability (prediction → explanation → report)
5. Application (React → FastAPI → models → PostgreSQL)
6. Deployment (Docker → complete software)

## Final Architecture

MRI → preprocessing → ViT → MRI embedding ─┐
                                            ├→ Multimodal Transformer → Risk (L/M/H)
Cognitive test → features → encoder → cog emb┘
→ Explainable report → User dashboard (MRI result, cognitive result, risk, recommendations).

**First milestone is NOT the website. It is proving the ViT extracts useful MRI representations.**
