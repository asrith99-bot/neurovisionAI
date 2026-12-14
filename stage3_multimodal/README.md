# Stage 3 — Multimodal Transformer (placeholder — needs Stage 1 + 2 embeddings)

## Fusion
```
MRI embedding [256] ─┐
                     ├→ cross-attention / concat + Transformer → joint rep → risk head
Cog embedding [128] ─┘        → P(LOW), P(MOD), P(HIGH)
```

## Design
- Start simple: concat + 2-layer Transformer + linear head (baseline fusion).
- Then: cross-attention (MRI queries ↔ cognitive keys) — this is the "innovation" claim; ablate it.
- Handle missing modality (MRI-only or cognitive-only) with modality dropout during training.

## Required experiment (Phase 16 table)
| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| CNN baseline (MRI-only) | | | |
| ViT (MRI-only) | | | |
| Multimodal (MRI + cog) | | | |
All on the SAME patient-level test split. Multimodal must beat MRI-only to justify complexity.

## Explainability hooks (feeds Stage 4)
- Save cross-attention weights per prediction → modality contribution %.
- SHAP on cognitive features; attention rollout on MRI patches → region highlights.
