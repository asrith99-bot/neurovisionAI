# Stage 4 — Explainability + Report (WORKING)

## Primitives (`explain.py`)

| Method | Faithfulness |
|--------|--------------|
| MRI patch occlusion (4×4, Δ predicted-RISK prob) | true model behavior on the real TinyViT |
| Drop-one-feature ablations (4 MRI posteriors + 10 cog feats, temp-scaled) | true fusion-head behavior |
| Modality split (MRI % / Cog %) | fusion projection-norm proxy (concat) |
| Confidence + margin + `calibration_note` | honest about synthetic-trained head |

## Report (`report.py`)

Self-contained HTML (inline CSS, base64 slice+heatmap figure, prints to PDF) + JSON.
Phase-10 format: risk, modality bars, MRI posteriors + regions, cognitive table +
indicators, recommendations, disclaimer.

## Demo

```bash
cd stage4_explain
python demo_explain.py --idx 0 --out explain_out
# -> report.html + report.json
```

Verified: all sections render; figure embedded; JSON has 11 keys.
Consumed by the backend (`POST /predict` → `GET /report/{id}`).
