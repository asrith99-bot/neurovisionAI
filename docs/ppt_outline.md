# NeuroVision AI — Review PPT Outline (15 slides, ~10 min)

| # | Slide | Talking points (30–45s each) | Speaker notes |
|---|-------|------------------------------|---------------|
| 1 | Title: NeuroVision AI — MRI + Cognitive Multimodal Screening | Team, guide, college; **screening only, not diagnosis** | Open with the one-line value prop |
| 2 | Problem | Alzheimer's needs early screening; MRI alone misses function, tests alone miss structure | Why multimodal |
| 3 | Objectives | MRI + web cognitive tests → LOW/MODERATE/HIGH + explanation + report | Scope: software-only, one dashboard |
| 4 | System architecture | MRI→ViT→emb + Cog→enc→emb → Multimodal Transformer → risk → report | Point to fusion as innovation |
| 5 | MRI dataset | OASIS (Kaggle mirror → official) / ADNI; explicit CDR→risk mapping; patient-level splits | Show you understand labels + leakage |
| 6 | Preprocessing | orient → denoise → skull-strip → resize → normalize → augment | Garbage-in-garbage-out slide |
| 7 | Vision Transformer | 3D patches + attention → MRI embedding; pretrained→fine-tune; 2D-slice path for Colab | Why not plain CNN |
| 8 | Cognitive assessment | Memory / Attention (RT) / Recall; feature vector, not one score | Demo the HTML prototype live |
| 9 | Multimodal fusion | Cross-attention over both embeddings; modality dropout | The research contribution |
| 10 | Risk + Explainability | P(LOW/MOD/HIGH) + modality % + indicators + attention regions | Never just "MODERATE" |
| 11 | Stage-1 results (demo) | Synthetic pipeline runs end-to-end; metrics + confusion matrix figure | Label clearly as SYNTHETIC; real OASIS numbers are next |
| 12 | Evaluation plan | Acc/Prec/Rec/F1/ROC-AUC + confusion; CNN vs ViT vs Multimodal table | Fair comparison on same splits |
| 13 | Application | React+Tailwind, FastAPI endpoints, PostgreSQL, Docker; single user dashboard | Built only after AI validates |
| 14 | Timeline | S1 prototype → S2 cognitive → S3 fusion → S4 explain → S5 app → S6 deploy | Show current position (S1 ✓) |
| 15 | Conclusion | What works today, what's next, disclaimer, references (OASIS/ADNI) | End on screening disclaimer |

**Live demo options:** (1) `demo_synthetic.py` output, (2) `cognitive_tests.html` in browser, (3) Colab notebook screenshots.
**Anticipated questions:** Why ViT over CNN? → global context + attention maps. Leakage? → patient-level splits. Risk vs diagnosis? → screening only + disclaimer. Compute? → 2D-slice ViT on Colab T4.
