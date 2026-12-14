# Stage 1 — MRI → Vision Transformer → Embedding

**Goal:** prove the ViT can reliably extract useful MRI representations *before* building any web app.

## What "done" looks like

- [ ] Dataset chosen + label meaning documented (see `../DATASET_GUIDE.md`)
- [ ] Preprocessing runs on real `.nii/.nii.gz` files
- [ ] ViT fine-tuned; embeddings saved
- [ ] Metrics reported: Accuracy, Precision, Recall, F1, ROC-AUC + confusion matrix
- [ ] CNN baseline trained on same splits
- [ ] Comparison table: CNN vs ViT (Multimodal comes in Stage 3)

## Files

| File | Needs | Purpose |
|------|-------|---------|
| `preprocessing.py` | nibabel, numpy | Full MRI pipeline: load → orient → denoise → skull-strip (simple) → resize → normalize → augment |
| `dataset.py` | torch, nibabel | PyTorch Dataset for `MRI_Dataset/Class_*/subject*.nii*` with patient-level splits |
| `vit_model.py` | torch, timm/monai | 3D ViT / Swin + embedding head |
| `baseline_cnn.py` | torch | Small 3D CNN baseline for fair comparison |
| `train.py` | torch | Train `--model vit` or `--model cnn_baseline` |
| `evaluate.py` | torch, sklearn | Metrics + confusion matrix + probability dump |
| `demo_synthetic.py` | CPU only | **Runs now:** synthetic `.nii` → preprocessing → mock embeddings → classifier → metrics |

## Run order

```bash
# 0. CPU smoke test (no dataset, runs in seconds)
python demo_synthetic.py

# 1. Real training (GPU)
python train.py --data /path/to/MRI_Dataset --model cnn_baseline --epochs 30 --out outputs/cnn
python train.py --data /path/to/MRI_Dataset --model vit --epochs 50 --out outputs/vit

# 2. Evaluate both on the SAME test split
python evaluate.py --checkpoint outputs/cnn/best.pt --data /path/to/MRI_Dataset --split splits.json
python evaluate.py --checkpoint outputs/vit/best.pt --data /path/to/MRI_Dataset --split splits.json
```

## Practical ViT advice (don't train giant models from scratch)

1. Start from a pretrained 3D ViT/Swin (MONAI Model Zoo or timm) and fine-tune.
2. If GPU memory is tight: use 2D slices + pretrained 2D ViT (e.g. `vit_base_patch16_224`) with
   patient-level aggregation (mean/max attention pooling over slices 100–160, as OASIS mirrors do).
3. Keep embedding dim modest (256–768). Save embeddings to `.npy` — Stage 3 needs them.
4. Always log: model name, pretrained source, input shape, patch size, seed, split file.

## Exit criteria → Stage 2

Proceed only if ViT validation F1 ≥ baseline-ish and attention/embedding sanity checks pass
(e.g. t-SNE of embeddings shows class separation). If it fails, fix data/splits/preprocessing
first — don't hide a weak core behind a polished UI.
