# Dataset Guide — Alzheimer's MRI for NeuroVision AI

> ⚠️ **Do NOT rename dataset classes to LOW/MODERATE/HIGH until you verify what the labels actually mean.**
> Most public datasets label **Normal / MCI / Alzheimer's (or CDR stages)** — that is a *diagnostic category*,
> not a *risk level*. Your risk mapping must be an explicit, documented decision.

## Option A — OASIS (recommended for college project)

**What it is:** Open Access Series of Imaging Studies — structural brain MRIs for Alzheimer's research,
with T1 MRIs plus metadata (age, sex, MMSE, diagnosis), ~1100 scans in DICOM + NiFTI formats [3](https://www.innovatiana.com/en/datasets/oasis-open-access-series-of-imaging-studies).

- OASIS-1: cross-sectional, OASIS-2: longitudinal, OASIS-3: MRI + clinical + biomarkers [3](https://www.innovatiana.com/en/datasets/oasis-open-access-series-of-imaging-studies)
- Free for academic use under data-use agreement [3](https://www.innovatiana.com/en/datasets/oasis-open-access-series-of-imaging-studies)

**Easiest on-ramp (Kaggle mirrors):**
- OASIS Alzheimer's Detection (~80k 2D slices from 461 patients, 4 classes by CDR: non-demented / very mild / mild / demented, 1.3 GB JPG) [1](https://www.kaggle.com/datasets/ninadaithal/imagesoasis)
- OASIS Multi-Class leakage-free 224×224 version with train/test splits + patient metadata CSVs [4](https://www.kaggle.com/datasets/shreyanmohanty/oasis-alzheimers-detection-multi-class-dataset)
- Skull-stripped axial PNGs from 457 OASIS individuals, sourced directly from OASIS with per-individual labels [5](https://gts.ai/dataset-download/well-documented-alzheimers-dataset/)

**Pros:** small enough for Colab, already skull-stripped options, CDR labels map naturally to risk.
**Cons:** 2D slices (not full 3D `.nii`); if you use slices you must do **patient-level splits** (never split slices from the same patient across train/test — leakage).

## Option B — ADNI (most prestigious, heaviest)

- The Alzheimer's Disease Neuroimaging Initiative. 3D T1 `.nii`, longitudinal, with rich clinical/cognitive data.
- Access requires application + approval (days–weeks). Large downloads (100s of GB if unfiltered).
- Use only if you have a lab server + time. Ideal for final paper, overkill for first prototype.

## Option C — Kaggle "Augmented Alzheimer MRI Dataset" (fastest prototype)

- ~40k 2D images, 4 classes, ~398 MB. Good for Day-1 pipeline smoke test only.
- Weak provenance vs OASIS/ADNI — don't make it your final evaluation dataset.

## Recommended path

| Milestone | Dataset | Why |
|-----------|---------|-----|
| Week 1: pipeline smoke test | Kaggle augmented 2D (~398 MB) | Prove preprocessing → model → metrics in hours |
| Stage 1 real result | OASIS Kaggle mirror [1](https://www.kaggle.com/datasets/ninadaithal/imagesoasis) or leakage-free split [4](https://www.kaggle.com/datasets/shreyanmohanty/oasis-alzheimers-detection-multi-class-dataset) | Citable, CDR labels, manageable size |
| Final / paper | OASIS official [3](https://www.innovatiana.com/en/datasets/oasis-open-access-series-of-imaging-studies) or ADNI subset | Strongest credibility |

## Label mapping (explicit — document this in your report)

Example — **only if your dataset uses CDR**:

| Dataset label (CDR) | Interpretation | Your risk output |
|---------------------|----------------|------------------|
| Non-demented (CDR 0) | Normal | LOW |
| Very mild (CDR 0.5) | MCI-like | MODERATE |
| Mild+ (CDR ≥ 1) | Dementia | HIGH |

If your dataset uses Normal / MCI / AD instead:

| Dataset label | Your risk output |
|---------------|------------------|
| Normal | LOW |
| MCI | MODERATE |
| AD | HIGH |

**Rules:**
1. Never invent this mapping silently — print the mapping in training logs and in your report.
2. Keep the *original* label in the database alongside the mapped risk.
3. Report metrics on BOTH the original classes and the mapped risk levels.

## Required directory layout

For 3D NIfTI training (`train.py` expects this):

```
MRI_Dataset/
├── Class_1/          # e.g. Normal (document what Class_1 means!)
│   ├── subject001.nii.gz
│   └── ...
├── Class_2/          # e.g. MCI
│   └── ...
└── Class_3/          # e.g. AD
    └── ...
```

For 2D slice training (OASIS Kaggle mirrors), use the provided `train/` / `test/` splits
plus `*_patients_metadata.csv` for patient-level grouping [4](https://www.kaggle.com/datasets/shreyanmohanty/oasis-alzheimers-detection-multi-class-dataset).

## Splits — avoid the #1 student mistake

- ❌ Random split of 2D slices → same patient in train AND test → inflated accuracy.
- ✅ **Patient-level split:** all slices/scans of one patient go to exactly one of train/val/test.
- ✅ Stratify by class + age band if possible.
- ✅ Fix random seed, save split file (`splits.json`) with your results.

## Preprocessing checklist (mirrors `preprocessing.py`)

1. Load 3D volume (`.nii` / `.nii.gz`)
2. Orientation normalization (canonical RAS)
3. Noise / artifact handling
4. Brain extraction / skull-strip (or use pre-stripped data and note it)
5. Resize to fixed shape (e.g. 128³ or 160³)
6. Intensity normalization (z-score or [0,1])
7. Augmentation (train only): flip, small rotation, intensity shift
