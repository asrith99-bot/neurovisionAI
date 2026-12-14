# NeuroVision AI — Frontend Application (Completed)

Modern React + Vite + Tailwind CSS User Dashboard for software-only multimodal Alzheimer's risk screening.

## Features
- **Mandatory Clinical Disclaimer Banner:** Always visible per Phase 1 & 11 specifications.
- **Stage 1 (MRI Upload):** Drag-and-drop or select 2D slices (PNG, JPG) or 3D NIfTI volumes (.nii, .nii.gz). Includes a 1-click **"Load Verified Sample MRI"** button for immediate verification without searching for raw files. Displays axial slice preview, 4-class probabilities, and initial MRI risk tier.
- **Stage 2 (Cognitive Battery):** Standardized computerized 3-tier neuropsychological test battery (Memory word recall, Continuous performance attention on '7' with reaction time tracking, and Narrative delayed recall). Also includes quick **Clinical Presets** (Healthy Low Risk, Mild Moderate Risk, Significant High Risk) for instant verification.
- **Stage 3 (Multimodal Fusion):** Interactive late fusion pipeline combining the 64-d MRI embedding with the 64-d cognitive feature projection into the posterior fusion head.
- **Stage 4 & 5 (Results & Explainability):**
  - Final Risk Level Badge (LOW / MODERATE / HIGH)
  - Model Confidence % and Margin
  - Modality Contribution Ratio (MRI % vs. Cognitive %)
  - Posterior Probability Distribution across LOW, MODERATE, HIGH
  - MRI Spatial Attention Regions (computed via 4x4 patch occlusion sensitivity)
  - Top Cognitive Feature Drivers (computed via drop-one feature ablation)
  - Clinical Recommendations & Next Steps tailored to risk tier
  - Printable Diagnostic Report Modal with print/PDF export and JSON export
- **Phase 16 Benchmark View:** Head-to-head empirical comparison table (Baseline CNN vs. Vision Transformer vs. Multimodal Fusion).
- **Architecture View:** Visual breakdown of the 17-Phase development pipeline.

## Running Locally

### Development Server (Vite)
```bash
cd frontend
npm install
npm run dev
# Opens on http://localhost:3000 (proxies API requests to http://localhost:8000)
```

### Production Build
```bash
cd frontend
npm run build
# Built files output to frontend/dist and are automatically mounted by the FastAPI backend at http://localhost:8000/app
```
