# NeuroVision AI — Project Status & Operational Guide

## Project Status: Application Stack 100% Complete & Running ✅

### Completed Components
- [x] **Stage 1 (MRI ViT / CNN representations):** Production classifier (`experiments/prod_out/best_cnn.pt`), axial slice & 3D NIfTI volume preprocessing, and patch representations.
- [x] **Stage 2 (Cognitive Assessment):** Standardized computerized battery (Memory, Continuous Performance Attention on '7' with reaction time tracking, Narrative Delayed Recall) + 10-dimensional feature encoder bridge.
- [x] **Stage 3 (Multimodal Fusion):** Late posterior fusion head (`stage3_multimodal/posterior_fusion.pt`) combining 64-d MRI patch representations with 10-d cognitive vectors.
- [x] **Stage 4 (Explainable AI):** Model-faithful 4x4 spatial patch occlusion maps on MRI + drop-one feature ablation ranking on cognitive indicators + printable 25KB+ HTML diagnostic reports.
- [x] **Stage 5 (Backend API):** FastAPI backend (`backend/app.py`) with security token authentication, SQLite/PostgreSQL storage, CORS middleware, and endpoints for upload, cognitive features, prediction, slice viewing, sample generation, and report rendering.
- [x] **Stage 5 (User Dashboard Frontend):** Modern React + Tailwind CSS dashboard (`frontend/`) featuring:
  - Persistent clinical screening disclaimer banner
  - 1-click sample MRI loader or custom file uploader (.png, .jpg, .nii, .nii.gz)
  - Interactive cognitive test battery + clinical presets (Healthy, Mild, Significant impairment)
  - Multimodal Transformer fusion trigger & visualization
  - Joint Risk Tier badge (LOW / MODERATE / HIGH) with confidence % and margin
  - Proportional modality contribution bar (MRI % vs. Cognitive %)
  - Posterior probability distribution across risk classes
  - Top spatial MRI occlusion regions & cognitive feature drivers
  - Interactive report modal with print/PDF export and JSON export
  - Phase 16 empirical benchmark comparison table (Baseline CNN vs. ViT vs. Multimodal Fusion)
- [x] **Integration & Verification:** Verified end-to-end with unit and integration tests passing (`backend/test_security.py`, `backend/test_flow.py`).

---

## Live Services (Currently Running)

| Service | Port / URL | Description |
|---|---|---|
| **React User Dashboard** | **http://localhost:3000** | Interactive web application with MRI upload, cognitive tests, and multimodal risk reports |
| **FastAPI Backend** | **http://127.0.0.1:8000** | REST API serving neural inference, fusion predictions, and explanations |
| **API Documentation** | **http://127.0.0.1:8000/docs** | Interactive Swagger / OpenAPI documentation |
| **Embedded App Mount** | **http://127.0.0.1:8000/app** | Static mount of the production React build |
| **Cognitive Lab Prototype** | **http://127.0.0.1:8000/cognitive/** | Standalone HTML test battery runner |
