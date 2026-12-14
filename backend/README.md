# Backend — FastAPI (Stage 5, WORKING)

Real checkpoints, no mocks: `tiny_vit.pt` (real MRI) + `posterior_fusion.pt` (fusion head).

## Run

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
# docs: http://localhost:8000/docs   cognitive tests: http://localhost:8000/cognitive/
```

## Endpoints

| Method | Path | Input | Output |
|--------|------|-------|--------|
| GET | `/` | — | endpoint list + disclaimer |
| POST | `/upload-mri` | image (png/jpg) or volume (nii/nii.gz) | `assessment_id`, one-time `access_token`, MRI 4-class + RISK probs |
| POST | `/cognitive-test` | `{assessment_id, payload}` + `X-Assessment-Token` header | 10-d features |
| POST | `/predict` | `{assessment_id}` + `X-Assessment-Token` header | risk, confidence, probs, modality %, top regions/indicators, `report_url` |
| GET | `/result/{id}` | `X-Assessment-Token` header | full JSON (all branches + explanation) |
| GET | `/report/{id}` | `X-Assessment-Token` header | printable HTML report |
| GET | `/cognitive/` | — | static cognitive-test prototype |

## Tested flow (agent-verified live)

```
POST /upload-mri (real slice, true=VeryMild) -> MRI RISK MODERATE 0.49
POST /cognitive-test (with X-Assessment-Token) -> 10 features, source=raw_tests
POST /predict (with X-Assessment-Token)        -> LOW, conf=1.0, MRI 6% / Cog 94%
GET  /report/1 (with X-Assessment-Token)      -> 49 KB HTML report (200 OK)
POST /upload-mri (synthetic .nii.gz)         -> kind=nifti, n_slices_pooled=5
```

## Database

SQLite file `data/app.db` by default (tables auto-created); PostgreSQL in production:

```bash
DATABASE_URL=postgresql://nv:changeme@db:5432/neurovision uvicorn app:app
# + pip install psycopg2-binary
```

Tables: `assessments` (all branches, joint prediction, full explanation JSON, report HTML).
Uploads/slices in `data/uploads/`, `data/slices/`.

The upload response returns a per-assessment bearer token. Keep it private and send it
as `X-Assessment-Token` on every cognitive-test, prediction, result, and report request.
Only a hash is stored. Older assessments without a token are intentionally inaccessible.
Upload filenames are never used as filesystem paths.
