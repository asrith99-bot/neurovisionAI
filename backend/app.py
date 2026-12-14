"""NeuroVision AI — FastAPI backend (Stage 5).

  POST /upload-mri        image (.png/.jpg) or volume (.nii/.nii.gz) -> assessment_id + MRI probs
  POST /cognitive-test    {assessment_id, payload} + X-Assessment-Token -> 10-d features
  POST /predict           {assessment_id} + X-Assessment-Token -> risk + explanation
  GET  /result/{id}       full JSON (requires X-Assessment-Token)
  GET  /report/{id}       printable HTML report (requires X-Assessment-Token)
  GET  /cognitive/        web cognitive tests (static prototype)

Run:  cd backend && uvicorn app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data" / "mpl"))

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

import ai
import models
import schemas
from db import Base, engine, get_db
from security import (
    assessment_token_digest,
    assessment_token_matches,
    new_assessment_token,
    upload_extension,
)

Base.metadata.create_all(bind=engine)
if "access_token_hash" not in {
    column["name"] for column in inspect(engine).get_columns("assessments")
}:
    with engine.begin() as connection:
        connection.execute(text(
            "ALTER TABLE assessments ADD COLUMN access_token_hash VARCHAR(64)"
        ))

@asynccontextmanager
async def lifespan(_app: FastAPI):
    ai.load_all()
    yield


app = FastAPI(title="NeuroVision AI", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UP, SL = ROOT / "data" / "uploads", ROOT / "data" / "slices"
UP.mkdir(parents=True, exist_ok=True)
SL.mkdir(parents=True, exist_ok=True)
(ROOT / "data" / "mpl").mkdir(parents=True, exist_ok=True)
DISC = "AI-assisted screening only. Not a medical diagnosis."


@app.get("/")
def index():
    return {"app": "NeuroVision AI", "status": "ok",
            "endpoints": ["POST /upload-mri", "POST /cognitive-test", "POST /predict",
                          "GET /result/{id}", "GET /report/{id}", "GET /cognitive/"],
            "disclaimer": DISC}


@app.post("/upload-mri")
def upload_mri(file: UploadFile = File(...), db: Session = Depends(get_db)):
    raw = file.file.read()
    if not raw:
        raise HTTPException(400, "empty file")
    extension = upload_extension(file.filename)
    if extension is None:
        raise HTTPException(400, "unsupported MRI file type")
    dest = UP / f"{secrets.token_hex(16)}{extension}"
    dest.write_bytes(raw)
    try:
        if extension in (".nii", ".nii.gz"):
            valid, reason = ai.validate_mri_volume(dest)
            if not valid:
                dest.unlink(missing_ok=True)
                raise HTTPException(422, f"Invalid scan: {reason}")
            r, kind = ai.mri_from_nifti(dest), "nifti"
        else:
            try:
                pil_img = Image.open(io.BytesIO(raw))
            except Exception as e:
                dest.unlink(missing_ok=True)
                raise HTTPException(400, f"could not decode image file: {e}")
            valid, reason = ai.validate_mri_slice(pil_img)
            if not valid:
                dest.unlink(missing_ok=True)
                raise HTTPException(422, f"Invalid scan: {reason}")
            r, kind = ai.mri_from_pil(pil_img), "slice"
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        dest.unlink(missing_ok=True)
        raise HTTPException(400, f"could not read MRI: {e}")
    access_token = new_assessment_token()
    row = models.Assessment(
        subject="SUBJ", mri_filename=dest.name, mri_kind=kind,
        mri_probs4=r["p4"], mri_risk=r["risk"], status="mri_done",
        access_token_hash=assessment_token_digest(access_token),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    Image.fromarray(r["rgb"]).save(SL / f"{row.id}.png")
    out = {"assessment_id": row.id, "access_token": access_token,
           "kind": kind, "mri_probs4": dict(zip(ai.CLS4, r["p4"])),
           "mri_risk": dict(zip(ai.RISK, r["risk"])), "disclaimer": DISC}
    if "n_slices" in r:
        out["n_slices_pooled"] = r["n_slices"]
    return out


@app.post("/cognitive-test")
def cognitive_test(
    body: schemas.CognitiveIn,
    access_token: str = Header(..., alias="X-Assessment-Token"),
    db: Session = Depends(get_db),
):
    row = _authorized_assessment(body.assessment_id, access_token, db)
    try:
        vec, src = ai.cog_from_payload(body.payload)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"bad cognitive payload: {e}")
    if vec.shape[0] != 10:
        raise HTTPException(400, f"need 10 features, got {vec.shape[0]}")
    row.cog_features = [round(float(v), 4) for v in vec]
    row.cog_source = src
    if body.subject:
        row.subject = body.subject
    row.status = "cog_done"
    db.commit()
    return {"assessment_id": row.id, "features": row.cog_features, "source": src}


@app.post("/predict")
def predict(
    body: schemas.PredictIn,
    access_token: str = Header(..., alias="X-Assessment-Token"),
    db: Session = Depends(get_db),
):
    row = _authorized_assessment(body.assessment_id, access_token, db)
    if not row or not row.mri_probs4 or not row.cog_features:
        raise HTTPException(400, "need MRI (/upload-mri) + cognitive (/cognitive-test) first")
    if body.subject:
        row.subject = body.subject
    M = ai.load_all()
    rep = Image.open(SL / f"{row.id}.png").convert("RGB").resize((ai.IMG, ai.IMG))
    x, _ = ai.prep(rep)
    exp = ai.build_explanation(M["mri"], M["fus"], M["fmeta"], x,
                               np.array(row.cog_features, dtype=np.float32),
                               subject=row.subject or f"SUBJ{row.id}")
    html = ai.render_html(exp, np.asarray(rep), np.array(exp["mri"]["grid"]))
    row.joint_probs = exp["probabilities"]
    row.risk = exp["risk"]
    row.confidence = exp["confidence"]
    row.margin = exp["margin"]
    row.modality = {"mri": exp["fusion"]["mri_contribution"],
                    "cognitive": exp["fusion"]["cognitive_contribution"]}
    row.explanation = exp
    row.report_html = html
    row.status = "done"
    db.commit()
    return {"assessment_id": row.id, "risk": row.risk, "confidence": row.confidence,
            "margin": row.margin, "probabilities": row.joint_probs, "modality": row.modality,
            "mri_top_regions": exp["mri"]["top_regions"],
            "cog_top_indicators": exp["cognitive"]["top_indicators"][:3],
            "report_url": f"/report/{row.id}", "disclaimer": DISC}


@app.get("/result/{aid}")
def result(
    aid: int,
    access_token: str | None = Header(None, alias="X-Assessment-Token"),
    token: str | None = None,
    db: Session = Depends(get_db),
):
    eff_token = access_token or token
    if not eff_token:
        raise HTTPException(401, "missing X-Assessment-Token header or token query parameter")
    row = _authorized_assessment(aid, eff_token, db)
    return {"assessment_id": row.id, "created_at": str(row.created_at),
            "subject": row.subject, "status": row.status,
            "mri_filename": row.mri_filename, "mri_kind": row.mri_kind,
            "mri_probs4": row.mri_probs4, "mri_risk": row.mri_risk,
            "cog_features": row.cog_features, "cog_source": row.cog_source,
            "risk": row.risk, "confidence": row.confidence, "margin": row.margin,
            "probabilities": row.joint_probs, "modality": row.modality,
            "explanation": row.explanation, "disclaimer": DISC}


@app.get("/report/{aid}", response_class=HTMLResponse)
def report(
    aid: int,
    access_token: str | None = Header(None, alias="X-Assessment-Token"),
    token: str | None = None,
    db: Session = Depends(get_db),
):
    eff_token = access_token or token
    if not eff_token:
        raise HTTPException(401, "missing X-Assessment-Token header or token query parameter")
    row = _authorized_assessment(aid, eff_token, db)
    if not row.report_html:
        raise HTTPException(404, "no report yet — POST /predict first")
    return row.report_html


def _authorized_assessment(aid: int, access_token: str, db: Session):
    row = db.get(models.Assessment, aid)
    if row is None or row.access_token_hash is None:
        raise HTTPException(404, "assessment not found")
    if not assessment_token_matches(row.access_token_hash, access_token):
        raise HTTPException(404, "assessment not found")
    return row


@app.get("/slice/{aid}")
def get_slice(aid: int):
    p = SL / f"{aid}.png"
    if not p.exists():
        raise HTTPException(404, "slice not found")
    return FileResponse(p, media_type="image/png")


@app.get("/sample-mri")
def get_sample_mri():
    p = UP / "test_mri.png"
    if not p.exists():
        raise HTTPException(404, "sample MRI not found")
    return FileResponse(p, media_type="image/png", filename="sample_mri.png")


@app.get("/model-comparison")
def get_model_comparison():
    import json
    prod_json = ROOT.parent / "experiments" / "prod_out" / "prod_comparison.json"
    fusion_json = ROOT.parent / "stage3_multimodal" / "fusion_out" / "fusion_comparison.json"
    res = {}
    if prod_json.exists():
        res["mri_models"] = json.loads(prod_json.read_text())
    if fusion_json.exists():
        res["fusion_models"] = json.loads(fusion_json.read_text())
    return res


@app.get("/cognitive/", response_class=HTMLResponse)
def cognitive_prototype():
    proto = ROOT.parent / "stage2_cognitive" / "prototype" / "cognitive_tests.html"
    if not proto.exists():
        raise HTTPException(404, "cognitive prototype not found")
    return proto.read_text(encoding="utf-8")


app.mount("/cognitive", StaticFiles(
    directory=str(ROOT.parent / "stage2_cognitive" / "prototype"), html=True),
    name="cognitive")

FRONTEND_DIST = ROOT.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
