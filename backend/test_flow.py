"""End-to-end integration test for backend functions."""

import io
import sys
from pathlib import Path
from PIL import Image
from fastapi import UploadFile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import app
from db import SessionLocal
import models
import schemas

def run_test():
    db = SessionLocal()
    try:
        # 1. Test index
        idx = app.index()
        assert idx["status"] == "ok"
        print("1. Index endpoint: OK")

        # 2a. Test rejection of non-MRI scan (OOD / validation gate)
        bad_img = Image.new("RGB", (80, 80), color=(100, 150, 200))
        bad_buf = io.BytesIO()
        bad_img.save(bad_buf, format="PNG")
        bad_buf.seek(0)
        try:
            app.upload_mri(UploadFile(filename="color_photo.png", file=bad_buf), db)
            raise AssertionError("Non-MRI image was NOT rejected!")
        except Exception as e:
            assert getattr(e, "status_code", None) == 422
            print(f"2a. Non-MRI rejection check: OK (correctly blocked: {e.detail[:40]}...)")

        # 2b. Test valid MRI upload with genuine brain MRI
        mri_path = ROOT / "data" / "uploads" / "test_mri.png"
        buf = io.BytesIO(mri_path.read_bytes())
        uf = UploadFile(filename="test_mri.png", file=buf)
        upload_out = app.upload_mri(uf, db)
        aid = upload_out["assessment_id"]
        token = upload_out["access_token"]
        print(f"2b. Valid MRI upload: OK (assessment_id={aid}, token={token[:8]}...)")
        print(f"    MRI Risk: {upload_out['mri_risk']}")

        # 3. Test cognitive test
        cog_in = schemas.CognitiveIn(
            assessment_id=aid,
            subject="SUBJ-001",
            payload={"feature_vector": [0.875, 0.9, 1.0, 0.75, 0.05, 0.52, 0.12, 1.0, 0.8, 4.0]}
        )
        cog_out = app.cognitive_test(cog_in, token, db)
        print(f"3. Cognitive test: OK (features={cog_out['features'][:3]}...)")

        # 4. Test prediction + explainability
        pred_in = schemas.PredictIn(assessment_id=aid, subject="SUBJ-001")
        pred_out = app.predict(pred_in, token, db)
        print(f"4. Prediction: OK -> Risk={pred_out['risk']}, Confidence={pred_out['confidence']}")
        print(f"   Modality contribution: {pred_out['modality']}")
        print(f"   Top MRI regions: {pred_out['mri_top_regions']}")
        print(f"   Top Cog indicators: {pred_out['cog_top_indicators']}")

        # 5. Test result
        res_out = app.result(aid, access_token=token, db=db)
        assert res_out["status"] == "done"
        print(f"5. Result retrieval: OK (status={res_out['status']})")

        # 6. Test report HTML
        rep_html = app.report(aid, access_token=token, db=db)
        assert len(rep_html) > 1000
        assert "NeuroVision AI" in rep_html
        print(f"6. Report HTML: OK (length={len(rep_html)} chars)")

        # 7. Model comparison
        comp = app.get_model_comparison()
        print(f"7. Model comparison: OK (keys={list(comp.keys())})")

        print("\nALL END-TO-END PIPELINE CHECKS PASSED PERFECTLY!")
    finally:
        db.close()

if __name__ == "__main__":
    run_test()
