"""Tables: Assessment (+ embedded report). Minimal sensitive data per Phase 13."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Column, DateTime, Integer, String, Text

from db import Base


class Assessment(Base):
    __tablename__ = "assessments"

    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    subject = Column(String(64), default="SUBJ")
    access_token_hash = Column(String(64))
    # MRI branch
    mri_filename = Column(String(256))
    mri_kind = Column(String(16))          # slice | nifti
    mri_probs4 = Column(JSON)              # [mild, moderate, non, verymild]
    mri_risk = Column(JSON)                # [LOW, MODERATE, HIGH]
    # Cognitive branch
    cog_features = Column(JSON)            # 10-d vector
    cog_source = Column(String(32))        # feature_vector | raw_tests
    # Joint
    joint_probs = Column(JSON)
    risk = Column(String(16))
    confidence = Column(JSON)
    margin = Column(JSON)
    modality = Column(JSON)                # {mri, cognitive}
    explanation = Column(JSON)             # full Stage-4 dict
    report_html = Column(Text)
    status = Column(String(16), default="new")  # new|mri_done|cog_done|done
