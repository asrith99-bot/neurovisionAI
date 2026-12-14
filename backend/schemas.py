"""Pydantic I/O schemas."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel


class CognitiveIn(BaseModel):
    assessment_id: int
    subject: Optional[str] = None
    payload: dict[str, Any]  # HTML-test JSON ({tests:{...},feature_vector:[...]} or raw tests)


class PredictIn(BaseModel):
    assessment_id: int
    subject: Optional[str] = None
