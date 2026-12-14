"""Small standard-library security helpers for assessment access."""

from __future__ import annotations

import hashlib
import hmac
import secrets


def new_assessment_token() -> str:
    return secrets.token_urlsafe(32)


def assessment_token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def assessment_token_matches(stored_digest: str, supplied_token: str) -> bool:
    return hmac.compare_digest(stored_digest, assessment_token_digest(supplied_token))


def upload_extension(filename: str | None) -> str | None:
    normalized = (filename or "").lower()
    return next(
        (suffix for suffix in (".nii.gz", ".nii", ".png", ".jpg", ".jpeg")
         if normalized.endswith(suffix)),
        None,
    )
