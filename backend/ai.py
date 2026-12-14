"""Backend AI bridge: REAL checkpoints + Stage 2/3/4 code. No mocks.

MRI model: experiments/prod_out/best_cnn.pt (production winner, 80px) with
fallback to experiments/real_out/tiny_vit.pt. Fusion: posterior_fusion.pt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for _p in ("experiments", "stage1_mri_vit", "stage2_cognitive",
           "stage3_multimodal", "stage4_explain"):
    sys.path.insert(0, str(ROOT / _p))

from explain import (  # noqa: E402
    CLS4, RISK, build_explanation, load_fusion, load_mri_model, probs4_to_risk,
)
from features import from_html_json  # noqa: E402
from report import render_html  # noqa: E402

PROD_CKPT = ROOT / "experiments" / "prod_out" / "best_cnn.pt"
FALLBACK_CKPT = ROOT / "experiments" / "real_out" / "tiny_vit.pt"
IMG = 64  # default; overwritten from checkpoint meta on load
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

_M: dict = {}


def load_all() -> dict:
    global IMG
    if not _M:
        ckpt = PROD_CKPT if PROD_CKPT.exists() else FALLBACK_CKPT
        mri, mmeta = load_mri_model(ckpt)
        IMG = int(mmeta.get("img", 64))
        fus, fmeta = load_fusion(ROOT / "stage3_multimodal" / "posterior_fusion.pt")
        _M.update(mri=mri, fus=fus, fmeta=fmeta, ckpt=str(ckpt))
        print(f"[ai] MRI model: {ckpt.name} (img={IMG})")
    return _M


def prep(pil_img: Image.Image):
    load_all()
    rgb = np.asarray(pil_img.convert("RGB").resize((IMG, IMG)))
    x = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return (x - _MEAN) / _STD, rgb


def validate_mri_slice(pil_img: Image.Image) -> tuple[bool, str]:
    """Validate that an uploaded 2D image is an authentic brain MRI scan.

    Checks:
    1. Minimum resolution & aspect ratio (allows standard clinical aspect ratios up to 2.5).
    2. Color / Chromatic dispersion (MRIs are physical single-channel monochrome signals;
       tolerates minor JPEG compression chroma or tiny PACS orientation letters).
    3. Dynamic range / Contrast (avoids blank or solid images).
    4. Rejects documents or solid white backgrounds.
    """
    w, h = pil_img.size
    if w < 32 or h < 32:
        return False, f"Image resolution too low ({w}×{h}). Minimum required resolution is 32×32."

    aspect = max(w, h) / min(w, h)
    if aspect > 2.5:
        return False, f"Extreme aspect ratio ({aspect:.2f} > 2.50). Brain MRI scans are typically centered in a standard field of view."

    # Convert to RGB array
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)

    # 1. Color check (MRI scans are single-channel grayscale)
    rg = np.abs(arr[:, :, 0] - arr[:, :, 1])
    rb = np.abs(arr[:, :, 0] - arr[:, :, 2])
    gb = np.abs(arr[:, :, 1] - arr[:, :, 2])
    chroma = (rg + rb + gb) / 3.0
    mean_chroma = float(np.mean(chroma))
    color_pixel_ratio = float(np.mean(chroma > 25.0))

    if mean_chroma > 16.0 or color_pixel_ratio > 0.18:
        return False, (
            f"Color detected (chroma index: {mean_chroma:.1f}). Clinical brain MRI scans are monochrome grayscale acquisitions. "
            "Uploaded file appears to be a natural photo, illustration, or non-medical graphic."
        )

    # Grayscale luminance
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # 2. Dynamic range check
    min_val, max_val = float(gray.min()), float(gray.max())
    if max_val - min_val < 25.0:
        return False, "Insufficient dynamic range or blank image."

    # 3. Reject solid white document scans
    if float(np.mean(gray > 220)) > 0.90:
        return False, "Document or solid white background detected. MRI scans require dark scanner air background."

    return True, "Valid Brain MRI Scan"


def validate_mri_volume(path: str | Path) -> tuple[bool, str]:
    """Validate that a 3D NIfTI file contains a valid cranial MRI volume."""
    import nibabel as nib
    try:
        vol_obj = nib.load(str(path))
        data = np.asarray(vol_obj.dataobj)
    except Exception as e:
        return False, f"Cannot parse NIfTI volume: {e}"

    if data.ndim == 4:
        data = data[..., 0]

    if data.ndim != 3:
        return False, f"Invalid NIfTI dimensionality ({data.ndim}D). Expected 3D brain volume."

    x, y, z = data.shape
    if x < 32 or y < 32 or z < 8:
        return False, f"Volume resolution too small ({x}x{y}x{z}). Expected at least 32x32x8 voxels."

    # Check central axial slice
    mid_z = z // 2
    s = data[:, :, mid_z].astype(np.float32)
    lo, hi = np.percentile(s, (1, 99))
    if hi - lo < 1e-4:
        return False, "NIfTI volume contains uniform or blank voxel values."

    s_norm = np.clip((s - lo) / max(hi - lo, 1e-8) * 255.0, 0, 255).astype(np.uint8)
    gray = s_norm.astype(np.float32)
    h, w = gray.shape

    cw, ch = max(2, w // 10), max(2, h // 10)
    corners = np.concatenate([
        gray[:ch, :cw].ravel(), gray[:ch, -cw:].ravel(),
        gray[-ch:, :cw].ravel(), gray[-ch:, -cw:].ravel()
    ])
    corner_mean = float(np.mean(corners))
    if corner_mean > 50.0:
        return False, f"Invalid NIfTI background (corner intensity: {corner_mean:.1f}/255). Scanner air must surround the brain."

    center = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    center_mean = float(np.mean(center))
    if center_mean < 25.0:
        return False, "No cranial mass detected in central axial slices."

    return True, "Valid NIfTI Brain MRI Volume"


@torch.no_grad()
def mri_from_pil(pil_img: Image.Image) -> dict:
    load_all()
    x, rgb = prep(pil_img)
    p4 = torch.softmax(_M["mri"](x), 1).numpy()[0]
    return {"p4": [round(float(v), 4) for v in p4],
            "risk": [round(float(v), 4) for v in probs4_to_risk(p4)],
            "tensor": x, "rgb": rgb}


@torch.no_grad()
def mri_from_nifti(path: str | Path) -> dict:
    """NIfTI: classify 5 central axial slices, mean-pool (=(patient pooling idea)."""
    import nibabel as nib
    load_all()
    vol = np.asarray(nib.load(str(path)).dataobj)
    if vol.ndim == 4:
        vol = vol[..., 0]
    z = vol.shape[2]
    idx = [min(max(z // 2 + d, 0), z - 1) for d in (-2, -1, 0, 1, 2)]
    ps, rep = [], None
    for k, i in enumerate(idx):
        s = vol[:, :, i].astype(np.float32)
        lo, hi = np.percentile(s, (1, 99))
        s = np.clip((s - lo) / max(hi - lo, 1e-8) * 255, 0, 255).astype(np.uint8)
        r = mri_from_pil(Image.fromarray(s).convert("RGB"))
        ps.append(r["p4"])
        if k == 2:
            rep = r
    p4 = np.mean(ps, axis=0)
    rep["p4"] = [round(float(v), 4) for v in p4]
    rep["risk"] = [round(float(v), 4) for v in probs4_to_risk(p4)]
    rep["n_slices"] = len(idx)
    return rep


def cog_from_payload(payload: dict):
    if "feature_vector" in payload:
        return np.asarray(payload["feature_vector"], dtype=np.float32), "feature_vector"
    tests = payload.get("tests", payload)
    return from_html_json(tests), "raw_tests"
