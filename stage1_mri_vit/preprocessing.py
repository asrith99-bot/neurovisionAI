"""Stage 1 — MRI preprocessing pipeline.

MRI (.nii/.nii.gz)
  -> Load 3D volume
  -> Orientation normalization (canonical RAS)
  -> Noise / artifact handling (clip + Gaussian smooth + background mask)
  -> Brain extraction / segmentation (simple intensity + connected-component mask;
     use HD-BET/pre-stripped data for real runs — see notes)
  -> Resize (to fixed shape, e.g. 128^3)
  -> Intensity normalization (z-score on brain voxels, or [0,1])
  -> Data augmentation (train only)
  -> Model input (C, D, H, W) float32

CPU-only: requires nibabel + numpy (+scipy if available, else numpy fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

try:
    from scipy import ndimage as ndi

    _HAS_SCIPY = True
except ImportError:  # lightweight fallback
    _HAS_SCIPY = False


@dataclass
class PreprocessConfig:
    target_shape: tuple[int, int, int] = (128, 128, 128)
    intensity: str = "zscore"  # "zscore" | "01"
    clip_percentiles: tuple[float, float] = (0.5, 99.5)
    smooth_sigma: float = 0.5  # 0 = off
    augment: bool = False
    seed: int = 42


# ---------------------------------------------------------------- load / orient

def load_volume(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load .nii/.nii.gz -> (volume float32, affine)."""
    img = nib.load(str(path))
    vol = np.asarray(img.dataobj, dtype=np.float32)
    if vol.ndim == 4:  # take first 3D volume if 4D
        vol = vol[..., 0]
    return vol, np.asarray(img.affine)


def orientation_normalize(vol: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Reorient to canonical RAS using nibabel (handles differing orientations)."""
    img = nib.Nifti1Image(vol, affine)
    canonical = nib.as_closest_canonical(img)
    return np.asarray(canonical.dataobj, dtype=np.float32)


# ------------------------------------------------------- denoise / skull-strip

def denoise(vol: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    lo, hi = np.percentile(vol, cfg.clip_percentiles)
    vol = np.clip(vol, lo, hi).astype(np.float32)
    if cfg.smooth_sigma > 0 and _HAS_SCIPY:
        vol = ndi.gaussian_filter(vol, sigma=cfg.smooth_sigma).astype(np.float32)
    return vol


def simple_brain_mask(vol: np.ndarray) -> np.ndarray:
    """Lightweight brain-ish mask: Otsu-like threshold + largest component + fill holes.

    NOTE: for real results prefer pre-skull-stripped data (OASIS mirrors) or HD-BET/
    MONAI brain extraction. This keeps the demo dependency-free and deterministic.
    """
    if _HAS_SCIPY:
        hist, edges = np.histogram(vol.ravel(), bins=64)
        centers = (edges[:-1] + edges[1:]) / 2
        # Otsu threshold
        w = np.cumsum(hist).astype(float);
        means = np.cumsum(hist * centers) / np.maximum(w, 1)
        gmean = means[-1]
        between = w * (np.maximum(len(w) - w, 1)) * (means - gmean) ** 2
        thresh = float(centers[int(np.nanargmax(between))])
        mask = vol > thresh
        labeled, n = ndi.label(mask)
        if n == 0:
            return np.ones_like(vol, dtype=bool)
        sizes = ndi.sum(mask, labeled, range(1, n + 1))
        mask = labeled == (int(np.argmax(sizes)) + 1)
        mask = ndi.binary_fill_holes(mask)
        mask = ndi.binary_closing(mask, iterations=2)
        return mask
    # numpy fallback: top-40% intensities
    return vol > np.percentile(vol, 60)


def apply_brain_mask(vol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = simple_brain_mask(vol)
    return (vol * mask).astype(np.float32), mask


# ------------------------------------------------------------- resize/normalize

def resize_volume(vol: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    if vol.shape == shape:
        return vol.astype(np.float32)
    if _HAS_SCIPY:
        factors = [t / s for t, s in zip(shape, vol.shape)]
        return ndi.zoom(vol, factors, order=1).astype(np.float32)
    # numpy fallback: center-crop or zero-pad (no interpolation)
    out = np.zeros(shape, dtype=np.float32)
    src = [slice(max(0, (s - t) // 2), max(0, (s - t) // 2) + min(s, t))
           for s, t in zip(vol.shape, shape)]
    dst = [slice(max(0, (t - s) // 2), max(0, (t - s) // 2) + min(s, t))
           for s, t in zip(vol.shape, shape)]
    out[tuple(dst)] = vol[tuple(src)]
    return out


def normalize_intensity(vol: np.ndarray, mask: np.ndarray | None, mode: str) -> np.ndarray:
    vox = vol[mask] if mask is not None else vol.ravel()
    if mode == "zscore":
        mu, sd = float(vox.mean()), float(vox.std() + 1e-8)
        return ((vol - mu) / sd).astype(np.float32)
    if mode == "01":
        lo, hi = float(vox.min()), float(vox.max())
        return ((vol - lo) / max(hi - lo, 1e-8)).astype(np.float32)
    raise ValueError(f"unknown intensity mode: {mode}")


# ------------------------------------------------------------------ augmentation

def augment(vol: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.5:  # axial flip
        vol = vol[:, :, ::-1].copy()
    if rng.random() < 0.5:  # small intensity shift
        vol = (vol + rng.normal(0, 0.05)).astype(np.float32)
    if rng.random() < 0.3 and _HAS_SCIPY:  # small rotation in axial plane
        angle = float(rng.uniform(-7, 7))
        vol = ndi.rotate(vol, angle, axes=(0, 1), reshape=False, order=1).astype(np.float32)
    return vol


# ------------------------------------------------------------------ full pipeline

def preprocess_file(path: str | Path, cfg: PreprocessConfig,
                     rng: np.random.Generator | None = None) -> np.ndarray:
    """Run full pipeline on one file -> (C=1, D, H, W) float32."""
    vol, affine = load_volume(path)
    vol = orientation_normalize(vol, affine)
    vol = denoise(vol, cfg)
    vol, mask = apply_brain_mask(vol)
    vol = resize_volume(vol, cfg.target_shape)
    mask_r = resize_volume(mask.astype(np.float32), cfg.target_shape) > 0.5
    vol = normalize_intensity(vol, mask_r, cfg.intensity)
    if cfg.augment:
        rng = rng or np.random.default_rng(cfg.seed)
        vol = augment(vol, rng)
    return vol[np.newaxis].astype(np.float32)  # add channel dim


def preprocess_array(vol: np.ndarray, cfg: PreprocessConfig,
                     rng: np.random.Generator | None = None) -> np.ndarray:
    """Same pipeline for an in-memory 3D array (synthetic/demo use)."""
    vol = np.asarray(vol, dtype=np.float32)
    vol = denoise(vol, cfg)
    vol, mask = apply_brain_mask(vol)
    vol = resize_volume(vol, cfg.target_shape)
    mask_r = resize_volume(mask.astype(np.float32), cfg.target_shape) > 0.5
    vol = normalize_intensity(vol, mask_r, cfg.intensity)
    if cfg.augment:
        rng = rng or np.random.default_rng(cfg.seed)
        vol = augment(vol, rng)
    return vol[np.newaxis].astype(np.float32)


if __name__ == "__main__":
    import argparse, json

    ap = argparse.ArgumentParser(description="Preprocess one MRI file")
    ap.add_argument("input", help=".nii / .nii.gz path")
    ap.add_argument("--out", default="preprocessed.npy")
    ap.add_argument("--shape", nargs=3, type=int, default=[128, 128, 128])
    ap.add_argument("--intensity", default="zscore", choices=["zscore", "01"])
    args = ap.parse_args()
    cfg = PreprocessConfig(target_shape=tuple(args.shape), intensity=args.intensity)
    arr = preprocess_file(args.input, cfg)
    np.save(args.out, arr)
    print(json.dumps({"in": args.input, "out": args.out, "shape": list(arr.shape),
                      "mean": float(arr.mean()), "std": float(arr.std())}, indent=2))
