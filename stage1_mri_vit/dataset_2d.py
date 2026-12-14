"""2D-slice dataset for OASIS Kaggle mirrors (Colab-Free friendly).

Supported layouts:
  A) Kaggle leakage-free mirror:
       root/train/<class>/*.jpg, root/test/<class>/*.jpg
       + oasis_train_patients_metadata.csv / oasis_test_patients_metadata.csv
  B) Flat mirror (ImagesOASIS):
       root/<class>/*.jpg  (filenames contain patient id, e.g. OAS1_0001_...)
  C) Generic: root/<class>/*.png|*.jpg

Patient ID resolution order:
  1. metadata CSV lookup (if --meta provided, match on filename stem)
  2. regex prefix from filename (default: first two '_' parts, e.g. OAS1_0042)
  3. fallback: whole stem (each slice = own patient — warns about leakage)

Requires: torch, torchvision, PIL (see requirements-full.txt + timm for train_2d.py).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms
    from PIL import Image
except ImportError as e:
    raise ImportError("dataset_2d.py needs torch+torchvision+PIL (Colab/GPU env).") from e

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# CDR-style default mapping for OASIS 4-class mirrors -> 3-class risk.
# Adjust to YOUR folder names and document it.
DEFAULT_RISK_MAP_4TO3 = {
    "NonDemented": "LOW",
    "VeryMildDemented": "MODERATE",
    "MildDemented": "HIGH",
    "ModerateDemented": "HIGH",
}


def normalize_cls(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def discover_slices(root: str | Path, split: str | None = None):
    """Return (items, classes). items: {path, label, class_name}."""
    root = Path(root)
    base = root / split if split and (root / split).is_dir() else root
    class_dirs = sorted([d for d in base.iterdir() if d.is_dir()]);
    if not class_dirs:  # maybe root itself has images of one class? no -> error
        raise FileNotFoundError(f"no class dirs in {base}")
    classes = [d.name for d in class_dirs]
    items = []
    for ci, d in enumerate(class_dirs):
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMG_EXTS:
                items.append({"path": str(f), "label": ci, "class_name": d.name,
                              "stem": f.stem})
    return items, classes


def load_meta_map(meta_csv: str | Path | None):
    """Map filename-stem -> patient id from metadata CSV (tries common columns)."""
    if not meta_csv:
        return {}
    meta_csv = Path(meta_csv)
    if not meta_csv.exists():
        print(f"WARN: meta {meta_csv} not found, using filename heuristic")
        return {}
    with open(meta_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    cols = [c.lower() for c in rows[0].keys()]
    id_col = next((c for c in rows[0].keys()
                   if c.lower() in ("patient_id", "subject", "id", "oasis_id")), None)
    file_col = next((c for c in rows[0].keys()
                     if c.lower() in ("filename", "file", "image", "slice", "path")), None)
    m = {}
    for r in rows:
        pid = r.get(id_col, "") if id_col else ""
        key = (Path(r.get(file_col, "")).stem if file_col and r.get(file_col)
               else pid)
        if key:
            m[key] = pid or key
            m[Path(key).stem] = pid or key
    print(f"loaded {len(m)} meta entries from {meta_csv.name}")
    return m


def patient_id_of(item: dict, meta_map: dict, pattern: str = r"^([A-Za-z0-9]+_[A-Za-z0-9]+)"):
    stem = item["stem"]
    if stem in meta_map:
        return meta_map[stem]
    mt = re.match(pattern, stem)
    if mt:
        return mt.group(1)
    return stem  # fallback (leakage risk — warn once at split time)


def attach_patients(items, meta_csv=None, pattern=r"^([A-Za-z0-9]+_[A-Za-z0-9]+)"):
    meta = load_meta_map(meta_csv)
    for it in items:
        it["patient_id"] = patient_id_of(it, meta, pattern)
    return items


def patient_split(items: list[dict], seed=42, ratios=(0.7, 0.15, 0.15)):
    """Group by patient_id; each patient -> exactly one split (stratified by majority label)."""
    rng = np.random.default_rng(seed)
    pats: dict[str, list[dict]] = {}
    for it in items:
        pats.setdefault(it.get("patient_id", it["stem"]), []).append(it)
    by_label: dict[int, list[str]] = {}
    for pid, grp in pats.items():
        maj = int(np.bincount([g["label"] for g in grp]).argmax())
        by_label.setdefault(maj, []).append(pid)
    n_stem_only = sum(1 for pid in pats if len(pats[pid]) == 1)
    if n_stem_only == len(pats):
        print("WARN: every 'patient' has 1 slice — patient grouping likely failed. "
              "Accuracy may be inflated by leakage. Fix --meta or --pid-pattern.")
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for lab, pids in by_label.items():
        order = rng.permutation(pids)
        n = len(order)
        n_tr, n_va = int(n * ratios[0]), int(n * ratios[1])
        for j, pid in enumerate(order):
            k = "train" if j < n_tr else ("val" if j < n_tr + n_va else "test")
            splits[k].extend(pats[pid])
    sizes = {k: (len(v), len({x.get('patient_id') for x in v})) for k, v in splits.items()}
    print(f"patient split (slices, patients): {sizes}")
    return splits


def tfms(img_size=224, train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(7),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class SliceDataset(Dataset):
    def __init__(self, items, train=True, img_size=224):
        self.items = items
        self.t = tfms(img_size, train)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(it["path"]).convert("RGB")
        return (self.t(img), torch.tensor(it["label"], dtype=torch.long),
                it.get("patient_id", it["stem"]))
