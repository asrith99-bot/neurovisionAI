"""PyTorch dataset for MRI_Dataset/Class_*/subject*.nii* with patient-level splits.

Expected layout:
    MRI_Dataset/
    ├── Class_1/subject001.nii.gz ...
    ├── Class_2/...
    └── Class_3/...

Label mapping is EXPLICIT and saved with splits — never silently rename classes.
Requires: torch, nibabel (see ../requirements-full.txt).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError as e:  # friendly error on CPU-only demo env
    raise ImportError("dataset.py needs torch. For the CPU demo run demo_synthetic.py instead.") from e

from preprocessing import PreprocessConfig, preprocess_file


def discover_files(root: str | Path, label_map: dict[str, int] | None = None):
    """Walk MRI_Dataset -> list of (path, label, subject_id, original_class)."""
    root = Path(root)
    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"no class dirs in {root}")
    if label_map is None:
        label_map = {d.name: i for i, d in enumerate(class_dirs)}
    items = []
    for d in class_dirs:
        for f in sorted(d.glob("subject*.nii*")):
            items.append({
                "path": str(f),
                "label": label_map[d.name],
                "subject_id": f.name.split(".")[0],
                "original_class": d.name,
            })
    return items, label_map


def patient_split(items: list[dict], seed: int = 42,
                  ratios: tuple[float, float, float] = (0.7, 0.15, 0.15)):
    """Patient-level stratified-ish split. One subject -> exactly one split."""
    rng = np.random.default_rng(seed)
    by_label: dict[int, list[dict]] = {}
    for it in items:
        by_label.setdefault(it["label"], []).append(it)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for _, group in by_label.items():
        idx = rng.permutation(len(group))
        n = len(group)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        for j, k in enumerate(idx):
            if j < n_train:
                splits["train"].append(group[k])
            elif j < n_train + n_val:
                splits["val"].append(group[k])
            else:
                splits["test"].append(group[k])
    return splits


class MRIDataset(Dataset):
    def __init__(self, items: list[dict], cfg: PreprocessConfig, cache: bool = False):
        self.items = items
        self.cfg = cfg
        self.cache = cache
        self._mem: dict[str, np.ndarray] = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index: int):
        it = self.items[index]
        if it["path"] in self._mem:
            arr = self._mem[it["path"]]
        else:
            arr = preprocess_file(it["path"], self.cfg)
            if self.cache:
                self._mem[it["path"]] = arr
        return (torch.from_numpy(arr),
                torch.tensor(it["label"], dtype=torch.long),
                it["subject_id"])


def save_splits(splits: dict, label_map: dict, path: str | Path,
                risk_map: dict[str, str] | None = None):
    Path(path).write_text(json.dumps(
        {"label_map": label_map, "risk_map": risk_map,
         "splits": {k: v for k, v in splits.items()}}, indent=2))
    print(f"saved splits -> {path} | train={len(splits['train'])} "
          f"val={len(splits['val'])} test={len(splits['test'])} | map={label_map}")
