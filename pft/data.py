"""Data loading: task label files, tile-embedding bags and omics embeddings.

Inputs
------
Task label file (JSON), one per downstream task::

    {
      "label2id": {"Primary": 0, "Metastatic": 1},
      "train": [{"case_id": "case-001", "label_id": 0}, ...],
      "val":   [...],
      "cal":   [...],          # optional, dedicated conformal calibration split
      "test":  [...]
    }

Image embeddings: a directory of ``.pt`` files, one per whole-slide image,
each holding a ``[n_tiles, dim]`` tensor of tile embeddings (or a dict with
such a tensor under ``features``/``embeddings``). The case a slide belongs to
is read from the file name with ``case_id_regex`` (first capture group), or
from an optional ``manifest.csv`` (columns ``case_id,file``) in the same
directory.

Omics embeddings: a parquet/CSV table with a ``case_id`` column and one
numeric column per embedding dimension.
"""
from __future__ import annotations

import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DEFAULT_CASE_ID_REGEX = r"^([^_]+)"  # "case-001_slide2.pt" -> "case-001"
SPLITS = ("train", "val", "cal", "test")

# Column-name fragments that must never be used as omics features.
_NON_FEATURE_TOKENS = ("label", "target", "class", "split")


# --------------------------------------------------------------------------- #
# Task label files
# --------------------------------------------------------------------------- #
def load_task(label_json: str | os.PathLike) -> dict:
    """Load a task label file. Returns a dict with ``label2id`` and splits."""
    with open(label_json) as f:
        task = json.load(f)
    for key in ("label2id", "train", "val", "test"):
        if key not in task:
            raise KeyError(f"{label_json}: missing required key '{key}'")
    task.setdefault("cal", [])
    return task


def task_name(label_json: str | os.PathLike) -> str:
    return Path(label_json).stem


# --------------------------------------------------------------------------- #
# Image embeddings
# --------------------------------------------------------------------------- #
def index_slides(emb_dir: str | os.PathLike,
                 case_id_regex: str = DEFAULT_CASE_ID_REGEX) -> dict[str, list[str]]:
    """Map ``case_id -> sorted list of slide .pt paths``."""
    emb_dir = Path(emb_dir)
    index: dict[str, list[str]] = defaultdict(list)
    manifest = emb_dir / "manifest.csv"
    if manifest.exists():
        with open(manifest) as f:
            for row in csv.DictReader(f):
                index[row["case_id"]].append(str(emb_dir / row["file"]))
    else:
        pattern = re.compile(case_id_regex)
        for p in sorted(emb_dir.glob("*.pt")):
            m = pattern.match(p.stem)
            if m:
                index[m.group(1)].append(str(p))
    return {k: sorted(v) for k, v in index.items()}


def load_tile_embeddings(path: str) -> torch.Tensor:
    """Load one slide as a ``[n_tiles, dim]`` float tensor."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("features", "embeddings", "embedding", "feats"):
            if isinstance(obj.get(key), torch.Tensor):
                obj = obj[key]
                break
        else:
            obj = next(v for v in obj.values() if isinstance(v, torch.Tensor))
    if not isinstance(obj, torch.Tensor):
        raise ValueError(f"unsupported content in {path}: {type(obj)}")
    return (obj.unsqueeze(0) if obj.dim() == 1 else obj).float()


# --------------------------------------------------------------------------- #
# Omics embeddings
# --------------------------------------------------------------------------- #
def load_omics(path: str | os.PathLike) -> tuple[dict[str, np.ndarray], list[str]]:
    """Return ``(case_id -> float32 vector, feature_columns)``.

    Features are all numeric columns except ``case_id`` and any column whose
    name looks like a label (contains label/target/class/split), which guards
    against accidentally training on the target.
    """
    path = str(path)
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    if "case_id" not in df.columns:
        raise ValueError(f"{path}: omics table needs a 'case_id' column")
    cols = [
        c for c in df.columns
        if c != "case_id"
        and pd.api.types.is_numeric_dtype(df[c])
        and not any(tok in str(c).lower() for tok in _NON_FEATURE_TOKENS)
    ]
    if not cols:
        raise ValueError(f"{path}: no numeric feature columns found")
    values = df[cols].to_numpy(dtype=np.float32, copy=True)
    lookup = dict(zip(df["case_id"].astype(str), values))
    return lookup, cols


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class CaseDataset(Dataset):
    """Samples for one split of one task.

    Each item is ``(img_tiles or None, omics_vector or None, label, case_id)``.
    Cases missing a required modality are skipped. For the training split
    every slide of a case is a separate bag; for evaluation splits only the
    first slide (sorted by file name) is used, so each case is scored once.
    """

    def __init__(self, entries, split, slide_index=None, omics_lookup=None):
        self.items = []
        n_missing = 0
        for e in entries:
            cid, label = str(e["case_id"]), int(e["label_id"])
            slides = slide_index.get(cid, []) if slide_index is not None else [None]
            omics = omics_lookup.get(cid) if omics_lookup is not None else None
            if not slides or (omics_lookup is not None and omics is None):
                n_missing += 1
                continue
            if split != "train":
                slides = slides[:1]
            for slide in slides:
                self.items.append((slide, omics, label, cid))
        if n_missing:
            print(f"[data] {split}: skipped {n_missing} cases with a missing modality")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        slide, omics, label, cid = self.items[i]
        img = load_tile_embeddings(slide) if slide is not None else None
        om = torch.from_numpy(omics) if omics is not None else None
        return img, om, label, cid

    def case_label_counts(self, n_classes: int) -> np.ndarray:
        counts = np.zeros(n_classes)
        seen = set()
        for _, _, label, cid in self.items:
            if cid not in seen:
                seen.add(cid)
                counts[label] += 1
        return np.maximum(counts, 1)


def collate(batch):
    """Keep variable-size tile bags as a list; stack omics vectors."""
    imgs = [b[0] for b in batch] if batch[0][0] is not None else None
    omics = torch.stack([b[1] for b in batch]) if batch[0][1] is not None else None
    labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
    case_ids = [b[3] for b in batch]
    return imgs, omics, labels, case_ids
