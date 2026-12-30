"""Fixed sample order, partitions and evaluation settings of the main table."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "artifacts" / "reference"
SPLIT_DIR = ROOT / "splits"
DATASETS = ("BACE", "BBBP", "D4LA", "DocLayNet")
SEEDS = tuple(range(5))
HEADS = ("LR", "SVM")
METRICS = ("accuracy", "auc", "f1", "precision", "recall")
SPLITS = ("train", "val", "test")
GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
BITS = 4096
WIDTH = 60
ROUNDS = 3


def metadata(dataset):
    return json.loads((SPLIT_DIR / "manifest.json").read_text(encoding="utf-8"))[dataset]


def load_index(dataset):
    info = metadata(dataset)
    path = SPLIT_DIR / f"{dataset}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["split_sha256"]:
        raise ValueError(f"Invalid split manifest: {path}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
