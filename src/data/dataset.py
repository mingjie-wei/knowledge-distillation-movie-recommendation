"""On-disk schema plus framework-agnostic loaders for the processed outputs.

Files in ``outputs/processed/`` (all NPZ files load with ``np.load(..., allow_pickle=False)``):

  train_L50.npz / train_L100.npz   grouped training examples (canonical L=50; L=100 ablation)
  validation_queries.npz           fixed validation queries
  test_queries.npz                 fixed test queries
  catalog.csv                      item_id <-> movie_id, title, genres, popularity, cohort
  seen_index.npz                   all ratings, for timestamp-aware candidate exclusion
  manifest.json                    configuration, checksums, counts, output files

Variable-sized groups (targets, seen items) are stored flattened with CSR offsets:
``values[offsets[i]:offsets[i+1]]`` belongs to row i, and ``len(offsets) == n_rows + 1``.

Hourly protocol: ``target_timestamp`` is the PREDICTION time and equals ``hour_start`` (the start
of the target UTC hour). ``history_timestamps`` hold RAW event times (audit); ``history_hour_start``
holds each history item's hour group. ``target_event_timestamps`` (aligned with
``target_item_ids``) hold the raw times of the target ratings.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .candidate_mask import SeenIndex, exclusion_mask

PAD_ID = 0
TRAIN_FILE = "train_L{L}.npz"
QUERY_FILE = "{split}_queries.npz"
CATALOG_FILE = "catalog.csv"
SEEN_INDEX_FILE = "seen_index.npz"
MANIFEST_FILE = "manifest.json"

TRAIN_SHARED_KEYS = ("sample_id", "user_id", "hour_start", "target_timestamp",
                     "history_length_full", "target_offsets", "target_item_ids",
                     "target_event_timestamps", "target_size")
TRAIN_PER_L_KEYS = ("history", "history_timestamps", "history_hour_start", "input_length")


# ---------------------------------------------------------------------------------------------
# Writers (used by src/data/prepare_data.py)
# ---------------------------------------------------------------------------------------------
def write_npz(path: Path, **arrays) -> Path:
    """np.savez_compressed into memory, then one sequential write.

    np.savez seeks back and forth inside the zip; on cloud-synced folders (OneDrive File
    Provider) that can raise ``TimeoutError``. A temporary file plus rename keeps writes atomic.
    """
    import io
    import os
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(buf.getbuffer())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def save_training(train: dict, L: int, out_dir: Path, catalog_size: int) -> Path:
    path = Path(out_dir) / TRAIN_FILE.format(L=L)
    arrays = {k: train[k] for k in TRAIN_SHARED_KEYS}
    for k in TRAIN_PER_L_KEYS:
        arrays[k] = train[f"{k}_L{L}"]
    write_npz(path, **arrays, max_len=np.int64(L), catalog_size=np.int64(catalog_size),
                        pad_id=np.int64(PAD_ID))
    return path


def save_queries(queries: dict, split: str, out_dir: Path, catalog_size: int,
                 sequence_lengths) -> Path:
    path = Path(out_dir) / QUERY_FILE.format(split=split)
    write_npz(path, **queries, catalog_size=np.int64(catalog_size),
                        pad_id=np.int64(PAD_ID),
                        sequence_lengths=np.asarray(sequence_lengths, np.int64))
    return path


# ---------------------------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------------------------
def _csr(values: np.ndarray, offsets: np.ndarray, i: int) -> np.ndarray:
    return values[offsets[i]:offsets[i + 1]]


def load_catalog(processed_dir: Path) -> pd.DataFrame:
    """One row per item (item_id 1..N). item_id 0 is padding and has no row."""
    return pd.read_csv(Path(processed_dir) / CATALOG_FILE)


def load_seen_index(processed_dir: Path) -> SeenIndex:
    return SeenIndex.load(Path(processed_dir) / SEEN_INDEX_FILE)


class TrainingExamples:
    """Arrays from ``train_L{L}.npz`` loaded into memory.

    Shapes: history (n, L) int32 left-padded with 0 (most recent item in the last column);
    history_timestamps (n, L) int32 raw event times, 0 at padding; history_hour_start (n, L)
    int32 hour group of each item, 0 at padding (equal values = same hourly group).
    """

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as z:
            self.data = {k: z[k] for k in z.files}
        self.max_len = int(self.data["max_len"])
        self.catalog_size = int(self.data["catalog_size"])

    def __len__(self) -> int:
        return len(self.data["sample_id"])

    def __getattr__(self, name):
        try:
            return self.__dict__["data"][name]
        except KeyError:
            raise AttributeError(name) from None

    def targets(self, i: int) -> np.ndarray:
        """Unordered target set of example i (sorted ascending for determinism)."""
        return _csr(self.data["target_item_ids"], self.data["target_offsets"], i)

    def example(self, i: int) -> dict:
        d = self.data
        return {"sample_id": int(d["sample_id"][i]), "user_id": int(d["user_id"][i]),
                "hour_start": int(d["hour_start"][i]),
                "target_timestamp": int(d["target_timestamp"][i]),
                "history": d["history"][i], "history_timestamps": d["history_timestamps"][i],
                "history_hour_start": d["history_hour_start"][i],
                "input_length": int(d["input_length"][i]),
                "history_length_full": int(d["history_length_full"][i]),
                "targets": self.targets(i),
                "target_event_timestamps": _csr(d["target_event_timestamps"], d["target_offsets"], i)}

    def batch(self, indices) -> dict:
        """Numpy batch. ``targets`` is (B, max_targets) right-padded with 0; ``target_size`` gives
        the true sizes. Wrap in torch tensors on the model side."""
        idx = np.asarray(indices, dtype=np.int64)
        d = self.data
        sizes = d["target_size"][idx]
        tgt = np.zeros((len(idx), int(sizes.max()) if len(idx) else 0), dtype=np.int32)
        for b, i in enumerate(idx):
            tgt[b, :sizes[b]] = self.targets(int(i))
        return {"sample_id": d["sample_id"][idx], "user_id": d["user_id"][idx],
                "hour_start": d["hour_start"][idx],
                "target_timestamp": d["target_timestamp"][idx], "history": d["history"][idx],
                "input_length": d["input_length"][idx], "targets": tgt, "target_size": sizes}


class EvalQueries:
    """Arrays from ``{validation,test}_queries.npz``."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as z:
            self.data = {k: z[k] for k in z.files}
        self.catalog_size = int(self.data["catalog_size"])

    def __len__(self) -> int:
        return len(self.data["query_id"])

    def __getattr__(self, name):
        try:
            return self.__dict__["data"][name]
        except KeyError:
            raise AttributeError(name) from None

    def targets(self, i: int) -> np.ndarray:
        return _csr(self.data["target_item_ids"], self.data["target_offsets"], i)

    def seen_item_ids(self, i: int) -> np.ndarray:
        """All in-catalog items rated (1-5) strictly before the query time. Not truncated."""
        return _csr(self.data["seen_item_ids"], self.data["seen_offsets"], i)

    def seen_movie_ids_raw(self, i: int) -> np.ndarray:
        """All raw movie IDs rated strictly before the query time, including out-of-catalog."""
        return _csr(self.data["seen_movie_ids_raw"], self.data["seen_movie_offsets"], i)

    def exclusion_mask(self, i: int) -> np.ndarray:
        """(catalog_size + 1,) bool, True = exclude."""
        return exclusion_mask(self.seen_item_ids(i), self.catalog_size)

    def query(self, i: int, L: int = 50) -> dict:
        d = self.data
        return {"query_id": int(d["query_id"][i]), "user_id": int(d["user_id"][i]),
                "hour_start": int(d["hour_start"][i]),
                "target_timestamp": int(d["target_timestamp"][i]),
                "history": d[f"history_L{L}"][i],
                "history_timestamps": d[f"history_timestamps_L{L}"][i],
                "history_hour_start": d[f"history_hour_start_L{L}"][i],
                "input_length": int(d[f"input_length_L{L}"][i]),
                "history_length_full": int(d["history_length_full"][i]),
                "targets": self.targets(i), "seen_item_ids": self.seen_item_ids(i),
                "candidate_count": int(d["candidate_count"][i])}


def load_training(processed_dir: Path, L: int = 50) -> TrainingExamples:
    return TrainingExamples(Path(processed_dir) / TRAIN_FILE.format(L=L))


def load_queries(processed_dir: Path, split: str) -> EvalQueries:
    if split not in ("validation", "test"):
        raise ValueError("split must be 'validation' or 'test'")
    return EvalQueries(Path(processed_dir) / QUERY_FILE.format(split=split))
