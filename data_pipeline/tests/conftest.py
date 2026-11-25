import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import Config, run_pipeline  # noqa: E402

H = 3600


def at(hour: int, seconds: int = 0) -> int:
    """Unix time ``seconds`` into UTC hour number ``hour`` (hour 0 = 1970-01-01 00:00)."""
    return hour * H + seconds


def frame(rows):
    """rows: (user_id, movie_id, rating, timestamp)."""
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])


@pytest.fixture
def build():
    """Run the full pipeline on synthetic ratings with explicit RAW cutoffs and short windows.

    The hour-aligned split boundaries are derived from the raw cutoffs exactly as in production.
    """
    def _build(rows, raw_train_cut, raw_val_cut, lengths=(2, 3), min_train_positives=5,
               group_seconds=H):
        cfg = Config(sequence_lengths=lengths, canonical_sequence_length=lengths[0],
                     min_train_positives=min_train_positives, group_seconds=group_seconds)
        return run_pipeline(frame(rows), cfg=cfg, cutoffs=(raw_train_cut, raw_val_cut))
    return _build
