import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import Config, run_pipeline  # noqa: E402


def frame(rows):
    """rows: (user_id, movie_id, rating, timestamp)."""
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])


@pytest.fixture
def build():
    """Run the full pipeline on synthetic ratings with explicit cutoffs and short windows."""
    def _build(rows, train_cut, val_cut, lengths=(2, 3), min_train_positives=5):
        cfg = Config(sequence_lengths=lengths, canonical_sequence_length=lengths[0],
                     min_train_positives=min_train_positives)
        return run_pipeline(frame(rows), cfg=cfg, cutoffs=(train_cut, val_cut))
    return _build
