"""Training batches for SASRec: train_L{L}.npz wrapped in a PyTorch DataLoader.

One training example = one (user, target hour):
  history      the user's last L positive movies before that hour (left-padded with 0)
  targets      the bundle: every movie the user liked in that hour (unordered)

Bundles have different sizes (median 12, max 352), so in each batch the targets are
right-padded with 0 to the biggest bundle in that batch, and target_mask marks the
real ones. History never contains anything from the target hour, so no extra leakage handling is needed here.

exclusion_mask marks, for each example, every movie the user rated (any stars) before
the target hour, plus padding 0. The loss hides these, so training ranks the same
candidates as validation. It comes from Member 1's SeenIndex, queried at hour_start.

Run from the repo root to print one batch:
    python -m src.training.data
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.data.dataset import load_seen_index, load_training

DEFAULT_PROCESSED_DIR = Path(__file__).resolve().parents[2] / "outputs" / "processed"


class TrainingData(Dataset):
    """Item i is just the example index i; the real work happens in collate()."""

    def __init__(self, processed_dir: Path | str = DEFAULT_PROCESSED_DIR, L: int = 50):
        self.examples = load_training(Path(processed_dir), L=L)  # Member 1's loader
        self.seen_index = load_seen_index(Path(processed_dir))  # all ratings, any stars
        self.L = L
        self.catalog_size = self.examples.catalog_size          # N = 3,469; item 0 = padding

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> int:
        return i

    def collate(self, indices: list[int]) -> dict:
        """Turn a list of example indices into one batch of tensors."""
        b = self.examples.batch(indices)                        # Member 1's numpy batch
        targets = torch.as_tensor(b["targets"], dtype=torch.long)
        # Rated before the START of the target hour (never a raw time inside the hour).
        exclusion = self.seen_index.exclusion_mask_batch(b["user_id"], b["hour_start"])
        return {
            "history": torch.as_tensor(b["history"], dtype=torch.long),        # (B, L)
            "targets": targets,                                                # (B, maxT), 0 = padding
            "target_mask": targets > 0,                                        # (B, maxT), True = real target
            "target_size": torch.as_tensor(b["target_size"], dtype=torch.long),  # (B,)
            "user_id": torch.as_tensor(b["user_id"], dtype=torch.long),          # (B,) raw user ID
            "hour_start": torch.as_tensor(b["hour_start"], dtype=torch.long),    # (B,) prediction time
            "exclusion_mask": torch.as_tensor(exclusion),                        # (B, N+1), True = hide
        }


def make_train_loader(data: TrainingData, batch_size: int = 128, seed: int = 0) -> DataLoader:
    """Shuffled batches. The same seed gives the same order every run (for the 3 seeds)."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(data, batch_size=batch_size, shuffle=True, generator=generator,
                      collate_fn=data.collate)


class FeatureTrainingData(TrainingData):
    """Same examples and labels, with prepared metadata supplied to the model."""
    def __init__(self, processed_dir, packed):
        super().__init__(processed_dir, L=50)
        self.packed = torch.as_tensor(packed, dtype=torch.long)
        if len(self.packed) != len(self):
            raise ValueError('Feature/example count mismatch')

    def collate(self, indices):
        batch = super().collate(indices)
        batch['history'] = self.packed[indices]
        return batch


if __name__ == "__main__":
    data = TrainingData(L=50)
    loader = make_train_loader(data, batch_size=4, seed=0)
    batch = next(iter(loader))
    print(f"{len(data)} training examples, {len(loader)} batches of 4, catalog size {data.catalog_size}")
    for name, value in batch.items():
        print(f"  {name:12s} shape {tuple(value.shape)}  dtype {value.dtype}")
    print("first example in the batch:")
    print("  history (last 10):", batch["history"][0, -10:].tolist())
    n = int(batch["target_size"][0])
    print(f"  targets ({n}):", batch["targets"][0, :n].tolist())
