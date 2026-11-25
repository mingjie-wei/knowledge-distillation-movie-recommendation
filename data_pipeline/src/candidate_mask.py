"""Timestamp-aware candidate exclusion.

``SeenIndex`` stores every rating (1-5 stars, in or out of the catalog) once, as a per-user
event list sorted by (timestamp, movie_id). Exclusion sets are computed at query time, so no
dense per-example mask is ever stored.

Rule for a prediction made for ``user`` at time ``t``:

* exclude every in-catalog movie the user rated at a timestamp STRICTLY LESS than ``t``
  (any rating, regardless of whether it appears in the 50/100-item input window);
* do NOT exclude movies rated at ``t`` or later;
* always exclude padding item 0.

Mask convention: boolean array of length ``catalog_size + 1`` indexed by item ID,
``True = exclude`` (set the score to -inf), ``False = valid candidate``.

Example::

    index = SeenIndex.load("outputs/processed/seen_index.npz")
    mask = index.exclusion_mask(user_id=10, timestamp=975_000_000)   # (N+1,) bool
    scores[mask] = -np.inf                                            # numpy
    # torch: scores = scores.masked_fill(torch.as_tensor(mask, device=scores.device), float("-inf"))
    # batch: masks = index.exclusion_mask_batch(user_ids, timestamps)  # (B, N+1) bool
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PAD_ID = 0


def exclusion_mask(seen_item_ids, catalog_size: int) -> np.ndarray:
    """Dense mask from a sparse list of item IDs. True = exclude. Index 0 (padding) is always True."""
    mask = np.zeros(int(catalog_size) + 1, dtype=bool)
    mask[PAD_ID] = True
    ids = np.asarray(seen_item_ids, dtype=np.int64)
    if ids.size:
        if ids.min() < 1 or ids.max() > catalog_size:
            raise ValueError("seen item IDs must lie in [1, catalog_size]")
        mask[ids] = True
    return mask


@dataclass
class SeenIndex:
    user_ids: np.ndarray        # (U,) int64, ascending
    offsets: np.ndarray         # (U+1,) int64; events of user k are [offsets[k], offsets[k+1])
    timestamps: np.ndarray      # (E,) int64, ascending within each user
    movie_ids: np.ndarray       # (E,) int64 raw MovieLens IDs (out-of-catalog included)
    item_ids: np.ndarray        # (E,) int32 contiguous IDs, 0 = out of catalog
    ratings: np.ndarray         # (E,) int8, 1..5
    movie_to_item: np.ndarray   # dense lookup raw movie_id -> item_id (frozen catalog)
    catalog_size: int

    # ---- construction -----------------------------------------------------------------------
    @classmethod
    def from_ratings(cls, ratings: pd.DataFrame, movie_to_item: np.ndarray,
                     catalog_size: int) -> "SeenIndex":
        """Build from a DataFrame with user_id, movie_id, rating, timestamp."""
        r = ratings[["user_id", "movie_id", "rating", "timestamp"]].sort_values(
            ["user_id", "timestamp", "movie_id"], kind="mergesort")
        u = r["user_id"].to_numpy(np.int64)
        users, starts = np.unique(u, return_index=True)
        mids = r["movie_id"].to_numpy(np.int64)
        items = np.zeros(len(mids), dtype=np.int32)
        inside = mids < len(movie_to_item)
        items[inside] = movie_to_item[mids[inside]]
        return cls(users, np.r_[starts, len(u)].astype(np.int64),
                   r["timestamp"].to_numpy(np.int64), mids, items,
                   r["rating"].to_numpy(np.int8), np.asarray(movie_to_item, np.int32),
                   int(catalog_size))

    @classmethod
    def from_annotated(cls, r: pd.DataFrame, movie_to_item: np.ndarray, catalog_size: int):
        return cls.from_ratings(r, movie_to_item, catalog_size)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"user_id": np.repeat(self.user_ids, np.diff(self.offsets)),
                             "movie_id": self.movie_ids, "rating": self.ratings.astype(np.int64),
                             "timestamp": self.timestamps})

    def with_ratings(self, new_ratings: pd.DataFrame) -> "SeenIndex":
        """Return a rebuilt index that also contains ``new_ratings``.

        Use this when new interactions are observed (e.g. streaming evaluation). The catalog and
        item IDs stay frozen: movies outside the training catalog keep item_id 0, so they are
        recorded in the raw history but never get a mask position. The original index is unchanged.
        """
        combined = pd.concat([self.to_frame(), new_ratings[["user_id", "movie_id", "rating",
                                                            "timestamp"]]], ignore_index=True)
        return SeenIndex.from_ratings(combined, self.movie_to_item, self.catalog_size)

    # ---- persistence ------------------------------------------------------------------------
    def save(self, path: Path) -> None:
        from .dataset import write_npz
        write_npz(path, user_ids=self.user_ids, offsets=self.offsets,
                            timestamps=self.timestamps, movie_ids=self.movie_ids,
                            item_ids=self.item_ids, ratings=self.ratings,
                            movie_to_item=self.movie_to_item,
                            catalog_size=np.int64(self.catalog_size))

    @classmethod
    def load(cls, path: Path) -> "SeenIndex":
        with np.load(path, allow_pickle=False) as z:
            return cls(z["user_ids"], z["offsets"], z["timestamps"], z["movie_ids"],
                       z["item_ids"], z["ratings"], z["movie_to_item"], int(z["catalog_size"]))

    # ---- queries ----------------------------------------------------------------------------
    def _prior_slice(self, user_id: int, timestamp: int) -> slice:
        k = np.searchsorted(self.user_ids, user_id)
        if k == len(self.user_ids) or self.user_ids[k] != user_id:
            return slice(0, 0)
        lo, hi = int(self.offsets[k]), int(self.offsets[k + 1])
        n = int(np.searchsorted(self.timestamps[lo:hi], timestamp, side="left"))  # strictly < t
        return slice(lo, lo + n)

    def seen_before(self, user_id: int, timestamp: int) -> np.ndarray:
        """Sorted unique in-catalog item IDs rated (any rating) strictly before ``timestamp``."""
        items = self.item_ids[self._prior_slice(user_id, timestamp)]
        return np.unique(items[items > 0]).astype(np.int32)

    def seen_movies_before(self, user_id: int, timestamp: int) -> np.ndarray:
        """Sorted unique RAW movie IDs rated strictly before ``timestamp`` (includes out-of-catalog)."""
        return np.unique(self.movie_ids[self._prior_slice(user_id, timestamp)])

    def exclusion_mask(self, user_id: int, timestamp: int) -> np.ndarray:
        """(catalog_size + 1,) bool. True = exclude (padding + items rated strictly before t)."""
        return exclusion_mask(self.seen_before(user_id, timestamp), self.catalog_size)

    def exclusion_mask_batch(self, user_ids, timestamps) -> np.ndarray:
        """(B, catalog_size + 1) bool masks for a batch of (user, prediction time) pairs."""
        user_ids, timestamps = np.asarray(user_ids), np.asarray(timestamps)
        out = np.zeros((len(user_ids), self.catalog_size + 1), dtype=bool)
        out[:, PAD_ID] = True
        for b, (u, t) in enumerate(zip(user_ids, timestamps)):
            out[b, self.seen_before(int(u), int(t))] = True
        return out
