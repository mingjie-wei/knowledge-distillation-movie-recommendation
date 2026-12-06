"""Validation Recall@K / NDCG@K for model selection during src.training.

FOR MODEL SELECTION ONLY. Official results (test set, head / less-popular breakdown,
efficiency) not from this file.

Rules:
  * Same metric definition as the team's popularity baseline:
      - full-catalog ranking; movies the user rated before the target hour (any stars)
        and the padding item 0 are excluded
      - Recall@K = hits / |T|               (|T| = size of the target bundle)
      - NDCG@K   = DCG / IDCG, binary relevance, IDCG over min(K, |T|) perfect slots
      - both averaged over queries (every user counts equally)
  * Self-check: popularity scores from evaluate() must equal the step-by-step loop in
    src/training/popularity_baseline.py (Recall@10 0.0564, NDCG@10 0.0791 on the hourly
    validation set). Run it from the repo root:
        python -m src.training.validation_metric
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from src.data.dataset import load_queries
from src.training.popularity_baseline import compute_popularity_baseline

DEFAULT_PROCESSED_DIR = Path(__file__).resolve().parents[2] / "outputs" / "processed"


class ValidationSet:
    """All validation queries as tensors, built once and reused every epoch.

    histories       (Q, L)      int64  model input, left-padded with 0
    exclusion_mask  (Q, N + 1)  bool   True = never recommend (seen before, or padding 0)
    targets         (Q, maxT)   int64  target bundle, right-padded with -1
    target_size     (Q,)        int64  |T| for each query
    """

    def __init__(self, processed_dir: Path | str = DEFAULT_PROCESSED_DIR, L: int = 50):
        q = load_queries(Path(processed_dir), "validation")  
        self.num_queries = len(q)
        self.catalog_size = q.catalog_size  # N; item IDs are 1..N, 0 is padding
        self.L = L

        self.histories = torch.as_tensor(q.data[f"history_L{L}"], dtype=torch.long)
        self.exclusion_mask = torch.as_tensor(
            np.stack([q.exclusion_mask(i) for i in range(self.num_queries)]))

        # Unpack the packed (CSR) target lists into one padded table. Padding is -1,
        # not 0, so a padded slot can never count as a hit.
        sizes = np.diff(q.data["target_offsets"])
        targets = np.full((self.num_queries, sizes.max()), -1, dtype=np.int64)
        for i in range(self.num_queries):
            targets[i, :sizes[i]] = q.targets(i)
        self.targets = torch.as_tensor(targets)
        self.target_size = torch.as_tensor(sizes, dtype=torch.long)


@torch.no_grad()
def evaluate(score_fn: Callable[[torch.Tensor], torch.Tensor], val: ValidationSet,
             k: int = 10, batch_size: int = 256, device: str | torch.device = "cpu") -> dict:
    """Recall@k and NDCG@k on the validation set.

    score_fn takes a batch of histories, shape (B, L), and returns scores for every
    item, shape (B, N + 1). Column i is the score of item ID i. For a model, use
    something like ``lambda h: model(h)`` with the model in eval mode.
    """
    # Discount for ranks 1..k: 1 / log2(rank + 1)
    discount = 1.0 / torch.log2(torch.arange(2, k + 2, dtype=torch.float64))
    recall_sum = ndcg_sum = 0.0

    for start in range(0, val.num_queries, batch_size):
        end = min(start + batch_size, val.num_queries)
        histories = val.histories[start:end].to(device)

        # Step 1: score every movie.
        scores = score_fn(histories).float().cpu()
        if scores.shape != (end - start, val.catalog_size + 1):
            raise ValueError(f"score_fn must return shape (B, {val.catalog_size + 1}), "
                             f"got {tuple(scores.shape)}")

        # Step 2: hide movies the user already rated, and padding item 0.
        scores = scores.masked_fill(val.exclusion_mask[start:end], float("-inf"))

        # Step 3: top-k item IDs.
        top_items = torch.topk(scores, k, dim=1).indices                 # (B, k)

        # Step 4: hits[b, r] = 1 if the item at rank r+1 is in query b's bundle.
        targets = val.targets[start:end]                                 # (B, maxT)
        hits = (top_items[:, :, None] == targets[:, None, :]).any(dim=2).double()  # (B, k)
        size = val.target_size[start:end].double()

        # Step 5: Recall@k = hits / |T|.
        recall_sum += (hits.sum(dim=1) / size).sum().item()

        # Step 6: NDCG@k = DCG / IDCG, with IDCG over min(k, |T|) perfect slots.
        dcg = (hits * discount).sum(dim=1)
        ideal_slots = torch.clamp(size, max=k).long()
        idcg = torch.cumsum(discount, dim=0)[ideal_slots - 1]
        ndcg_sum += (dcg / idcg).sum().item()

    # Step 7: average over all queries.
    return {f"recall@{k}": recall_sum / val.num_queries,
            f"ndcg@{k}": ndcg_sum / val.num_queries}


def popularity_score_fn(processed_dir: Path | str = DEFAULT_PROCESSED_DIR):
    """Score every movie by training popularity (same for every user).

    Uses -popularity_rank from catalog.csv: rank 1 = most positive training ratings,
    ties already broken by smaller movie ID. Ranks are distinct, so there are no ties.
    """
    catalog = pd.read_csv(Path(processed_dir) / "catalog.csv")
    scores = torch.full((len(catalog) + 1,), float("-inf"))
    scores[torch.as_tensor(catalog["item_id"].to_numpy())] = torch.as_tensor(
        -catalog["popularity_rank"].to_numpy(), dtype=torch.float32)
    return lambda histories: scores.expand(histories.shape[0], -1)


def self_check(processed_dir: Path | str = DEFAULT_PROCESSED_DIR) -> bool:
    """Score the popularity baseline two ways, with evaluate() and with the step-by-step
    loop in popularity_baseline.py, and check that they agree. Takes a few seconds.
    train.py runs this before every training run."""
    val = ValidationSet(processed_dir)
    result = evaluate(popularity_score_fn(processed_dir), val)
    # Expected numbers come directly from the step-by-step loop in popularity_baseline.py.
    expected_recall, expected_ndcg = compute_popularity_baseline(str(processed_dir))

    print(f"{val.num_queries} validation queries, {val.catalog_size} movies")
    print(f"evaluate()           Recall@10 = {result['recall@10']:.4f}  NDCG@10 = {result['ndcg@10']:.4f}")
    print(f"popularity_baseline  Recall@10 = {expected_recall:.4f}  NDCG@10 = {expected_ndcg:.4f}")
    ok = (abs(result["recall@10"] - expected_recall) < 1e-9
          and abs(result["ndcg@10"] - expected_ndcg) < 1e-9)
    print("self-check PASSED" if ok else "self-check FAILED: the two calculations disagree")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if self_check() else 1)
