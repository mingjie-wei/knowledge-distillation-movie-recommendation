"""Offline ranking, popularity-stratified, and imitation metrics."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch


def load_catalog_cohorts(catalog_path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load 1-based boolean masks (length N + 1, index 0 = padding) for head (top 20%) and less_popular (bottom 80%)."""
    with open(catalog_path, newline="") as f:
        rows = list(csv.DictReader(f))

    num_items = len(rows)
    head_mask = np.zeros(num_items + 1, dtype=bool)  # index 0 is padding

    if rows and ("popularity_group" in rows[0] or "cohort" in rows[0]):
        col = "popularity_group" if "popularity_group" in rows[0] else "cohort"
        for row in rows:
            item_id = int(row["item_id"])
            head_mask[item_id] = row[col].strip().lower() in {"head", "popular", "top20"}
    else:
        count_col = next(
            (c for c in ("train_positive_count", "positive_count", "train_count", "count") if c in rows[0]),
            None,
        )
        if count_col is None:
            raise ValueError(f"Could not find cohort or count column in {catalog_path}")
        item_ids = np.array([int(r["item_id"]) for r in rows])
        counts = np.array([int(r[count_col]) for r in rows])
        cutoff = max(1, int(0.20 * num_items))
        top_item_ids = item_ids[np.argsort(-counts)[:cutoff]]
        head_mask[top_item_ids] = True

    tail_mask = ~head_mask
    tail_mask[0] = False  # padding is neither head nor tail
    return head_mask, tail_mask


def load_queries(npz_path: Path | str, L: int = 50) -> dict[str, np.ndarray]:
    """Adapt the canonical packed query schema to dense evaluation batches."""
    from src.data.dataset import EvalQueries

    q = EvalQueries(Path(npz_path))
    if not len(q):
        raise ValueError("Cannot evaluate an empty query set")
    sizes = np.diff(q.target_offsets)
    targets = np.zeros((len(q), int(sizes.max())), dtype=np.int64)
    for i in range(len(q)):
        targets[i, :sizes[i]] = q.targets(i)
    return {
        "history": q.data[f"history_L{L}"],
        "targets": targets,
        "target_mask": targets > 0,
        "exclusion_mask": np.stack([q.exclusion_mask(i) for i in range(len(q))]),
    }


@torch.no_grad()
def get_topk_predictions(
    model: torch.nn.Module,
    histories: np.ndarray,
    exclusion_masks: np.ndarray,
    k: int = 10,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Return top-k item indices (shape: [num_users, k]) after masking seen items."""
    model.eval()
    num_users = len(histories)
    topk_all = np.empty((num_users, k), dtype=np.int64)

    for start in range(0, num_users, batch_size):
        end = min(start + batch_size, num_users)
        hist_batch = torch.as_tensor(histories[start:end], dtype=torch.long, device=device)
        scores = model(hist_batch)  # [B, num_items]

        excl = torch.as_tensor(exclusion_masks[start:end], dtype=torch.bool, device=device)
        scores = scores.masked_fill(excl, float("-inf"))

        _, topk_idx = torch.topk(scores, k=k, dim=1)
        topk_all[start:end] = topk_idx.cpu().numpy()

    return topk_all


def _dcg_at_k(hits: np.ndarray) -> float:
    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
    return float(np.sum(hits * discounts))


def _idcg_at_k(num_targets: int, k: int) -> float:
    n = min(num_targets, k)
    if n == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, n + 2))
    return float(np.sum(discounts))


def compute_ranking_metrics(
    topk_preds: np.ndarray,
    targets: np.ndarray,
    target_masks: np.ndarray | None = None,
    head_mask: np.ndarray | None = None,
    k: int = 10,
) -> dict[str, float | int]:
    """Compute overall and stratified (head vs. less_popular) Recall@k and NDCG@k.

    - Overall metrics weight users equally.
    - Existing group recall keys are macro averages over eligible users.
      Group micro_recall keys divide total hits by total targets.
    - Stratified metrics report Recall@k and
      NDCG@k over users who have at least one target in that popularity group,
      plus total target counts per group.
    """
    recalls, ndcgs = [], []
    head_recalls, head_ndcgs = [], []
    tail_recalls, tail_ndcgs = [], []
    head_target_count = 0
    tail_target_count = 0
    head_hit_count = tail_hit_count = 0

    for i in range(len(topk_preds)):
        preds = topk_preds[i, :k]
        if target_masks is not None:
            user_targets = set(int(t) for t, m in zip(targets[i], target_masks[i]) if m and t > 0)
        else:
            user_targets = set(int(t) for t in targets[i] if t > 0)

        if not user_targets:
            continue

        hits = np.array([1.0 if p in user_targets else 0.0 for p in preds])
        recalls.append(float(hits.sum()) / len(user_targets))
        ndcgs.append(_dcg_at_k(hits) / _idcg_at_k(len(user_targets), k))

        if head_mask is not None:
            h_targets = {t for t in user_targets if head_mask[t]}
            t_targets = {t for t in user_targets if not head_mask[t]}
            head_target_count += len(h_targets)
            tail_target_count += len(t_targets)

            if h_targets:
                h_hits = np.array([1.0 if p in h_targets else 0.0 for p in preds])
                head_hit_count += int(h_hits.sum())
                head_recalls.append(float(h_hits.sum()) / len(h_targets))
                head_ndcgs.append(_dcg_at_k(h_hits) / _idcg_at_k(len(h_targets), k))

            if t_targets:
                t_hits = np.array([1.0 if p in t_targets else 0.0 for p in preds])
                tail_hit_count += int(t_hits.sum())
                tail_recalls.append(float(t_hits.sum()) / len(t_targets))
                tail_ndcgs.append(_dcg_at_k(t_hits) / _idcg_at_k(len(t_targets), k))

    results: dict[str, float | int] = {
        "num_users": len(recalls),
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }

    if head_mask is not None:
        results.update({
            "head_target_count": head_target_count,
            "head_hit_count": head_hit_count,
            f"head_micro_recall@{k}": head_hit_count / head_target_count if head_target_count else 0.0,
            "head_user_count": len(head_recalls),
            f"head_recall@{k}": float(np.mean(head_recalls)) if head_recalls else 0.0,
            f"head_ndcg@{k}": float(np.mean(head_ndcgs)) if head_ndcgs else 0.0,
            "less_popular_target_count": tail_target_count,
            "less_popular_hit_count": tail_hit_count,
            f"less_popular_micro_recall@{k}": tail_hit_count / tail_target_count if tail_target_count else 0.0,
            "less_popular_user_count": len(tail_recalls),
            f"less_popular_recall@{k}": float(np.mean(tail_recalls)) if tail_recalls else 0.0,
            f"less_popular_ndcg@{k}": float(np.mean(tail_ndcgs)) if tail_ndcgs else 0.0,
        })

    return results


def compute_topk_overlap(
    student_topk: np.ndarray,
    teacher_topk: np.ndarray,
    k: int = 10,
) -> float:
    """Mean fraction of top-k items shared between teacher and student per user."""
    overlaps = []
    for s_row, t_row in zip(student_topk[:, :k], teacher_topk[:, :k]):
        overlaps.append(len(set(s_row.tolist()) & set(t_row.tolist())) / k)
    return float(np.mean(overlaps)) if overlaps else 0.0