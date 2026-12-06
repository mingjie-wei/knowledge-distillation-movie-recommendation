"""Strictly historical rating strength, hour recency, previous-hour gap and batch membership."""

import numpy as np
import pandas as pd
from src.feature.schema import require

TIME_EDGES = np.array([3600, 86400, 7 * 86400, 30 * 86400, 365 * 86400])


def transform(d, split, ratings, catalog):
    item_to_movie = np.r_[0, catalog.movie_id.to_numpy()]
    lookup = ratings.set_index(["user_id", "movie_id"])
    # Group gaps and sizes use positive in-catalog ratings, never later hours.
    positive = ratings[
        (ratings.rating >= 4) & ratings.movie_id.isin(catalog.movie_id)
    ].copy()
    positive["hour"] = (positive.timestamp // 3600) * 3600
    grouped = positive.groupby(["user_id", "hour"]).size().rename("size").reset_index()
    grouped["gap"] = grouped.groupby("user_id").hour.diff()
    groups = grouped.set_index(["user_id", "hour"])
    history = d["history" if split == "train" else "history_L50"].astype(np.int64)
    raw_ts = d["history_timestamps" if split == "train" else "history_timestamps_L50"]
    hours = d["history_hour_start" if split == "train" else "history_hour_start_L50"]
    valid = history > 0
    uid = np.broadcast_to(d["user_id"][:, None], history.shape)
    keys = pd.MultiIndex.from_arrays([uid[valid], item_to_movie[history[valid]]])
    records = lookup.reindex(keys)
    require(
        not records.isna().any().any(),
        "Historical metadata mismatch or target-hour leakage",
    )
    require(
        np.array_equal(records.timestamp.to_numpy(), raw_ts[valid]),
        "Historical metadata mismatch or target-hour leakage",
    )
    require(
        (records.rating >= 4).all(),
        "Historical metadata mismatch or target-hour leakage",
    )
    require(
        (
            raw_ts[valid]
            < np.broadcast_to(d["hour_start"][:, None], history.shape)[valid]
        ).all(),
        "Historical metadata mismatch or target-hour leakage",
    )
    context = np.zeros((*history.shape, 4), np.int64)
    context[..., 0][valid] = records.rating.to_numpy() - 3
    age = np.broadcast_to(d["hour_start"][:, None], history.shape)[valid] - hours[valid]
    context[..., 1][valid] = np.searchsorted(TIME_EDGES, age, side="right") + 1
    group_records = groups.reindex(
        pd.MultiIndex.from_arrays([uid[valid], hours[valid]])
    )
    gaps = group_records.gap.to_numpy()
    context[..., 2][valid] = np.where(
        np.isnan(gaps),
        0,
        np.searchsorted(TIME_EDGES, np.nan_to_num(gaps), side="right") + 1,
    )
    context[..., 3][valid] = 1 + (group_records["size"].to_numpy() > 1)
    # Every movie in a rating hour shares hour-level age/gap/membership.

    require(
        not context[~valid].any(), "Historical metadata mismatch or target-hour leakage"
    )
    return history, context
