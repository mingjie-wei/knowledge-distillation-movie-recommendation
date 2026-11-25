"""Leakage-safe MovieLens 1M preprocessing for ECE 661 Team 22 (hourly target groups).

Protocol (see README.md for the full specification):

* Positive preference: rating >= 4. All ratings 1-5 are kept for candidate exclusion.
* Groups: fixed UTC calendar hours. ``hour_start = (timestamp // 3600) * 3600``; ratings are
  grouped by (user_id, hour_start). 10:00:00 and 10:59:59 are one group; 11:00:00 starts a new one.
  ``Config.group_seconds`` sets the width (3600). Setting it to 1 reproduces the earlier
  exact-second protocol and is used only for before/after comparisons.
* Split: raw global cutoffs are the nearest-rank 80th / 90th percentiles of ALL rating records
  (before positive filtering). Each is moved to the end of its UTC hour:
  ``train_end_exclusive = (raw_train_cut // 3600 + 1) * 3600`` (same for validation).
  Train ``t < train_end_exclusive``; validation ``train_end_exclusive <= t < validation_end_exclusive``;
  test ``t >= validation_end_exclusive``. No hourly group straddles two partitions.
* Catalog: movies with >= 1 positive TRAINING rating, frozen from training data only.
  Raw movie IDs (ascending) map to contiguous item IDs 1..N; 0 is padding.
* Head cohort: top ceil(20% of N) movies by positive training count, ties broken by raw movie ID.
* Prediction time: the START of the target hour, h. Inputs are positive in-catalog ratings with
  raw timestamp < h. Exclusions are all catalog movies rated (1-5) with raw timestamp < h.
  Nothing from the target hour enters its own history or exclusion set.
* Training examples: every positive training hour after the user's first positive training hour
  is one example; the target is the unordered set of all positive items in that hour.
* Evaluation queries: per held-out window, each user with >= 5 positive training RATINGS
  contributes the first hour in the window that contains an unseen, positive, in-catalog item.

Serialization order inside an hour is (hour_start, movie_id): deterministic only. Raw event
timestamps are kept for auditing and need not be monotone inside an hour.

All functions are pure (DataFrames in, arrays out) so the tests can run them on synthetic data.
"""
from __future__ import annotations

import hashlib
import io
import math
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

OFFICIAL_ML1M_MD5 = "c4d9eecfca2ab87c1945afe126590906"
PAD_ID = 0
RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
MOVIE_COLUMNS = ["movie_id", "title", "genres"]
USER_COLUMNS = ["user_id", "gender", "age", "occupation", "zip_code"]
INT32_MAX = np.iinfo(np.int32).max
HOUR = 3600


@dataclass(frozen=True)
class Config:
    positive_threshold: int = 4
    train_quantile: str = "0.80"        # strings so the nearest-rank rule uses exact fractions
    validation_quantile: str = "0.90"
    head_fraction: str = "0.20"
    min_train_positives: int = 5        # evaluation eligibility only (ratings, not hours)
    sequence_lengths: tuple[int, ...] = (50, 100)   # measured in positive ITEMS
    canonical_sequence_length: int = 50
    group_seconds: int = HOUR           # fixed UTC calendar buckets; 1 = legacy exact-second groups

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sequence_lengths"] = list(self.sequence_lengths)
        return d


# ---------------------------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------------------------
def file_digest(path: Path, algorithm: str = "md5") -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_dat(raw: bytes, columns: list[str], dtypes: dict | None = None) -> pd.DataFrame:
    # '::' is a multi-character separator; replace it with a byte that never occurs in ML-1M
    # (asserted) so the fast C parser can be used. Titles contain ':' and ',' but never '\t'.
    if b"\t" in raw:
        raise ValueError("Unexpected tab character in MovieLens .dat file.")
    text = raw.replace(b"::", b"\t")
    df = pd.read_csv(io.BytesIO(text), sep="\t", header=None, names=columns,
                     encoding="latin-1", dtype=dtypes, quoting=3, keep_default_na=False)
    return df


def load_movielens(source: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Read ratings, movies and users from ``ml-1m.zip`` or an extracted ``ml-1m/`` directory.

    Returns (ratings, movies, users, source_info). The source is never modified.
    """
    source = Path(source)
    names = {"ratings": "ratings.dat", "movies": "movies.dat", "users": "users.dat"}
    blobs: dict[str, bytes] = {}
    info: dict = {"path": str(source.resolve()), "files": {}}
    if source.is_file() and source.suffix == ".zip":
        info["kind"] = "zip"
        info["md5"] = file_digest(source, "md5")
        info["sha256"] = file_digest(source, "sha256")
        info["official_md5"] = OFFICIAL_ML1M_MD5
        info["md5_matches_official"] = info["md5"] == OFFICIAL_ML1M_MD5
        with zipfile.ZipFile(source) as zf:
            for key, fname in names.items():
                member = f"ml-1m/{fname}"
                if member not in zf.namelist():
                    raise FileNotFoundError(f"{member} missing from {source}")
                blobs[key] = zf.read(member)
    elif source.is_dir():
        info["kind"] = "directory"
        base = source / "ml-1m" if (source / "ml-1m").is_dir() else source
        for key, fname in names.items():
            p = base / fname
            if not p.is_file():
                raise FileNotFoundError(f"{p} not found")
            blobs[key] = p.read_bytes()
    else:
        raise FileNotFoundError(f"MovieLens source not found: {source}")

    for key, fname in names.items():
        info["files"][fname] = {"bytes": len(blobs[key]),
                                "md5": hashlib.md5(blobs[key]).hexdigest()}

    ratings = _read_dat(blobs["ratings"], RATING_COLUMNS,
                        {"user_id": np.int64, "movie_id": np.int64,
                         "rating": np.int64, "timestamp": np.int64})
    movies = _read_dat(blobs["movies"], MOVIE_COLUMNS, {"movie_id": np.int64, "title": str, "genres": str})
    users = _read_dat(blobs["users"], USER_COLUMNS,
                      {"user_id": np.int64, "gender": str, "age": np.int64,
                       "occupation": np.int64, "zip_code": str})
    return ratings, movies, users, info


def validate_raw(ratings: pd.DataFrame, movies: pd.DataFrame | None = None,
                 users: pd.DataFrame | None = None) -> None:
    """Raise ValueError on structural problems the protocol cannot handle."""
    missing = set(RATING_COLUMNS) - set(ratings.columns)
    if missing:
        raise ValueError(f"ratings missing columns {sorted(missing)}")
    if ratings[RATING_COLUMNS].isna().any().any():
        raise ValueError("ratings contain missing values")
    if not ratings["rating"].isin([1, 2, 3, 4, 5]).all():
        raise ValueError("ratings outside 1..5")
    if ratings.duplicated(["user_id", "movie_id"]).any():
        raise ValueError("repeated (user_id, movie_id) pairs; the protocol assumes one rating per pair")
    if (ratings["user_id"] <= 0).any() or (ratings["movie_id"] <= 0).any():
        raise ValueError("user_id and movie_id must be positive integers")
    if ratings["timestamp"].max() > INT32_MAX:
        raise ValueError("timestamps exceed int32; history_timestamps would overflow")
    if movies is not None and not ratings["movie_id"].isin(movies["movie_id"]).all():
        raise ValueError("ratings reference movie IDs absent from movies.dat")
    if users is not None and not ratings["user_id"].isin(users["user_id"]).all():
        raise ValueError("ratings reference user IDs absent from users.dat")


# ---------------------------------------------------------------------------------------------
# Split and catalog
# ---------------------------------------------------------------------------------------------
def nearest_rank(q: str | Fraction, n: int) -> int:
    """1-based nearest rank ceil(q * n), computed exactly (no float rounding)."""
    r = math.ceil(Fraction(q) * n)
    return min(max(r, 1), n)


def chronological_cutoffs(timestamps, train_q: str = "0.80", val_q: str = "0.90") -> tuple[int, int]:
    """Raw nearest-rank cutoffs (inclusive record timestamps) over ALL rating records."""
    t = np.sort(np.asarray(timestamps, dtype=np.int64))
    if t.size == 0:
        raise ValueError("cannot split an empty ratings table")
    return int(t[nearest_rank(train_q, t.size) - 1]), int(t[nearest_rank(val_q, t.size) - 1])


def group_start(timestamps, group_seconds: int = HOUR) -> np.ndarray:
    """Start of the fixed UTC bucket containing each timestamp: (t // g) * g."""
    return (np.asarray(timestamps, dtype=np.int64) // group_seconds) * group_seconds


def bucket_end_exclusive(raw_cut: int, group_seconds: int = HOUR) -> int:
    """First instant after the bucket containing ``raw_cut``: (raw_cut // g + 1) * g."""
    return (int(raw_cut) // group_seconds + 1) * group_seconds


def split_boundaries(timestamps, cfg: Config, raw_cuts: tuple[int, int] | None = None) -> dict:
    """Raw percentile cutoffs and the hour-aligned exclusive boundaries derived from them."""
    raw_train, raw_val = raw_cuts or chronological_cutoffs(timestamps, cfg.train_quantile,
                                                           cfg.validation_quantile)
    return {"raw_train_cut": int(raw_train), "raw_validation_cut": int(raw_val),
            "train_end_exclusive": bucket_end_exclusive(raw_train, cfg.group_seconds),
            "validation_end_exclusive": bucket_end_exclusive(raw_val, cfg.group_seconds)}


def assign_split(timestamps, train_end_exclusive: int, validation_end_exclusive: int) -> np.ndarray:
    t = np.asarray(timestamps)
    return np.where(t < train_end_exclusive, "train",
                    np.where(t < validation_end_exclusive, "validation", "test"))


def build_catalog(ratings: pd.DataFrame, train_end_exclusive: int, cfg: Config,
                  movies: pd.DataFrame | None = None) -> pd.DataFrame:
    """Frozen training catalog. One row per item, ordered by item_id (1..N)."""
    pos = ratings["rating"].to_numpy() >= cfg.positive_threshold
    train_pos = ratings.loc[pos & (ratings["timestamp"].to_numpy() < train_end_exclusive), "movie_id"]
    counts = train_pos.value_counts()
    if counts.empty:
        raise ValueError("training catalog is empty")
    cat = pd.DataFrame({"movie_id": counts.index.astype(np.int64),
                        "train_positive_count": counts.to_numpy(np.int64)})
    cat = cat.sort_values("movie_id", kind="mergesort").reset_index(drop=True)
    cat.insert(0, "item_id", np.arange(1, len(cat) + 1, dtype=np.int64))
    ranked = cat.sort_values(["train_positive_count", "movie_id"], ascending=[False, True],
                             kind="mergesort")
    rank = pd.Series(np.arange(1, len(cat) + 1), index=ranked.index)
    cat["popularity_rank"] = rank.sort_index().to_numpy(np.int64)
    head_n = math.ceil(Fraction(cfg.head_fraction) * len(cat))
    cat["cohort"] = np.where(cat["popularity_rank"] <= head_n, "head", "less_popular")
    if movies is not None:
        cat = cat.merge(movies[["movie_id", "title", "genres"]], on="movie_id", how="left",
                        validate="one_to_one")
    return cat


def movie_to_item_lookup(catalog: pd.DataFrame, max_movie_id: int) -> np.ndarray:
    """Dense array: lookup[raw_movie_id] -> item_id, 0 for out-of-catalog movies."""
    lut = np.zeros(max(int(max_movie_id), int(catalog["movie_id"].max())) + 1, dtype=np.int32)
    lut[catalog["movie_id"].to_numpy()] = catalog["item_id"].to_numpy()
    return lut


def annotate(ratings: pd.DataFrame, cfg: Config, bounds: dict, lut: np.ndarray) -> pd.DataFrame:
    """Add positive / hour_start / split / item_id; sort by (user_id, hour_start, movie_id)."""
    r = ratings[RATING_COLUMNS].copy()
    r["positive"] = r["rating"].to_numpy() >= cfg.positive_threshold
    r["hour_start"] = group_start(r["timestamp"].to_numpy(), cfg.group_seconds)
    r["split"] = assign_split(r["timestamp"].to_numpy(), bounds["train_end_exclusive"],
                              bounds["validation_end_exclusive"])
    mids = r["movie_id"].to_numpy()
    item = np.zeros(len(r), dtype=np.int32)
    inside = mids < len(lut)
    item[inside] = lut[mids[inside]]
    r["item_id"] = item
    return r.sort_values(["user_id", "hour_start", "movie_id", "timestamp"],
                         kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Positive in-catalog event table (shared by training examples and evaluation histories)
# ---------------------------------------------------------------------------------------------
@dataclass
class PositiveEvents:
    """Positive, in-catalog ratings sorted by (user, hour_start, movie_id), CSR by user."""
    user_ids: np.ndarray      # unique users, ascending
    offsets: np.ndarray       # len(user_ids) + 1
    hour_starts: np.ndarray   # int64 group start (sort key)
    timestamps: np.ndarray    # int64 raw event time (audit)
    item_ids: np.ndarray      # int32, all > 0

    @classmethod
    def from_annotated(cls, r: pd.DataFrame, split: str | None = None) -> "PositiveEvents":
        keep = r["positive"].to_numpy() & (r["item_id"].to_numpy() > 0)
        if split is not None:
            keep &= r["split"].to_numpy() == split
        p = r.loc[keep]
        u = p["user_id"].to_numpy(np.int64)
        users, starts = np.unique(u, return_index=True)
        return cls(users, np.r_[starts, len(u)].astype(np.int64),
                   p["hour_start"].to_numpy(np.int64), p["timestamp"].to_numpy(np.int64),
                   p["item_id"].to_numpy(np.int32))

    def before(self, user_id: int, prediction_time: int):
        """(item_ids, raw timestamps, hour_starts) of positive in-catalog events with raw ts < h.

        ``prediction_time`` must be a group start, so "raw ts < h" equals "hour_start < h".
        """
        k = np.searchsorted(self.user_ids, user_id)
        if k == len(self.user_ids) or self.user_ids[k] != user_id:
            e = np.empty(0, np.int64)
            return np.empty(0, np.int32), e, e
        lo, hi = self.offsets[k], self.offsets[k + 1]
        n = np.searchsorted(self.hour_starts[lo:hi], prediction_time, side="left")
        s = slice(lo, lo + n)
        return self.item_ids[s], self.timestamps[s], self.hour_starts[s]


def left_pad(values: np.ndarray, length: int, pad=PAD_ID, dtype=np.int32) -> np.ndarray:
    """Keep the last ``length`` values, left-padded with ``pad`` (most recent item last)."""
    out = np.full(length, pad, dtype=dtype)
    tail = values[-length:] if length else values[:0]
    if len(tail):
        out[length - len(tail):] = tail
    return out


# ---------------------------------------------------------------------------------------------
# Training examples
# ---------------------------------------------------------------------------------------------
def build_training_examples(r: pd.DataFrame, cfg: Config) -> dict:
    """Vectorized grouped examples over positive TRAINING ratings, one per (user, hour) group.

    Returns shared arrays plus, for every L in cfg.sequence_lengths, ``history_L{L}``,
    ``history_timestamps_L{L}`` (raw), ``history_hour_start_L{L}`` and ``input_length_L{L}``.
    """
    ev = PositiveEvents.from_annotated(r, split="train")
    u = np.repeat(ev.user_ids, np.diff(ev.offsets))
    g, t, item = ev.hour_starts, ev.timestamps, ev.item_ids
    n = len(g)
    idx = np.arange(n)
    new_user = np.r_[True, u[1:] != u[:-1]] if n else np.zeros(0, bool)
    new_group = np.r_[True, (u[1:] != u[:-1]) | (g[1:] != g[:-1])] if n else np.zeros(0, bool)
    user_start = np.maximum.accumulate(np.where(new_user, idx, 0)) if n else idx
    g_start = np.flatnonzero(new_group)
    g_end = np.r_[g_start[1:], n].astype(np.int64)
    is_example = ~new_user[g_start]                      # first positive hour is context only
    e_start, e_end = g_start[is_example], g_end[is_example]

    group_of_event = np.cumsum(new_group) - 1
    event_is_target = is_example[group_of_event] if n else np.zeros(0, bool)
    sizes = (e_end - e_start).astype(np.int64)

    out = {
        "sample_id": np.arange(len(e_start), dtype=np.int64),
        "user_id": u[e_start].astype(np.int64),
        "hour_start": g[e_start].astype(np.int64),
        "target_timestamp": g[e_start].astype(np.int64),   # prediction time = hour_start
        "history_length_full": (e_start - user_start[e_start]).astype(np.int32),
        "target_offsets": np.r_[0, np.cumsum(sizes)].astype(np.int64),
        "target_item_ids": item[event_is_target].astype(np.int32),
        "target_event_timestamps": t[event_is_target].astype(np.int64),
        "target_size": sizes.astype(np.int32),
    }
    for L in cfg.sequence_lengths:
        pos = e_start[:, None] - L + np.arange(L)[None, :]
        valid = pos >= user_start[e_start][:, None]
        safe = np.clip(pos, 0, max(n - 1, 0))
        out[f"history_L{L}"] = np.where(valid, item[safe] if n else 0, PAD_ID).astype(np.int32)
        out[f"history_timestamps_L{L}"] = np.where(valid, t[safe] if n else 0, 0).astype(np.int32)
        out[f"history_hour_start_L{L}"] = np.where(valid, g[safe] if n else 0, 0).astype(np.int32)
        out[f"input_length_L{L}"] = valid.sum(axis=1).astype(np.int32)
    return out


# ---------------------------------------------------------------------------------------------
# Evaluation queries
# ---------------------------------------------------------------------------------------------
def build_eval_queries(r: pd.DataFrame, seen_index, events: PositiveEvents, split: str,
                       cfg: Config) -> tuple[dict, dict]:
    """One query per eligible user for a held-out split ("validation" or "test").

    ``seen_index`` is a candidate_mask.SeenIndex over ALL ratings (raw timestamps); ``events``
    is a PositiveEvents table over ALL periods (test histories may include validation positives).
    """
    split_arr = r["split"].to_numpy()
    pos = r["positive"].to_numpy()
    w = r.loc[(split_arr == split) & pos]

    train_pos_per_user = r.loc[pos & (split_arr == "train")].groupby("user_id").size()
    first_rated = r.groupby(["user_id", "movie_id"])["timestamp"].transform("min").to_numpy()
    # Unseen = not rated (any stars) before the START of its hour.
    unseen = first_rated[w.index] >= w["hour_start"].to_numpy()
    eligible_events = w.loc[(w["item_id"].to_numpy() > 0) & unseen]

    users_with_pos = np.unique(w["user_id"].to_numpy())
    n_train_pos = train_pos_per_user.reindex(users_with_pos, fill_value=0).to_numpy()
    enough = n_train_pos >= cfg.min_train_positives
    target_h = eligible_events.groupby("user_id")["hour_start"].min()

    funnel = {
        "users_with_positive_in_window": int(len(users_with_pos)),
        "excluded_no_training_ratings": int((~np.isin(users_with_pos,
                                             r.loc[split_arr == "train", "user_id"].unique())).sum()),
        "excluded_fewer_than_min_train_positives": int((~enough).sum()),
        "excluded_no_eligible_in_catalog_target": int((enough & ~np.isin(users_with_pos,
                                                       target_h.index)).sum()),
    }
    selected = users_with_pos[enough & np.isin(users_with_pos, target_h.index)]
    funnel["selected"] = int(len(selected))

    rows = []
    elig_by_key = eligible_events.groupby(["user_id", "hour_start"])
    for uid in selected:
        h = int(target_h.loc[uid])
        grp = elig_by_key.get_group((uid, h)).sort_values("item_id", kind="mergesort")
        hist, hist_ts, hist_h = events.before(int(uid), h)
        rows.append({
            "user_id": int(uid), "hour_start": h,
            "targets": grp["item_id"].to_numpy(np.int32),
            "target_ts": grp["timestamp"].to_numpy(np.int64),
            "history": hist, "history_ts": hist_ts, "history_h": hist_h,
            "seen_items": seen_index.seen_before(int(uid), h),
            "seen_movies": seen_index.seen_movies_before(int(uid), h),
        })

    Q = len(rows)
    out = {
        "query_id": np.arange(Q, dtype=np.int64),
        "user_id": np.array([q["user_id"] for q in rows], dtype=np.int64),
        "hour_start": np.array([q["hour_start"] for q in rows], dtype=np.int64),
        "target_timestamp": np.array([q["hour_start"] for q in rows], dtype=np.int64),
        "history_length_full": np.array([len(q["history"]) for q in rows], dtype=np.int32),
    }
    _flatten(out, "target", [q["targets"] for q in rows], np.int32)
    out["target_size"] = np.diff(out["target_offsets"]).astype(np.int32)
    out["target_event_timestamps"] = (np.concatenate([q["target_ts"] for q in rows]).astype(np.int64)
                                      if Q else np.zeros(0, np.int64))
    _flatten(out, "seen", [q["seen_items"] for q in rows], np.int32)
    _flatten(out, "seen_movie", [q["seen_movies"] for q in rows], np.int64)
    out["candidate_count"] = (seen_index.catalog_size - np.diff(out["seen_offsets"])).astype(np.int32)
    for L in cfg.sequence_lengths:
        for key, src, pad in ((f"history_L{L}", "history", PAD_ID),
                              (f"history_timestamps_L{L}", "history_ts", 0),
                              (f"history_hour_start_L{L}", "history_h", 0)):
            out[key] = (np.stack([left_pad(q[src], L, pad=pad) for q in rows]) if Q
                        else np.zeros((0, L), np.int32))
        out[f"input_length_L{L}"] = np.minimum(out["history_length_full"], L).astype(np.int32)
    out["target_item_ids"] = out.pop("target_values")
    out["seen_item_ids"] = out.pop("seen_values")
    out["seen_movie_ids_raw"] = out.pop("seen_movie_values")
    return out, funnel


def _flatten(out: dict, name: str, groups: list[np.ndarray], dtype) -> None:
    sizes = np.array([len(g) for g in groups], dtype=np.int64)
    out[f"{name}_offsets"] = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    out[f"{name}_values"] = (np.concatenate(groups).astype(dtype) if groups and sizes.sum()
                             else np.zeros(0, dtype))


# ---------------------------------------------------------------------------------------------
# End-to-end (in memory)
# ---------------------------------------------------------------------------------------------
def utc(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def run_pipeline(ratings: pd.DataFrame, movies: pd.DataFrame | None = None,
                 users: pd.DataFrame | None = None, cfg: Config = Config(),
                 cutoffs: tuple[int, int] | None = None) -> dict:
    """Build every artifact in memory. Returns a dict consumed by scripts/prepare_data.py.

    ``cutoffs`` overrides the raw percentile cutoffs (inclusive record timestamps); the
    hour-aligned boundaries are still derived from them. Used only by unit tests.
    """
    from .candidate_mask import SeenIndex

    validate_raw(ratings, movies, users)
    bounds = split_boundaries(ratings["timestamp"], cfg, cutoffs)
    catalog = build_catalog(ratings, bounds["train_end_exclusive"], cfg, movies)
    lut = movie_to_item_lookup(catalog, int(ratings["movie_id"].max()))
    r = annotate(ratings, cfg, bounds, lut)
    seen_index = SeenIndex.from_annotated(r, lut, len(catalog))
    events_all = PositiveEvents.from_annotated(r)

    train = build_training_examples(r, cfg)
    val, val_funnel = build_eval_queries(r, seen_index, events_all, "validation", cfg)
    test, test_funnel = build_eval_queries(r, seen_index, events_all, "test", cfg)
    return {"cfg": cfg, "bounds": bounds, "catalog": catalog, "lookup": lut, "ratings": r,
            "seen_index": seen_index, "train": train, "validation": val, "test": test,
            "funnels": {"validation": val_funnel, "test": test_funnel}}


def _dist(sizes) -> dict:
    s = np.asarray(sizes)
    if s.size == 0:
        return {"n": 0}
    return {"n": int(s.size), "mean": round(float(s.mean()), 4), "median": float(np.median(s)),
            "p95": float(np.percentile(s, 95)), "max": int(s.max()),
            "share_gt_1": round(float((s > 1).mean()), 4)}


def summarize(res: dict) -> dict:
    """Counts computed from the generated artifacts (nothing here is hard-coded)."""
    r, cat, cfg = res["ratings"], res["catalog"], res["cfg"]
    split, pos = r["split"].to_numpy(), r["positive"].to_numpy()
    head_ids = cat.loc[cat["cohort"] == "head", "item_id"].to_numpy()
    tr = res["train"]

    def cohort_counts(item_ids):
        h = int(np.isin(item_ids, head_ids).sum())
        return {"head": h, "less_popular": int(len(item_ids) - h)}

    # Positive training hours per user (all training positives are in the catalog).
    tp = r.loc[pos & (split == "train")]
    hours_per_user = tp.groupby("user_id")["hour_start"].nunique()
    n_ex = int(len(tr["sample_id"]))
    out = {
        "group_seconds": cfg.group_seconds,
        "ratings": int(len(r)),
        "users": int(r["user_id"].nunique()),
        "rated_movies": int(r["movie_id"].nunique()),
        "positive_ratings_all_periods": int(pos.sum()),
        "records": {s: int((split == s).sum()) for s in ("train", "validation", "test")},
        "record_shares": {s: round(float((split == s).mean()), 6) for s in ("train", "validation", "test")},
        "positive_records": {s: int((pos & (split == s)).sum()) for s in ("train", "validation", "test")},
        "heldout_positive_out_of_catalog": {
            s: int((pos & (split == s) & (r["item_id"].to_numpy() == 0)).sum())
            for s in ("validation", "test")},
        "catalog_size": int(len(cat)),
        "head_movies": int(len(head_ids)),
        "head_min_train_positive_count": int(cat.loc[cat["cohort"] == "head", "train_positive_count"].min()),
        "users_with_positive_training_ratings": int(len(hours_per_user)),
        "users_with_exactly_one_positive_training_group": int((hours_per_user == 1).sum()),
        "training_examples": n_ex,
        "training_target_occurrences": int(len(tr["target_item_ids"])),
        "training_multi_target_examples": int((tr["target_size"] > 1).sum()),
        "training_target_group_size": _dist(tr["target_size"]),
        "training_examples_truncated": {
            str(L): int((tr["history_length_full"] > L).sum()) for L in cfg.sequence_lengths},
        "training_truncation_rate": {
            str(L): round(float((tr["history_length_full"] > L).mean()), 4) if n_ex else None
            for L in cfg.sequence_lengths},
        "training_users_with_examples": int(len(np.unique(tr["user_id"]))),
    }
    for name in ("validation", "test"):
        q = res[name]
        nq = len(q["query_id"])
        out[f"{name}_queries"] = int(nq)
        out[f"{name}_target_occurrences"] = int(len(q["target_item_ids"]))
        out[f"{name}_target_cohorts"] = cohort_counts(q["target_item_ids"])
        out[f"{name}_target_group_size"] = _dist(q["target_size"])
        out[f"{name}_truncation_rate"] = {
            str(L): round(float((q["history_length_full"] > L).mean()), 4) if nq else None
            for L in cfg.sequence_lengths}
        out[f"{name}_funnel"] = res["funnels"][name]
        out[f"{name}_mean_candidate_count"] = float(np.mean(q["candidate_count"])) if nq else None
    return out
