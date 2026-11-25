"""Leakage-safe MovieLens 1M preprocessing for ECE 661 Team 22.

Protocol (see README.md for the full specification):

* Positive preference: rating >= 4. All ratings 1-5 are kept for candidate exclusion.
* Split: global chronological cutoffs computed from ALL rating records (before positive
  filtering) at the nearest-rank 80th / 90th percentile of record count. Records that share
  a cutoff timestamp stay in the earlier partition:
  train ``t <= train_cut``; validation ``train_cut < t <= validation_cut``; test ``t > validation_cut``.
* Catalog: movies with >= 1 positive TRAINING rating, frozen from training data only.
  Raw movie IDs (ascending) map to contiguous item IDs 1..N; 0 is padding.
* Head cohort: top ceil(20% of N) movies by positive training count, ties broken by raw movie ID.
* Training examples: ratings are grouped by (user_id, timestamp). Every positive training
  timestamp group after the user's first one is one example. The input is all positive
  in-catalog items with a timestamp STRICTLY LESS than the target timestamp; the target is
  the unordered set of all positive items at the target timestamp.
* Evaluation queries: per held-out window, each user with >= 5 positive training ratings
  contributes the first timestamp group in the window that contains an unseen, positive,
  in-catalog item. History and exclusions use strictly earlier observations only.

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


@dataclass(frozen=True)
class Config:
    positive_threshold: int = 4
    train_quantile: str = "0.80"        # strings so the nearest-rank rule uses exact fractions
    validation_quantile: str = "0.90"
    head_fraction: str = "0.20"
    min_train_positives: int = 5        # evaluation eligibility only; not applied to training
    sequence_lengths: tuple[int, ...] = (50, 100)
    canonical_sequence_length: int = 50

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
    """Nearest-rank cutoffs over ALL record timestamps. Records at a cutoff go to the earlier split."""
    t = np.sort(np.asarray(timestamps, dtype=np.int64))
    if t.size == 0:
        raise ValueError("cannot split an empty ratings table")
    return int(t[nearest_rank(train_q, t.size) - 1]), int(t[nearest_rank(val_q, t.size) - 1])


def assign_split(timestamps, train_cut: int, val_cut: int) -> np.ndarray:
    t = np.asarray(timestamps)
    return np.where(t <= train_cut, "train", np.where(t <= val_cut, "validation", "test"))


def build_catalog(ratings: pd.DataFrame, train_cut: int, cfg: Config,
                  movies: pd.DataFrame | None = None) -> pd.DataFrame:
    """Frozen training catalog. One row per item, ordered by item_id (1..N)."""
    pos = ratings["rating"].to_numpy() >= cfg.positive_threshold
    train_pos = ratings.loc[pos & (ratings["timestamp"].to_numpy() <= train_cut), "movie_id"]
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


def annotate(ratings: pd.DataFrame, cfg: Config, train_cut: int, val_cut: int,
             lut: np.ndarray) -> pd.DataFrame:
    """Add positive / split / item_id columns and sort by (user_id, timestamp, movie_id)."""
    r = ratings[RATING_COLUMNS].copy()
    r["positive"] = r["rating"].to_numpy() >= cfg.positive_threshold
    r["split"] = assign_split(r["timestamp"].to_numpy(), train_cut, val_cut)
    mids = r["movie_id"].to_numpy()
    item = np.zeros(len(r), dtype=np.int32)
    inside = mids < len(lut)
    item[inside] = lut[mids[inside]]
    r["item_id"] = item
    return r.sort_values(["user_id", "timestamp", "movie_id"], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Positive in-catalog event table (shared by training examples and evaluation histories)
# ---------------------------------------------------------------------------------------------
@dataclass
class PositiveEvents:
    """Positive, in-catalog ratings sorted by (user, timestamp, movie_id), CSR by user."""
    user_ids: np.ndarray      # unique users, ascending
    offsets: np.ndarray       # len(user_ids) + 1
    timestamps: np.ndarray    # int64
    item_ids: np.ndarray      # int32, all > 0

    @classmethod
    def from_annotated(cls, r: pd.DataFrame, max_timestamp: int | None = None) -> "PositiveEvents":
        keep = r["positive"].to_numpy() & (r["item_id"].to_numpy() > 0)
        if max_timestamp is not None:
            keep &= r["timestamp"].to_numpy() <= max_timestamp
        p = r.loc[keep]
        u = p["user_id"].to_numpy(np.int64)
        users, starts = np.unique(u, return_index=True)
        return cls(users, np.r_[starts, len(u)].astype(np.int64),
                   p["timestamp"].to_numpy(np.int64), p["item_id"].to_numpy(np.int32))

    def before(self, user_id: int, timestamp: int) -> tuple[np.ndarray, np.ndarray]:
        """(item_ids, timestamps) of the user's positive in-catalog events with ts < timestamp."""
        k = np.searchsorted(self.user_ids, user_id)
        if k == len(self.user_ids) or self.user_ids[k] != user_id:
            return np.empty(0, np.int32), np.empty(0, np.int64)
        lo, hi = self.offsets[k], self.offsets[k + 1]
        n = np.searchsorted(self.timestamps[lo:hi], timestamp, side="left")
        return self.item_ids[lo:lo + n], self.timestamps[lo:lo + n]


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
def build_training_examples(r: pd.DataFrame, train_cut: int, cfg: Config) -> dict:
    """Vectorized grouped next-basket examples inside the training period.

    Returns a dict with shared arrays and, for every L in cfg.sequence_lengths,
    ``history_L{L}``, ``history_timestamps_L{L}`` and ``input_length_L{L}``.
    """
    ev = PositiveEvents.from_annotated(r, max_timestamp=train_cut)
    u = np.repeat(ev.user_ids, np.diff(ev.offsets))
    t, item = ev.timestamps, ev.item_ids
    n = len(t)
    idx = np.arange(n)
    new_user = np.r_[True, u[1:] != u[:-1]] if n else np.zeros(0, bool)
    new_group = np.r_[True, (u[1:] != u[:-1]) | (t[1:] != t[:-1])] if n else np.zeros(0, bool)
    user_start = np.maximum.accumulate(np.where(new_user, idx, 0)) if n else idx
    g_start = np.flatnonzero(new_group)
    g_end = np.r_[g_start[1:], n].astype(np.int64)
    is_example = ~new_user[g_start]                      # the first positive group is context only
    e_start, e_end = g_start[is_example], g_end[is_example]

    group_of_event = np.cumsum(new_group) - 1
    event_is_target = is_example[group_of_event] if n else np.zeros(0, bool)
    sizes = (e_end - e_start).astype(np.int64)

    out = {
        "sample_id": np.arange(len(e_start), dtype=np.int64),
        "user_id": u[e_start].astype(np.int64),
        "target_timestamp": t[e_start].astype(np.int64),
        "history_length_full": (e_start - user_start[e_start]).astype(np.int32),
        "target_offsets": np.r_[0, np.cumsum(sizes)].astype(np.int64),
        "target_item_ids": item[event_is_target].astype(np.int32),
        "target_size": sizes.astype(np.int32),
    }
    for L in cfg.sequence_lengths:
        pos = e_start[:, None] - L + np.arange(L)[None, :]
        valid = pos >= user_start[e_start][:, None]
        safe = np.clip(pos, 0, max(n - 1, 0))
        out[f"history_L{L}"] = np.where(valid, item[safe] if n else 0, PAD_ID).astype(np.int32)
        out[f"history_timestamps_L{L}"] = np.where(valid, t[safe] if n else 0, 0).astype(np.int32)
        out[f"input_length_L{L}"] = valid.sum(axis=1).astype(np.int32)
    return out


# ---------------------------------------------------------------------------------------------
# Evaluation queries
# ---------------------------------------------------------------------------------------------
def build_eval_queries(r: pd.DataFrame, seen_index, events: PositiveEvents, lo: int,
                       hi: int | None, train_cut: int, cfg: Config) -> tuple[dict, dict]:
    """One query per eligible user for the window (lo, hi]; hi=None means unbounded.

    ``seen_index`` is a candidate_mask.SeenIndex over ALL ratings; ``events`` is a
    PositiveEvents table over ALL periods (test histories may include validation positives).
    """
    ts = r["timestamp"].to_numpy()
    in_window = (ts > lo) & (np.ones_like(ts, bool) if hi is None else ts <= hi)
    pos = r["positive"].to_numpy()
    w = r.loc[in_window & pos]

    train_pos_per_user = r.loc[pos & (ts <= train_cut)].groupby("user_id").size()
    first_rated = r.groupby(["user_id", "movie_id"])["timestamp"].transform("min").to_numpy()
    unseen = first_rated[w.index] == w["timestamp"].to_numpy()  # not rated before this timestamp
    eligible_events = w.loc[(w["item_id"].to_numpy() > 0) & unseen]

    users_with_pos = np.unique(w["user_id"].to_numpy())
    n_train_pos = train_pos_per_user.reindex(users_with_pos, fill_value=0).to_numpy()
    enough = n_train_pos >= cfg.min_train_positives
    target_ts = eligible_events.groupby("user_id")["timestamp"].min()

    funnel = {
        "users_with_positive_in_window": int(len(users_with_pos)),
        "excluded_no_training_ratings": int((~np.isin(users_with_pos,
                                             r.loc[ts <= train_cut, "user_id"].unique())).sum()),
        "excluded_fewer_than_min_train_positives": int((~enough).sum()),
        "excluded_no_eligible_in_catalog_target": int((enough & ~np.isin(users_with_pos,
                                                       target_ts.index)).sum()),
    }
    selected = users_with_pos[enough & np.isin(users_with_pos, target_ts.index)]
    funnel["selected"] = int(len(selected))

    rows = []
    elig_by_key = eligible_events.groupby(["user_id", "timestamp"])["item_id"]
    for uid in selected:
        t0 = int(target_ts.loc[uid])
        targets = np.unique(elig_by_key.get_group((uid, t0)).to_numpy()).astype(np.int32)
        hist, hist_ts = events.before(int(uid), t0)
        rows.append({
            "user_id": int(uid), "target_timestamp": t0, "targets": targets,
            "history": hist, "history_ts": hist_ts,
            "seen_items": seen_index.seen_before(int(uid), t0),
            "seen_movies": seen_index.seen_movies_before(int(uid), t0),
        })

    Q = len(rows)
    out = {
        "query_id": np.arange(Q, dtype=np.int64),
        "user_id": np.array([q["user_id"] for q in rows], dtype=np.int64),
        "target_timestamp": np.array([q["target_timestamp"] for q in rows], dtype=np.int64),
        "history_length_full": np.array([len(q["history"]) for q in rows], dtype=np.int32),
    }
    _flatten(out, "target", [q["targets"] for q in rows], np.int32)
    out["target_size"] = np.diff(out["target_offsets"]).astype(np.int32)
    _flatten(out, "seen", [q["seen_items"] for q in rows], np.int32)
    _flatten(out, "seen_movie", [q["seen_movies"] for q in rows], np.int64)
    out["candidate_count"] = (seen_index.catalog_size - np.diff(out["seen_offsets"])).astype(np.int32)
    for L in cfg.sequence_lengths:
        out[f"history_L{L}"] = np.stack([left_pad(q["history"], L) for q in rows]) if Q \
            else np.zeros((0, L), np.int32)
        out[f"history_timestamps_L{L}"] = np.stack(
            [left_pad(q["history_ts"], L, pad=0) for q in rows]) if Q else np.zeros((0, L), np.int32)
        out[f"input_length_L{L}"] = np.minimum(out["history_length_full"], L).astype(np.int32)
    # Rename flattened keys to the documented schema.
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

    ``cutoffs`` overrides the computed (train_cut, validation_cut); used only by unit tests.
    """
    from .candidate_mask import SeenIndex

    validate_raw(ratings, movies, users)
    train_cut, val_cut = cutoffs or chronological_cutoffs(ratings["timestamp"], cfg.train_quantile,
                                                          cfg.validation_quantile)
    catalog = build_catalog(ratings, train_cut, cfg, movies)
    lut = movie_to_item_lookup(catalog, int(ratings["movie_id"].max()))
    r = annotate(ratings, cfg, train_cut, val_cut, lut)
    seen_index = SeenIndex.from_annotated(r, lut, len(catalog))
    events_all = PositiveEvents.from_annotated(r)

    train = build_training_examples(r, train_cut, cfg)
    val, val_funnel = build_eval_queries(r, seen_index, events_all, train_cut, val_cut, train_cut, cfg)
    test, test_funnel = build_eval_queries(r, seen_index, events_all, val_cut, None, train_cut, cfg)
    return {"cfg": cfg, "train_cut": train_cut, "val_cut": val_cut, "catalog": catalog,
            "lookup": lut, "ratings": r, "seen_index": seen_index, "train": train,
            "validation": val, "test": test,
            "funnels": {"validation": val_funnel, "test": test_funnel}}


def summarize(res: dict) -> dict:
    """Counts computed from the generated artifacts (nothing here is hard-coded)."""
    r, cat, cfg = res["ratings"], res["catalog"], res["cfg"]
    split, pos = r["split"].to_numpy(), r["positive"].to_numpy()
    head_ids = set(cat.loc[cat["cohort"] == "head", "item_id"])
    tr = res["train"]

    def cohort_counts(item_ids):
        h = int(np.isin(item_ids, list(head_ids)).sum())
        return {"head": h, "less_popular": int(len(item_ids) - h)}

    out = {
        "ratings": int(len(r)),
        "users": int(r["user_id"].nunique()),
        "rated_movies": int(r["movie_id"].nunique()),
        "positive_ratings_all_periods": int(pos.sum()),
        "records": {s: int((split == s).sum()) for s in ("train", "validation", "test")},
        "positive_records": {s: int((pos & (split == s)).sum()) for s in ("train", "validation", "test")},
        "heldout_positive_out_of_catalog": {
            s: int((pos & (split == s) & (r["item_id"].to_numpy() == 0)).sum())
            for s in ("validation", "test")},
        "catalog_size": int(len(cat)),
        "head_movies": int(len(head_ids)),
        "head_min_train_positive_count": int(cat.loc[cat["cohort"] == "head", "train_positive_count"].min()),
        "training_examples": int(len(tr["sample_id"])),
        "training_target_occurrences": int(len(tr["target_item_ids"])),
        "training_multi_target_examples": int((tr["target_size"] > 1).sum()),
        "training_examples_truncated": {
            str(L): int((tr["history_length_full"] > L).sum()) for L in cfg.sequence_lengths},
        "training_users_with_examples": int(len(np.unique(tr["user_id"]))),
    }
    for name in ("validation", "test"):
        q = res[name]
        out[f"{name}_queries"] = int(len(q["query_id"]))
        out[f"{name}_target_occurrences"] = int(len(q["target_item_ids"]))
        out[f"{name}_target_cohorts"] = cohort_counts(q["target_item_ids"])
        out[f"{name}_funnel"] = res["funnels"][name]
        out[f"{name}_mean_candidate_count"] = float(np.mean(q["candidate_count"])) if len(q["query_id"]) else None
    return out
