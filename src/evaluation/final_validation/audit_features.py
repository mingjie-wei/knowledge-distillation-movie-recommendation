"""Independent leakage audit of the prepared feature arrays (validation, read-only).

Recomputes every packed feature value from the raw MovieLens files with code that does
not import src.feature, then compares the result with the team's saved arrays
(features.npz for train/val, test_features.npz for test). It also checks the
fitting populations of the vocabularies and normalisation statistics.

Nothing here trains, tunes or scores a model. The test arrays are read only to check
their construction (the same rules as validation); no test metric is computed.

    python -m src.evaluation.final_validation.audit_features \
        --source data/raw/ml-1m.zip --processed <run>/processed \
        --features <run>/features --output <dir>/feature_audit.json
"""
from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

L = 50
EDGES = (3600, 86400, 7 * 86400, 30 * 86400, 365 * 86400)


def read_raw(source: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Plain reader for ratings/users/movies (no project code)."""
    with zipfile.ZipFile(source) as zf:
        def table(name, cols):
            text = zf.read(f"ml-1m/{name}").decode("latin-1")
            rows = [line.split("::") for line in text.splitlines() if line]
            return pd.DataFrame(rows, columns=cols)
        ratings = table("ratings.dat", ["user_id", "movie_id", "rating", "timestamp"]).astype("int64")
        users = table("users.dat", ["user_id", "gender", "age", "occupation", "zip_code"])
        movies = table("movies.dat", ["movie_id", "title", "genres"])
    users["user_id"] = users.user_id.astype("int64")
    movies["movie_id"] = movies.movie_id.astype("int64")
    return ratings, users, movies


def bucket(seconds: np.ndarray) -> np.ndarray:
    """1 + number of edges <= seconds (an exact boundary moves to the next bucket)."""
    seconds = np.asarray(seconds)
    return 1 + sum((seconds >= e).astype(np.int64) for e in EDGES)


def expected_context(q: dict, hist_key: str, ts_key: str, hour_key: str, ratings: pd.DataFrame,
                     catalog: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """(rows, 50, 4) context recomputed from raw ratings, plus leakage counters."""
    item_to_movie = np.r_[0, catalog.sort_values("item_id").movie_id.to_numpy()]
    in_catalog = set(catalog.movie_id.tolist())
    pos = ratings[(ratings.rating >= 4) & ratings.movie_id.isin(in_catalog)].copy()
    pos["hour"] = pos.timestamp // 3600 * 3600
    hours_by_user = {u: np.unique(g.hour.to_numpy()) for u, g in pos.groupby("user_id")}
    size = pos.groupby(["user_id", "hour"]).size().to_dict()
    rating_of = ratings.set_index(["user_id", "movie_id"])[["rating", "timestamp"]]
    if rating_of.index.has_duplicates:
        raise ValueError("a user rated the same movie twice; lookup would be ambiguous")
    rating_of = rating_of.to_dict("index")

    hist = q[hist_key].astype(np.int64)
    out = np.zeros((*hist.shape, 4), np.int64)
    counters = dict(rows=len(hist), positions=int((hist > 0).sum()), timestamp_mismatch=0,
                    hour_mismatch=0, not_positive=0, not_before_target=0,
                    hour_not_complete_before_target=0, target_item_in_history=0)
    for i in range(len(hist)):
        u, t0 = int(q["user_id"][i]), int(q["hour_start"][i])
        user_hours = hours_by_user.get(u, np.array([], np.int64))
        for j in np.flatnonzero(hist[i] > 0):
            movie = int(item_to_movie[hist[i, j]])
            rec = rating_of[(u, movie)]
            ts, r = int(rec["timestamp"]), int(rec["rating"])
            h = ts // 3600 * 3600
            counters["timestamp_mismatch"] += ts != int(q[ts_key][i, j])
            counters["hour_mismatch"] += h != int(q[hour_key][i, j])
            counters["not_positive"] += r < 4
            counters["not_before_target"] += ts >= t0
            counters["hour_not_complete_before_target"] += h + 3600 > t0
            earlier = user_hours[user_hours < h]
            out[i, j] = (r - 3, bucket(t0 - h),
                         0 if len(earlier) == 0 else bucket(h - earlier[-1]),
                         1 if size[(u, h)] == 1 else 2)
        if "targets" in q:
            counters["target_item_in_history"] += len(set(q["targets"][i]) & set(hist[i][hist[i] > 0]))
    return out, counters


def expected_profiles(users: pd.DataFrame, fit_ids: set, ids: np.ndarray) -> tuple[np.ndarray, dict]:
    fitted = users[users.user_id.isin(fit_ids)]
    maps = {f: {v: k + 1 for k, v in enumerate(sorted(fitted[f].astype(str).unique()))}
            for f in ("age", "occupation", "gender")}
    counts = fitted.zip_code.value_counts()
    known = sorted(counts[counts >= 5].index)
    zmap = {z: k + 2 for k, z in enumerate(known)}
    rare = set(counts.index) - set(known)
    by_id = users.set_index("user_id")
    rows = []
    for u in ids:
        rec = by_id.loc[int(u)]
        z = str(rec.zip_code)
        rows.append([maps["age"].get(str(rec.age), 0), maps["occupation"].get(str(rec.occupation), 0),
                     maps["gender"].get(str(rec.gender), 0), 1 if z in rare else zmap.get(z, 0)])
    info = dict(fit_users=len(fitted), known_zip_categories=len(known), rare_zip_values=len(rare))
    return np.asarray(rows, np.int64), info


def targets_of(q: dict) -> list[set]:
    off = q["target_offsets"]
    return [set(q["target_item_ids"][off[i]:off[i + 1]].tolist()) for i in range(len(off) - 1)]


def audit(source: Path, processed: Path, features: Path) -> dict:
    ratings, users, movies = read_raw(source)
    catalog = pd.read_csv(processed / "catalog.csv")
    train = dict(np.load(processed / "train_L50.npz"))
    val = dict(np.load(processed / "validation_queries.npz"))
    test = dict(np.load(processed / "test_queries.npz"))
    for q in (train, val, test):
        q["targets"] = [set(t) for t in targets_of(q)]
    arrays = np.load(features / "features.npz")
    test_arrays = np.load(features / "test_features.npz")
    schema = json.loads((features / "feature_schema.json").read_text())
    train_ids = set(train["user_id"].tolist())
    report: dict = {"splits": {}}
    for name, q, packed, hist_key, ts_key, hour_key in [
        ("train", train, arrays["train"], "history", "history_timestamps", "history_hour_start"),
        ("val", val, arrays["val"], "history_L50", "history_timestamps_L50", "history_hour_start_L50"),
        ("test", test, test_arrays["test"], "history_L50", "history_timestamps_L50", "history_hour_start_L50"),
    ]:
        ctx, counters = expected_context(q, hist_key, ts_key, hour_key, ratings, catalog)
        prof, pinfo = expected_profiles(users, train_ids, q["user_id"])
        saved_ctx = packed[:, L:5 * L].reshape(-1, L, 4)
        mism = {f: int((ctx[..., k] != saved_ctx[..., k]).sum())
                for k, f in enumerate(["rating_strength", "hour_recency", "previous_hour_gap",
                                       "hour_membership"])}
        mism.update({f: int((prof[:, k] != packed[:, 5 * L + k]).sum())
                     for k, f in enumerate(["age", "occupation", "gender", "zip"])})
        mism["history_ids"] = int((packed[:, :L] != q[hist_key]).sum())
        report["splits"][name] = dict(
            **counters, mismatches=mism,
            users_without_training_examples=int(sum(u not in train_ids for u in q["user_id"])),
            profile_unknown_codes={f: int((prof[:, k] == 0).sum())
                                   for k, f in enumerate(["age", "occupation", "gender", "zip"])},
            zip_rare_code=int((prof[:, 3] == 1).sum()))
    report["profile_fit"] = pinfo
    # Catalog-level vocabularies use static metadata of the training catalog only.
    cat = catalog.sort_values("item_id")
    genres = sorted({g for s in cat.genres for g in s.split("|")})
    years = pd.to_numeric(cat.title.str.extract(r"\((\d{4})\)\s*$")[0], errors="coerce")
    tokens = sorted({t for title in cat.title
                     for t in re.findall(r"[a-z0-9]+", re.sub(r"\s*\(\d{4}\)\s*$", "", title).lower())})
    report["catalog_fit"] = dict(
        catalog_items=len(cat), genres_match=genres == schema["genres"],
        year_mean_abs_diff=abs(float(years.mean()) - schema["year_mean"]),
        year_std_abs_diff=abs(float(years.std()) - schema["year_std"]),
        missing_years=int(years.isna().sum()),
        vocabulary_match=tokens == sorted(schema["title_vocabulary"]),
        catalog_titles_match_movies_dat=bool(
            (cat.merge(movies, on="movie_id", suffixes=("", "_raw")).eval("title == title_raw")).all()),
        max_release_year=int(years.max()),
        train_end_hour_utc=str(pd.to_datetime(int(train["hour_start"].max()), unit="s")))
    report["profile_fit_population"] = dict(
        users_with_training_examples=len(train_ids),
        schema_gender_values=sorted(schema["profile_mappings"]["gender"]),
        schema_zip_known=len(schema["profile_mappings"]["zip_code"]),
        schema_zip_rare=len(schema["rare_training_zips"]))
    total = sum(sum(s["mismatches"].values()) for s in report["splits"].values())
    leaks = sum(s[k] for s in report["splits"].values()
                for k in ("timestamp_mismatch", "hour_mismatch", "not_positive", "not_before_target",
                          "hour_not_complete_before_target", "target_item_in_history"))
    report["summary"] = dict(total_feature_mismatches=total, total_leakage_violations=leaks,
                             passed=total == 0 and leaks == 0
                             and report["catalog_fit"]["genres_match"]
                             and report["catalog_fit"]["vocabulary_match"]
                             and report["catalog_fit"]["catalog_titles_match_movies_dat"]
                             and report["catalog_fit"]["year_mean_abs_diff"] < 1e-8
                             and report["catalog_fit"]["year_std_abs_diff"] < 1e-8)
    return report


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--processed", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    report = audit(a.source, a.processed, a.features)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, default=int) + "\n")
    print(json.dumps(report["summary"], indent=2))
    if not report["summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
