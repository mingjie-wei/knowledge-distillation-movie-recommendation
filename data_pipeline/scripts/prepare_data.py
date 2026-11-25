#!/usr/bin/env python3
"""Generate all processed outputs from the raw MovieLens 1M data.

    python scripts/prepare_data.py                       # defaults below
    python scripts/prepare_data.py --source data/raw/ml-1m.zip --out outputs/processed

The raw source is read-only. Every count in manifest.json is computed from the data.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import dataset as ds  # noqa: E402
from src.preprocessing import (Config, file_digest, load_movielens, run_pipeline,  # noqa: E402
                               summarize, utc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=ROOT / "data/raw/ml-1m.zip",
                    help="ml-1m.zip or a directory containing ml-1m/*.dat")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/processed")
    ap.add_argument("--group-seconds", type=int, default=3600,
                    help="fixed UTC group width (3600 = hourly protocol; 1 = legacy exact-second)")
    ap.add_argument("--allow-unofficial-archive", action="store_true",
                    help="continue even if the zip MD5 differs from the official release")
    args = ap.parse_args()

    t0 = time.time()
    cfg = Config(group_seconds=args.group_seconds)
    ratings, movies, users, source_info = load_movielens(args.source)
    if source_info.get("kind") == "zip" and not source_info["md5_matches_official"]:
        msg = f"archive MD5 {source_info['md5']} != official {source_info['official_md5']}"
        if not args.allow_unofficial_archive:
            sys.exit(f"ERROR: {msg} (pass --allow-unofficial-archive to continue)")
        print(f"WARNING: {msg}")
    print(f"Loaded {len(ratings):,} ratings from {args.source}")

    res = run_pipeline(ratings, movies, users, cfg)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    N = len(res["catalog"])

    written = []
    for L in cfg.sequence_lengths:
        written.append(ds.save_training(res["train"], L, out, N))
    for split in ("validation", "test"):
        written.append(ds.save_queries(res[split], split, out, N, cfg.sequence_lengths))
    cat_cols = ["item_id", "movie_id", "title", "genres", "train_positive_count",
                "popularity_rank", "cohort"]
    res["catalog"][cat_cols].to_csv(out / ds.CATALOG_FILE, index=False)
    written.append(out / ds.CATALOG_FILE)
    res["seen_index"].save(out / ds.SEEN_INDEX_FILE)
    written.append(out / ds.SEEN_INDEX_FILE)

    counts = summarize(res)
    manifest = {
        "project": "ECE 661 Team 22: Knowledge Distillation for Compact Sequential Movie Recommendation",
        "component": "Member 1 data pipeline",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__},
        "config": cfg.to_dict(),
        "source": source_info,
        "protocol": {
            "grouping": f"fixed UTC buckets of {cfg.group_seconds} s: "
                        "group_start = (timestamp // group_seconds) * group_seconds",
            "prediction_time": "start of the target group; inputs and exclusions use raw timestamp < start",
            "note": "Hourly protocol change (previously exact-second groups). Results from the "
                    "second-level outputs are not directly comparable." if cfg.group_seconds == 3600 else
                    "Non-default group width.",
        },
        "cutoffs": {**{k: v for k, v in res["bounds"].items()},
                    **{f"{k}_utc": utc(v) for k, v in res["bounds"].items()},
                    "rule": "raw cuts = nearest-rank 80th/90th percentile of ALL records; "
                            "end_exclusive = (raw_cut // group_seconds + 1) * group_seconds; "
                            "train: t < train_end_exclusive; validation: train_end_exclusive <= t < "
                            "validation_end_exclusive; test: t >= validation_end_exclusive"},
        "counts": counts,
        "outputs": {p.name: {"bytes": p.stat().st_size, "sha256": file_digest(p, "sha256")}
                    for p in written},
    }
    manifest["source"]["path"] = str(Path(manifest["source"]["path"]).relative_to(ROOT)) \
        if Path(manifest["source"]["path"]).is_relative_to(ROOT) else manifest["source"]["path"]
    (out / ds.MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: counts[k] for k in ("ratings", "positive_ratings_all_periods", "records",
                                             "catalog_size", "head_movies", "training_examples",
                                             "validation_queries", "validation_target_occurrences",
                                             "test_queries", "test_target_occurrences")}, indent=2))
    b = res["bounds"]
    print(f"Raw cuts: {utc(b['raw_train_cut'])}, {utc(b['raw_validation_cut'])}; "
          f"exclusive ends: train {utc(b['train_end_exclusive'])}, "
          f"validation {utc(b['validation_end_exclusive'])}")
    print(f"Wrote {len(written) + 1} files to {out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
