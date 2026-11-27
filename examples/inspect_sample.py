#!/usr/bin/env python3
"""Load one training example and one validation query and print them with movie titles.

    python examples/inspect_sample.py [--index 12345] [--query 0]
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.dataset import load_catalog, load_queries, load_seen_index, load_training  # noqa: E402

P = ROOT / "outputs/processed"


def when(ts):
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=None, help="training row (default: first multi-target row)")
    ap.add_argument("--query", type=int, default=0)
    args = ap.parse_args()

    cat = load_catalog(P).set_index("item_id")
    title = lambda i: f"{cat.at[int(i), 'title']} [{cat.at[int(i), 'cohort']}]"

    train = load_training(P, L=50)
    i = args.index if args.index is not None else int(np.flatnonzero((train.target_size > 1)
                                                                      & (train.target_size <= 5))[0])
    ex = train.example(i)
    print(f"TRAINING EXAMPLE sample_id={ex['sample_id']} user={ex['user_id']} "
          f"target hour={when(ex['hour_start'])} UTC (prediction at the start of the hour)")
    print(f"  input length {ex['input_length']} of {ex['history_length_full']} earlier positives "
          f"(window 50, left-padded with 0)")
    for item, ts, hs in list(zip(ex["history"], ex["history_timestamps"], ex["history_hour_start"]))[-5:]:
        if item:
            print(f"    ... hour {when(hs)} (rated {when(ts)})  {title(item)}")
    print(f"  target set ({len(ex['targets'])} items rated in that hour, unordered):")
    for item, ts in list(zip(ex["targets"], ex["target_event_timestamps"]))[:8]:
        print(f"    -> {when(ts)}  {title(item)}")
    if len(ex["targets"]) > 8:
        print(f"    ... and {len(ex['targets']) - 8} more")

    vq = load_queries(P, "validation")
    q = vq.query(args.query, L=50)
    print(f"\nVALIDATION QUERY query_id={q['query_id']} user={q['user_id']} "
          f"hour={when(q['hour_start'])} UTC")
    print(f"  history: {q['input_length']} of {q['history_length_full']} positives; "
          f"excluded (rated earlier, any stars): {len(q['seen_item_ids'])}; candidates: {q['candidate_count']}")
    for item in q["targets"][:8]:
        print(f"    -> target {title(item)}")
    if len(q["targets"]) > 8:
        print(f"    ... and {len(q['targets']) - 8} more targets")

    # Applying the exclusion mask to model scores (random scores stand in for a model).
    scores = np.random.default_rng(0).normal(size=vq.catalog_size + 1)
    mask = vq.exclusion_mask(args.query)            # True = exclude; index 0 = padding
    scores[mask] = -np.inf
    top10 = np.argsort(-scores)[:10]
    assert not mask[top10].any() and (~mask).sum() == q["candidate_count"]
    print(f"  top-10 after masking contains no excluded item; {(~mask).sum()} candidates scored")

    # The same exclusion from the timestamp-aware index (works for any user/time, e.g. training rows).
    si = load_seen_index(P)
    assert np.array_equal(si.exclusion_mask(q["user_id"], q["target_timestamp"]), mask)
    print("  SeenIndex.exclusion_mask(user, time) reproduces the stored query mask")


if __name__ == "__main__":
    main()
