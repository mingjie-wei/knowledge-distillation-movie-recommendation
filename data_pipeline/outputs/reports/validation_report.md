# Validation report: Member 1 data pipeline (hourly target groups)

Generated 2026-11-25 15:59 UTC by `scripts/verify_outputs.py` against `data/raw/ml-1m.zip` (MD5 `c4d9eecfca2ab87c1945afe126590906`).

**Result: 60/60 checks passed.** The verifier re-parses the raw archive without importing `src/` and recomputes expectations with naive per-user loops over fixed UTC hours.

> **Protocol change:** targets are fixed one-hour groups predicted at the start of the hour. Results from the earlier exact-second outputs are not directly comparable. See `hourly_vs_second_level.md` for the before/after comparison.

## Split boundaries

- Raw nearest-rank cutoffs (all ratings): 80th = 2000-12-02 14:52:18 UTC, 90th = 2000-12-29 23:43:34 UTC.
- Hour-aligned exclusive ends: train < 2000-12-02 15:00:00 UTC, validation < 2000-12-30 00:00:00 UTC.
- Records: train 800,261 / validation 99,961 / test 99,987 (shares 0.8001 / 0.0999 / 0.1000).

## Counts (hourly) vs historical second-level reference

| Quantity | Hourly (computed) | Second-level reference |
|---|---:|---:|
| train_records | 800,261 | 800,168 |
| catalog_size | 3,469 | 3,469 |
| training_examples | 10,532 | 252,451 |
| validation_queries | 481 | 481 |
| validation_targets | 5,295 | 643 |
| test_queries | 954 | 954 |
| test_targets | 8,413 | 1,250 |

## Additional computed statistics

- Catalog 3,469; head 694 movies with >= 196 positive training ratings.
- Users with positive training ratings: 5,396; with exactly one positive training hour (no training example): 1,824.
- Training target group size: mean 26.0536, median 12.0, p95 99.0, max 352; 84.5% of examples have > 1 target.
- Training truncation: L=50 62.5%, L=100 40.5%.
- Validation: 481 queries, 5,295 targets (3,687 head / 1,608 less popular); group size median 3.0, p95 47.0, max 138; mean candidates 3216.6. Funnel: 1105 users with a positive; 624 with < 5 positive training ratings; 0 without an eligible in-catalog target.
- Test: 954 queries, 8,413 targets (6,031 head / 2,382 less popular); group size median 3.0, p95 35.0, max 135; mean candidates 3221.5. Funnel: 1188 users with a positive; 232 with < 5 positive training ratings; 2 without an eligible in-catalog target.

## Checks

| # | Check | Result | Detail |
|---:|---|:---:|---|
| 1 | archive MD5 equals official MovieLens 1M | PASS | c4d9eecfca2ab87c1945afe126590906 |
| 2 | manifest raw percentile cutoffs and hour-aligned boundaries equal independent values | PASS | raw 2000-12-02 14:52:18 UTC / 2000-12-29 23:43:34 UTC -> ends 2000-12-02 15:00:00 UTC / 2000-12-30 00:00:00 UTC |
| 3 | no UTC hour straddles two partitions | PASS | 12,637 distinct hours, 0 straddling |
| 4 | split record counts match t < train_end / t < validation_end rule | PASS | {"train": 800261, "validation": 99961, "test": 99987} |
| 5 | output train_L50.npz present and sha256 matches manifest | PASS |  |
| 6 | output train_L100.npz present and sha256 matches manifest | PASS |  |
| 7 | output validation_queries.npz present and sha256 matches manifest | PASS |  |
| 8 | output test_queries.npz present and sha256 matches manifest | PASS |  |
| 9 | output catalog.csv present and sha256 matches manifest | PASS |  |
| 10 | output seen_index.npz present and sha256 matches manifest | PASS |  |
| 11 | catalog = movies with >=1 positive training rating | PASS | N = 3469 |
| 12 | item IDs contiguous 1..N by ascending raw movie ID; 0 unused (padding) | PASS |  |
| 13 | train_positive_count matches raw | PASS |  |
| 14 | head = top ceil(20% N) by count, ties by movie ID | PASS | 694 head movies |
| 15 | titles match movies.dat | PASS |  |
| 16 | training keys (user, hour_start) match raw hourly recomputation | PASS | 10,532 examples |
| 17 | training target sets, raw target times and uncapped history lengths match raw (ALL rows) | PASS |  |
| 18 | each (user, hour) is exactly one example (no within-hour split) | PASS |  |
| 19 | users with exactly one positive training hour (no examples) match manifest | PASS | 1,824 users |
| 20 | prediction time = hour_start (multiple of 3600); target ratings lie inside [h, h+3600) | PASS |  |
| 21 | training examples contain no held-out interactions (targets and inputs < train_end) | PASS |  |
| 22 | L=50: every input rating is strictly before its prediction hour (raw ts < h) | PASS |  |
| 23 | L=50: history_hour_start = hour of raw time; non-decreasing within rows | PASS |  |
| 24 | L=50: padding 0 and left-aligned; input_length = min(full, L) | PASS |  |
| 25 | L=50: item IDs within [0, N] | PASS |  |
| 26 | L=100: every input rating is strictly before its prediction hour (raw ts < h) | PASS |  |
| 27 | L=100: history_hour_start = hour of raw time; non-decreasing within rows | PASS |  |
| 28 | L=100: padding 0 and left-aligned; input_length = min(full, L) | PASS |  |
| 29 | L=100: item IDs within [0, N] | PASS |  |
| 30 | 50/100 variants share identical sample IDs, users, hours, targets | PASS |  |
| 31 | 50-item window equals last 50 positions of the 100-item window | PASS |  |
| 32 | histories of 5,000 random rows equal direct raw filtering (items, raw times, hours) | PASS | 0 mismatches |
| 33 | hourly groups identifiable in histories via equal history_hour_start | PASS | 383,877 adjacent same-hour pairs in L=50 windows |
| 34 | validation: query users = users with >=5 positive training ratings and an eligible hour | PASS | 481 queries |
| 35 | validation: query hour = first eligible hour; target set matches raw | PASS | 5,295 target occurrences |
| 36 | validation: target_timestamp = hour_start | PASS |  |
| 37 | validation: histories (full length, L=50, L=100) match raw | PASS | 0 mismatches |
| 38 | validation: prior-seen catalog items match raw | PASS | 0 mismatches |
| 39 | validation: prior-seen raw movie IDs incl. out-of-catalog match raw | PASS | 0 mismatches |
| 40 | validation: candidate_count = N - |prior-seen| match raw | PASS | 0 mismatches |
| 41 | validation: no target is excluded by the mask match raw | PASS | 0 mismatches |
| 42 | validation: no rating from the target hour or later enters history or exclusions | PASS | 0 violations |
| 43 | validation: exclusions complete beyond the 50-item window | PASS | 416 queries exclude items outside their 50-item input |
| 44 | validation: earlier low-rated (1-3) catalog items are excluded and absent from inputs | PASS | 481 queries with earlier low ratings; 0 violations |
| 45 | test: query users = users with >=5 positive training ratings and an eligible hour | PASS | 954 queries |
| 46 | test: query hour = first eligible hour; target set matches raw | PASS | 8,413 target occurrences |
| 47 | test: target_timestamp = hour_start | PASS |  |
| 48 | test: histories (full length, L=50, L=100) match raw | PASS | 0 mismatches |
| 49 | test: prior-seen catalog items match raw | PASS | 0 mismatches |
| 50 | test: prior-seen raw movie IDs incl. out-of-catalog match raw | PASS | 0 mismatches |
| 51 | test: candidate_count = N - |prior-seen| match raw | PASS | 0 mismatches |
| 52 | test: no target is excluded by the mask match raw | PASS | 0 mismatches |
| 53 | test: no rating from the target hour or later enters history or exclusions | PASS | 0 violations |
| 54 | test: exclusions complete beyond the 50-item window | PASS | 816 queries exclude items outside their 50-item input |
| 55 | test: earlier low-rated (1-3) catalog items are excluded and absent from inputs | PASS | 948 queries with earlier low ratings; 0 violations |
| 56 | test: histories include already-observed validation positives | PASS | 9,469 validation-period positives inside test histories |
| 57 | out-of-catalog movies exist and never receive item IDs | PASS | 237 rated movies outside catalog |
| 58 | seen_index lookups at hour start equal raw prior-rated sets (1,000 training rows) | PASS | 0 mismatches |
| 59 | seen_index stores every rating (all 1-5, in and out of catalog) | PASS |  |
| 60 | synthetic edge-case unit tests (pytest tests/) | PASS | 23 passed in 0.17s |
