# Validation report: Member 1 data pipeline

Generated 2026-11-25 05:05 UTC by `scripts/verify_outputs.py` against `data/raw/ml-1m.zip` (MD5 `c4d9eecfca2ab87c1945afe126590906`).

**Result: 54/54 checks passed.** The verifier re-parses the raw archive without importing `src/` and recomputes expectations with naive per-user logic.

## Counts vs team EDA reference

| Quantity | Computed | EDA reference | Match |
|---|---:|---:|:---:|
| ratings | 1,000,209 | 1,000,209 | yes |
| positive_ratings_all_periods | 575,281 | 575,281 | yes |
| train_records | 800,168 | 800,168 | yes |
| train_positive_ratings | 463,021 | 463,021 | yes |
| catalog_size | 3,469 | 3,469 | yes |
| head_movies | 694 | 694 | yes |
| training_examples | 252,451 | 252,451 | yes |
| validation_queries | 481 | 481 | yes |
| validation_targets | 643 | 643 | yes |
| test_queries | 954 | 954 | yes |
| test_targets | 1,250 | 1,250 | yes |
| train_cut_utc | 2000-12-02 14:52:18 UTC | 2000-12-02 14:52:18 UTC | yes |
| validation_cut_utc | 2000-12-29 23:43:34 UTC | 2000-12-29 23:43:34 UTC | yes |

## Additional computed statistics

- Split records: train 800,168 / validation 100,021 / test 100,020; 4 record(s) share the train cutoff timestamp, 1 the validation cutoff (all kept in the earlier split).
- Head cohort: 694 movies with >= 196 positive training ratings.
- Training target occurrences: 454,462; multi-target examples: 110,513 (43.8%).
- Examples with history longer than the window: L=50 138,992, L=100 81,755.
- Held-out positive ratings of out-of-catalog movies: validation 24, test 118.
- Validation: 481 queries, 643 targets (450 head / 193 less popular), mean candidates 3216.4. Funnel: 1103 users with a positive in the window; 622 with < 5 positive training ratings (of which 611 had no training ratings); 0 with no unseen in-catalog positive.
- Test: 954 queries, 1250 targets (843 head / 407 less popular), mean candidates 3221.0. Funnel: 1188 users with a positive in the window; 232 with < 5 positive training ratings (of which 195 had no training ratings); 2 with no unseen in-catalog positive.

## Checks

| # | Check | Result | Detail |
|---:|---|:---:|---|
| 1 | archive MD5 equals official MovieLens 1M | PASS | c4d9eecfca2ab87c1945afe126590906 |
| 2 | manifest cutoffs equal independently computed cutoffs | PASS | train 2000-12-02 14:52:18 UTC, validation 2000-12-29 23:43:34 UTC |
| 3 | records at each cutoff timestamp kept in the earlier split | PASS | 4 record(s) at train cut, 1 at validation cut |
| 4 | output train_L50.npz present and sha256 matches manifest | PASS |  |
| 5 | output train_L100.npz present and sha256 matches manifest | PASS |  |
| 6 | output validation_queries.npz present and sha256 matches manifest | PASS |  |
| 7 | output test_queries.npz present and sha256 matches manifest | PASS |  |
| 8 | output catalog.csv present and sha256 matches manifest | PASS |  |
| 9 | output seen_index.npz present and sha256 matches manifest | PASS |  |
| 10 | catalog = movies with >=1 positive training rating | PASS | N = 3469 |
| 11 | item IDs contiguous 1..N by ascending raw movie ID; 0 unused (padding) | PASS |  |
| 12 | train_positive_count matches raw | PASS |  |
| 13 | head = top ceil(20% N) by count, ties by movie ID | PASS | 694 head movies |
| 14 | titles match movies.dat | PASS |  |
| 15 | training example keys (user, target timestamp) match raw recomputation | PASS | 252,451 examples |
| 16 | training target sets and uncapped history lengths match raw for ALL examples | PASS |  |
| 17 | no duplicate (user, timestamp) examples; each simultaneous group is one example | PASS |  |
| 18 | training examples contain no held-out interactions (targets and inputs <= train cut) | PASS |  |
| 19 | L=50: every input item is strictly earlier than its target timestamp | PASS |  |
| 20 | L=50: padding is 0 and left-aligned; input_length = min(full, L) | PASS |  |
| 21 | L=50: item IDs within [0, N] | PASS |  |
| 22 | L=100: every input item is strictly earlier than its target timestamp | PASS |  |
| 23 | L=100: padding is 0 and left-aligned; input_length = min(full, L) | PASS |  |
| 24 | L=100: item IDs within [0, N] | PASS |  |
| 25 | 50/100 variants share identical sample IDs, users, timestamps, targets | PASS |  |
| 26 | 50-item window equals last 50 positions of the 100-item window | PASS |  |
| 27 | histories of 5,000 random examples equal direct raw filtering (both L) | PASS | 0 mismatches |
| 28 | tied history items identifiable via equal history_timestamps | PASS | 3,917,037 adjacent tied pairs in L=50 windows |
| 29 | validation: query users are exactly the eligible users (>=5 train positives, eligible target) | PASS | 481 queries |
| 30 | validation: target timestamp = first eligible group; target set matches raw | PASS | 643 target occurrences |
| 31 | validation: histories (full length, L=50, L=100) match raw | PASS | 0 mismatches |
| 32 | validation: prior-seen catalog items match raw | PASS | 0 mismatches |
| 33 | validation: prior-seen raw movie IDs incl. out-of-catalog match raw | PASS | 0 mismatches |
| 34 | validation: candidate_count = N - |prior-seen| match raw | PASS | 0 mismatches |
| 35 | validation: no target is excluded by the mask match raw | PASS | 0 mismatches |
| 36 | validation: ratings at/after query time never appear in the exclusion set | PASS |  |
| 37 | validation: exclusions complete beyond the 50-item window | PASS | 416 queries exclude items outside their 50-item input |
| 38 | validation: earlier low-rated (1-3) catalog items are excluded and absent from inputs | PASS | 481 queries have earlier low-rated catalog items; 0 violations |
| 39 | test: query users are exactly the eligible users (>=5 train positives, eligible target) | PASS | 954 queries |
| 40 | test: target timestamp = first eligible group; target set matches raw | PASS | 1250 target occurrences |
| 41 | test: histories (full length, L=50, L=100) match raw | PASS | 0 mismatches |
| 42 | test: prior-seen catalog items match raw | PASS | 0 mismatches |
| 43 | test: prior-seen raw movie IDs incl. out-of-catalog match raw | PASS | 0 mismatches |
| 44 | test: candidate_count = N - |prior-seen| match raw | PASS | 0 mismatches |
| 45 | test: no target is excluded by the mask match raw | PASS | 0 mismatches |
| 46 | test: ratings at/after query time never appear in the exclusion set | PASS |  |
| 47 | test: exclusions complete beyond the 50-item window | PASS | 817 queries exclude items outside their 50-item input |
| 48 | test: earlier low-rated (1-3) catalog items are excluded and absent from inputs | PASS | 948 queries have earlier low-rated catalog items; 0 violations |
| 49 | test: histories include already-observed validation positives | PASS | 9,508 validation-period positives inside test histories |
| 50 | out-of-catalog movies exist in held-out data and never receive item IDs | PASS | 237 rated movies outside catalog |
| 51 | seen_index lookups equal raw prior-rated sets for 1,000 training examples | PASS | 0 mismatches |
| 52 | seen_index stores every rating (all 1-5, in and out of catalog) | PASS |  |
| 53 | all computed counts equal the team EDA reference | PASS |  |
| 54 | synthetic edge-case unit tests (pytest tests/) | PASS | 17 passed in 0.10s |
