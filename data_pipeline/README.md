# Member 1 data pipeline: MovieLens 1M for sequential recommendation

ECE 661 Team 22, *Knowledge Distillation for Compact Sequential Movie Recommendation*.
This folder turns the raw MovieLens 1M archive into model-ready training examples, fixed
validation/test queries, a frozen item catalog and a timestamp-aware candidate-exclusion index.
It contains no models, training, distillation, negative sampling or metrics.

## Commands

Run from this folder (`data_pipeline/`). Requires Python 3.10+ with numpy and pandas
(pytest for tests): `pip install -r requirements.txt`.

```bash
python scripts/prepare_data.py      # raw -> outputs/processed/   (~5 s)
python scripts/verify_outputs.py    # independent raw-data checks + pytest -> outputs/reports/  (~5 s)
python -m pytest -q tests           # synthetic edge-case tests only
python examples/inspect_sample.py   # one training example + one validation query, with titles
```

The raw archive is not committed (the MovieLens license forbids redistribution). Download it once:

```bash
curl -L -o data/raw/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
```

`prepare_data.py` reads `data/raw/ml-1m.zip` (read-only; the official archive, MD5
`c4d9eecfca2ab87c1945afe126590906`) and stops if the MD5 differs (override with
`--allow-unofficial-archive`). `--source` also accepts an extracted `ml-1m/` directory.
Outputs are deterministic: re-running reproduces identical arrays.

## Layout

```
src/preprocessing.py     split, catalog, grouped training examples, evaluation queries
src/candidate_mask.py    SeenIndex (seen_before / exclusion masks / update) + exclusion_mask()
src/dataset.py           on-disk schema, writers and loaders (TrainingExamples, EvalQueries)
scripts/prepare_data.py  generates outputs/processed/ and manifest.json
scripts/verify_outputs.py  re-derives everything from the raw zip without importing src/
tests/                   17 synthetic edge-case tests
examples/inspect_sample.py
data/raw/ml-1m.zip       source archive (download; not committed)
outputs/processed/       generated data (see schema)
outputs/reports/         validation_report.md, validation_results.json
```

## Protocol

| Step | Rule |
|---|---|
| Positive | rating >= 4. All ratings 1-5 are kept for candidate exclusion. |
| Split | Global cutoffs from **all** 1,000,209 records (before positive filtering): nearest-rank 80th / 90th percentile of record count. Train `t <= train_cut`, validation `train_cut < t <= validation_cut`, test `t > validation_cut`, so records at a cutoff timestamp stay in the earlier partition. No per-user splits. |
| Catalog | Movies with >= 1 positive training rating, frozen from training data. Raw movie IDs ascending map to item IDs `1..N`; **0 = padding**. Out-of-catalog movies never appear in inputs or targets. |
| Cohort | `head` = top ceil(20% of N) by positive training count, ties broken by smaller raw movie ID; the rest are `less_popular`. |
| Training examples | Ratings grouped by `(user_id, timestamp)`. Each positive training group **after the user's first** is one example. Input = positive in-catalog items with timestamp **strictly less** than the target timestamp. Target = all positive items at that timestamp, as one unordered set. No minimum-history rule. |
| Evaluation queries | Independently for validation and test: users with >= 5 positive **training** ratings and >= 1 eligible target in the window. Each contributes the first timestamp group in the window containing an unseen, positive, in-catalog item; the target set is all such items at that timestamp. History and exclusions use strictly earlier observations, so test histories include already-observed validation positives. |
| Exclusion | For a prediction at time `t`: exclude every in-catalog movie the user rated (any stars) at a timestamp `< t`, without capping at 50/100. Items rated at `t` or later are not excluded. Padding 0 is always excluded. |

Ordering within a timestamp tie is by raw movie ID, **for deterministic serialization only**:
tied items are simultaneous, not sequential. `history_timestamps` lets you identify them, since
items with equal timestamps are one group.

## Output schema (`outputs/processed/`)

All NPZ files load with `np.load(path, allow_pickle=False)`. Variable-sized groups use CSR
layout: the values for row `i` are `values[offsets[i]:offsets[i+1]]`, with `len(offsets) == rows + 1`.

### `train_L50.npz` (canonical) and `train_L100.npz` (optional ablation)

n = 252,451 rows. The two files have **identical** `sample_id`, `user_id`, `target_timestamp`,
`history_length_full` and target arrays; only the input window differs
(`train_L50.history == train_L100.history[:, -50:]`).

| Field | dtype | Shape | Meaning |
|---|---|---|---|
| `sample_id` | int64 | (n,) | Stable ID = row index, ordered by (user_id, target_timestamp); same in both files |
| `user_id` | int64 | (n,) | Raw MovieLens user ID |
| `target_timestamp` | int64 | (n,) | Unix seconds of the target group |
| `history` | int32 | (n, L) | Last L earlier positive item IDs, **left-padded with 0**; most recent item in the last column |
| `history_timestamps` | int32 | (n, L) | Unix seconds for each history item; 0 at padding. Equal values = tied group |
| `input_length` | int32 | (n,) | Non-padding positions = min(history_length_full, L) |
| `history_length_full` | int32 | (n,) | Uncapped number of earlier positive in-catalog items |
| `target_offsets` | int64 | (n+1,) | CSR offsets into `target_item_ids` |
| `target_item_ids` | int32 | (454,462,) | Flattened target sets (each set sorted ascending, but unordered in meaning) |
| `target_size` | int32 | (n,) | Size of each target set (43.8% of examples have > 1) |
| `max_len`, `catalog_size`, `pad_id` | int64 | () | L, N = 3,469, 0 |

### `validation_queries.npz` / `test_queries.npz`

Q = 481 / 954 queries; one per eligible user.

| Field | dtype | Shape | Meaning |
|---|---|---|---|
| `query_id`, `user_id`, `target_timestamp` | int64 | (Q,) | Query index, raw user, prediction time |
| `target_offsets` / `target_item_ids` / `target_size` | int64 / int32 / int32 | CSR | Target set (643 / 1,250 occurrences) |
| `history_L50`, `history_L100` | int32 | (Q, 50) / (Q, 100) | Left-padded inputs (same rules as training) |
| `history_timestamps_L50`, `history_timestamps_L100` | int32 | (Q, L) | Timestamps of input items |
| `input_length_L50`, `input_length_L100` | int32 | (Q,) | Non-padding positions |
| `history_length_full` | int32 | (Q,) | Uncapped earlier positive in-catalog count |
| `seen_offsets` / `seen_item_ids` | int64 / int32 | CSR | **Complete** in-catalog items rated (1-5) strictly before the query time = the exclusion set |
| `seen_movie_offsets` / `seen_movie_ids_raw` | int64 / int64 | CSR | All raw movie IDs rated before the query time, including out-of-catalog |
| `candidate_count` | int32 | (Q,) | N - len(seen items) = items left to score |
| `catalog_size`, `pad_id`, `sequence_lengths` | int64 | | 3,469, 0, [50, 100] |

### `catalog.csv`

`item_id, movie_id, title, genres, train_positive_count, popularity_rank, cohort`, with one row
per item ID 1..N. Item 0 (padding) has no row.

### `seen_index.npz`

All 1,000,209 ratings as per-user CSR (`user_ids`, `offsets`), sorted by (timestamp, movie_id)
within each user: `timestamps`, `movie_ids` (raw), `item_ids` (0 = out of catalog), `ratings`,
plus the frozen `movie_to_item` lookup and `catalog_size`. Load it with `SeenIndex.load`. No dense
per-example masks are stored.

### `manifest.json`

Configuration, source checksums (archive MD5/SHA-256 and per-file MD5), cutoffs, every computed
count, and the size and SHA-256 of each output file.

## Candidate exclusion

```python
from src.dataset import load_seen_index, load_queries
idx = load_seen_index("outputs/processed")

idx.seen_before(user_id, t)          # sorted in-catalog item IDs rated at time < t (any stars)
idx.seen_movies_before(user_id, t)   # raw movie IDs incl. out-of-catalog
mask = idx.exclusion_mask(user_id, t)               # bool (N+1,), True = EXCLUDE, mask[0] = True
masks = idx.exclusion_mask_batch(user_ids, ts)      # bool (B, N+1), e.g. for a training batch

scores[mask] = -np.inf                                               # numpy, scores shape (N+1,)
scores = scores.masked_fill(torch.as_tensor(masks, device=scores.device), float("-inf"))  # torch (B, N+1)

q = load_queries("outputs/processed", "validation")
q.exclusion_mask(i)                  # same mask from the stored query (identical to idx.exclusion_mask)
```

**Updating with newly observed ratings:** `idx2 = idx.with_ratings(new_df)` (columns `user_id,
movie_id, rating, timestamp`) returns a rebuilt index and leaves `idx` unchanged. The catalog stays
frozen, so new or out-of-catalog movies are recorded in raw history with item ID 0 and get no mask
position. To rebuild from scratch, rerun `scripts/prepare_data.py`, or call
`SeenIndex.from_ratings(df, movie_to_item, catalog_size)`.

## Hand-off

**Member 2 (teacher/student training):**
- `train_L50.npz` via `src.dataset.load_training(dir, L=50)`. `.batch(indices)` returns `history`
  (B, 50) plus `targets` (B, max_targets) right-padded with 0, along with `target_size`. How to
  turn a target *set* into a loss (multi-label, one positive per set member, etc.) is a modelling
  choice for Member 2. Use `train_L100.npz` only for the context-length ablation.
- Embedding table size N + 1 = 3,470, with `padding_idx=0`.
- For masking during training or sampling, use `SeenIndex.exclusion_mask_batch(user_id, target_timestamp)`.
- `validation_queries.npz` for model selection.

**Member 3 (evaluation/distillation analysis):**
- `validation_queries.npz` and `test_queries.npz` via `load_queries`. Score all N+1 positions,
  apply `exclusion_mask(i)`, then rank. Targets are sets, so a hit is any member of the set.
- Use `catalog.csv` `cohort` for head / less-popular metrics. Target occurrences are
  450 head / 193 less popular (validation) and 843 / 407 (test).
- `manifest.json` for exact counts and checksums to cite in the report.

Freeze settings on validation; never recompute the catalog or cohorts on later data.

## Verification

`scripts/verify_outputs.py` re-parses the zip with plain Python and recomputes the expected
results with naive per-user loops, without importing `src/`. It checks: the archive MD5, cutoffs
and ties, catalog/mapping/head rule, **every** training example's key, target set and uncapped
length, strict-before histories (all rows) and row-by-row raw histories (5,000 random rows, both
windows), 50/100 alignment, **every** validation/test query's eligibility, target set, histories,
complete exclusion sets, candidate counts and mask/target disjointness, the SeenIndex, output
SHA-256 against the manifest, and agreement with the team EDA counts. It also runs the pytest
suite. Results are written to `outputs/reports/validation_report.md`.

## Notes and limitations

- The protocol assumes one rating per (user, movie), which holds in ML-1M and is enforced by
  `validate_raw`. `SeenIndex.with_ratings` tolerates re-ratings.
- `history_timestamps` are int32 (valid until 2038; `validate_raw` rejects larger timestamps).
- Training examples have no stored exclusion sets. Query them on demand from `SeenIndex`
  (about 0.01 ms per row; measured on 253 rows), or precompute per batch.
- NPZ files are written in memory and then saved with one sequential write. Direct `np.savez` into
  this OneDrive folder timed out (`TimeoutError: [Errno 60]`).
- An earlier local implementation (`team22_member1_preprocessing/`, not in this repo) was validated against these outputs
  and is left untouched. Its training arrays and query targets, histories and exclusion sets are
  identical; this version adds the SeenIndex API, history timestamps, loaders, an independent
  verifier and edge-case tests.
