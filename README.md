# Knowledge Distillation for Compact Sequential Movie Recommendation

ECE 661 Team 22, *Knowledge Distillation for Compact Sequential Movie Recommendation*.
The data pipeline (`src/`, `scripts/`, `tests/`) turns the raw MovieLens 1M archive into
model-ready training examples, fixed validation/test queries, a frozen item catalog and a
timestamp-aware candidate-exclusion index. Model training (SASRec teacher and students) lives
in `training/`; see [Training](#training) below.

> **Hourly target groups.** Targets are fixed one-hour UTC groups,
> predicted at the start of each hour. Inputs and candidate exclusions use only
> ratings recorded strictly before that hour.

## Commands

Run from the repo root. Requires Python 3.10+ with numpy and pandas (pytest for tests,
PyTorch for training): `pip install -r requirements.txt`.

The raw archive is not committed. Download the official release once:

```bash
mkdir -p data/raw
curl -L -o data/raw/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
```

```bash
python scripts/prepare_data.py      # raw -> outputs/processed/   (~3 s)
python scripts/verify_outputs.py    # independent raw-data checks + pytest -> outputs/reports/  (~5 s)
python -m pytest -q tests           # synthetic edge-case tests only
python examples/inspect_sample.py   # one training example + one validation query, with titles
```

`prepare_data.py` reads `data/raw/ml-1m.zip` (read-only; the official archive, MD5
`c4d9eecfca2ab87c1945afe126590906`) and stops if the MD5 differs (override with
`--allow-unofficial-archive`). `--source` also accepts an extracted `ml-1m/` directory.
Outputs are deterministic. The NPZ files are gitignored; `manifest.json` records their SHA-256.

## Layout

```
src/preprocessing.py       split, hourly grouping, catalog, training examples, evaluation queries
src/candidate_mask.py      SeenIndex (seen_before / exclusion masks / update) + exclusion_mask()
src/dataset.py             on-disk schema, writers and loaders (TrainingExamples, EvalQueries)
scripts/prepare_data.py    generates outputs/processed/ and manifest.json
scripts/verify_outputs.py  re-derives everything from the raw zip without importing src/
tests/                     22 synthetic edge-case tests
examples/inspect_sample.py
data/raw/ml-1m.zip         source archive (download; not committed)
outputs/processed/         generated data (NPZ gitignored; catalog.csv and manifest.json committed)
outputs/reports/           validation_report.md and validation_results.json
training/                  SASRec model, bundle loss, training loop, validation metric (see Training)
```

## Training

Full guide (all options, outputs, Google Colab steps, common errors): [training/README.md](training/README.md).

Run from the repo root after `prepare_data.py`.

```bash
python -m training.validation_metric                    # self-check (also runs automatically before each training run)
python -m training.train --model teacher --seed 0       # 2 blocks, 128 features
python -m training.train --model student --seed 0       # 1 block, 32 features
python -m training.train --model student --L 100        # optional history-length ablation
```

**Distilled student** (student size, also learns from a saved teacher; train the teacher first):

```bash
python -m training.train --model student --seed 0 \
    --teacher training/checkpoints/teacher_L50_seed0.pt --kd-alpha 0.5 --kd-temperature 2
```

- Loss = `alpha * hard + (1 - alpha) * T^2 * KL(teacher || student)`. Both models hide the same
  already-rated movies; the teacher is frozen.
- `--kd-alpha` is the weight on the true targets (1 = ordinary student, 0 = teacher only);
  `--kd-temperature` (T) softens both score lists. Pick both by validation NDCG@10.
- The teacher must use the same `--L`. The model is saved as
  `distilled_student_L50_seed0_a0.5_T2.pt`, so runs with different settings don't overwrite
  each other.

```
training/data.py                 shuffled training batches + exclusion masks (from SeenIndex)
training/model.py                one configurable SASRec (teacher / student sizes); Log-Q hook off by default
training/loss.py                 bundle loss (full-catalog cross-entropy averaged over the bundle) + distillation loss
training/train.py                training loop: early stopping on validation NDCG@10, saves the best model
training/validation_metric.py    validation Recall@10 / NDCG@10, for model selection only
training/popularity_baseline.py  step-by-step popularity baseline used by the self-check
training/checkpoints/            saved models and logs (gitignored); --checkpoint-dir changes it
```

On Google Colab, save models to Drive so they survive the session:
`python -m training.train --model teacher --checkpoint-dir /content/drive/MyDrive/kd_checkpoints`.
Load a saved model with `training.train.load_model(path)`.

## Protocol

| Step | Rule |
|---|---|
| Positive | rating >= 4. All ratings 1-5 are kept for candidate exclusion. |
| Groups | Fixed UTC calendar hours: `hour_start = (timestamp // 3600) * 3600`; group by `(user_id, hour_start)`. 10:00:00 and 10:59:59 are one group; 11:00:00 starts a new one. These are not sliding 60-minute sessions. |
| Prediction time | The **start** of the target hour `h`. Input = positive in-catalog ratings with raw timestamp `< h`. No rating from the target hour (target or not, any stars) enters its own history or exclusion set. |
| Split | Raw cutoffs = nearest-rank 80th / 90th percentile of **all** 1,000,209 records. Each is moved to the end of its UTC hour: `train_end_exclusive = (raw_train_cut // 3600 + 1) * 3600`, likewise `validation_end_exclusive`. Train `t < train_end_exclusive`; validation `train_end_exclusive <= t < validation_end_exclusive`; test `t >= validation_end_exclusive`. No hour straddles two partitions. Shares are approximately 80/10/10. |
| Catalog | Movies with >= 1 positive **training** rating, frozen. Raw movie IDs ascending map to item IDs `1..N`; **0 = padding**. Out-of-catalog movies never appear in inputs or targets. |
| Cohort | `head` = top ceil(20% of N) by positive training count, ties broken by smaller raw movie ID; the rest are `less_popular`. |
| Training examples | The user's first positive training hour is context only; every later positive training hour is one example whose target is the unordered set of all positive items rated in that hour. No minimum-history rule. |
| Evaluation queries | Independently for validation and test: users with >= 5 positive training **ratings** (not hours) and an eligible target. Each contributes the first hour in the window containing an unseen, positive, in-catalog item. The target set is all such items in that hour. Test histories include already-observed validation positives. |
| Exclusion | For prediction time `h`: exclude every in-catalog movie the user rated (1-5 stars) at raw timestamp `< h`, uncapped. Padding 0 is always excluded. |
| Windows | L = 50 (canonical) and L = 100 (ablation), measured in positive **items**, not hours. |

**Serialization inside an hour** is by raw movie ID, for determinism only. Items in the same hour
are one group, not a sequence, and this order never creates separate within-hour targets. Because of
this, raw timestamps inside an hour need not be increasing.

## Output schema (`outputs/processed/`)

All NPZ files load with `np.load(path, allow_pickle=False)`. Variable-sized groups use CSR
layout: values for row `i` are `values[offsets[i]:offsets[i+1]]`, and `len(offsets) == rows + 1`.

**Timestamp fields:**
- `hour_start` and `target_timestamp` are both the **prediction time**, i.e. the start of the
  target hour, and are equal.
- `history_timestamps` holds **raw event times**, kept for auditing.
- `history_hour_start` holds each history item's **hour group**. Equal values mark one group.
- `target_event_timestamps` holds the raw times of the target ratings.

### `train_L50.npz` (canonical) and `train_L100.npz` (optional ablation)

n = 10,532 rows. Both files have **identical** `sample_id`, `user_id`, `hour_start`,
`target_timestamp`, `history_length_full` and target arrays; only the input window differs
(`train_L50.history == train_L100.history[:, -50:]`).

| Field | dtype | Shape | Meaning |
|---|---|---|---|
| `sample_id` | int64 | (n,) | Stable ID = row index, ordered by (user_id, hour_start); same in both files |
| `user_id` | int64 | (n,) | Raw MovieLens user ID |
| `hour_start` | int64 | (n,) | Start of the target UTC hour (Unix s) = prediction time |
| `target_timestamp` | int64 | (n,) | Same as `hour_start`: the prediction time |
| `history` | int32 | (n, L) | Last L earlier positive item IDs, **left-padded with 0**; most recent hour last |
| `history_timestamps` | int32 | (n, L) | Raw event time of each history item; 0 at padding |
| `history_hour_start` | int32 | (n, L) | Hour group of each history item; 0 at padding |
| `input_length` | int32 | (n,) | Non-padding positions = min(history_length_full, L) |
| `history_length_full` | int32 | (n,) | Uncapped number of earlier positive in-catalog items |
| `target_offsets` | int64 | (n+1,) | CSR offsets into the two target arrays below |
| `target_item_ids` | int32 | (274,397,) | Flattened target sets (sorted ascending; unordered in meaning) |
| `target_event_timestamps` | int64 | (274,397,) | Raw rating time of each target, aligned with `target_item_ids` |
| `target_size` | int32 | (n,) | Target-set size (median 12, p95 99, max 352) |
| `max_len`, `catalog_size`, `pad_id` | int64 | () | L, N = 3,469, 0 |

### `validation_queries.npz` / `test_queries.npz`

Q = 481 / 954 queries; one per eligible user.

| Field | dtype | Shape | Meaning |
|---|---|---|---|
| `query_id`, `user_id` | int64 | (Q,) | Query index, raw user |
| `hour_start`, `target_timestamp` | int64 | (Q,) | Target hour start = prediction time (equal) |
| `target_offsets` / `target_item_ids` / `target_size` | int64 / int32 / int32 | CSR | Target set (5,295 / 8,413 occurrences) |
| `target_event_timestamps` | int64 | (targets,) | Raw time of each target rating |
| `history_L50`, `history_L100` | int32 | (Q, 50) / (Q, 100) | Left-padded inputs (same rules as training) |
| `history_timestamps_L50`, `history_timestamps_L100` | int32 | (Q, L) | Raw event times of input items |
| `history_hour_start_L50`, `history_hour_start_L100` | int32 | (Q, L) | Hour group of input items |
| `input_length_L50`, `input_length_L100` | int32 | (Q,) | Non-padding positions |
| `history_length_full` | int32 | (Q,) | Uncapped earlier positive in-catalog count |
| `seen_offsets` / `seen_item_ids` | int64 / int32 | CSR | **Complete** in-catalog items rated (1-5) before the hour start = exclusion set |
| `seen_movie_offsets` / `seen_movie_ids_raw` | int64 / int64 | CSR | All raw movie IDs rated before the hour start, incl. out-of-catalog |
| `candidate_count` | int32 | (Q,) | N - len(seen items) |
| `catalog_size`, `pad_id`, `sequence_lengths` | int64 | | 3,469, 0, [50, 100] |

### `catalog.csv`

`item_id, movie_id, title, genres, train_positive_count, popularity_rank, cohort`, with one row
per item ID 1..N. Item 0 (padding) has no row.

### `seen_index.npz`

All 1,000,209 ratings as per-user CSR (`user_ids`, `offsets`), sorted by (raw timestamp, movie_id):
`timestamps`, `movie_ids` (raw), `item_ids` (0 = out of catalog), `ratings`, plus the frozen
`movie_to_item` lookup and `catalog_size`. Lookups use raw times, so querying at `hour_start` gives
exactly "rated before the hour". No dense per-example masks are stored.

### `manifest.json`

Configuration, protocol (hourly grouping, `hour_seconds` = 3600, prediction at `hour_start`),
source checksums, raw percentile cutoffs **and** hour-aligned boundaries (Unix and UTC), every
computed count, and the size and SHA-256 of each output file.

## Candidate exclusion

```python
from src.dataset import load_seen_index, load_queries
idx = load_seen_index("outputs/processed")

idx.seen_before(user_id, h)          # sorted in-catalog item IDs rated at raw time < h (any stars)
idx.seen_movies_before(user_id, h)   # raw movie IDs incl. out-of-catalog
mask = idx.exclusion_mask(user_id, h)               # bool (N+1,), True = EXCLUDE, mask[0] = True
masks = idx.exclusion_mask_batch(user_ids, hour_starts)   # bool (B, N+1), e.g. a training batch

scores[mask] = -np.inf                                               # numpy, scores shape (N+1,)
scores = scores.masked_fill(torch.as_tensor(masks, device=scores.device), float("-inf"))  # torch (B, N+1)

q = load_queries("outputs/processed", "validation")
q.exclusion_mask(i)                  # identical to idx.exclusion_mask(user, hour_start)
```

Always pass the **hour start** (`hour_start` / `target_timestamp`), not a raw rating time. Passing a
raw time inside the hour would leak earlier same-hour ratings into the exclusion set.

**Updating with newly observed ratings:** `idx2 = idx.with_ratings(new_df)` (columns `user_id,
movie_id, rating, timestamp`) returns a rebuilt index and leaves `idx` unchanged. The catalog stays
frozen, so new or out-of-catalog movies are recorded in raw history with item ID 0. To rebuild from
scratch, rerun `scripts/prepare_data.py`.

## Loader API

Use `load_training`, `load_queries`, `.example()`, `.batch()`, `.query()`,
`.exclusion_mask()`, and the `SeenIndex` methods to access processed data.

- `example()`, `query()` and `batch()` return `hour_start`, the prediction time.
- `target_timestamp` equals `hour_start`.
- `history_hour_start` identifies each input item's hourly group.
- `history_timestamps` contains raw event times for auditing. Within each hour,
  items are serialized by movie ID, so their raw timestamps need not be sorted.
- `target_event_timestamps` preserves the raw rating time of each target item.

## Hand-off

**Member 2 (teacher/student training):**
- Load `train_L50.npz` with `src.dataset.load_training(dir, L=50)`.
  - `.batch(indices)` returns `history` (B, 50), plus `targets` (B, max_targets) right-padded
    with 0, and `target_size`.
  - Hourly target sets are large (median 12, max 352). Turning a set into a loss is Member 2's
    modelling choice.
  - Use `train_L100.npz` only for the context-length ablation.
- The embedding table has N + 1 = 3,470 rows, with `padding_idx=0`.
- For masking, use `SeenIndex.exclusion_mask_batch(user_id, hour_start)`.

**Member 3 (evaluation/distillation analysis):**
- Load `validation_queries.npz` and `test_queries.npz` with `load_queries`. Score all N+1
  positions, apply `exclusion_mask(i)`, then rank. Targets are sets.
- Use `catalog.csv` `cohort` for head / less-popular metrics. Target occurrences are
  3,687 head / 1,608 less popular (validation) and 6,031 / 2,382 (test).
- With larger target sets, metric choice matters: Recall@K is capped when a set has more than K
  items.

## Verification

`scripts/verify_outputs.py` re-parses the zip with plain Python, without importing `src/`, and
recomputes expectations with naive per-user loops over UTC hours. It checks:

- **Split:** raw and hour-aligned cutoffs, and that no hour straddles two partitions.
- **Catalog:** contents, item-ID mapping, head rule.
- **Training:** every example's (user, hour) key, target set, raw target times and uncapped
  history length; that inputs are strictly before the hour; that `history_hour_start` is correct;
  row-by-row raw histories (5,000 random rows, both windows); 50/100 alignment.
- **Queries:** every validation/test query's eligibility, hour and target set, histories and
  complete exclusion sets; that nothing from the target hour leaks in; that earlier low ratings
  are excluded.
- **Other:** the SeenIndex, and output SHA-256 against the manifest.

It also runs the pytest suite and writes `outputs/reports/validation_report.md`.

## Notes and limitations

- **Training coverage:** the dataset contains 10,532 grouped training examples. A total of
  1,824 users have only one positive training hour and contribute no training example, because
  that first hour supplies context only. Whether the available training signal is sufficient
  must be assessed through model training and validation.
- **One rating per (user, movie):** the protocol assumes this. It holds in ML-1M and is enforced
  by `validate_raw`.
- **int32 times:** `history_timestamps` and `history_hour_start` are int32 (valid until 2038).
- **Training exclusion sets:** these are not stored. Query them on demand from `SeenIndex`
  (about 0.01 ms per row).
- **NPZ writes:** files are serialized in memory and then written in one sequential pass, because
  a direct `np.savez` into a OneDrive-synced folder timed out.


## Colab experiments and final analysis

Start with `notebooks/run_colab.ipynb` and run its cells in order. Commit and push the
local code first so that Colab can clone the updated repository. Checkpoints, training
logs, selected settings, and evaluation reports are saved in the shared Google Drive
folder configured in the notebook.

### Run sequence

- **Step 1: Set up Colab.** Mount Google Drive, clone or update the repository, and
  install the required packages. Confirm that `SHARED_DIR` points to your team's folder.

- **Step 2: Prepare and check the data.** Download MovieLens 1M if it is missing, then
  run `scripts/prepare_data.py` and `scripts/verify_outputs.py`. These build and check
  the chronological splits, training catalog, input histories, and candidate exclusion
  masks. Resolve any verification failure before training.

- **Step 3: Choose the teacher using seed 0.** Train `teacher` and `teacher_large`.
  Each run saves its best checkpoint using validation NDCG@10 and stops when that score
  has not improved for the configured number of epochs. The notebook selects the
  teacher architecture with the higher best validation NDCG@10.

- **Step 4: Tune the ordinary student using seed 0.** Run four combinations of learning
  rate and dropout. Select the combination with the highest validation NDCG@10 and
  keep its checkpoint as the ordinary-student result for seed 0.

- **Step 5: Tune the distilled student using seed 0.** Freeze the selected teacher and
  run six combinations of distillation weight (`alpha`) and temperature, using the
  selected student learning rate and dropout. Alpha weights the observed-target loss;
  `1 - alpha` weights teacher guidance. Select the best combination using validation
  NDCG@10. Save the teacher architecture, student settings, and distillation settings
  in `selected_config.json` on Drive.

- **Step 6: Repeat the selected configurations on seeds 1 and 2.** Train the winning
  teacher architecture, ordinary student, and distilled student without changing the
  selected settings. Each distilled student learns from the teacher trained on the
  same seed. Together with seed 0, this gives three runs of each selected model.

- **Step 7: Evaluate validation performance.** Run `evaluation/run_eval.py --split val`
  separately for each seed, using that seed's teacher for top-10 overlap. Save reports
  as `eval_val_L50_seed{seed}.json`. Reports include the popularity baseline,
  recommendation quality, popularity-group results, and efficiency measurements.
  Use the same hardware and precision when comparing inference latency.

- **Step 8: Optionally compare longer histories.** Set `RUN_L100 = True` to train the
  selected teacher architecture and ordinary student with 100 input items instead of
  50, then evaluate on validation. This is a seed-0-only comparison without distillation,
  not a full three-seed experiment. Decide whether to include it before final testing.

- **Step 9: Run the final test evaluation.** Keep the test cells commented out throughout
  tuning. Once all configurations and checkpoints are fixed, uncomment and run the
  final test cells once per seed. They save `eval_test_L50_seed{seed}.json` and refuse
  to overwrite an existing report. If you selected the optional L100 comparison,
  enable its separate seed-0 test cell too. Do not use test results to retune models.

- **Step 10: Export tables and figures.** Run `notebooks/analysis_plots.ipynb` with
  `SPLIT = "test"` after final evaluation. It reads `selected_config.json`, checks that
  all three seeds of the selected models are present with matching overlap teachers,
  and exports CSV tables and PNG figures to Drive's `figures/` directory. You can also
  run it with `SPLIT = "val"` after Step 7 to inspect validation results during development.

### How to read the results

- **Popularity baseline:** this ranking is determined by training popularity and does
  not depend on a random seed, so it appears once in the summary.
- **Popularity-group recall:** `head_recall@10` and `less_popular_recall@10` average
  recall across users who have targets in that group. The corresponding
  `head_micro_recall@10` and `less_popular_micro_recall@10` divide total retrieved targets
  by total targets in the group. Both use the same full-catalog recommendation lists.
- **Training cost:** tables cover the selected runs. Distilled-student time minus
  ordinary-student time estimates additional training cost, but does not isolate the
  teacher's prediction time. Different stopping epochs and hardware affect the estimate;
  validation time and hyperparameter-search costs are excluded.
