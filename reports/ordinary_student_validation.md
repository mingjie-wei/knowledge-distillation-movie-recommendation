# Ordinary Student validation audit

Independent audit of the Ordinary (Independent) Student: SASRec, 1 attention block, 32
features, trained on observed positive ratings only. No model was trained or retrained for
this audit, and no production file was changed.

## 1. Executive summary

- **The Ordinary Student code matches the proposal.** Architecture, loss, data handling,
  masking and metrics all behave as specified. 18 new tests run the production code directly
  and all pass. A read-only audit on the real MovieLens 1M protocol data also found zero
  leakage or masking violations.
- **I found no Critical defects and no code defect that would change the reported numbers.**
- **The main risks are in the experimental protocol, not the code** (Section 8):
  - **H-1.** The seed-0 checkpoint of each model is the best of several tuning runs on the
    same validation set. Seeds 1 and 2 are single runs. The three-seed validation averages
    therefore mix selected and unselected runs.
  - **H-2.** The Ordinary Student had a smaller tuning budget than the Distilled Student
    (4 settings vs. 4 inherited + 6 more). The proposal requires "comparable tuning
    opportunities".
- **The recorded validation results do not support a distillation gain.**
  - The Distilled Student is ahead of the Ordinary Student by +0.0012, +0.0013 and −0.0002
    NDCG@10 on the three seeds (mean +0.0008).
  - That gap is smaller than the 0.0041 spread among the Ordinary Student's own four
    tuning settings.
  - The selected teacher (`teacher_large`) is below the Ordinary Student on seeds 0 and 1.
- **One verified code gap (M-2):** checkpoints do not record the optimiser settings
  (`lr`, `weight_decay`, `batch_size`). It is kept as a strict expected-failure test.

## 2. Scope and inspected commit

| Item | Value |
|---|---|
| Repository | `mingjie-wei/knowledge-distillation-movie-recommendation` |
| Base branch | `main` (newest branch; contains the merged Colab workflow, PR #2, plus teacher tuning) |
| Inspected commit | `d536d274fbb3b6988b3b8a70c1ec8a36aa70933f` (2026-11-29) |
| Audit branch | `feature/ordinary-student-validation` |
| Other branches | `feat/colab-distillation-workflow` (b245c10) is already merged into `main`; `sasrec` (935594e) and `feature/hourly-target-groups` (226de51) are older ancestors |
| Proposal | `ECE661_Team22_Proposal.pdf` (team Drive) |
| Files inspected | `training/{model,loss,data,train,validation_metric,popularity_baseline}.py`, `evaluation/{run_eval,metrics,reports,efficiency}.py`, `src/{candidate_mask,dataset,preprocessing}.py`, `scripts/prepare_data.py`, `notebooks/run_colab.ipynb` (code **and saved outputs**), `README.md`, `training/README.md`, existing tests |

**Where the evidence comes from:**
- All experimental numbers below are copied from the saved outputs of the committed
  `notebooks/run_colab.ipynb`. I did not re-run them.
- Checkpoints and the `eval_*.json` files are on the team Google Drive and are not in the
  repository. They were **not** available to this audit.
- I regenerated `outputs/processed/` from the official `ml-1m.zip` into a temporary folder
  outside the repository. Its contents match `manifest.json` (same SHA-256 values; only the
  source path differs).

## 3. Architecture compliance

| Requirement (proposal) | Implementation | Status |
|---|---|---|
| SASRec | Item + learned position embeddings, causal self-attention blocks, LayerNorm, shared item table for scoring (`training/model.py:69-139`) | ✅ Verified |
| 1 attention block, 32 features | `STUDENT_CONFIG = {"num_blocks": 1, "hidden_size": 32}` (`model.py:33`), used by `--model student` (`train.py:47,218-220`) | ✅ Verified by test |
| Max history 50 | `max_len=50`, `--L 50` default (`train.py:188`) | ✅ Verified by test |
| Same architecture as Distilled Student | Both built from `MODEL_CONFIGS["student"]`; with the same seed they get **identical initial weights** and the same training settings | ✅ Verified by test |
| Attention heads / FFN | 1 head; FFN 32→32→32 with ReLU (`model.py:52-58`), as in SASRec | ✅ Verified by test |
| Parameters | 119,168 for N = 3,469. Matches the closed-form count and the Colab log | ✅ Verified |
| Causal + padding masks | `model.py:122-126`. Changing a later item does not change earlier outputs. Padding positions have no effect on scores. Batch rows are independent. Also correct with 2 heads (checked for `teacher_large`) | ✅ Verified by test |
| Padding ID 0 | `padding_idx=0`, row 0 starts at zero and stays zero after an Adam step; score column 0 is set to `PAD_SCORE` (`model.py:138`); never in the top-k even when the mask leaves column 0 open | ✅ Verified by test |

**Design choices, not defects:**
- **Pre-LN block.** LayerNorm comes before attention and before the FFN, with a residual
  around each (`model.py:61-66`). The original SASRec instead normalises only the query
  and adds the residual to the normalised query. Every model uses the same block, so this
  is a stated deviation, not a bias.
- **Scaled embeddings.** Item embeddings are multiplied by √d (`model.py:114`), as in the
  reference SASRec code.
- **Redundant line.** The `* is_item` at `model.py:116` has no effect. A mutation test that
  removed it changed no output, because real positions never attend to padding keys. It
  is harmless defence-in-depth.

## 4. Training and loss validation

| Check | Evidence | Status |
|---|---|---|
| No teacher dependency | `--model student` without `--teacher` passes `loss_fn = hard_loss` (`train.py:222`). The test replaces `load_model` and `make_distillation_loss` with functions that fail if called; neither is called | ✅ Verified by test |
| Full-catalog CE, averaged over the movies in a group, then over examples | `bundle_loss` (`loss.py:25-39`) equals a hand-computed value. Every example counts equally, not every target movie (checked) | ✅ Verified by test |
| Multi-target groups | Order does not matter; padded target slots are ignored; a group's loss equals the mean of the per-movie losses. On the synthetic data, user 1's hour-9 positives form **one** example with 2 targets | ✅ Verified by test |
| Same hard objective as KD | `distillation_loss(alpha=1)` equals `bundle_loss` exactly | ✅ Verified by test |
| Gradients | Every parameter gets a finite gradient; the padding row gets none; weights change after an Adam step | ✅ Verified by test |
| Optimiser | Adam, lr 1e-3 by default, no weight decay, no LR schedule, no gradient clipping (`train.py:120`) | Design choice |
| Early stopping / checkpoint | Saves on a strict improvement in validation NDCG@10 (`train.py:158-163`). Ties do not count. Patience counts epochs since the last improvement | ✅ Verified by test |
| Seeds | `set_seed` covers `random`, `numpy` and `torch`. Shuffling uses its own seeded generator (`data.py:64`). Same seed on CPU gives **bit-identical** weights and logs; a different seed gives different weights | ✅ Verified on CPU; ⚠️ GPU not verified (M-3) |

**Real-data checks** (read-only, untrained model, no optimiser step):
- The untrained student's mean training loss is 8.095, close to log N = 8.152, as expected
  for a near-uniform start.
- 0 of the 10,532 training examples have a target inside their own exclusion mask.
  (If one did, the loss would be about 1e9.)

## 5. Data leakage and masking

| Check | Result |
|---|---|
| History strictly before the target hour | Real data: 0 non-padding history timestamps ≥ `hour_start` across 10,532 training examples. Synthetic data: tested |
| Exclusions taken at the start of the hour | `TrainingData.collate` queries `SeenIndex` at `hour_start` (`data.py:50`). A 1-star rating *inside* the target hour is not excluded, and an earlier 2-star rating is. Tested |
| All earlier ratings excluded, including low ratings and items outside the 50-item window | Validation masks on synthetic data include the 1-star and 2-star movies and items outside the history window. A scorer that ranks excluded movies first never gets them into the top 10 (`evaluate` and `get_topk_predictions`). Tested |
| Training and validation use the same exclusion rule | Real data: the `SeenIndex` mask at `hour_start` equals the stored validation mask for all 481 queries |
| Preprocessing | `scripts/verify_outputs.py`: 60/60 checks pass in the notebook output. Not modified |

## 6. Evaluation correctness

- **Hand-checked metrics.** Recall@10 and NDCG@10 were checked against three
  hand-computed queries:
  - hits at ranks 1 and 3 with |T| = 2;
  - hits at ranks 2 and 10 with |T| = 12;
  - no hit.

  Both the model-selection metric (`training/validation_metric.evaluate`, run across a
  batch boundary) and the final-report metric (`evaluation/metrics.compute_ranking_metrics`)
  return the exact expected values. Users are weighted equally.
- **Training log agrees with `run_eval`.** For the Ordinary Student, the NDCG@10 printed
  at the best epoch (0.1368 / 0.1331 / 0.1357) equals the NDCG@10 that `run_eval` reports
  for the saved checkpoint, for every seed.
- **Full catalog.** All N = 3,469 items are scored, and only excluded items are removed.
- **Recall denominator.** Recall@10 divides hits by |T|, not by min(10, |T|)
  (`validation_metric.py:97`, `metrics.py:137`). 26.6% of validation queries have
  |T| > 10, so their Recall@10 cannot reach 1. This is the same for every model; the
  report should state the definition.
- **Validation and test are kept apart.**
  - Training selects checkpoints using validation only.
  - The test cell in the notebook is commented out and refuses to overwrite an existing
    test report.
  - No test results exist yet.
- **Combining seeds.** `evaluation/reports.load_selected_reports` rejects missing,
  duplicated or mismatched rows. Averaging is left to the analysis notebook, which this
  audit did not cover.

## 7. Test execution results

Commands, run from the repository root (Python 3.12, torch 2.13.0, numpy 2.2.6,
pandas 3.0.2, pytest 8.4.2, CPU):

```bash
python3 -m pytest tests/test_ordinary_student.py -v -p no:cacheprovider
python3 -m pytest tests -q -p no:cacheprovider -rxs
```

| Suite | Executed | Passed | Failed | Expected failures (strict) | Skipped |
|---|---|---|---|---|---|
| `tests/test_ordinary_student.py` (new) | 19 | 18 | 0 | 1 | 0 |
| Full `tests/` (28 existing + 19 new) | 47 | 46 | 0 | 1 | 0 |

- **Expected failure.** The one strict expected failure is
  `test_checkpoint_records_optimizer_settings`, which records defect M-2. It will turn
  into an *unexpected pass* (and fail the run) once the gap is fixed, so the marker must be
  removed at that point.
- **Runtime and repeatability.** The new file runs in about 1 s and gave identical
  results over 5 repeated runs.
- **First-run failures came from my own test code.** Two tests failed on the first run,
  both because of mistakes in the tests, not in production code:
  - a hand-rounded constant was wrong in the 7th digit (0.202482 instead of 0.2024832);
  - a fake scorer ignored batching.

  Both were fixed in the test file.
- **Mutation check.** I ran the tests against a temporary copy of the repository with
  seven deliberately injected bugs:
  - causal mask removed;
  - padding given a real score;
  - loss averaged per target movie instead of per example;
  - a tie counted as an improvement;
  - exclusions taken at the end of the hour;
  - IDCG fixed at 10 slots;
  - padding embedding not zeroed.

  The tests caught 6 of the 7. The seventh is the equivalent change described in
  Section 3.

## 8. Findings

Status labels:
- **Verified defect:** reproduced by a test or by direct inspection.
- **Verified protocol issue:** visible in the committed notebook code and outputs.
- **Potential risk:** plausible, but not demonstrated.
- **Design choice:** intentional; documented only.

| ID | Severity | Status | Location | Finding |
|---|---|---|---|---|
| H-1 | **High** | Verified protocol issue | `notebooks/run_colab.ipynb` cell 8 (copies the trial winner into `student_L50_seed0.pt`), cells 6 and 10 (same for teacher and KD), cell 14 (evaluates these as seed 0) | Seed 0 of every model is the **best of 4–8 runs on the validation set**. Seeds 1 and 2 are single runs with the chosen settings. The seed-0 validation number is biased upward, and the three seeds are not interchangeable replicates. On the test set the seed-0 model is still valid, but it was chosen partly for a lucky start. |
| H-2 | **High** | Verified protocol issue | Notebook cells 6, 8 and 10 | **Unequal tuning budgets.** Ordinary Student: 4 settings (lr × dropout). Distilled Student: the student's chosen lr/dropout plus 6 (α, T) settings. Teacher: 8. The proposal promises "comparable tuning opportunities". The measured KD gain (+0.0008 mean) is smaller than the Ordinary Student's spread across its own settings (0.1327–0.1368), so the extra search alone could explain it. |
| M-1 | Medium | Potential risk | `training/train.py:116-117, 223` | Checkpoint names do not include hyperparameters (`student_L50_seed{s}`). Rerunning in the same folder overwrites the `.pt` and `.json`. The notebook uses one folder per trial, but cell 12 writes seeds 1–2 straight into the shared folder, so rerunning that cell silently replaces the reported models. The README documents this behaviour. |
| M-2 | Medium | **Verified defect** (strict expected-failure test) | `training/train.py:91-92, 162-163, 171-172` | Checkpoints and logs store `model_kwargs`, seed, epoch and validation metrics, but **not** `lr`, `weight_decay`, `batch_size`, `patience`, the commit SHA or the data manifest hash. Once copied out of its trial folder, the seed-0 student checkpoint cannot show its learning rate; that is recorded only in `selected_config.json` on Drive. |
| M-3 | Medium | Potential risk (unverified) | `training/train.py:60-63` | `set_seed` does not turn on deterministic algorithms (`torch.use_deterministic_algorithms`, cuDNN flags). On CUDA, the embedding backward pass uses atomic operations, so a rerun with the same seed may not match exactly. Reproducibility is verified on CPU only. |
| M-4 | Medium | Potential risk | `training/validation_metric.py`, `evaluation/run_eval.py` | Only averages are saved. Per-query NDCG and recall are not, so paired bootstrap confidence intervals or significance tests cannot be computed from the existing files. With 481 validation and 954 test queries, gaps of about 0.001 are unlikely to be significant, but that cannot currently be checked. |
| L-1 | Low | Design choice | `validation_metric.py:97`, `metrics.py:137` | Recall@10 divides by |T|, not by min(10, |T|). 26.6% of validation queries have |T| > 10. This is the same for all models; the report should define it. |
| L-2 | Low | Potential risk (checked on real data) | `training/loss.py:38` | There is no guard against an example with no targets (gives NaN) or a target inside the exclusion mask (gives a loss of about 1e9). The real data currently has neither. |
| L-3 | Low | Design choice | `training/model.py:61-66` | Pre-LN Transformer block instead of the original SASRec LayerNorm placement. Applies to all models. |
| L-4 | Low | Informational | `training/model.py:116` | `* is_item` after the embedding dropout is redundant (equivalent mutant). |
| I-1 | Info | Design deviation (outside the student's scope) | Notebook cell 6, `model.py:32` | The selected teacher is `teacher_large` (3 blocks, 256 features, 2 heads, 2,088,960 parameters), not the proposal's starting size of 2×128. The proposal allows changes after a pilot, but the report must state it. |

### Is the claim "the teacher overfits" supported?

**Partly.** The saved logs (notebook cell 6) show that validation NDCG@10 for every teacher
trial peaks early (epochs 3–7) and then falls steeply while the training loss keeps
dropping. For example, `teacher` with lr 1e-3 and dropout 0.2:
- epoch 3: NDCG 0.1238, training loss 6.95;
- epoch 13: NDCG 0.0668, training loss 5.49.

That pattern is consistent with overfitting. However:
1. **No training-set ranking metric is logged.** The training loss includes dropout, so
   the train/validation gap is not measured directly.
2. **The same pattern appears for the Ordinary Student** at lr 1e-3, dropout 0.2:
   - epoch 6: NDCG 0.1327;
   - epoch 16: NDCG 0.0975, while the loss falls from 6.94 to 6.52.

   So it is not specific to the teacher.
3. **Early stopping already uses the peak epoch.** Overfitting after that epoch does not
   explain the teacher's final quality.

The supported statement is: *"Validation NDCG@10 drops after a few epochs for every model,
and fastest for the larger teachers. Early stopping keeps the peak checkpoint."* Any claim
that **teacher overfitting explains weak distillation** is not supported yet.

### Recorded validation results

From the notebook's saved outputs (cell 14). These are validation numbers, used for
selection; they are not test numbers.

| Model | NDCG@10 per seed (0 / 1 / 2) | Mean ± SD | Recall@10 mean |
|---|---|---|---|
| Popularity | 0.0791 | — | — |
| Teacher (`teacher_large`) | 0.1336 / 0.1247 / 0.1391 | 0.1325 ± 0.0073 | 0.1337 |
| Ordinary Student | 0.1368 / 0.1331 / 0.1357 | 0.1352 ± 0.0019 | 0.1368 |
| Distilled Student (α 0.7, T 2) | 0.1380 / 0.1344 / 0.1355 | 0.1360 ± 0.0018 | 0.1409 |

- **Distilled minus Ordinary Student (paired by seed):** +0.0012 / +0.0013 / −0.0002.
- **Teacher minus Ordinary Student:** −0.0032 / −0.0084 / +0.0034.
- **Less-popular items.** The Ordinary Student's NDCG@10 on less-popular targets is
  0.0000 / 0.0013 / 0.0000. It almost never retrieves less-popular targets; this matters
  for the popularity objective.

## 9. Recommended fixes, by impact

1. **(H-1) Make all seeds independent replicates.**
   - Retrain the Ordinary Student, the Distilled Student and the teacher for seed 0 with
     the **locked** settings, in a fresh folder.
   - Alternatively, report seeds 1, 2 and 3 and keep seed 0 as the tuning seed.
   - Do this before running the test set.
2. **(H-2) Equalise tuning budgets.**
   - Give the Ordinary Student as many trials as the Distilled Student. For example, add
     weight decay {0, 1e-4} or a third lr/dropout value, for 6 or more settings.
   - Or tune lr and dropout jointly for the Distilled Student as well.
   - Report the number of settings tried for each model.
3. **(M-4) Save per-query metrics** in `run_eval` output and report paired bootstrap CIs
   for the differences between models (KD − Ordinary, Ordinary − Teacher).
4. **(M-2) Save the full run settings** in the `.pt` and `.json` files: the argparse
   namespace, git SHA and `manifest.json` hash. Then remove the `xfail` marker on
   `test_checkpoint_records_optimizer_settings`.
5. **(M-1) Protect checkpoints from silent overwrites.** Encode the hyperparameters in
   `name`, or refuse to overwrite an existing `{name}.pt` without a `--force` flag.
6. **(M-3) GPU determinism.** Add an optional `--deterministic` flag that calls
   `torch.use_deterministic_algorithms(True)` and sets `CUBLAS_WORKSPACE_CONFIG`. Record
   whether it was on.
7. **(L-2) Add a cheap assertion in `bundle_loss`** that every example has at least one
   target and that no target is excluded.

Items 4–7 change production code and need team approval. None of them changes what is
computed for the reported metrics.

## 10. Hyperparameters that need experimental validation

The Ordinary Student was tuned only over lr ∈ {1e-3, 3e-4} and dropout ∈ {0.2, 0.4}, on
seed 0. Untested so far:
- **Weight decay:** always 0.
- **Batch size:** 128.
- **Patience:** 10. Runs at lr 3e-4 were still improving slowly near their stopping
  point. In the lr 3e-4, dropout 0.4 run, NDCG improved at epochs 17–22 after a 4-epoch
  plateau.
- **LR warm-up or schedule:** none used.
- **History length:** L = 100. The ablation is prepared but disabled (`RUN_L100 = False`).
- **Width:** 64 features for the student (the proposal's optional second compression
  level).

The four tuned settings fall within 0.0041 NDCG@10 of each other on one seed. This audit
cannot tell whether that spread reflects the settings or noise.

## 11. Next steps for performance and reliability

1. Apply fixes 1–3 above **before** running the test set; otherwise the student-vs-KD
   comparison cannot be interpreted.
2. Run a matched, small grid (same size for both students) over weight decay {0, 1e-4}
   and patience {10, 20} at the selected lr and dropout.
3. **Use every history position for training (SASRec-style).** Each example currently
   trains only the last position, which gives 10,532 supervised positions per epoch. The
   original SASRec trains on all positions. This would change the training definition, so
   it must be applied to **all three** models and agreed by the team.
4. Investigate the 0.000 less-popular NDCG. Log-Q correction already exists
   (`logit_adjust_tau`) but is off. Any use must be a separate, clearly labelled experiment
   for all models.
5. Log a training-subset ranking metric each epoch, so overfitting can be measured rather
   than inferred.

## 12. What could and could not be verified

| Category | Items |
|---|---|
| Verified by test on production code | architecture and parameter count; forward shape; padding; causal mask; padding never recommended; hand-checked CE; hourly groups; teacher independence; KD α=1 equivalence; gradients; evaluation exclusions; hand-checked Recall/NDCG in both metric implementations; best-epoch checkpoint selection; CPU seed reproducibility |
| Verified on real protocol data (no training) | 119,168 parameters; no history leakage; no target inside an exclusion mask; training and validation exclusion rules agree; popularity self-check passes; initial loss ≈ log N |
| Verified from committed notebook outputs | per-trial best epochs and NDCG; selected settings; three-seed validation table; training log agrees with `run_eval` |
| Not verifiable without Drive checkpoints or logs | that the Drive checkpoints are the ones described in the notebook; GPU run-to-run determinism; per-query metric distributions and CIs; test-set results (none exist) |
| Unverified claims | "the teacher overfits" as the reason distillation helps little (see Section 8) |
