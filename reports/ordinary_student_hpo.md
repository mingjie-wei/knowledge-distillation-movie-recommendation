# Ordinary Student hyperparameter optimisation

**Validation split only. No test data was read. The Teacher and Distilled Student were not trained.**

| | |
|---|---|
| Branch | `feature/ordinary-student-validation` |
| Code commit used for every training run | `4b0022da60341d37b2a8ac6892a2e52f60f9c902` (clean working tree) |
| Experiment | `hpo_v1_2026-12-03`, CPU (Apple M4), 51 training runs, 0 failures |
| Locked configuration | **lr 0.0005, dropout 0.2, weight decay 0.001** (`best_config.json`, SHA-256 `94802089…ba711f7`) |
| Tables and figures | `reports/ordinary_student_hpo/tables/`, `reports/ordinary_student_hpo/figures/` |

## 1. Summary

- **The protocol ran exactly as agreed.**
  - Stage 1 evaluated 20 unique configurations on seeds 0 and 4, with the baseline first.
  - Stage 2 re-trained the top 3 plus the baseline on seeds 5 and 6.
  - The winner was then locked before seeds 7, 8 and 9 were trained.
- **The tuned configuration is not meaningfully better than the baseline.**
  - On seeds 5 and 6, which decided the winner, its mean NDCG@10 was 0.13575. The baseline's was 0.13558, a gap of +0.00016.
  - The baseline had the higher Recall@10 (0.1418 vs 0.1407).
  - Across all four seeds both were trained on (0, 4, 5, 6), the per-seed differences were +0.0012, −0.0002, +0.0012 and −0.0009 (mean +0.0003). Each of these is smaller than the 0.0031 seed-to-seed SD of the baseline itself.
- **The Stage 1 leader shows the selection effect.** `lr0.0005_do0.2_wd0` led Stage 1 by +0.0016 over the baseline, then lost to it on both new seeds (−0.0034 and −0.0029). The 2nd-ranked configuration behaved the same way. A 20-configuration search on 2 seeds cannot reliably rank configurations that differ by about 0.002.
- **The final seeds are stable but not better.** The locked configuration scored NDCG@10 0.1353 ± 0.0009 and Recall@10 0.1381 ± 0.0007 (mean ± sample SD, seeds 7–9). The baseline's mean on its four seeds was 0.1355.
- **Only extreme regularisation clearly hurts.** The two worst configurations both combine lr 0.0001 with dropout 0.5 (NDCG@10 0.1240). Apart from those, all 18 configurations fall within 0.0059 of each other.
- **Training overfits after an early peak, and early stopping handles it.**
  - In all 51 runs, training loss kept falling after the best epoch (median −5.4% by the end of the run).
  - Over the same 20 epochs, validation NDCG@10 fell by a median of 0.026.
  - The best epoch arrives earlier at higher learning rates (median 7 at lr 0.001, 50 at lr 0.0001).
  - No run came near the 200-epoch cap (the longest stopped at epoch 99).
- **Less-popular targets are still almost never retrieved.** NDCG@10 on less-popular targets is 0.0002 for the locked configuration, against 0.1735 on popular targets. Tuning these three hyperparameters does not change that.
- **Recommendation:** keep the locked configuration, as the protocol requires. Describe it as equivalent to the baseline, not as an improvement. Its main value is that it was chosen and confirmed on fresh seeds, which removes the seed-selection bias of the previous seed-0 checkpoints (finding H-1).

## 2. Research objective

The aim was to find a strong and stable Ordinary Student training configuration before the Distilled Student inherits it. The Distilled Student then tunes only α and T.

Only learning rate, dropout and weight decay were searched. The architecture, data, loss and evaluation are those of the proposal and stayed unchanged.

## 3. Previous baseline and its limitations

The team's Ordinary Student (lr 0.0003, dropout 0.2, weight decay 0, batch 128) was chosen in `notebooks/run_colab.ipynb`. That notebook tried 4 settings (lr ∈ {0.001, 0.0003} × dropout ∈ {0.2, 0.4}) on seed 0 only. It ran on GPU with early-stopping patience 10.

The audit (`reports/ordinary_student_validation.md`) recorded the problems with this:

- **H-1:** the seed-0 checkpoint is the best of 4 runs on the same validation set.
- **H-2:** the Ordinary Student had a smaller tuning budget than the Distilled Student.
- **M-2:** checkpoints do not record lr, weight decay or batch size.

Those checkpoints scored validation NDCG@10 0.1368, 0.1331 and 0.1357 on seeds 0–2. They are not directly comparable with this experiment, because the device, patience and seeds all differ.

## 4. Methodological justification

- **Course basis.** The project brief places the strategy on Lecture 6 (learning-rate sensitivity, regularisation, dropout, hyperparameter tuning) and Lecture 21 (black-box hyperparameter optimisation, Bayesian optimisation). I did not re-read the slides; the link to them is as stated in the brief.
- **TPE is our implementation choice.** Optuna's Tree-structured Parzen Estimator was chosen as a practical model-based optimiser. It was not taught as a specific algorithm in the course lectures.
  - TPE was introduced by Bergstra, Bardenet, Bengio and Kégl, *Algorithms for Hyper-Parameter Optimization*, NeurIPS 2011 ([proceedings](https://proceedings.nips.cc/paper_files/paper/2011/file/86e8f7ab32cfd12577bc2619bc635690-Paper.pdf)).
  - Optuna is described by Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019 ([arXiv:1907.10902](https://arxiv.org/abs/1907.10902)).
- **SASRec.** Kang and McAuley, *Self-Attentive Sequential Recommendation*, ICDM 2018 ([arXiv:1808.09781](https://arxiv.org/abs/1808.09781)).
  - The paper trains with Adam at learning rate 0.001 and batch size 128, with dropout 0.2 on MovieLens-1M (0.5 on its sparser datasets).
  - Its MovieLens-1M model has 2 blocks and a sequence length of 200. Our student has 1 block of width 32 and length 50, so those settings are a starting point, not a target.
  - The search space contains the paper's learning rate and both of its dropout values.
- **UnKD.** Chen et al., *Unbiased Knowledge Distillation for Recommendation*, WSDM 2023 ([arXiv:2211.14729](https://arxiv.org/abs/2211.14729)), report that distillation can amplify popularity bias. This is why the final seeds report popular and less-popular targets separately.
- **Hyperparameter importance** uses fANOVA (Hutter, Hoos and Leyton-Brown, ICML 2014, [PMLR 32](https://proceedings.mlr.press/v32/hutter14.html)), through Optuna's `FanovaImportanceEvaluator`.

## 5. Search space

All 4 × 5 × 5 = 100 combinations were allowed. Optuna sampled the exact listed values (`CategoricalDistribution`), not a continuous range.

| Hyperparameter | Values | Why |
|---|---|---|
| Learning rate | 0.0001, 0.0003, 0.0005, 0.001 | Brackets the team baseline (0.0003) and the SASRec paper value (0.001). Includes one slower setting to test whether the student was under-trained. |
| Dropout | 0.1 – 0.5 in steps of 0.1 | Covers the SASRec paper's 0.2 (MovieLens-1M) and 0.5 (sparse data). The student is small, so heavy dropout may under-fit. |
| Weight decay | 0, 1e-5, 1e-4, 5e-4, 1e-3 | Adam's built-in L2 term (`torch.optim.Adam(weight_decay=…)`, as in `training/train.py`). 0 is the team default. |

Fixed settings, the same as the protocol and the production code:

- **Model:** 1 block, width 32, 1 head, feed-forward width 32, ReLU, L = 50, 119,168 parameters.
- **Training:** Adam with no scheduler, batch 128, at most 200 epochs, early stopping on validation NDCG@10 with patience 20.
- **Loss and data:** full-catalog bundle cross-entropy, popularity correction off. Hourly targets, exclusion masks and metrics are unchanged.

The workflow checks the architecture before every run (`check_architecture`).

## 6. Experimental protocol and seed allocation

| Stage | Seeds | Rule | Runs |
|---|---|---|---|
| 1. TPE search | 0, 4 | Baseline enqueued as trial 0, then 9 random start-up trials, then TPE. Objective = mean of the two best-epoch validation NDCG@10 values. Stops at 20 unique configurations. | 40 |
| 2. Robustness check | 5, 6 | Top 3 by Stage 1 objective (tie → mean Recall@10), plus the baseline if not already included. Winner = highest mean NDCG@10 on seeds 5–6 (tie → mean Recall@10). Stage 1 scores play no part. | 8 |
| 3. Lock | none | Writes `best_config.json` once, plus its SHA-256. Later stages refuse an edited or different lock. | 0 |
| 4. Final seeds | 7, 8, 9 | The locked configuration, unchanged. | 3 |

The stage seeds do not overlap, and none of them reuses the team's seeds 1 and 2. Seed 0 was also used in the team's earlier tuning.

Implementation details:

- **Reuse of production code.** Every run calls `training.train.train()` unchanged. A test confirms the resulting epoch logs and weights are identical to `python -m training.train` with the same settings.
- **No test data.** The experiment folder receives a copy of only `train_L50.npz`, `validation_queries.npz`, `seen_index.npz`, `catalog.csv` and `manifest.json`, each checked against the manifest's SHA-256. The test file is never copied, so it cannot be read.
- **TPE sampler.** `TPESampler(seed = 661 + trial index, n_startup_trials = 10)`, independent (not multivariate). Trials ran sequentially.
- **Resuming.**
  - The Optuna study is stored in SQLite, and each completed run is cached as `runs/<config>/seed<k>/run_result.json`.
  - A trial that was interrupted is marked failed and its configuration is re-queued.
  - Because the sampler seed is tied to the trial index, a resumed study proposes the same configurations as an uninterrupted one. A test checks this.
- **Duplicate suggestions.** When TPE proposed an already-evaluated configuration, its recorded score was returned without training. The suggestion is logged in `duplicate_suggestions.csv`. The loop continued until 20 unique configurations had been evaluated.

## 7. Results

### 7.1 Stage 1: all 20 configurations (none omitted)

TPE made 45 suggestions: 20 unique and 25 duplicates. There were no failures.

| Rank | Trial | Phase | lr | Dropout | Weight decay | NDCG@10 seed 0 | NDCG@10 seed 4 | **Mean NDCG@10** | Mean Recall@10 | Best epochs (0 / 4) | Re-suggested |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | 39 | tpe | 0.0005 | 0.2 | 0 | 0.1392 | 0.1348 | **0.1370** | 0.1406 | 10 / 13 | 2 |
| 2 | 28 | tpe | 0.0005 | 0.2 | 1e-05 | 0.1380 | 0.1342 | **0.1361** | 0.1395 | 10 / 12 | 5 |
| 3 | 26 | tpe | 0.0005 | 0.2 | 0.001 | 0.1388 | 0.1329 | **0.1358** | 0.1394 | 13 / 16 | 1 |
| 4 | 14 | tpe | 0.0005 | 0.4 | 0.001 | 0.1366 | 0.1351 | **0.1358** | 0.1389 | 17 / 17 | 10 |
| 5 | 5 | random_startup | 0.0003 | 0.1 | 0.0001 | 0.1368 | 0.1344 | **0.1356** | 0.1385 | 13 / 17 | 4 |
| 6 | 0 | enqueued (baseline) | 0.0003 | 0.2 | 0 | 0.1376 | 0.1331 | **0.1353** | 0.1390 | 18 / 18 | 0 |
| 7 | 8 | random_startup | 0.0003 | 0.4 | 1e-05 | 0.1342 | 0.1365 | **0.1353** | 0.1419 | 28 / 31 | 0 |
| 8 | 7 | random_startup | 0.0001 | 0.3 | 0 | 0.1343 | 0.1361 | **0.1352** | 0.1380 | 59 / 79 | 0 |
| 9 | 30 | tpe | 0.0001 | 0.2 | 1e-05 | 0.1376 | 0.1325 | **0.1351** | 0.1376 | 43 / 59 | 1 |
| 10 | 44 | tpe | 0.0001 | 0.2 | 0 | 0.1376 | 0.1315 | **0.1346** | 0.1368 | 43 / 58 | 0 |
| 11 | 20 | tpe | 0.0005 | 0.4 | 1e-05 | 0.1356 | 0.1334 | **0.1345** | 0.1373 | 16 / 17 | 0 |
| 12 | 3 | random_startup | 0.001 | 0.3 | 0.001 | 0.1323 | 0.1363 | **0.1343** | 0.1360 | 7 / 7 | 0 |
| 13 | 9 | random_startup | 0.001 | 0.1 | 0.0001 | 0.1334 | 0.1332 | **0.1333** | 0.1351 | 5 / 7 | 0 |
| 14 | 42 | tpe | 0.0005 | 0.3 | 0 | 0.1321 | 0.1341 | **0.1331** | 0.1354 | 13 / 12 | 0 |
| 15 | 38 | tpe | 0.0005 | 0.5 | 1e-05 | 0.1326 | 0.1335 | **0.1330** | 0.1368 | 18 / 24 | 0 |
| 16 | 6 | random_startup | 0.0005 | 0.1 | 0.0005 | 0.1352 | 0.1305 | **0.1329** | 0.1416 | 10 / 9 | 0 |
| 17 | 33 | tpe | 0.001 | 0.2 | 1e-05 | 0.1324 | 0.1318 | **0.1321** | 0.1332 | 6 / 7 | 1 |
| 18 | 1 | random_startup | 0.001 | 0.2 | 0 | 0.1315 | 0.1307 | **0.1311** | 0.1299 | 6 / 7 | 1 |
| 19 | 2 | random_startup | 0.0001 | 0.5 | 0.0001 | 0.1230 | 0.1250 | **0.1240** | 0.1314 | 33 / 50 | 0 |
| 20 | 4 | random_startup | 0.0001 | 0.5 | 0.0005 | 0.1238 | 0.1242 | **0.1240** | 0.1315 | 32 / 51 | 0 |

How to read this table:

- **Seed noise is as large as the differences between configurations.** Within a configuration, seed 0 and seed 4 differ by a median of 0.0022 (up to 0.0061). That matches the spread of configurations 1–18, which span 0.0059.
- **The 3rd and 4th places are effectively tied.** Their means differ by 0.000002 (0.135811 vs 0.135809), so this gap alone decided which one entered Stage 2.
- **TPE narrowed its search early.** Its later suggestions centred on lr 0.0005 with dropout 0.2 or 0.4, and 25 of its 45 suggestions repeated configurations already evaluated. Each repeat reuses a recorded score that TPE then counts again, which strengthens its focus on that region.
- **Coverage.** The search covered 20 of 100 configurations (Figure 3), so it says nothing reliable about the 80 untried ones.
- **Marginal means (exploratory, unbalanced counts).**
  - **Learning rate:** 0.0001 → 0.1306 (n = 5); 0.0003 → 0.1354 (3); 0.0005 → 0.1348 (8); 0.001 → 0.1327 (4).
  - **Dropout:** 0.5 is lowest at 0.1270 (n = 3); 0.1 to 0.4 range from 0.1339 to 0.1352.
  - **Weight decay:** no consistent trend.
- **fANOVA importance** (Figure 2) is dropout 0.53, weight decay 0.24, learning rate 0.23. The two dropout-0.5 / lr-0.0001 configurations are probably driving it, since they are the only large outliers. It comes from 20 points on one validation set, so treat it as exploratory, not as a ranking.

### 7.2 Stage 2: robustness check on seeds 5 and 6

| Configuration | Reason | Stage 1 rank (mean) | NDCG@10 seed 5 | NDCG@10 seed 6 | **Mean NDCG@10** | Mean Recall@10 | Selected |
|---|---|---|---:|---:|---:|---:|---|
| lr 0.0005, do 0.2, wd 0 | top 3 | 1 (0.1370) | 0.1292 | 0.1357 | 0.13240 | 0.1392 | |
| lr 0.0005, do 0.2, wd 1e-5 | top 3 | 2 (0.1361) | 0.1293 | 0.1358 | 0.13256 | 0.1383 | |
| **lr 0.0005, do 0.2, wd 0.001** | top 3 | 3 (0.1358) | 0.1338 | 0.1377 | **0.13575** | 0.1407 | **yes** |
| lr 0.0003, do 0.2, wd 0 (baseline) | baseline added | 6 (0.1353) | 0.1326 | 0.1386 | 0.13558 | 0.1418 | |

The rule picked the highest mean NDCG@10, `lr0.0005_do0.2_wd0.001`. Its lead over the baseline is +0.00016, the Recall@10 tie-break was not reached, and the baseline is ahead on Recall@10.

### 7.3 Baseline comparison on matched seeds

On a given seed, every configuration starts from the same initial weights and sees the same batch order. That makes these differences paired comparisons (Figure 8).

| Configuration | Δ seed 0 | Δ seed 4 | Δ seed 5 | Δ seed 6 | Stage 1 mean Δ | Stage 2 mean Δ | Seeds better |
|---|---:|---:|---:|---:|---:|---:|---:|
| lr 0.0005, do 0.2, wd 0 | +0.0016 | +0.0017 | −0.0034 | −0.0029 | +0.0016 | −0.0032 | 2 / 4 |
| lr 0.0005, do 0.2, wd 1e-5 | +0.0004 | +0.0012 | −0.0032 | −0.0028 | +0.0008 | −0.0030 | 2 / 4 |
| **lr 0.0005, do 0.2, wd 0.001 (locked)** | +0.0012 | −0.0002 | +0.0012 | −0.0009 | +0.0005 | +0.0002 | 2 / 4 |

Δ is the configuration's NDCG@10 minus the baseline's on the same seed.

- **No consistent improvement.** No configuration beats the baseline on all four seeds.
- **The Stage 1 leaders do not hold up.** The two best Stage 1 configurations reverse sign on the new seeds.
- **The locked configuration roughly ties the baseline.** Its mean Δ is +0.0003 with SD 0.0010 over 4 seeds. Seeds 5 and 6 also chose it, so even that small advantage is optimistic.
- **No significance test.** With 4 seeds, one would have almost no power, so none is reported.

### 7.4 Locked configuration

`best_config.json` records:

- the hyperparameters and the fixed architecture and training settings;
- the selection rule with the Stage 1 and Stage 2 evidence for every shortlisted configuration;
- the seeds;
- the data checksums: per-file SHA-256 values, identical to the committed `outputs/processed/manifest.json`, and the SHA-256 of that manifest's `outputs` block (`c8a3d665…`, also identical). The manifest *file* hash (`735e699b…`) differs from the committed copy only in its timestamp and source path;
- the code commit, plus a ready-made `python -m training.train` command:

```
python -m training.train --model student --L 50 --lr 0.0005 --dropout 0.2 --weight-decay 0.001 \
    --batch-size 128 --epochs 200 --patience 20 --seed <seed>
```

**For the Distilled Student:** reuse lr, dropout, weight decay, batch size, max epochs and **patience 20** unchanged. Tune only `--kd-alpha` and `--kd-temperature`. `training/train.py` defaults to patience 10, so `--patience 20` must be passed explicitly.

### 7.5 Final independent training seeds (7, 8, 9)

| Seed | NDCG@10 | Recall@10 | Best epoch | Epochs run | Training time (s) | NDCG@10 popular targets | NDCG@10 less-popular targets | Recall@10 less-popular |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 0.1353 | 0.1374 | 12 | 32 | 39.4 | 0.1734 | 0.0003 | 0.0005 |
| 8 | 0.1344 | 0.1385 | 13 | 33 | 39.9 | 0.1727 | 0.0003 | 0.0005 |
| 9 | 0.1361 | 0.1385 | 13 | 33 | 40.1 | 0.1743 | 0.0000 | 0.0000 |
| **Mean ± SD** | **0.1353 ± 0.0009** | **0.1381 ± 0.0007** | 12.7 | 32.7 | 39.8 | 0.1735 ± 0.0008 | 0.0002 ± 0.0002 | 0.0003 ± 0.0003 |

SD is the sample SD with ddof = 1.

- **Parameters:** 119,168.
- **Popular / less-popular split:** 408 validation users have at least one popular target (3,687 targets in total). 311 users have at least one less-popular target (1,608 targets). The figures come from the team's `evaluation/metrics.py`, and its overall NDCG@10 matches the training log to within 1e-6 for each seed.
- **What these seeds measure.** They are independent *training* replicates on the *same* 481 validation users. They show how stable the locked configuration is across retraining. They are not an independent evaluation on new data.
- **They cannot confirm an improvement.** The baseline was not trained on seeds 7–9, so it has no matched scores there. Across all seeds trained so far, the locked configuration averages 0.1356 (7 seeds, SD 0.0021) and the baseline 0.1355 (4 seeds, SD 0.0031).

## 8. Training and computational cost

| Stage | Runs | Epochs | Training minutes | Median per run (s) |
|---|---:|---:|---:|---:|
| 1 | 40 | 1,711 | 31.4 | 40.4 |
| 2 | 8 | 275 | 5.8 | 42.2 |
| 4 | 3 | 98 | 2.0 | 39.9 |
| **Total** | **51** | **2,084** | **39.2** | |

- **Hardware and software.** All runs used the CPU of an Apple M4 (10 cores) with Python 3.12.11, torch 2.13.0 and Optuna 4.8.0. The full environment is in `reproducibility.json`.
- **Speed.** An epoch takes about 1.1 s, and validation adds about 0.01 s. Runs at lr 0.0001 take about twice as long (median 75 s), because their best epoch comes later.
- **Why CPU.** CPU training here is deterministic: a repeated smoke experiment reproduced every metric and loss bit for bit. GPU runs are not bit-for-bit reproducible (audit finding M-3).
- **The device is part of the experiment's fingerprint.** A CPU experiment cannot be resumed on GPU, or the other way round.

## 9. Convergence and regularisation

**Evidence** (Figure 7 and `epoch_logs.csv`):

- **Training loss decreases** in every run: strictly every epoch in 42 of 51 runs, and the other 9 have small upticks.
- **Validation NDCG@10 rises fast, peaks, then declines.**
  - It first reaches 0.12 at a median epoch of 2.5 (lr 0.001), 4 (lr 0.0005), 7 (lr 0.0003) and 20 (lr 0.0001).
  - Best epochs range from 5–7 at lr 0.001, 9–24 at 0.0005, 13–31 at 0.0003 and 32–79 at 0.0001.
  - After the peak, validation NDCG@10 falls while training loss keeps decreasing. Training loss at the last epoch is below its value at the best epoch in all 51 runs.
- **The decline is larger at higher learning rates.** Median drop by the end of the run: 0.0033 at lr 0.0001, 0.021 at 0.0003, 0.031 at 0.0005, 0.050 at 0.001.
- **Early stopping keeps the peak checkpoint.** The decline therefore does not affect the reported numbers. It does make the best epoch, and so the result, sensitive to the seed.
- **Weight decay 0.001 did not prevent the decline.** The locked configuration still dropped 0.025–0.037 after its peak.
- **Dropout 0.5 with lr 0.0001 gives the lowest scores** (0.1240). Dropout 0.5 at lr 0.0005 is mid-table (0.1330).

**Interpretation, as hypotheses only:**

- The divergence between falling training loss and falling validation NDCG is consistent with overfitting to the training targets.
- Validation also covers a later period than training. Temporal drift could produce the same pattern, and these runs cannot separate the two explanations.
- The poor dropout-0.5 / lr-0.0001 result is consistent with under-fitting from too much regularisation combined with slow learning. That was not tested directly.
- Nothing here shows that tuning "removed" overfitting. Every configuration overfits after its peak, and early stopping is what protects the reported results.

## 10. Limitations

- **Reusing the validation set introduces selection bias.** The same 481 validation users scored all 51 runs and chose both the shortlist and the winner, so the selected configuration's validation score is optimistic.
- **New seeds reduce seed-selection bias, not validation-set bias.** Stage 2 and the final seeds use new training seeds but the same validation users.
- **Twenty configurations do not guarantee a global optimum.** 80 of the 100 configurations were never trained. TPE concentrated near one region, and the importance and interaction plots (Figures 2–6) are exploratory.
- **Duplicates may have narrowed the search.** Reused scores count as observations in TPE's model, which may have pulled the search further toward the lr 0.0005 / dropout 0.2 region. This is standard Optuna practice, but it narrows exploration.
- **TPE treats the values as unordered categories.** It cannot use the fact that 0.0003 lies between 0.0001 and 0.0005. This is the price of sampling the exact listed values.
- **The robustness check is small.** It has 2 seeds per configuration, and the decisive margin (+0.00016) is about a twentieth of the baseline's seed-to-seed SD.
- **The final test evaluation must wait** until all three models and the evaluation rules are finalised. Nothing here touched the test split.
- **The Distilled Student will inherit this configuration** and separately tune α and T. That measures the effect of *adding distillation to this Ordinary Student configuration*. It does not guarantee the best possible Distilled Student, because its own optimal lr, dropout or weight decay may differ.
- **Tuning budgets must be discussed with the team.**
  - The Ordinary Student has now had 20 configurations × 2 seeds plus a robustness check (48 selection runs).
  - The team's earlier Distilled Student search had 6 (α, T) runs on one seed.
  - For "comparable tuning opportunities" (proposal; audit H-2), the Distilled Student's α × T search should get a similar run budget and the same staged, multi-seed selection. The Teacher should be documented the same way.
- **Results are CPU-specific.** CPU and GPU runs of the same configuration do not give identical numbers. The team's existing GPU checkpoints (patience 10) are not directly comparable with these.
- **Existing Distilled Student checkpoints are out of date.** They were trained with the old baseline settings and patience 10. They must be retrained with the locked configuration before any comparison with the new Ordinary Student.

## 11. Recommendations

1. **Keep the lock.** Report the locked configuration as statistically indistinguishable from the baseline. Switching back to the baseline now would itself be a post-hoc choice made after seeing the results.
2. **Share `best_config.json` with the Distilled Student owner.** Use the same seeds 7, 8 and 9 for the final Ordinary and Distilled runs, so the comparison is paired by seed.
3. **Apply the same staged protocol to α × T**, with a comparable budget, and document the Teacher's selection the same way.
4. **Once final Teacher and Distilled checkpoints exist,** put them in one folder with these Ordinary Student checkpoints (`runs/lr0.0005_do0.2_wd0.001/seed{7,8,9}/student_L50_seed{7,8,9}.pt`). Then rerun `evaluation/run_per_user_analysis.py` with `--seeds 7 8 9`. A test confirms these checkpoints load through the per-user pipeline's loader with its seed, L and catalog checks.
5. **Optional, not part of this protocol:** train the baseline on seeds 7–9 as well. That would give a clean matched comparison on seeds that played no part in selection, for 3 more runs (about 2 minutes on CPU).

## 12. Files, tests and how to rerun

**Added files:**

- `experiments/ordinary_student_hpo.py`: the workflow and CLI.
- `experiments/ordinary_student_hpo_config.json`: the protocol.
- `experiments/ordinary_student_hpo_figures.py`: the figures.
- `experiments/__init__.py`.
- `notebooks/ordinary_student_hpo.ipynb`: the Colab notebook.
- `tests/test_ordinary_student_hpo.py`: 24 tests.
- `reports/ordinary_student_hpo.md`, `reports/ordinary_student_hpo/tables/` and `reports/ordinary_student_hpo/figures/` (9 figures, PNG and PDF).

**No production file was modified.**

The repo has the summary tables, the Optuna SQLite study and the per-epoch logs (`epoch_logs.csv`, no user data). The checkpoints, the per-run folders and the copied data stay in the experiment folder, `~/ece661-kd-recsys/experiments/ordinary_student_hpo/hpo_v1_2026-12-03/`.

**Tests**

- The full suite gives 92 passed and 1 expected failure: the 68 existing tests, the 24 new ones, and the audit's known M-2 gap, which stays open because the `.pt` files themselves still don't record optimiser settings. Each HPO run records them in `run_result.json` instead.
- Mutation check: 7 deliberately injected bugs, each caught by the new tests. They were single-seed objective, no de-duplication, selection by Stage 1, baseline not added, test file copied, non-deterministic resume, and cache ignored.

**Smoke tests (excluded from results)**

- `--smoke` experiments ran on the real data in `~/ece661-kd-recsys/experiments/ordinary_student_hpo_smoke/`: 3 epochs per run, 17 runs. A repeat run was bit-for-bit identical.
- The notebook ran end to end on a copy of the finished experiment (9 code cells, 0 errors). Every stage reused cached runs without retraining. The Colab-only cell (Drive mount and clone) cannot run locally, so it is untested.

**Rerun locally (CPU):**

```
python -m experiments.ordinary_student_hpo all \
    --experiment-dir <new folder>/hpo_v2 --data-dir outputs/processed --device cpu \
    --protect <team checkpoint folder>
```

- Each stage can also be run on its own: `stage1`, `stage2`, `lock`, `stage4`, `report --figures`.
- Rerunning a command resumes and reuses completed runs.
- Changing the protocol, data or device requires a new `--experiment-dir`.

**Run on Colab:**

1. Open `notebooks/ordinary_student_hpo.ipynb` from this branch.
2. Set `SHARED_DIR`, `TEAM_CHECKPOINT_DIR` and `EXPERIMENT_ID`.
3. Run all cells. GPU is selected automatically when available.
