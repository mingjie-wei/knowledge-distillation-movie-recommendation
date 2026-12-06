# Per-user analysis: paired confidence intervals and case studies

**Status: preliminary, validation split only.** These results come from the checkpoints selected
in `run_colab.ipynb` (see Section 2). They inherit the selection issues documented in
`reports/ordinary_student_validation.md` (H-1, H-2). No model was trained or retrained, and the
test split was not touched.

## 1. Summary

1. **No reliable difference between the three neural models.**
   - Pooled over seeds, every paired difference in NDCG@10 and Recall@10 has a 95% CI that
     includes 0 (Section 5.2).
   - Distilled − Ordinary Student is +0.0008 NDCG@10 [−0.0031, +0.0047].
   - With a CI half-width of about 0.004, a true mean gain larger than about +0.005 NDCG@10 is
     unlikely, given these checkpoints.
2. **All three neural models clearly beat the popularity baseline.** The gain is +0.053 to +0.057
   NDCG@10, and every CI excludes 0.
3. **Per-user "wins" for distillation are mostly retraining noise.**
   - A user's Distilled − Ordinary difference barely correlates between seeds (mean r = 0.03).
   - Only 33 of the 214 users with any difference keep the same sign in all three seeds.
   - So "users helped by distillation" are not a stable group in these models (Section 5.3).
4. **Distillation changes the lists measurably, but not their quality.**
   - Distilled Student lists overlap more with the popularity list: +0.034 [0.028, 0.040],
     about one extra popularity-list movie every 3 users.
   - They overlap slightly more with the Teacher: +0.013 [0.007, 0.018].
   - Both students recommend popular (top-20%) movies 99.7–99.9% of the time.
5. **Half of the users get nothing useful from either student.**
   - 249 of 481 users (52%) get no hit from either student in any seed; the Teacher also scores 0
     for 215 of them.
   - These users have smaller target groups (median 2 vs 8) and more less-popular targets
     (44% vs 21%).
   - All 73 users whose targets are *all* less popular are in this group.
   - The typical (median) validation user gets no hit from any model.
6. **Less-popular targets are essentially never retrieved:** 0.02–0.25% hit rate for the neural
   models versus 9.4–10.0% for popular targets (Section 5.6).
7. **One exploratory cohort signal: short histories.** For users with ≤ 20 earlier positives
   (n = 35), both students beat the Teacher (Ordinary − Teacher +0.044 NDCG@10
   [0.019, 0.071]). This is 4 of 72 cohort intervals, close to the 3.6 expected by chance, so it
   is a hypothesis to test, not a finding.

## 2. Inputs and verification

| Item | Value |
|---|---|
| Code | branch `feature/ordinary-student-validation`, based on `main` d536d27 |
| Split | validation: 481 users, 5,295 target occurrences, catalog 3,469 movies |
| Models | `teacher_large` (3 blocks, 256 features, 2 heads), `student` (1 block, 32), `distilled_student_*_a0.7_T2` (1 block, 32) |
| Seeds | 0, 1, 2 (seed 0 = best of the tuning trials; see audit H-1) |
| Checkpoints | read-only copies of the team Drive files, identified by SHA-256 in `per_user_analysis/tables/extraction.json` |
| Processed data | regenerated with `scripts/prepare_data.py`; checksums match `outputs/processed/manifest.json` |
| Reproduction check | for all 12 (seed, model) pairs, the mean of the per-user rows equals `compute_ranking_metrics` (|Δ| ≤ 1e-9), matches the team's `eval_val_L50_seed{0,1,2}.json` (|Δ| ≤ 1e-6), and head / less-popular hit counts match exactly |

## 3. What was reused and what is new

**Reused unchanged:**
- **Dense query adapter:** `evaluation.metrics.load_queries`.
- **Official NDCG pieces:** `_dcg_at_k` and `_idcg_at_k`.
- **Head / less-popular split:** `load_catalog_cohorts` (top 20% of the training catalog).
- **Checkpoint names:** `reports.selected_checkpoints`.
- **Model loading:** `train.load_model`.
- **Popularity scorer:** `validation_metric.popularity_score_fn`.
- **Masking:** the same `masked_fill(-inf)` rule as `get_topk_predictions`. A test checks the
  top-10 lists are identical; another checks the popularity path matches `run_eval`.

**New modules (no production file changed):**

| File | Purpose |
|---|---|
| `evaluation/per_user_analysis.py` | per-user extraction, matching checks, aggregate verification, CLI |
| `evaluation/statistical_analysis.py` | paired / clustered / two-stage bootstrap, win–loss–tie, cohorts, seed consistency, secondary comparisons |
| `evaluation/case_studies.py` | pre-declared selection rules, evidence tables, case write-ups |
| `evaluation/per_user_figures.py` | 8 figures, PNG (300 dpi) + PDF |
| `evaluation/run_per_user_analysis.py` | one command for all four steps |
| `notebooks/per_user_analysis.ipynb` | Colab workflow (configurable paths, seeds, output folder) |
| `tests/test_per_user_analysis.py` | 22 tests |

## 4. Method and statistical assumptions

- **Unit of analysis.** The unit is the validation user: one query per user, one target hour.
  Every comparison is **paired**: the same user's metric under model A minus under model B.
- **Metrics** are exactly the existing ones:
  - full-catalog ranking with every previously rated movie excluded;
  - Recall@10 = hits / |T|;
  - NDCG@10 with IDCG over min(10, |T|) slots;
  - users weighted equally.
- **Bootstrap.** Percentile bootstrap with 10,000 resamples and RNG seed 661 (fixed, so results
  are reproducible to the last digit). Matched users are resampled together; the two models are
  never resampled independently.
- **Three kinds of interval:**
  - **Per seed:** resample users; the three checkpoints of that seed are fixed.
  - **Pooled, user-clustered (headline):** average each user's difference over the three seeds,
    then resample users. A user seen under three seeds counts as **one** independent unit, not
    three. On these data the naive "3 × 481 independent rows" interval would be too narrow
    whenever user effects persist across seeds; a test checks this.
  - **Two-stage (users + seeds):** also resample the three seeds. This adds training randomness,
    but three seeds give a very rough estimate of it, so treat it as a sensitivity check.
- **What the CIs capture.** Uncertainty about the mean difference over users drawn like these
  481, for these trained checkpoints (per seed and pooled) or for this training recipe
  (two-stage).
- **What the CIs do not capture:**
  - the optimistic selection of seed-0 checkpoints and unequal tuning budgets (audit H-1/H-2);
  - variation from other hyperparameters;
  - the shift from validation to test.
- **Win / loss / tie.**
  - Computed on each user's seed-averaged difference. A tie means an exactly equal value
    (tolerance 1e-12).
  - Most ties are users for whom both models score 0.
  - "Better in all seeds" is reported separately.
- **Multiple comparisons.** The headline analysis is 3 comparisons × 2 metrics, uncorrected. The
  72 cohort intervals are exploratory; about 5% of them are expected to exclude 0 by chance.
- **Cohort rules** were fixed in code before looking at outcomes:
  - **History:** ≤ 20 / 21–100 / > 100 earlier positives.
  - **Truncation:** more than L = 50 earlier positives.
  - **Target size:** 1–3 / 4–10 / > 10 movies.
  - **Target popularity:** any target outside the head (top 20% of the training catalog by
    positive ratings, as in the proposal).
  - **Genre diversity:** normalised genre entropy of the input history, split at its median.
    This uses inputs only, never outcomes.

  Cohorts with fewer than 30 users are flagged; none were this small.

## 5. Results

### 5.1 Model means (seed-averaged per user, 95% user-bootstrap CI)

| Model | NDCG@10 | Recall@10 | Per-seed NDCG@10 |
|---|---|---|---|
| Teacher | 0.1325 [0.1149, 0.1508] | 0.1337 [0.1124, 0.1561] | 0.1336 / 0.1247 / 0.1391 |
| Ordinary Student | 0.1352 [0.1167, 0.1540] | 0.1368 [0.1142, 0.1604] | 0.1368 / 0.1331 / 0.1357 |
| Distilled Student | 0.1360 [0.1170, 0.1552] | 0.1409 [0.1171, 0.1656] | 0.1380 / 0.1344 / 0.1355 |
| Popularity | 0.0791 [0.0656, 0.0937] | 0.0564 [0.0433, 0.0708] | deterministic |

![Model means](per_user_analysis/figures/fig1_model_means_ci.png)

### 5.2 Paired differences (headline)

Pooled = seed-averaged per user, user-clustered CI. Two-stage = users + seeds.

| Comparison | Metric | Mean | Median | SD | 95% CI (pooled) | 95% CI (two-stage) | Better / tie / worse |
|---|---|---|---|---|---|---|---|
| Distilled − Ordinary | NDCG@10 | +0.0008 | 0 | 0.045 | [−0.0031, +0.0047] | [−0.0043, +0.0061] | 20% / 56% / 24% |
| Distilled − Ordinary | Recall@10 | +0.0040 | 0 | 0.070 | [−0.0020, +0.0104] | [−0.0050, +0.0140] | 12% / 77% / 11% |
| Ordinary − Teacher | NDCG@10 | +0.0027 | 0 | 0.106 | [−0.0069, +0.0120] | [−0.0095, +0.0151] | 28% / 47% / 25% |
| Ordinary − Teacher | Recall@10 | +0.0031 | 0 | 0.162 | [−0.0113, +0.0178] | [−0.0138, +0.0204] | 22% / 59% / 19% |
| Distilled − Teacher | NDCG@10 | +0.0035 | 0 | 0.111 | [−0.0065, +0.0134] | [−0.0085, +0.0164] | 27% / 47% / 25% |
| Distilled − Teacher | Recall@10 | +0.0072 | 0 | 0.173 | [−0.0083, +0.0230] | [−0.0099, +0.0265] | 20% / 59% / 21% |

**Per-seed Distilled − Ordinary NDCG@10:**

| Seed | Mean | 95% CI |
|---|---|---|
| 0 | +0.0012 | [−0.0038, +0.0062] |
| 1 | +0.0013 | [−0.0081, +0.0110] |
| 2 | −0.0002 | [−0.0049, +0.0047] |

No per-seed interval in any comparison excludes 0 (`tables/stats_comparisons.csv`).

**Conclusion:** the data do not support a claim that distillation improves the student, or that
either student differs from the Teacher. A true mean Distilled − Ordinary gain above about +0.005
NDCG@10 is unlikely for these checkpoints. Smaller effects cannot be excluded.

![Paired differences](per_user_analysis/figures/fig2_paired_differences_ci.png)
![Distributions](per_user_analysis/figures/fig3_difference_distributions.png)
![Wins, ties, losses](per_user_analysis/figures/fig4_wins_losses_ties.png)

### 5.3 Are per-user differences stable across seeds?

`tables/stats_seed_consistency.csv`:

| Comparison (NDCG@10) | Between-seed correlation of per-user differences | Users with any difference | Same sign in all 3 seeds |
|---|---|---|---|
| Distilled − Ordinary | 0.07, 0.19, −0.19 (mean 0.03) | 214 | 33 |
| Ordinary − Teacher | 0.21, 0.44, 0.25 (mean 0.30) | 257 | 60 |
| Distilled − Teacher | 0.42, 0.44, 0.36 (mean 0.41) | 254 | 74 |

- **Student vs student.** Which users "benefit from distillation" changes almost completely when
  the models are retrained. Individual case studies of distillation success or failure therefore
  mostly illustrate training variance, not a property of the user.
- **Student vs teacher.** The two architectures differ consistently for some users
  (r ≈ 0.3–0.4), so those comparisons carry more user-specific signal.

![Scatter](per_user_analysis/figures/fig7_ordinary_vs_distilled_scatter.png)

### 5.4 Secondary comparisons (`tables/stats_secondary.csv`)

| Quantity | A − B | Mean diff | 95% CI |
|---|---|---|---|
| NDCG@10 | Teacher − Popularity | +0.053 | [0.037, 0.071] |
| NDCG@10 | Ordinary − Popularity | +0.056 | [0.041, 0.072] |
| NDCG@10 | Distilled − Popularity | +0.057 | [0.041, 0.074] |
| Top-10 overlap with the popularity list | Distilled − Ordinary | +0.034 (0.524 vs 0.490) | [0.028, 0.040] |
| Top-10 overlap with the Teacher | Distilled − Ordinary | +0.013 (0.550 vs 0.537) | [0.007, 0.018] |
| Share of popular (head) movies recommended | Distilled − Ordinary | +0.002 (0.999 vs 0.997) | [0.001, 0.003] |

The Teacher itself recommends head movies 97.5% of the time. So the Distilled Student moves closer
to the Teacher's lists but is *more* popularity-heavy than the Teacher, not less. One explanation
consistent with this (not tested here): at T = 2 the soft targets mainly pass on the Teacher's
probability mass over popular movies. Whatever the cause, the shift does not change NDCG@10 or
Recall@10 measurably (Section 5.2).

### 5.5 Cohorts (`tables/stats_cohorts.csv`, seed-averaged NDCG@10)

| Cohort | n | Teacher | Ordinary | Distilled | Popularity | Distilled − Ordinary [95% CI] |
|---|---|---|---|---|---|---|
| History ≤ 20 | 35 | 0.135 | 0.179 | 0.175 | 0.154 | −0.004 [−0.013, +0.004] |
| History 21–100 | 195 | 0.139 | 0.127 | 0.129 | 0.072 | +0.002 [−0.003, +0.008] |
| History > 100 | 251 | 0.127 | 0.135 | 0.136 | 0.074 | +0.000 [−0.006, +0.007] |
| Not truncated (≤ 50) | 106 | 0.137 | 0.140 | 0.138 | 0.104 | −0.001 [−0.008, +0.006] |
| Truncated (> 50) | 375 | 0.131 | 0.134 | 0.135 | 0.072 | +0.001 [−0.003, +0.006] |
| Targets 1–3 | 258 | 0.115 | 0.112 | 0.117 | 0.029 | +0.005 [−0.001, +0.011] |
| Targets 4–10 | 95 | 0.109 | 0.115 | 0.112 | 0.057 | −0.003 [−0.009, +0.003] |
| Targets > 10 | 128 | 0.185 | 0.198 | 0.192 | 0.197 | −0.006 [−0.013, +0.001] |
| Popular targets only | 170 | 0.183 | 0.181 | 0.184 | 0.060 | +0.003 [−0.006, +0.011] |
| Has a less-popular target | 311 | 0.105 | 0.110 | 0.110 | 0.090 | −0.000 [−0.004, +0.004] |
| Concentrated genres | 241 | 0.141 | 0.144 | 0.143 | 0.089 | −0.001 [−0.007, +0.005] |
| Diverse genres | 240 | 0.124 | 0.126 | 0.129 | 0.070 | +0.003 [−0.003, +0.008] |

- **Distillation and cohorts.** No cohort shows a reliable Distilled − Ordinary difference. There
  is no evidence that distillation helps one kind of user and harms another.
- **Large target groups.** For groups of more than 10 movies, popularity scores as well as every
  neural model (0.197). For 1–3 targets it is far behind (0.029 vs 0.11–0.12). The neural models'
  advantage over popularity comes almost entirely from small and medium target groups.
- **Exploratory signal: short histories.** With ≤ 20 earlier positives (n = 35), both students
  beat the Teacher:
  - Ordinary − Teacher +0.044 [0.019, 0.071];
  - Distilled − Teacher +0.040 [0.017, 0.064].

  These are 4 of the 72 cohort intervals that exclude 0. All four are the same cohort and
  direction, but 3.6 such intervals are expected by chance. The audit already documents that the
  teachers' validation scores peak after only 3–7 epochs. That fact alone does not establish
  overfitting, and this analysis cannot separate overfitting from other causes.

![Cohorts](per_user_analysis/figures/fig5_by_history_and_target_size.png)

### 5.6 Target popularity (share of target movies retrieved in the top 10)

User-clustered 95% CI.

| Model | Popular targets (3,687) | Less-popular targets (1,608) |
|---|---|---|
| Teacher | 9.4% [8.4, 10.6] | 0.25% [0.09, 0.45] |
| Ordinary Student | 10.0% [8.9, 11.2] | 0.04% [0.00, 0.11] |
| Distilled Student | 9.9% [8.8, 11.2] | 0.02% [0.00, 0.07] |
| Popularity | 8.3% [7.3, 9.3] | 0.00% |

30% of target occurrences are less-popular movies, and none of the models recommends them in
practice. The proposal's popularity question therefore cannot be answered by comparing hit rates
on less-popular targets: all are near 0, with too few hits to compare. The list-composition
measures in Section 5.4 are a more informative signal for that question.

![Target popularity](per_user_analysis/figures/fig6_by_target_popularity.png)

## 6. Case studies

**Selection rules** were fixed in `evaluation/case_studies.py::CRITERIA` before selection and are
saved to `case_criteria.json`.
- **Seed averaging.** Scenarios use seed-averaged NDCG@10.
- **Substantial.** "Substantial" means |difference| ≥ 0.10.
- **Consistency.** The direction must hold in a majority of seeds.
- **Which users are shown.** For each scenario, the users at the median position and at the
  extreme of the qualifying set are shown.
- **Display seed.** Lists are shown for the seed whose difference is closest to the user's
  average.

Every qualifying user enters the scenario's evidence table (`tables/case_scenario_evidence.csv`),
not only the ones shown. Full write-ups with histories, targets, the four top-10 lists and target
ranks are in `per_user_analysis/tables/case_studies.md`.

![Case table](per_user_analysis/figures/fig8_case_study_table.png)

| Scenario | Qualifying users | Shown |
|---|---|---|
| A. Distilled ≫ Ordinary | 8 | 3592, 2878 |
| B. Ordinary ≫ Distilled | 5 | 2008, 1584 |
| C. Both students fail | 249 | 2454, 1717 |
| D1. Teacher beats both students | 31 | 2849, 1941 |
| D2. Ordinary beats Teacher | 41 | 1227, 1584 |
| D3. Distilled beats Teacher | 46 | 5172, 2878 |
| E. Typical (median difference) | — | 635, 639 |

**Caveat for A and B (Section 5.3).** Per-user Distilled − Ordinary differences barely repeat
across seeds, so cases A and B should be presented as examples of *variation*, not as users that
distillation reliably helps or harms. Only 13 of 481 users qualify for either.

**A. Distillation helps.**
- *Observed:*
  - **User 2878** (2 targets). In seed 0 the Distilled Student ranks *Being John Malkovich* 1st
    and *The Talented Mr. Ripley* 10th (NDCG 0.79). The Ordinary Student ranks *Being John
    Malkovich* 6th (0.22).
  - **The Teacher does not rank these targets highly:** its best target rank for 2878 is 64, and
    its NDCG is 0 in every seed.
  - **User 3592:** the Distilled Student moves *High Fidelity* from rank 4 to rank 2. The
    Teacher's NDCG is 0.31 / 0 / 0 by seed.
  - **Group level (8 users).** The Teacher's mean NDCG (0.25) is below the Distilled Student's
    (0.40). Best target rank (each user's median over seeds, averaged over the 8 users): Teacher 12.6,
    Ordinary 5.9, Distilled 2.6.
- *Interpretation:* the observed data do **not** show the Teacher ranking these targets well and
  the student copying that. The gains are as consistent with student training variance
  (Section 5.3) as with a teacher effect.

**B. Distillation hurts.**
- *Observed:*
  - **User 2008** has a 53-movie target hour. The Distilled Student replaces older
    titles that were hits for the Ordinary Student (*Rear Window*, *One Flew Over the Cuckoo's Nest*) with blockbusters
    (*Star Wars IV*, *The Sixth Sense*), which overlap more with the popularity list. Its NDCG is
    0.30–0.44 against the Ordinary Student's 0.43–0.57 by seed.
  - **The Teacher does well for 2008** (NDCG 0.52–0.59).
  - **User 1584 qualifies mainly through one seed:** the Ordinary Student scores 1.0 in seed 1.
    The gap in seed 0 is only 0.018, and the seeds tie in seed 2. This is a limitation of the
    majority rule.
  - **Group level (5 users).** Popularity-list overlap: Distilled 0.43 vs Ordinary 0.37. Teacher
    overlap: 0.51 vs 0.49. Teacher NDCG 0.25 vs Ordinary 0.35.
- *Interpretation:* consistent with a **popularity pull**, which matches the population-level
  shift in Section 5.4. **Transfer of incorrect teacher preferences** is not supported for 2008,
  where the Teacher was accurate. Five users are too few to say more.

**C. Both students fail** (249 users; numbers compared with the other 232 users).
- *Observed:*
  - **Smaller target groups:** median 2 vs 8; a single target for 49% vs 17%.
  - **More less-popular targets:** 44% vs 21%. All 73 users whose targets are all less popular
    are here.
  - **Lower history–target genre similarity:** cosine 0.54 vs 0.64.
  - **Not distinguished by history:** similar history length (median 104 vs 108), truncation
    (79% vs 77%) and genre entropy (0.70 vs 0.68).
  - **The Teacher also fails** for 215 of the 249.
  - **Users 2454 and 1717** each have two less-popular targets (*The Karate Kid* I & II;
    *Ghost Dog* and *Requiem for a Dream*). All three models rank them between 127th and 393rd.
- *Interpretation:* failures are explained mostly by targets the models essentially never
  recommend (less-popular items), and by having few targets to hit. They are not explained by
  short or truncated histories.

**D. Teacher vs students.**
- *Observed:*
  - **User 2849 (D1)** has an older-film history (*City Lights*, *The General*, *Trouble in
    Paradise*). The Teacher hits *Casablanca* and *The Graduate*, while both students recommend
    1990s hits (*Fargo*, *Pulp Fiction*).
  - **User 1941 (D1):** the Teacher ranks the single target 1st in two of three seeds; the
    Ordinary Student never reaches the top 10.
  - **User 1227 (D2)** has 8 earlier positives and a 91-movie target hour. The students' popular
    picks hit more often, and popularity itself scores 0.36.
  - **User 5172 (D3)** has 14 earlier positives.
  - Users 2878 and 1584 recur from A and B.
- *Interpretation:* where the Teacher wins, the examples are consistent with it capturing a
  less-mainstream taste that the 32-feature students do not. Where the students win, the users
  often have short histories and/or large target hours that favour popular picks. Neither pattern
  is evidence of teacher overfitting by itself.

**E. Typical users.**
- *Observed:* the median Distilled − Ordinary difference is exactly 0, and so is the median
  student NDCG. Users 635 (27 targets, 11 less popular) and 639 (9 targets, 4 less popular) get
  no hit from any model or seed.
- *Interpretation:* this is the honest typical case. For most validation users, every model
  recommends a similar set of popular titles and misses.

## 7. Conclusions

**Supported by the evidence:**
- All neural models are better than popularity.
- None of the three neural models differs reliably from the others in mean NDCG@10 or Recall@10.
- Distillation shifts the student's lists slightly toward the popularity list and toward the
  Teacher.
- All models almost never retrieve less-popular targets.
- About half of the users get no hit from either student.

**Not supported:**
- that distillation improves the student;
- that it helps or harms an identifiable kind of user;
- that the Teacher is stronger than the students;
- that teacher overfitting explains any of these results.

**Hypotheses worth testing:**
- students outperform the Teacher for short histories;
- distillation at T = 2 mainly transfers popularity mass.

## 8. Limitations

- **Preliminary checkpoints.** Seed-0 checkpoints are best-of-trials and tuning budgets differ
  (audit H-1/H-2). Every validation number here was also used for model selection, so absolute
  levels are optimistic.
- **Few seeds.** Three seeds give a crude estimate of training variance; the two-stage CIs should
  be read with that in mind.
- **One query per user.** Each user contributes one target hour. Results describe returning users
  with at least 5 positive training ratings, as in the proposal.
- **Exploratory cohorts.** The cohort analysis is exploratory and uncorrected for multiple
  comparisons.
- **Genre descriptors** are coarse (18 MovieLens genres).

## 9. How to run

### Google Colab (team checkpoints on Drive)
1. Open `notebooks/per_user_analysis.ipynb` from branch `feature/ordinary-student-validation`
   (badge at the top). Any runtime works; a GPU is not needed.
2. In the settings cell, check:
   - `SHARED_DIR` (default `/content/drive/MyDrive/ECE_661_Project`);
   - `CHECKPOINT_DIR` (default `SHARED_DIR/checkpoints`);
   - `CONFIG_PATH` (`SHARED_DIR/selected_config.json`);
   - `REFERENCE_DIR` (folder with `eval_val_L50_seed*.json`; optional cross-check);
   - `SEEDS`;
   - `EXPERIMENT_NAME`.
3. Run all cells. Results go to `SHARED_DIR/analysis/<EXPERIMENT_NAME>/`. The notebook stops if
   that folder already has results, and never writes to the checkpoint or report folders.

### Command line (any machine with the processed data)
```bash
python -m evaluation.run_per_user_analysis \
    --checkpoint-dir <folder with the .pt files> --config <selected_config.json> \
    --reference-dir <folder with eval_val_L50_seed*.json> --seeds 0 1 2 \
    --output-dir <new experiment folder>
```
About 8 s on a laptop CPU for 3 seeds. The individual steps can also be run separately:
- `python -m evaluation.per_user_analysis`
- `python -m evaluation.statistical_analysis --analysis-dir <dir>`
- `python -m evaluation.case_studies --analysis-dir <dir>`
- `python -m evaluation.per_user_figures --analysis-dir <dir>`

### When the final models are ready
1. Save them with the existing naming rule. Write the new `selected_config.json` and run
   `run_eval` as usual.
2. Rerun the notebook with a new `EXPERIMENT_NAME`. Keep `CRITERIA` and the cohort bins unchanged,
   or change them *before* looking at the new results and record why.
3. Only after all choices are locked, set `SPLIT = "test"` and `ALLOW_TEST = True` **once**.

### Outputs (per experiment folder)
- **Per-user tables:** `per_user_queries.csv`, `per_user_long.csv`, `per_user_wide.csv`.
- **Statistics:** `stats_*.csv` and `stats_settings.json`.
- **Case studies:** `case_*.csv/json/md`.
- **Figures:** `figures/*.png|pdf`.
- **Provenance:** `extraction.json` (checkpoint SHA-256 and aggregate verification).

Per-user CSVs contain MovieLens-derived histories and are **not** committed. This report and
`reports/per_user_analysis/` contain the figures and aggregate tables of the run above.
