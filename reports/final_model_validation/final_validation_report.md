# Final model validation

**Branch:** `feature/final-model-validation`, created from `main` at `e9c791e`.
**Scope:** an independent audit of the refactored pipeline and the locked final models, a reproduction of the reported test metrics, paired test statistics, per-user and popularity analyses, and a review of the v1 report.

**Constraints followed:**
- No training, tuning, configuration change or model selection.
- The team had already evaluated the test split once. It is used here only to characterise that evaluation.
- No team file (code, notebooks, reports, checkpoints, locks) was modified.

**Companion documents:**
- [`statistical_analysis.md`](statistical_analysis.md): paired test statistics.
- [`case_studies.md`](case_studies.md): per-user and case-study analysis.
- [`report_review.md`](report_review.md): critical review of the report, with findings classified.
- [`suggested_report_revisions.md`](suggested_report_revisions.md): replacement wording for team review.
- [`poster_recommendations.md`](poster_recommendations.md).

## Summary

1. **The reported numbers reproduce exactly.**
   - All nine final checkpoints (teacher, ordinary student, distilled student × seeds 7, 8, 9) and the popularity baseline were found on the team Drive.
   - Their SHA-256 hashes match the run records, and their stored specifications match the locked configurations.
   - Re-scoring them on CPU gives the team's exported test metrics exactly, for every model and seed.
   - All 48 numerical claims checked in the report's abstract, tables and text match the unrounded outputs at the stated precision (`tables/report_claim_checks.csv`). This includes 2.9% / 4.2% (exact: 2.92% / 4.23%) and "about 78% fewer parameters" (exact: 77.6%).
2. **No leakage, protocol violation or implementation bug was found.**
   - An independent re-implementation reproduced every packed feature value from the raw MovieLens files for train, validation and test (474,561 history positions; 0 mismatches; 0 leakage violations).
   - The data verifier passes 59/59 checks.
   - The KD loss, masking, frozen teacher, seed separation, configuration locks and the "test after lock" order all verify. 64/64 artifact checks pass, including that the code on `main` is the code that produced the models.
3. **The headline improvement is not statistically established on test.**
   - The distilled student's +0.0037 NDCG@10 (+2.9%) over the ordinary student has a 95% user-clustered CI of [−0.0010, +0.0085], relative [−0.8%, +6.8%].
   - The two-stage interval (seeds + users) is [−0.0026, +0.0097]. The paired randomisation p-value is 0.13.
   - The direction is positive in all three seeds, but only seed 8 is individually distinguishable from zero.
   - The report's sentence "Distillation improves overall accuracy in this setting" therefore needs qualification. The data are compatible with a modest gain and also with no gain.
4. **All neural models clearly beat popularity** (+62–68% NDCG). Distilled vs teacher (+3.9%) is suggestive but not robust to seed-aware or multiplicity-adjusted intervals. Ordinary student vs teacher shows no detectable difference.
5. **Distillation does not help less-popular movies.** Its gain is concentrated in popular targets: head NDCG +0.0080, CI excludes zero; less-popular NDCG −0.0003, CI includes zero. It also makes recommendations more teacher-like and less diverse:
   - teacher overlap 0.57 → 0.75;
   - less-popular share of recommended slots 7.2% → 6.3% (CI excludes zero);
   - catalog coverage 288 → 185 movies per seed.
6. **New finding: the context features shift strongly between training and test.**
   - In training, 66% of examples have their most recent input less than a day before the target hour. In test, 84% have a gap of 30 days or more.
   - 13.9% of test history positions fall in the "≥ 365 days" recency bucket, which never occurs in training. Weight decay drives the students' embedding for that bucket to exactly zero.
   - This is not leakage, but it limits how far the validation-based feature conclusions ("context matters most") carry over to test, and it is a plausible contributor to the post-peak validation decline that the report attributes to overfitting.
7. **Tuning was not symmetric across roles.** KD confirmed a single finalist. The ordinary student's baseline settings came from the earlier 51-run Optuna study, which the report does not mention. The asymmetry should be described; it is not a reason to change the locks.

Overall: the pipeline is sound and the reported numbers are correct. The main corrections are interpretive: how strongly KD's test improvement and its popularity effects are described.

## 1. Repository state and the earlier work

| Item | Status |
|---|---|
| Latest `main` | `e9c791e` (PR #5), fetched 2026-12-06. Contains the whole earlier `feature/ordinary-student-validation` history (`9feacbf` … `a2252d5`) |
| Earlier branch | Unchanged (`a2252d5`) |
| Local uncommitted changes | None before branching |
| This branch | `feature/final-model-validation` from `origin/main`; not merged; no PR |

**How the earlier work was carried over:**
- **Ordinary-student audit:** `tests/test_ordinary_student.py` (18 tests + 1 strict xfail) still runs, with imports moved to `src.*`. It tests the ID-only `SASRec` and `train.py` path, not the `FeatureSASRec` used by the final models.
- **Optuna TPE HPO (51 runs):**
  - The code (`experiments/ordinary_student_hpo*`), its 24 tests and its notebook were removed from `main`.
  - `reports/ordinary_student_hpo.md` and its tables and figures remain.
  - The locked result (lr 0.0005, dropout 0.2, weight decay 0.001) became `configs/student.json → baseline`. It is the configuration the refactored student selection finally chose (§2.4).
- **Per-user analysis, paired bootstrap, case studies:** moved to `src/evaluation/` and adapted to feature models (per-model packed inputs), with 23 tests. They are wired into `src/evaluation/workflow.py --analysis` and notebook 05, which ran them on validation. They also support `--split test --allow-test`; that is what this validation used.
- **Not carried over:** the HPO's own determinism and resume tests, the old notebooks (`run_colab`, `per_user_analysis`, `ordinary_student_hpo`, `analysis_plots`) and `examples/`.

## 2. Pipeline audit

### 2.1 Data, split and candidates

- **Data identity.** `processed/` on Drive is byte-identical to the committed `outputs/processed/manifest.json`: SHA-256 of all six outputs, the raw source and the cutoffs all match. It is also identical to the copy used in the earlier HPO.
- **Verifier.** `src.data.verify_outputs` passes **59/59 checks** on the final data with 2,000 sampled training rows (`tables/audits/data_verification.md`). Covered:
  - chronological hour-aligned cutoffs (2000-12-02 15:00 and 2000-12-30 00:00 UTC);
  - hourly target groups;
  - positives defined as ratings ≥ 4;
  - the frozen 3,469-movie catalog;
  - no same-hour target in any history;
  - exclusion of every earlier rating, at any star level and outside the 50-item window;
  - test histories that include validation positives;
  - 481 / 954 queries.
- **Same queries for every model.** All three roles and the per-user analysis read the same query files. Feature arrays are checked row-by-row against query user IDs, hours and histories (`load_inputs`).

### 2.2 Feature engineering

`experiments/final_validation/audit_features.py` re-derives every packed value from the raw zip without importing `src.feature`. Results (`tables/audits/feature_audit.json`):

| Check | Train (10,532 rows) | Validation (481) | Test (954) |
|---|---|---|---|
| History positions checked | 412,343 | 21,717 | 42,501 |
| Rating strength / recency / gap / hour-membership mismatches | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Age / occupation / gender / ZIP mismatches | 0 | 0 | 0 |
| History rating not before the target hour, or its hour not complete before it | 0 | 0 | 0 |
| Target movie present in its own history | 0 | 0 | 0 |
| Users without training examples (profile still mapped) | 0 | 43 | 125 |

- **Fitting populations.**
  - **Static movie metadata:** genres, year statistics and the title vocabulary are fitted on the 3,469 training-catalog movies only. The latest release year is 2000.
  - **Profiles:** age, occupation, gender and ZIP are fitted on the 3,572 users with training examples.
  - **ZIP:** a ZIP code needs at least 5 training users to get its own category. Only 61 ZIP codes qualify, so 88% of training rows and 80% of test users get the "rare" code. 60 test users get the "unseen" code.
- **Gap and size features.** These use positive in-catalog hours over the whole dataset, but always for historical hours strictly before the target hour. Each hour is complete before the prediction time, so no future information enters.
- **Rebuilding.** Rebuilding the features locally reproduces `features.npz` and `test_features.npz` byte-for-byte. `feature_id` differs only because `year_std` differs in the 15th significant digit (16.498447369472657 vs …945), and `feature_id` hashes that float. **Minor reproducibility issue:** features rebuilt on another platform are rejected by the checkpoints' `feature_id` check. Comparing the arrays is a better identity test.
- **Shortcuts.** No leakage shortcut was found. The year and title features let models favour recent releases legitimately. Targets in the test period are dominated by 1999–2000 releases (see the case lists), so this is a real, time-dependent signal rather than leakage.

### 2.3 Models and training

| Check | Result |
|---|---|
| Ordinary and distilled students: identical architecture (32 hidden, 1 block, 1 head, dropout 0.2, all five groups, the same `feature_id`) | ✔ lock model specs equal, and stored `model_spec` in all 6 checkpoints equals the lock |
| Identical optimizer and training conditions (Adam lr 0.0005, wd 0.001, batch 128, ≤ 200 epochs, patience 20) | ✔ lock optimizers and protocol `fixed` blocks equal |
| Teacher frozen during KD | ✔ loaded in eval mode, `requires_grad=False`, scored under `no_grad`. Teacher checkpoint hash is checked before each KD fit; a new test confirms the teacher file is unchanged after KD |
| Temperature-scaled KL, KL(teacher ‖ student), T² scaling, α = weight of the hard loss | ✔ matches the report's equation 2. New tests compare it with a hand computation for (α, T) ∈ {(0.5, 1), (0.3, 2), (0.7, 2)}; 3 injected mutations (no T², unmasked teacher, reversed KL) are all caught |
| Same candidate mask for teacher and student | ✔ the same `exclusion_mask` is applied to both before the softmax. New test: changing either model's scores on excluded items leaves the loss unchanged |
| KD for seed *s* uses the locked teacher trained with seed *s* | ✔ for tuning (0), confirmation (1, 2) and final (7–9) runs |
| Seed groups disjoint (tune 0; confirm 1, 2; final 7, 8, 9) | ✔ for all roles; the tuner rejects overlap (new tests) |
| Final checkpoints = locked recipe, correct seed and best epoch, stored validation metrics = `final_runs.json` | ✔ 9/9 |
| Parameters | teacher 688,056; students 154,040 (item embeddings are 72% of the student) |
| Code identity | All three roles record code hash `cd385b8b435f7dd1`, and the code on `main` hashes to the same value |
| Test isolation | Tuning never loads `test_queries` (existing test). Test outputs on Drive were written at 03:20 UTC, after the last lock (03:02) and the last final run (03:07). The test cell refuses to rerun if output exists |

Full list: `tables/audits/artifact_verification.json` (64 checks, all pass).

**GPU nondeterminism.** The KD notebook shows a CUDA warning that memory-efficient attention is nondeterministic. Seeds therefore do not guarantee bitwise-identical retraining. The report already says this.

### 2.4 Feature screening, hyperparameter search and confirmation

| | Teacher | Ordinary student | Distilled student |
|---|---|---|---|
| Screening (seed 0, baseline settings) | 2 architectures × 7 feature sets = 14 runs | 7 runs | — (inherits the student) |
| Search on seed 0 | Optuna TPE over 2 shortlisted recipes × 18 settings; 8 trials (1 = baseline) | the same | grid: α ∈ {0.3, 0.5, 0.7} × T ∈ {1, 2} = 6 runs |
| Confirmation (seeds 1, 2) | 2 candidates (top 2 tuned + screening baseline, deduplicated) → 4 runs | 3 candidates → 6 runs | **1 candidate** → 2 runs |
| Final (seeds 7–9) | 3 | 3 | 3 |
| Training runs (this pipeline) | 28 | 23 | 11 |
| Earlier tuning feeding the baseline | — | **51-run Optuna study** (ID-only student; 20 configs; seeds 0, 4 → 5, 6 → 7–9) | — |
| Selected | baseline settings (lr 3e-4, do 0.2, wd 0), 128 × 2, without content | baseline settings (lr 5e-4, do 0.2, wd 1e-3), all five groups | α = 0.5, T = 1 |

**Observations:**
- **The baseline won for both teacher and student.**
  - *Teacher:* tuning found nothing better on seed 0 than the screening baseline, which was then confirmed.
  - *Student:* the seed-0 tuning leader (0.1507) dropped to 0.1444 on seeds 1–2 and lost to the baseline (0.1457). The same winner's-curse pattern appeared in the earlier 51-run study.
  - In both cases the confirmation step did its job.
- **KD confirmed only one candidate.** The six seed-0 KD results span 0.1471–0.1518. The top three (α 0.5 / T 1, α 0.5 / T 2, α 0.7 / T 1) are within 0.001 of each other, less than the KD students' between-seed SD on validation (0.0018). Confirming only the winner cannot detect a selection that seed 0 alone decided. The confirmed mean (0.1493 on seeds 1–2) is still above the ordinary student's confirmed 0.1457, so the choice of KD over no-KD does not hinge on it. The choice among α/T values is weakly supported.
  - *Possible direction of bias:* KD had the smallest tuning budget, which would tend to *disadvantage* it relative to the student. But the student's baseline itself came from a separate 51-run search on the ID-only model, and KD inherits that baseline. The budgets are therefore not directly comparable.
  - *Recommendation:* describe this as a limitation (wording in `suggested_report_revisions.md`). Do not re-tune.
- **Screening is noisy.** Teacher and student feature sets were chosen from one seed. Seed-to-seed SD on validation is about 0.001–0.002 NDCG, and several screening differences are smaller than that (e.g. student all groups 0.1436 vs without location 0.1433 vs without text 0.1432). Only the context removal (−0.0085 student, −0.0142 teacher) and the teacher's content removal (+0.0039) clearly exceed this noise.

## 3. Popularity bias and feature engineering

### 3.1 Popularity groups (test, mean of seeds 7–9)

Head = the 694 most-popular catalog movies (top 20%); 2,775 are less popular. Less-popular targets are 28% of test target occurrences (2,382 of 8,413).

| Model | Head NDCG | Head macro / micro R | LP NDCG | LP macro / micro R | LP hits / seed | LP share of slots | Distinct items (coverage) | Popularity overlap | Teacher overlap |
|---|---|---|---|---|---|---|---|---|---|
| Popularity | .0998 | .0896 / .0871 | 0 | 0 / 0 | 0 | 0% | 145 | 1.000 | 0.230 |
| Teacher | .1743 | .2163 / .1038 | .0048 | .0106 / .0071 | 17.0 | 4.7% | 190 ± 33 | 0.230 | 1.000 |
| Ordinary | .1740 | .2152 / .1039 | .0058 | .0140 / .0080 | 19.0 | 7.2% | 288 ± 65 | 0.197 | 0.575 |
| Distilled | .1820 | .2269 / .1039 | .0055 | .0133 / .0077 | 18.3 | 6.3% | 185 ± 12 | 0.191 | 0.748 |

Paired Distilled − Ordinary on the test users (user-clustered, 95% CI; `tables/popularity_paired.csv`):

| Quantity | Diff | 95% CI |
|---|---|---|
| Head NDCG (776 users) | +0.0080 | **[+0.0016, +0.0145]** |
| Head Recall (776) | +0.0117 | **[+0.0012, +0.0229]** |
| Less-popular NDCG (670) | −0.0003 | [−0.0021, +0.0016] |
| Less-popular Recall (670) | −0.0007 | [−0.0053, +0.0041] |
| Less-popular share of recommended slots (954) | −0.0085 | **[−0.0122, −0.0049]** |
| Mean popularity rank of recommended items | −6.0 (more popular) | **[−9.9, −2.3]** |
| Overlap with the popularity list | −0.0057 | [−0.0116, +0.0002] |

**Conclusions:**
- The improvement in overall accuracy does **not** extend to less-popular movies. The less-popular differences are tiny and statistically indistinguishable from zero.
- "Slightly lower less-popular retrieval than the ordinary student" (report) is accurate as a description of the means. It is not a demonstrated reduction.
- Distillation makes the student's lists **less diverse and more teacher-like**: fewer less-popular slots, a third fewer distinct movies, higher teacher overlap. Its gains come from head targets.
- The ordinary student's coverage and less-popular share vary widely across seeds (coverage SD 65; seed 8 recommends far fewer less-popular items). Three seeds are too few to say which model is more stable.
- Every neural model retrieves under 1% of less-popular target occurrences. Hit counts per seed are 17–19 out of 2,382, so even the group metrics rest on very few events.

### 3.2 New finding: context features shift between training and evaluation

`tables/context_feature_shift.csv`:

| Recency of the *most recent* input | Train | Validation | Test |
|---|---:|---:|---:|
| 1 hour – 1 day | 66.3% | 1.9% | 0.2% |
| 1 – 7 days | 17.9% | 18.1% | 4.0% |
| 7 – 30 days | 11.1% | 52.8% | 11.9% |
| 30 – 365 days | 4.6% | 27.2% | 71.2% |
| ≥ 365 days | **0%** | **0%** | **12.7%** |

| Share of all history positions in the ≥ 365-day recency bucket | 0% | 0% | 13.9% |
|---|---:|---:|---:|

- **Why the shift exists.** Training examples are mostly the user's next rating session. Evaluation queries are each user's first eligible hour after a global cutoff, usually months after their last activity.
- **An unseen bucket.** Recency bucket 6 (≥ 365 days) cannot occur in training: ML-1M ratings start in April 2000 and training ends in December 2000.
  - In the students (wd = 0.001) its embedding row has decayed to **exactly zero**, the same as padding.
  - In the teacher (wd = 0) it keeps its random initialisation.
  - The previous-hour-gap bucket 6 never occurs in any split.
- **Unreachable buckets.** Bucket 1 (< 1 hour) of both recency and gap can never occur, because historical hours are whole hours before the target hour. Of the "six non-padding bucket IDs" the feature README describes, at most four are ever used in training.
- **Implications.**
  - This is not leakage. It is a covariate shift that the validation split shows only partly.
  - It qualifies the screening conclusion that context gives "the strongest removal-based evidence of benefit". That evidence comes from validation, where the recency distribution differs from both training and test.
  - It is also a plausible alternative or contributing explanation for the sharp post-peak decline in validation NDCG while training loss keeps falling (§3.4).
  - None of this changes the reported results, which correctly reflect the locked models.

### 3.3 Did feature engineering help? (enriched vs ID-only)

A controlled test comparison is **not possible**: no ID-only model was evaluated on test under the final protocol. Two validation-only comparisons exist (`tables/id_only_vs_enriched_validation.csv`):

| Comparison | ID-only | All five groups | Same code / hardware? | Same seeds and settings? |
|---|---|---|---|---|
| Team screening, seed 0 (student, baseline settings) | 0.1383 | 0.1436 | Yes | Yes (one seed) |
| Final seeds 7–9, validation NDCG@10 (student, lr 5e-4 / do 0.2 / wd 1e-3, patience 20) | 0.1353 ± 0.0009 (earlier HPO, CPU, pre-refactor code) | 0.1437 ± 0.0007 (team, T4 GPU, refactored code) | **No** | Yes |
| … less-popular NDCG / micro recall | 0.0002 / 0.0004 | 0.0047 / 0.0048 | No | Yes |

- Both comparisons point the same way: the enriched student scores about 0.005–0.008 higher validation NDCG, and its less-popular retrieval is better, though still very low.
- The feature set was *selected* on this validation split, and the second comparison also differs in hardware and code version.
- **Conclusion:** the effect of feature engineering on held-out accuracy cannot be isolated with the available artifacts. The validation evidence is suggestive only.

### 3.4 Screening, Integrated Gradients and training curves

- **Integrated Gradients.** The IG numbers in the report and supplement reproduce from the Drive outputs (`val_v1/ig_*`): 1,133 / 1,136 / 1,126 diagnostic rows, all converged. History-content attribution is 4.17 vs 2.89, and so on. The report already disclaims causal interpretation. One remaining issue: the main text compares raw attribution magnitudes *between* the ordinary and distilled students, whose score scales differ. Such comparisons need normalisation (e.g. by the explained score difference) before any interpretation.
- **Training curves.** Reproduced from the epoch logs: validation NDCG peaks at epochs 6–8 for the teacher and then roughly halves within 20 epochs (0.142 → 0.072 for seed 7). The decline is milder for the students (−0.010 to −0.025) and KD (−0.005 to −0.010), while training loss falls monotonically for the teacher and students. Overfitting to the training period and the training-to-evaluation shift (§3.2) both predict this pattern; these runs cannot separate them. The KD students' hard loss also falls less than the ordinary students' (6.78 → 6.67 vs 6.64 → 6.41). That is consistent with regularisation but does not show it.

### 3.5 Efficiency

- **Model size.** Parameter and MAC numbers reproduce: 688,056 → 154,040 parameters (−77.6%); 15.21 M → 3.71 M estimated MACs (−75.6%).
- **The MAC estimate is mostly catalog feature projections.**
  - 3.11 M of the student's 3.71 M MACs (84%) are genre, year and title projections of all 3,470 catalog rows, recomputed for every query.
  - For the teacher, the title projection is 3.55 M of its 15.21 M.
  - These projections do not depend on the user and could be cached at deployment. Both the MAC ratio and the measured latency reflect this implementation choice.
- **Latency.** Measured on one test history repeated 300 times on a T4, the median falls only 6–8%. The report correctly separates latency from parameter and MAC reductions.

## 4. Tests

| Suite | Result |
|---|---|
| Existing suite on `main` (88 tests) | 86 passed, 1 xfailed (the earlier M-2: checkpoints do not record optimizer settings; in the new pipeline these are recorded in `result.json` and the lock instead), **1 failed**: `test_active_notebooks_have_only_five_ordered_entry_points` |
| New `tests/test_final_validation.py` (18 tests) | 18 passed |
| Full suite on this branch | **104 passed, 1 xfailed, 1 failed** (the same pre-existing failure) |

- **The pre-existing failure.** The test requires notebooks without saved outputs, but commit `a0ef286` saved the executed Colab notebooks. Either the test or the notebooks need to change. That is a team decision, so neither was modified here.
- **What the new tests cover:**
  - the KD loss against a hand-computed temperature-scaled KL;
  - shared masking (excluded scores cannot affect the loss);
  - the meaning of α;
  - the teacher checkpoint unchanged after KD;
  - overlapping seed groups rejected;
  - a changed lock rejected;
  - independent recomputation of context and profile features on the synthetic fixture;
  - the leakage guard (a history item inside the target hour raises);
  - time-bucket boundaries and the unreachable bucket;
  - `per_user_analysis` refusing the test split without `--allow-test`;
  - the added statistics (families, relative CIs, sign-flip, two-stage width);
  - the verifier's code hash matching the tuner's.
- **Mutation check.** Three KD-loss mutations were injected and all were caught. Production code was restored afterwards (`git status` clean for `src/`).
- **Remaining gaps, not addressed because they need new training or production changes:**
  - a test that the `FeatureSASRec` students in the tuner are bit-identical between the ordinary and KD roles at initialisation;
  - an end-to-end test of `transform_test` against the Drive-sized data;
  - a regression test pinning `feature_id` across platforms.

## 5. Issues by severity

The full list, with evidence and proposed wording, is in [`report_review.md`](report_review.md).

**Critical (threatens the validity of a stated conclusion):**
- **C1.** The abstract and conclusion say "Distillation improves overall accuracy in this setting" and "improves … by 2.9% and 4.2%", with no test-set uncertainty. The paired test CIs for the primary comparison include zero (p ≈ 0.13). The numbers are right; the inference is not supported as stated.

**Major:**
- **M1.** Paired test CIs are missing. The report says they "were not computed"; they now exist. Add the table and figure.
- **M2.** "Exceeds the teacher's mean accuracy" needs qualifying: user-clustered CIs exclude zero, but the two-stage and Bonferroni-adjusted intervals do not.
- **M3.** The popularity conclusions should state that less-popular differences are indistinguishable from zero, that the KD gain is in head targets, and that KD reduces less-popular share and catalog coverage.
- **M4.** The context-feature shift between training and evaluation, including the unseen ≥ 365-day bucket, is not discussed. It affects the feature conclusions and the overfitting interpretation.
- **M5.** "Validation NDCG declines while training loss decreases" is presented as overfitting / regularisation. Temporal distribution shift is an alternative that these runs cannot rule out.
- **M6.** Tuning asymmetry. KD's single-finalist confirmation and noisy α/T choice are acknowledged in Experimental Setup but not as a limitation. The 51-run HPO that produced the student's baseline settings is not described. Budgets differ (28 / 23 + 51 / 11 runs).
- **M7.** Contributions are not represented. The report does not credit the validation audit, the HPO or the per-user statistical pipeline it relies on (the validation CIs in the supplement come from that pipeline).

**Minor:**
- Three-seed SDs are interpreted ("Recall SD decreases from 0.0071 to 0.0029").
- IG magnitudes are compared across models with different score scales.
- MACs are dominated by cacheable catalog projections.
- Feature-screening differences are smaller than seed noise for most groups.
- Location feature: 88% of training rows use the rare-ZIP code.
- Unreachable time buckets (README says six).
- The UnKD citation should be the WSDM 2023 version. Optuna / TPE and bootstrap references are missing.
- The `feature_id` float sensitivity.
- The notebook test fails.
- The AI-assistance statement should cover all assistants used for any part of the submitted work, including the validation analyses.

## 6. Missing artifacts and unresolved limitations

- **Artifacts.** Nothing required is missing. The raw `ml-1m.zip` is not on Drive (`raw/` absent); the local copy matches the manifest hash. The non-final tuning checkpoints were not downloaded because they are not needed. Their summaries (`screen.json`, `tuning.json`, `confirmation.json`, `study.sqlite3`) were downloaded and used.
- **Limitations that cannot be resolved without new training:**
  - three final seeds;
  - no ID-only model on test;
  - no in-period validation split to separate overfitting from temporal shift;
  - no controlled feature or α experiments for the case-study hypotheses.

## 7. Files and reproduction

| Path | Content |
|---|---|
| `tables/report_claim_checks.csv` | 48 report claims vs recomputed unrounded values |
| `tables/final_test_metrics_per_seed.csv`, `final_test_metrics_summary.csv` | Unrounded test metrics and efficiency |
| `tables/paired_test_differences.csv` | All paired comparisons (see `statistical_analysis.md`) |
| `tables/popularity_*.csv` | Group metrics, list composition, coverage, paired popularity differences, cross-check vs the team export (max abs error 6e-17) |
| `tables/benefit_seed_consistency.csv`, `tables/case_*` | Per-user consistency and cases |
| `tables/context_feature_shift.csv` | Context-feature distributions by split |
| `tables/id_only_vs_enriched_validation.csv` | Validation-only feature comparison |
| `tables/per_user_test_stats/` | Output of the repository's own statistics module on test |
| `tables/audits/` | Data verifier report, feature audit, artifact verification, Drive file index |
| `figures/fig1`–`fig7` (PNG + PDF) | Performance, paired CIs, per-seed, wins/losses, popularity, cases, accuracy vs cost |
| `reproducibility.json` | Commits, hashes of every final checkpoint and data file, environment, exact commands |
| `experiments/final_validation/*.py` | `audit_features`, `verify_artifacts`, `final_statistics`, `case_studies_final`, `final_figures` |
| `tests/test_final_validation.py` | 18 targeted tests |

**Kept outside Git:** per-user prediction tables, the case table with user IDs, checkpoints and data. They are in `~/ece661-kd-recsys/experiments/final_validation_2026-12-06/`. Running the commands in `reproducibility.json` against a local copy of the Drive `refactored_v1` folder regenerates every table and figure. Scoring takes about 10 s on a CPU; the statistics take about 1 minute.
