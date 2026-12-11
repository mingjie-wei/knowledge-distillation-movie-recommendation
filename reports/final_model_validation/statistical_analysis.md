# Final paired statistical analysis (test split)

**Scope.** Paired statistics for the locked final checkpoints: teacher, ordinary student and distilled student, each trained on seeds 7, 8 and 9, plus the popularity baseline, on the 954 test users. The team had already run the test evaluation (`evaluation/test_final`, written after every configuration lock). This analysis only characterises that evaluation. No model, setting or selection was changed, and nothing here should feed back into model development.

**Code.**
- Per-user extraction and the base bootstrap come from the repository's `src/evaluation/per_user_analysis.py` and `src/evaluation/statistical_analysis.py`, run with `--split test --allow-test`.
- The additions are in `experiments/final_validation/final_statistics.py`:
  - comparisons against the popularity baseline;
  - CIs for relative improvements;
  - Bonferroni-adjusted secondary CIs;
  - a sign-flip randomisation p-value for the primary test.
- Settings: 10,000 resamples, RNG seed 661, 95% percentile intervals, tie tolerance 1e-12.

**Reproduction check.** For all 12 (seed, model) pairs, the per-user means equal the team's exported `eval_test_L50_seed{7,8,9}.json` exactly, for both NDCG@10 and Recall@10. The head-hit and less-popular-hit counts also match (`tables/per_user_test_stats/extraction.json`). Every user is paired across models: the same 954 queries, histories and exclusion masks.

## 1. What each interval means

| Method | Resamples | Uncertainty it reflects | What it ignores |
|---|---|---|---|
| Per-seed paired user bootstrap | users, within one seed | Which test users were sampled, for one trained model pair | Retraining variability |
| User-clustered bootstrap | users, after averaging each user's three seed values | Users, treating each user once (the three predictions per user are **not** counted as independent observations) | Retraining variability, beyond averaging over three seeds |
| Two-stage bootstrap | seeds (3), then users | Users plus training seeds | Can only resample from three seeds, so retraining variability is captured poorly (resamples contain at most 3 distinct seeds) |

None of these intervals covers selection effects. Every configuration was chosen on the validation split, and the test split is one chronological period from one dataset.

## 2. Primary comparison: Distilled − Ordinary Student, NDCG@10

The primary comparison is research question 1 of the report: distilled versus identically configured ordinary student.

| Quantity | Value |
|---|---|
| Ordinary student mean NDCG@10 (seeds 7–9, 954 users) | 0.125802 |
| Distilled student mean NDCG@10 | 0.129471 |
| Absolute difference | **+0.00367** |
| Relative difference | **+2.92%** |
| 95% CI, user-clustered | [−0.00102, +0.00847]; relative [−0.81%, +6.83%] |
| 95% CI, two-stage (seeds + users) | [−0.00257, +0.00969]; relative [−1.99%, +7.85%] |
| Paired sign-flip randomisation p (user-clustered, two-sided) | 0.13 |
| Per-seed differences (7, 8, 9) | +0.0019, +0.0069, +0.0023. All positive; only seed 8's CI excludes zero |
| Users: distilled better / worse / tie (seed-averaged) | 25.3% / 25.5% / 49.3% |
| Bootstrap SE (user-clustered) | 0.0024 |

**Interpretation.** The direction is positive in every seed, and the point estimate matches the report. However, the 95% intervals under both pooled methods include zero, and the randomisation test does not reject a zero mean difference at the 5% level. **The test data therefore do not establish that distillation improves NDCG@10 over the ordinary student.** They also do not show that the two are equivalent. Differences of up to about +0.0085 (+6.8%) are compatible with the data, and so are small negative differences.

With a standard error of about 0.0024, a true difference would need to be roughly 2.8 × SE ≈ 0.0068 (about 5% relative) to be detected with about 80% power at α = 0.05. The observed +0.0037 lies below that threshold.

Users are split evenly between gains and losses (25.3% vs 25.5%); about half are ties, mostly because neither model hits any target. The mean gain therefore comes from the size of the per-user changes, not from more users benefiting.

## 3. Secondary comparisons

The table below shows all secondary comparisons (difference = first model − second). The secondary family has 11 tests: Recall for the primary pair plus 5 comparisons × 2 metrics. Bonferroni-adjusted intervals (99.55%) are in `tables/paired_test_differences.csv`.

| Comparison | Metric | Mean diff | Relative | 95% CI, users | 95% CI, seeds + users | Bonferroni CI, users | Per-seed diffs (7, 8, 9) | Better / worse / tie (%) |
|---|---|---:|---:|---|---|---|---|---|
| Distilled − Ordinary | Recall@10 | +0.0059 | +4.2% [−1.4, +10.2] | [−0.0020, +0.0139] | [−0.0062, +0.0194] | [−0.0059, +0.0177] | +0.0043, +0.0163, −0.0028 | 16.0 / 16.5 / 67.5 |
| Distilled − Teacher | NDCG@10 | +0.0049 | +3.9% [+0.8, +7.1] | **[+0.0011, +0.0087]** | [−0.0002, +0.0101] | [−0.0005, +0.0105] | +0.0032, +0.0081, +0.0033 | 24.7 / 22.7 / 52.5 |
| Distilled − Teacher | Recall@10 | +0.0074 | +5.4% [+1.2, +10.0] | **[+0.0017, +0.0135]** | [−0.0002, +0.0157] | [−0.0009, +0.0162] | +0.0091, +0.0108, +0.0024 | 13.5 / 13.5 / 73.0 |
| Ordinary − Teacher | NDCG@10 | +0.0012 | +1.0% [−3.4, +5.7] | [−0.0044, +0.0069] | [−0.0053, +0.0076] | [−0.0069, +0.0096] | +0.0014, +0.0012, +0.0010 | 28.1 / 24.9 / 47.0 |
| Ordinary − Teacher | Recall@10 | +0.0015 | +1.1% [−5.0, +7.8] | [−0.0072, +0.0103] | [−0.0099, +0.0131] | [−0.0111, +0.0153] | +0.0048, −0.0055, +0.0052 | 19.0 / 18.0 / 63.0 |
| Teacher − Popularity | NDCG@10 | +0.0477 | +62% [+41, +88] | [+0.034, +0.061] | [+0.034, +0.062] | [+0.028, +0.067] | +0.046, +0.047, +0.051 | 34.4 / 18.1 / 47.5 |
| Ordinary − Popularity | NDCG@10 | +0.0490 | +64% [+42, +90] | [+0.035, +0.063] | [+0.035, +0.063] | [+0.029, +0.069] | +0.048, +0.048, +0.052 | 35.7 / 19.0 / 45.3 |
| Distilled − Popularity | NDCG@10 | +0.0526 | +68% [+45, +97] | [+0.038, +0.067] | [+0.038, +0.067] | [+0.032, +0.074] | +0.049, +0.055, +0.054 | 34.6 / 18.4 / 47.0 |
| Teacher / Ordinary / Distilled − Popularity | Recall@10 | +0.078 / +0.080 / +0.086 | +130% / +132% / +142% | all exclude 0 | all exclude 0 | all exclude 0 | — | see CSV |

**Reading the secondary results.**
- **All three neural models beat the popularity baseline.** The evidence is strong: every interval and adjustment excludes zero by a wide margin, in every seed.
- **Distilled vs teacher depends on the method.** The user-clustered intervals exclude zero for both metrics. The two-stage intervals and the Bonferroni-adjusted intervals do not, and the KD student's advantage over the teacher is concentrated in seed 8. The report's claim that the distilled student "exceeds the teacher's mean accuracy" is correct as a description of the means. Without qualification, it should not be read as an established difference.
- **Ordinary student vs teacher shows no detectable difference** in either direction. The intervals are wide, about ±0.006 NDCG.

**Multiple comparisons.** The report presents four models and two metrics. Only one comparison (Distilled − Ordinary NDCG@10) is primary. The other 11 are secondary; uncorrected intervals that barely exclude zero (Distilled − Teacher) should be treated as exploratory.

The primary comparison was not formally pre-registered before the test run. It is designated here because it answers the report's first research question, and the designation was not chosen after seeing these intervals.

## 4. Training-seed variability

- **Seed spread is about the size of the effect.** Test NDCG@10 standard deviations across seeds 7–9: teacher 0.0025, ordinary 0.0024, distilled 0.0028. These are of the same order as the primary effect (0.0037). With three seeds, each SD estimate is itself very uncertain (a 95% interval for a sample SD with 2 degrees of freedom spans roughly 0.5× to 6× the estimate). The report's observation that the distilled student's Recall SD (0.0029) is lower than the ordinary student's (0.0071) should not be interpreted.
- **Each per-user difference is mostly retraining noise.** Between-seed correlations of the per-user Distilled − Ordinary NDCG differences are 0.18 (7–8), 0.39 (7–9) and 0.14 (8–9), mean 0.23 (`per_user_test_stats/stats_seed_consistency.csv`).
  - Of 496 users with a non-zero difference in any seed, 101 keep the same sign in all three seeds.
  - 60 users are better with distillation in all three seeds and 41 are worse in all three (`tables/benefit_seed_consistency.csv`).
  - Under a naive independence model, about 9 and 6 users would be expected. So some users are consistently affected, but most user-level changes are driven by retraining. The independence benchmark overstates persistence: many users can never be hit by any model and are always ties.
- **Retraining uncertainty is underestimated.** The two-stage bootstrap with three seeds widens the intervals by 15–60% compared with the user-only intervals (bootstrap SE ratios). It still cannot represent retraining variability well. More final seeds (e.g. 10) would be needed to separate the seed and user components credibly. That would require new training, which is outside this task.

## 5. Validation versus test

The supplementary report's validation intervals for Distilled − Ordinary reproduce from the team's `val_v1/per_user` outputs:
- NDCG +0.0088 [+0.0010, +0.0171] user-clustered; [−0.0002, +0.0182] two-stage.
- Recall +0.0175 [+0.0060, +0.0299]; [+0.0040, +0.0321].

On test, the primary difference shrinks from +0.0088 (+6.1%) to +0.0037 (+2.9%). Shrinkage from validation to test is expected: the KD α/T, the student settings and the feature groups were all chosen on validation, and validation and test are different time periods (see the context-feature shift in `final_validation_report.md` §3.2). The validation intervals should not be combined with the test intervals.

## 6. What can be claimed

| Claim | Supported? |
|---|---|
| All neural models outperform the popularity baseline on test | **Yes**: large, consistent across seeds, robust to every interval method and to Bonferroni adjustment |
| The distilled student has higher mean test NDCG@10 and Recall@10 than the ordinary student (+2.9%, +4.2%) | **Yes, descriptively.** The means are correct |
| Distillation improves test accuracy over the ordinary student | **Not established**: the 95% CIs include zero (p ≈ 0.13 for NDCG); the direction is positive in 3/3 seeds for NDCG and 2/3 for Recall |
| The distilled student is as accurate as / no worse than the ordinary student | **Not established either**: a CI containing zero is not evidence of equivalence |
| The distilled student exceeds the teacher | Descriptively yes; user-level CI excludes zero but the seed-aware and multiplicity-adjusted intervals do not. Report as suggestive |
| The ordinary student matches the teacher | No detectable difference; the CI spans about ±4–5% relative |

## Files

- `tables/paired_test_differences.csv`: every comparison × metric × method, with relative CIs, win/loss/tie, Bonferroni CIs and the sign-flip p.
- `tables/final_test_metrics_per_seed.csv`, `tables/final_test_metrics_summary.csv`: unrounded metrics.
- `tables/per_user_test_stats/`: output of the repository's own statistics module on test (`stats_comparisons.csv`, `stats_model_means.csv`, `stats_cohorts.csv`, `stats_seed_consistency.csv`, `stats_target_popularity.csv`, `stats_secondary.csv`).
- `tables/benefit_seed_consistency.csv`.
- Figures 1–4 in `figures/`.
