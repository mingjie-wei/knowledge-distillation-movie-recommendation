# Critical review of the v1 report and supplement

**Reviewed files:**
- `reports/project_report/v1/recommender_distillation_report.pdf` and `latex/main.tex`
- `recommender_distillation_supplementary.pdf` and `latex/supplementary.tex`, `test_seeds.tex`, `ig_table.tex`, `references.bib`

The original files were not edited. Drop-in replacement text is in [`suggested_report_revisions.md`](suggested_report_revisions.md); the evidence is in [`final_validation_report.md`](final_validation_report.md) and [`statistical_analysis.md`](statistical_analysis.md).

**Severity:**
- **Critical:** threatens the validity of a stated conclusion.
- **Major:** needs correction or additional evidence.
- **Minor:** clarity, presentation or reproducibility.

## Overall assessment

The report is careful and unusually well hedged for a course project:
- validation-only intervals are labelled exploratory;
- IG is explicitly non-causal;
- latency is separated from MACs;
- the single-finalist KD confirmation is disclosed.

Every number checked matches the experimental outputs: 48 claims, all reproduced to the stated precision (`tables/report_claim_checks.csv`). The per-seed test table and the supplement's validation CI table also reproduce exactly.

The weaknesses are in inference, not arithmetic:
- The headline "distillation improves accuracy" is stated as a finding, but the newly computed paired test intervals include zero.
- The popularity and feature conclusions omit the evidence that qualifies them.
- The earlier validation and HPO work, which supplied the student's settings and the statistical analysis code, is not represented.

## Verified as correct (no change needed)

| Claim | Location | Verified value |
|---|---|---|
| Test means and SDs in Table 2 (all models) | Table 2 | e.g. Distilled 0.129471 ± 0.002847 / 0.145977 ± 0.002917 |
| 2.9% NDCG, 4.2% Recall vs ordinary student | Abstract, §5.1, §6 | 2.916%, 4.231% (ratio of means − 1) |
| 3.9% / 5.4% vs teacher | §5.1 | 3.921%, 5.372% |
| KD exceeds ordinary NDCG in all three seeds; Recall lower in seed 9 | §5.1 | +0.0019, +0.0069, +0.0023; Recall seed 9 −0.0028 |
| Teacher overlap 0.5746 ± 0.0327 → 0.7483 ± 0.0073 | Table 2 | ✔ |
| 688,056 vs 154,040 parameters, "approximately 78% fewer" | Abstract, §5.2 | 77.61% ✔ |
| MACs 15.21 M → 3.71 M; latencies; MiB; train seconds; +17.6 s | Table 3, §5.2 | ✔ (all within rounding) |
| Epoch ranges 26–28 / 29–38 / 29–44; peaks 6–8 / 9–18 / 9–24 | §5.2, §5.3 | ✔ |
| Popularity-group table (all 24 cells), 6,031 / 776 and 2,382 / 670, 18.3 / 19.0 / 17.0 hits, ≈ 645 hits | Table 4, §5.4 | ✔ (recomputed from top-10 lists; max error vs export 6e-17) |
| Validation KD 0.1525 / 0.1735 vs ordinary 0.1437 / 0.1560; validation CI table | §5.1, Supp. §3 | ✔ |
| Screening table (14 cells) | Supp. §1 | ✔ |
| IG table and diagnostic row counts 1,133 / 1,136 / 1,126 | Supp. §2 | ✔ |
| 481 / 954 queries, 3,469 movies, 1,000,209 ratings, 6,040 users | §3.1 | ✔ |
| Selected configurations, α = 0.5, T = 1, final seeds 7–9, test after lock | §3.3, §4 | ✔ (hashes, timestamps) |

## Findings

### C1 (Critical): Distillation's improvement presented as established

- **Section:** Abstract (last two sentences); §5.1 first paragraph; §6 Conclusion, first sentence.
- **Existing claim:** "relative improvements of 2.9% and 4.2% over the ordinary student … Distillation improves overall accuracy in this setting without resolving sparse retrieval of less-popular movies." Conclusion: "Knowledge distillation improves the compact student's mean test NDCG@10 by 2.9% and Recall@10 by 4.2%."
- **Problem:** On the test split, the primary paired difference is not distinguishable from zero:
  - NDCG +0.0037, 95% user-clustered CI [−0.0010, +0.0085], i.e. [−0.8%, +6.8%];
  - two-stage CI [−0.0026, +0.0097];
  - sign-flip p = 0.13.
  - Recall: [−0.0020, +0.0139].

  The descriptive numbers are correct. The causal-sounding verb "improves" in the abstract's conclusion sentence implies an established effect. §5.1's own caveat ("descriptive rather than claims of statistical significance") contradicts the abstract.
- **Evidence:** `statistical_analysis.md` §2; `tables/paired_test_differences.csv`; Figure 2.
- **Suggested replacement (abstract, final sentences):** "The distilled student's mean test NDCG@10 and Recall@10 are 2.9% and 4.2% higher than the ordinary student's, and higher in all three seeds for NDCG; however, paired 95% bootstrap intervals over test users include zero (NDCG: −0.8% to +6.8%), so the test data are consistent with a modest benefit but do not establish one. Distillation did not improve retrieval of less-popular movies."

### M1 (Major): Paired test confidence intervals missing

- **Section:** §5.1, end of the second paragraph; Supplement §3.
- **Existing claim:** "Paired test confidence intervals were not computed, so test improvements are descriptive rather than claims of statistical significance."
- **Problem:** The intervals have now been computed with the team's own statistical module (`src/evaluation/statistical_analysis.py`) on the locked checkpoints.
- **Evidence:** `statistical_analysis.md`; Figure 2; Table T1 in `suggested_report_revisions.md`.
- **Suggested replacement:** Add the compact table of paired test differences (T1) and one sentence per method; the full text is in the revisions file. Replace the quoted sentence with: "Paired bootstrap intervals over the 954 test users (Table X) include zero for both distilled-minus-ordinary differences; with three training seeds, intervals that also resample seeds are wider still."

### M2 (Major): "Exceeds the teacher" without uncertainty

- **Section:** Abstract; §5.1; §6.
- **Existing claim:** "It also exceeds the teacher's mean accuracy while using approximately 78% fewer parameters."
- **Problem:** The user-clustered CIs exclude zero (NDCG +0.0049 [+0.0011, +0.0087]), but:
  - the two-stage intervals include zero ([−0.0002, +0.0101]);
  - so do the Bonferroni-adjusted intervals;
  - the effect is driven mainly by seed 8 (+0.0081 vs +0.0032 and +0.0033).

  This is a secondary comparison.
- **Evidence:** `statistical_analysis.md` §3.
- **Suggested replacement:** "Its mean test accuracy is also slightly higher than the teacher's (NDCG@10 +3.9%), although this secondary difference is not robust once training-seed variability or multiple comparisons are accounted for."

### M3 (Major): Popularity conclusions incomplete

- **Section:** Abstract ("improved head-item metrics but slightly lower less-popular retrieval"); §5.4; §6.
- **Problem:** The text and Table 4 describe means only.
  - The Distilled − Ordinary less-popular differences are indistinguishable from zero: NDCG −0.0003 [−0.0021, +0.0016].
  - The head-target gain is the only group difference with a CI excluding zero: +0.0080 [+0.0016, +0.0145]. The overall gain therefore comes from popular targets.
  - Distillation measurably shifts recommendations toward the teacher and toward popular items: less-popular share of slots 7.2% → 6.3% (CI [−1.2, −0.5] points); distinct movies recommended per seed 288 → 185.

  These list-composition effects are directly relevant to research question 3, and to the motivation drawn from UnKD (popularity bias in teacher supervision).
- **Evidence:** `final_validation_report.md` §3.1; `tables/popularity_paired.csv`; Figure 5.
- **Suggested replacement:** See the revisions file (§5.4 paragraph). Key sentence: "Relative to the ordinary student, the distilled student's gain is concentrated in popular targets (head NDCG +0.008, 95% CI [+0.002, +0.015]); less-popular metrics are statistically indistinguishable (NDCG −0.0003 [−0.002, +0.002]), and its lists contain fewer less-popular movies (6.3% vs 7.2% of slots) and cover fewer distinct movies (185 vs 288 per seed), consistent with closer imitation of the teacher (overlap 0.75 vs 0.57)."

### M4 (Major): Context-feature distribution shift not discussed

- **Section:** §3.2 (features); §5.3 (feature contributions); §6 ("interaction context provides the strongest removal-based evidence of benefit").
- **Problem:** The context features change their distribution sharply between periods. The most recent input is less than 1 day before the target hour in 66% of training examples but in 0.2% of test queries. For 84% of test queries it is 30 days or more, and for 12.7% a year or more.
  - The "≥ 365 days" recency bucket never occurs in training (13.9% of test history positions). The students' learned embedding for it is exactly zero; the teacher's is its random initialisation.
  - The "< 1 hour" buckets are unreachable by construction.
  - The context group was selected on validation, whose distribution differs again. The strongest feature conclusion in the report therefore rests on a distribution that matches neither training nor test.
  - No leakage is involved; the issue is generalisation and interpretation.
- **Evidence:** `final_validation_report.md` §3.2; `tables/context_feature_shift.csv`.
- **Suggested replacement (add to §5.3 or Limitations):** "The interaction-context features shift between periods: most training examples follow the previous rating hour by less than a day, whereas most test queries follow it by more than 30 days, and 14% of test history positions fall in a recency bucket (≥ 365 days) that never occurs in training. Context removal was evaluated on validation only, so its benefit on later periods is not established."

### M5 (Major): Overfitting versus temporal shift

- **Section:** §5.3, first paragraph.
- **Existing claim:** "validation NDCG peaks at epochs 6–8 and then declines sharply while training loss continues decreasing … These observations are consistent with a regularizing effect of teacher supervision."
- **Problem:** Validation comes from a later period than training. A widening train–validation gap is what overfitting predicts, but also what fitting period-specific patterns under temporal shift predicts (M4 documents a large shift). Without an in-period held-out split the two cannot be separated. The current text attributes the pattern only to regularisation and architecture differences.
- **Evidence:** epoch logs (teacher 0.142 → 0.072 within 20 epochs after the peak); `final_validation_report.md` §3.4.
- **Suggested replacement:** "…while training loss continues decreasing. Because validation follows training in time, this gap reflects overfitting, temporal distribution shift, or both; our splits cannot separate them. The milder decline for KD is consistent with, but does not demonstrate, a regularising effect of teacher supervision."

### M6 (Major): Tuning budgets and KD selection

- **Section:** §4 Experimental Setup (second paragraph); Limitations.
- **Existing claim:** "Only its best combination is rerun on confirmation seeds 1–2. Thus, KD confirmation checks that selection rather than comparing multiple KD finalists."
- **Problem:** The disclosure is good, but the consequence is not stated.
  - The six seed-0 KD results span 0.147–0.152, and the top three lie within 0.001, below the validation seed-to-seed SD (≈ 0.0018). The α/T choice is effectively decided by seed 0.
  - Budgets differ: teacher 28 runs, student 23 runs plus the earlier 51-run study that chose its baseline settings, KD 11 runs.
  - The 51-run study is not mentioned at all, although the student, and therefore KD, uses its result.
  - The report should say that the KD-vs-ordinary comparison holds the student's settings fixed, so it measures the effect of adding distillation to that configuration, not each method at its own optimum.
- **Evidence:** `final_validation_report.md` §2.4; `reports/ordinary_student_hpo.md`.
- **Suggested replacement:** See the revisions file, §4 paragraph and the limitations sentence.

### M7 (Major): Contributions of the earlier validation and HPO work

- **Section:** §4 (where the student settings are introduced); Supplement §1 ("student settings are 0.0005, 0.2, and 0.001"); Supplement §3 (validation intervals); no contributions statement.
- **Problem:** The report presents these settings as given, but they came from the 51-run Optuna TPE study of the ordinary student:
  - 20 configurations on tuning seeds 0 and 4;
  - the top three plus the previous default confirmed on seeds 5–6;
  - locked before final seeds 7–9.

  The paired bootstrap, per-user and case-study analyses (and the code behind the supplement's validation intervals) come from the ordinary-student validation work, as do the validation audit and its tests. None of this is credited, and the report has no author-contributions statement.
- **Evidence:** `git log` (`9feacbf`, `71e2067`, `4b0022d`, `a2252d5`); `configs/student.json → baseline`; `reports/ordinary_student_hpo.md`; `src/evaluation/statistical_analysis.py`.
- **Suggested replacement:** One sentence in §4 and a contributions paragraph (draft in the revisions file; roles need team confirmation).

### Minor findings

| ID | Section | Existing claim | Problem | Evidence | Suggested change |
|---|---|---|---|---|---|
| m1 | §5.1 | "Recall SD decreases from 0.0071 to 0.0029 across the three seeds." | With 2 degrees of freedom, a sample SD's 95% interval spans about 0.5× to 6× the estimate. The comparison invites over-reading | `statistical_analysis.md` §4 | Delete, or add "with three seeds, these SDs are too imprecise to compare." |
| m2 | §5.3; Supp. §2 | "mean absolute history-content attribution is 4.17 for the ordinary student and 2.89 for KD" | Raw IG magnitudes from models with different score scales are not comparable; the supplement says so, but the main text contrasts them | `val_v1/ig_*` | "…(attribution scales differ between models, so values are not compared across models)." Or report attributions normalised by the explained score difference |
| m3 | §5.2 | "Estimated MACs decrease from 15.21 million to 3.71 million." | 84% of the student's MACs (3.11 M) are catalog feature projections recomputed per query, which a deployment would cache | `efficiency.py`; `final_validation_report.md` §3.5 | Add: "Most of the student's estimated MACs are catalog-level feature projections that do not depend on the user and could be precomputed." |
| m4 | §5.3, Supp. §1 | Screening differences listed to four decimals | Apart from context removal (and the teacher's content removal), the removal differences (≤ 0.002) are within validation seed-to-seed variation | screen.json; final-seed SDs | "Other single-group removals change NDCG by less than typical seed-to-seed variation." |
| m5 | Table 1 / feature README | Location: "exact ZIP categories; categories with fewer than five training users are grouped as rare" | Only 61 ZIP codes qualify: 88% of training rows and 80% of test users get the rare code | `tables/audits/feature_audit.json` | Add the coverage figure |
| m6 | Feature README (not the report) | "giving six non-padding bucket IDs" | Bucket 1 (< 1 h) is unreachable for both recency and gap; bucket 6 is unseen in training | §3.2 | Documentation fix (team code; not changed here) |
| m7 | References | `chen2022` cited as an arXiv 2022 preprint | Published at WSDM 2023 (Chen et al., "Unbiased Knowledge Distillation for Recommendation", WSDM '23, doi:10.1145/3539597.3570477) | ACM DL | Update the entry |
| m8 | References | Optuna TPE and bootstrap used but not cited | Methods should cite Akiba et al. (KDD 2019), Bergstra et al. (NeurIPS 2011) and a bootstrap reference (Efron & Tibshirani 1993) | — | Add three entries |
| m9 | AI-assistance paragraph | "ChatGPT assisted with code review, analysis, writing, and LaTeX preparation." | The statement should list every AI assistant used for any part of the submitted work, including the validation, HPO and statistical analyses it incorporates | — | The team should confirm and complete the list |
| m10 | §5.1 | "The teacher's mean performance need not exceed the student's for its supervision to be useful in this experiment." | Reads as if usefulness were shown; given C1 it is not | — | "…need not exceed the student's for distillation to be beneficial; whether it was beneficial here is uncertain (Table X)." |
| m11 | Reproducibility | — | `feature_id` hashes `year_std`, which differs in the 15th digit across platforms, so rebuilt features are rejected by checkpoints | §2.2 | Note in the README; compare arrays, not the float |
| m12 | Tests | — | `test_active_notebooks_have_only_five_ordered_entry_points` fails on `main` because the executed notebooks were committed | `pytest` | Update the test or clear outputs (team decision) |
| m13 | §5.4 | "These results establish weak less-popular retrieval, not that teacher popularity bias is its sole cause." | Good. Could add that the popularity baseline, by construction, never recommends less-popular items, so "all neural models recover fewer than 0.8%" is still far above popularity's 0% | Table 4 | Optional |

## Consistency between the main report and the supplement

- **Numbers agree.** The supplement's screening, IG, validation-interval and per-seed tables match the main text and the outputs.
- **Two wording conflicts:**
  - The supplement §3 says "These analyses … do not establish test significance." The abstract and conclusion then state that KD "improves" accuracy. Align them after C1/M1.
  - Supplement §1 gives the student's baseline settings without their origin. Align with M7.

## Items checked and found adequately handled

- Chronological split, hour alignment, returning-user and fixed-catalog scope: all stated.
- CUDA nondeterminism disclosed. Test evaluation after locking is stated and verified.
- IG described as score attribution, not causal. Latency distinguished from parameters and MACs.
- The single-finalist KD confirmation is disclosed. The validation reuse caveat is present.
- Demographic fairness is explicitly out of scope. Gender is a model input; the report could add one sentence noting that no fairness analysis of the profile features was done.
