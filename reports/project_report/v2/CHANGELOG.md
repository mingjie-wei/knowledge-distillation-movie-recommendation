# Report v2: changes from v1

v2 revises Mingjie's v1 report and supplement using the final independent validation in [`reports/final_model_validation/`](../../final_model_validation/). It adds the paired test statistics, the popularity and diversity findings, the temporal shift in the context features, the earlier hyperparameter study, case studies, and the limitations these imply.

**What did not change**
- **v1:** every file in [`../v1/`](../v1/) is byte-identical to commit `2fcf871`. `tests/test_final_validation.py::test_original_v1_report_is_unchanged` pins their SHA-256 hashes.
- **Structure and style:** v1's section structure, notation, LaTeX style and figures are kept.
- **Numbers:** every v1 number is kept. The validation reproduced all 48 checked claims from the unrounded outputs (`tables/report_claim_checks.csv`).
- **Experiments:** no model was retrained, no configuration changed, and no test result was used for selection.

**Length**
- **Main report:** 6 body pages plus 1 references page, the same as v1.
- **Supplement:** grows from 2 to 5 pages. No supplement page limit was available to check against; confirm one with the course rules before submission.

**Finding IDs.** C1, M1–M7 and m1–m13 refer to [`report_review.md`](../../final_model_validation/report_review.md).

---

## 1. Main report (`main.tex` → `recommender_distillation_report.pdf`)

| # | Where | What changed | Why | Source of numbers |
|---|---|---|---|---|
| 1 | Abstract, last four sentences | "relative improvements of 2.9% and 4.2%" now reads "2.9% and 4.2% higher … with higher NDCG in all three seeds". A sentence was added: paired 95% intervals over the 954 test users include zero (NDCG −0.8% to +6.8%), so the data are "consistent with a modest benefit but do not establish one". "Exceeds the teacher" became "slightly above the teacher's". The popularity sentence now says the gain is concentrated in popular movies, less-popular retrieval stays below 1% of targets for every model, and coverage narrows from 288 to 185 movies per seed. The closing claim "Distillation improves overall accuracy" was removed. | C1, M2, M3. The v1 wording asserted an improvement that the paired test intervals do not support. | `paired_test_differences.csv` (user-clustered rows); `popularity_summary.csv` |
| 2 | §4 Experimental Setup, ¶1 | Optuna and TPE are now cited. | m8: the methods were uncited. | Akiba et al. 2019; Bergstra et al. 2011 |
| 3 | §4, ¶2 | Added: the student's settings are its baseline, locked by an earlier 51-run Optuna TPE study of the ID-only student. That study's winner was essentially tied with the previous default, and its early leaders lost on new seeds. In this pipeline, no tuned setting beat the baseline after confirmation in either role. The top three seed-0 KD results differ by < 0.001 NDCG, so α and T are weakly determined. A pointer to Supplement §5 was added. | M6, M7. Tuning was asymmetric, and the HPO study that produced the student's configuration was not mentioned. | `reports/ordinary_student_hpo.md`; `final_validation_report.md` §2.4 |
| 4 | §4, metrics paragraph (end) | New sentences: test comparisons are paired on the same 954 users; distilled − ordinary NDCG@10 is the primary comparison; seed-averaged user bootstrap with 10,000 resamples (Efron & Tibshirani cited), a two-stage variant, and a paired sign-flip randomization test for the primary comparison. | M1: v1 had no test-set inference. | `statistics_settings.json` |
| 5 | §5.1, ¶1 | "All neural models exceed the popularity baseline" now gives the size: by 62–68% in NDCG@10. "KD improves … by 2.9%" became "KD's mean NDCG@10 is 2.9% … higher". "The teacher's mean performance need not exceed…" became "A teacher need not outperform the student for distillation to help; whether it helped here is uncertain (Table 3)." | C1, M2. | `paired_test_differences.csv` |
| 6 | §5.1, ¶2 | "Paired test confidence intervals were not computed…" was replaced with the test results: primary NDCG interval [−0.0010, +0.0085] (−0.8% to +6.8%), randomization p = 0.13, Recall interval [−0.0020, +0.0139]. The paragraph says the 2.9%/4.2% gains are not statistically significant, and that the intervals do not show equivalence either (gains up to ~7% remain compatible). Users split 25.3% better / 25.5% worse / 49.3% tied, mostly at zero. The distilled − teacher interval excludes zero only without seed resampling or multiplicity adjustment. v1's validation means are kept; the validation interval details moved to Supplement §3. | C1, M1, M2, m1. | `paired_test_differences.csv` |
| 7 | §5.1, new **Table 3** | A paired test-differences table: distilled − ordinary (NDCG, Recall), distilled − teacher (NDCG, Recall), distilled − popularity (NDCG). Columns are difference, relative difference, 95% CI (users) and 95% CI (seeds + users). Later tables are renumbered (efficiency is now Table 4, popularity Table 5). | M1. This is the central new evidence. Ordinary − teacher is in Supplement Table 4 to save space. | `paired_test_differences.csv`; checked programmatically, 0 mismatches |
| 8 | §5.3, ¶1 | After the learning-curve description, a sentence was added: the post-peak decline "usually signals overfitting", but validation follows training in time with shifted context features, so part of the decline may reflect temporal shift; the splits cannot separate the two. "Consistent with a regularizing effect" became "consistent with, but does not demonstrate". | M5: overfitting was the only explanation offered. | `final_validation_report.md` §3.2 |
| 9 | §5.3, ¶2 (screening) | Added the context shift. The most recent input precedes the target hour by under a day in 66% of training examples, but by ≥ 30 days in 27% of validation and 84% of test queries. 13.9% of test history positions fall in a ≥ 365-day bin never seen in training. "Not leakage", but the context evidence comes from validation and may not carry over. | M4: a new finding not in v1. | `context_feature_shift.csv` |
| 10 | §5.3, ¶3 (IG) | One sentence added: score scales differ between models, so the IG values describe each model separately rather than ranking the models. | m2. | n/a |
| 11 | §5.4, ¶1 | "KD improves head-group NDCG … while slightly reducing less-popular metrics" was replaced with paired results. The gain is concentrated in head targets: head NDCG +0.0080 [+0.0016, +0.0145], less-popular NDCG −0.0003 [−0.0021, +0.0016]. Recommendations shift toward the teacher's: the less-popular share of slots falls by [−1.2, −0.5] percentage points, and coverage is 185 vs 288 movies per seed (teacher 190). v1's retrieval counts (18.3 / 19.0 / 17.0) and the < 0.8% micro-recall statement are kept. | M3: popularity conclusions were incomplete; the diversity loss was not reported. | `popularity_paired.csv`; `popularity_summary.csv` |
| 12 | **Table 5** (was Table 4) | Two columns added: *LP share* (less-popular share of top-10 slots: .000 / .047 / .072 / .063) and *Movies* (distinct movies per seed: 145 / 190 / 288 / 185). The caption defines both. | M3, diversity. | `popularity_summary.csv` |
| 13 | §5.4, limitations ¶ | Three sentences added. Three seeds say little about retraining variability, so intervals mainly reflect user sampling. No ID-only model was evaluated on test, so test accuracy cannot be attributed to the added features. Tuning budgets differed and KD's α and T rest on one seed. | M6, limitations requested in the brief. | n/a |
| 14 | §6 Conclusion | "Improves … by 2.9% and 4.2%" became "raised … by 2.9% and 4.2%", followed by: NDCG was higher in all three seeds, but paired intervals include zero, so the data "suggest rather than establish a benefit". "Exceeds the teacher's" became "slightly above the teacher's". Context evidence is now qualified as "on validation, despite a shift between periods". The less-popular sentence now says the gain lies in popular movies and distillation narrows the recommended movies. | C1, M2, M3, M4. | as above |
| 15 | References | `chen2022` (UnKD) is now the published WSDM 2023 version (pp. 976–984, DOI 10.1145/3539597.3570477). `akiba2019`, `bergstra2011` and `efron1993` were added. | m7, m8. The DOIs were checked against Crossref. | Crossref; dblp |

**Removed for space** (not wrong in v2, just not included):
- The MAC breakdown (m3: 3.11 M of the student's 3.71 M MACs are catalog feature projections). It remains in `final_validation_report.md` §3.5.

**Kept from v1 unchanged** (the validation found these correct):
- the task, data, feature and objective definitions;
- Tables 1, 2 and 4;
- the learning-curve figure;
- the efficiency discussion;
- the screening and IG numbers;
- the validation means;
- the per-seed statements;
- the code link.

## 2. Supplement (`supplementary.tex` → `recommender_distillation_supplementary.pdf`)

| # | Where | What changed | Why |
|---|---|---|---|
| S1 | Preamble | Citation style, URL font and `\bibnumfmt` now match `main.tex`. `placeins` keeps tables inside their sections. A bibliography was added; v1's supplement had no citations. | Formatting consistency |
| S2 | §1 | One parenthesis added: the student settings were locked by the 51-run study (§5). | M7 |
| S3 | §3 | Retitled "Validation and test uncertainty". The v1 validation table is kept. "They do not establish test significance" was removed, because test intervals now exist. A test paragraph was added: NDCG is higher in every seed, but only seed 8's per-seed interval excludes zero ([+0.0007, +0.0133]); p = 0.13; only the popularity-baseline comparisons stay clearly positive after adjustment. | M1 |
| S4 | §3, new **Table 4** | All six paired comparisons × NDCG/Recall. Columns: per-seed differences (seeds 7, 8, 9), the 95% user interval, and Bonferroni-adjusted (99.55%) intervals for the 11 secondary comparisons. Generated as `test_paired.tex`. | M1, multiplicity |
| S5 | §4 | Unchanged (v1 per-seed test table, now Table 5). | n/a |
| S6 | new **§5** Tuning budgets and the earlier student study, **Table 6** | The 51-run HPO: search space, stages, locked winner, its +0.0002 lead over the previous default, and the early leaders that lost on new seeds. How the refactored pipeline then confirmed the baseline (0.1507 → 0.1444 vs 0.1457). The KD α/T spread (0.1471–0.1518, top three within 0.001 vs SD 0.0018). Runs per role: 28 / 23 (+51) / 11. | M6, M7; brief item 5 |
| S7 | new **§6** Popularity groups and recommendation diversity, **Table 7** | Paired head and less-popular NDCG/Recall and less-popular share, for distilled − ordinary and distilled − teacher. Coverage 185 / 288 / 190 / 145. Teacher overlap 0.575 → 0.748. The teacher-pull mechanism is labeled "consistent with … but we did not test". Generated as `popularity_paired.tex`. | M3; brief items 2–3 |
| S8 | new **§7** Temporal shift in context features, **Table 8** | Recency of the most recent input by split. The ≥ 365-day bin is unseen in training; the students' embedding for it is exactly zero, while the teacher's keeps its random initialization. Not leakage; a possible alternative explanation for the validation decline. Generated as `context_shift.tex`. | M4, M5; brief item 4 |
| S9 | new **§8** Per-user outcomes and case studies, **Table 9** | Selection rules, scenario counts (A 66, B 32, C 447, C* 432, D1 24, D2 66, D3 46). Cases: C*-1 (failure); A-2 vs B-2 (mirror cases: *Almost Famous* vs *Annie Hall*); group-B teacher 0.15 vs ordinary 0.34. Per-user instability: seed correlations 0.14–0.39; 60 users gain and 41 lose in all seeds, vs about 9 and 6 expected under independence. Explanations are labeled untested. | Brief item 6 |

**Privacy:** cases are pseudonymised and give only target titles. There are no user IDs, timestamps, histories, or age, occupation, gender or ZIP values.

## 3. Statistical claims: how they are labeled

| Type | Examples in v2 |
|---|---|
| **Statistically supported** (95% interval excludes zero) | Every neural model beats popularity (also after Bonferroni). Distilled − ordinary **head** NDCG and Recall. The fall in less-popular share. |
| **Not supported** (interval includes zero) | Distilled − ordinary overall NDCG (primary) and Recall. Distilled − teacher under two-stage or adjusted intervals. Ordinary − teacher. All less-popular differences. |
| **Descriptive** (no interval) | Coverage 288 → 185. Teacher overlap 0.575 → 0.748. Per-seed means. Training-time differences. |
| **Hypothesis** (explicitly untested) | Teacher pull toward recent, popular releases. Temporal shift as a cause of the validation decline. Context benefit carrying over to test. |

No interval that includes zero is described as showing equivalence.

## 4. Build and verification

- **Compiled with** TeX Live 2025 pdfLaTeX + BibTeX: `main` 7 pages, `supplementary` 5 pages.
- **Logs:** no errors, no overfull boxes, no undefined references or citations, no BibTeX warnings.
- **Visual check:** every page of both PDFs was rendered and inspected.
- **Supplement tables 4, 7 and 8:**
  - generated by `python -m experiments.final_validation.report_v2_tables` from the committed validation CSVs;
  - `test_v2_supplement_tables_regenerate_from_validation_outputs` checks that they regenerate identically.
- **Main Table 3:** compared programmatically with `paired_test_differences.csv`; 0 mismatches.
- **v1 integrity:** checked by hash; identical.

## 5. Open items for the team (not changed in v2)

1. **Contributions paragraph.** It was not added, because Yuqian Wang's role is unknown. A draft is in `suggested_report_revisions.md` §10.
2. **AI-assistance statement.** It still names ChatGPT only. The validation and the v2 revision used another AI assistant. The team should list every assistant used before submission (finding m9).
3. **Supplement length.** Check the course limit; §8 (case studies) can be shortened first if needed.
4. **MAC breakdown** (m3). Omitted for space; add it if room is found.
