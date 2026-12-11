# Revision notes

## Follow-up typography pass — 11 December 2026

- Verified all twenty-five table captions: five in the main report and twenty in the supplement. Table S10's caption was already above its table in both the preceding source and rendered PDF; no caption move was needed.
- Shortened the main report's repository lead-in to `Code.`. The full clickable GitHub URL now fits on one line, without splitting `recommendation`. The source already loaded `xurl`.
- Changed the three bold lead-ins in Section 5.5 from colons to periods.
- Protected the two components of the Table S20 path against mid-word wrapping and inserted a line break after `reports/final_model_validation/`, before `reproducibility.json`.
- Recompiled both documents. Page counts remain seven for the main report (six body pages plus references) and ten for the supplement. Compared with the preceding PDFs, extracted text changes only on main page 6 and supplement page 10. Those pages and supplement page 5 were visually rechecked. There are no overfull boxes or undefined references.

### Optional figure redesign

The current learning-curve figure is retained. The repository includes its raster export and plotting code, but the original nine final-run epoch histories remain in the separate run artifacts. The earlier HPO epoch CSV describes a different experiment and cannot reproduce this figure. A faithful three-role-color redesign needs these JSON files relative to the original run root:

- `teacher/runs/f82ad138659bb842/seed{7,8,9}/teacher.json`
- `student/runs/932b192f6ed468f8/seed{7,8,9}/student.json`
- `kd/runs/6dafa5c19aa514b7/seed{7,8,9}/kd.json`

Each log supplies the `epochs` array with `epoch`, `train_loss`, and `val_ndcg@10`. The intended rendering would use one color per role and solid/dashed/dotted lines for seeds 7/8/9, with separate model and seed legends. No checkpoint files or retraining are needed for that change.

### Repository license check

The live default-branch root and repository metadata were checked on 11 December 2026. No root `LICENSE` file was present, and GitHub's license metadata was null. The course guidelines recommend an open-source license rather than state a mandatory requirement. This document-only typography pass does not choose a license on the team's behalf.

Checked repository: <https://github.com/mingjie-wei/knowledge-distillation-movie-recommendation>

## Editorial and layout decisions

The revision preserves the uploaded drafts' direct voice, three research questions, experiment-workflow table, structured Results section, and limitations bullets. It restores the project's original NeurIPS paper template and fits the main report into six body pages plus a separate reference page. Repeated numerical detail was moved into the supplement rather than reducing the main body font or changing the template margins.

Section 4 presents the selection protocol, metrics, uncertainty procedure, and timing scope. Section 5 presents accuracy, efficiency, feature and learning behavior, popularity, and limitations. Tables carry parallel comparisons; prose explains the interpretation and uncertainty. The report retains five tables and the existing learning-curve figure.

The supplement has seven sections and twenty tables:

1. Data construction, eligibility, and implementation verification.
2. Architectures, feature groups, and complete teacher/student screening.
3. Hyperparameter selection, confirmation, distillation settings, and development history.
4. Final validation/test results, seed-level results, and uncertainty analyses.
5. Learning dynamics, temporal shift, and attribution diagnostics.
6. Popularity metrics, user groups, and concrete cases.
7. Efficiency-measurement scope, environment information, and repository map.

## Factual and interpretive corrections

- The historical-feature audit checked **476,561** sequence positions: 412,343 training, 21,717 validation, and 42,501 test. The earlier review's value of 474,561 was an arithmetic error.
- The ordinary student's reported workflow has **22 distinct fits**. Its eight TPE trials include two cached screening fits, so only six additional fits belong in that stage. The earlier 51-run study is reported separately.
- The complete teacher screening includes the larger 256-dimensional architecture, rather than showing only the selected 128-dimensional architecture. The earlier weight-decay grid includes the missing `5e-4` candidate.
- Distillation improves the reported mean NDCG@10 by 2.9% and Recall@10 by 4.2% over the ordinary student, while the paired uncertainty intervals include zero. The text therefore describes a modest observed improvement without claiming that a reliable gain has been established.
- The roughly 78% reduction is a parameter-count comparison with the teacher. MAC reduction, checkpoint-file reduction, and measured latency are reported separately.
- The small measured latency difference between the two student variants is not presented as an inherent inference cost of distillation.
- Popularity conclusions distinguish macro query-level metrics from micro target-level recall. Explanations of their different directions are framed as possibilities rather than an unverified decomposition.
- Case selection uses a seed-averaged NDCG gap of at least 0.10 together with a direction check in at least two of three seeds. The text does not claim a 0.10 gap in every seed or preregistration before test inspection.
- Case ranks and per-seed values were aligned with the saved case artifacts, including the A-2 third-seed reversal and the B-2 distilled student's zero NDCG values.
- The temporal order of model locking, test scoring, and later audits is explicit. Audits verify completed artifacts; they are not described as having preceded model selection.
- The reproducibility section distinguishes the audit environment from the Colab training environment and the reviewed repository snapshot from the historical training code hash.
- Editorial placeholders were removed. Optional diagnostic values absent from the available artifacts were not invented.

## Main evidence locations

Paths below are relative to the repository at commit `a68ec5e41802c8c5ddb2f84a277d762ea9b8fd00`.

- `outputs/processed/manifest.json`: data splits, supervised examples, and query counts.
- `reports/final_model_validation/tables/final_test_metrics_summary.csv`: main model comparisons.
- `reports/final_model_validation/tables/paired_test_differences.csv`: paired differences and uncertainty.
- `reports/final_model_validation/tables/per_user_test_stats/stats_seed_consistency.csv`: seed consistency and user-level win/loss/tie summaries.
- `reports/final_model_validation/tables/popularity_summary.csv`: popularity and coverage results.
- `reports/final_model_validation/tables/case_studies_test.csv`: representative cases and seed-level outcomes.
- `reports/final_model_validation/tables/audits/data_verification.md`: 59 data/protocol checks.
- `reports/final_model_validation/tables/audits/feature_audit.json`: historical-feature audit counts and results.
- `reports/final_model_validation/tables/audits/artifact_verification.json`: 64 final-artifact checks.

The supplementary document provides the fuller repository map and additional source details.

## Validation of this revision

Both documents compile successfully. The rendered PDFs were inspected across all seventeen pages. The main report has six body pages and one reference page; the supplement has ten pages. Compilation reported no overfull boxes, missing glyphs, or undefined references. All source files and the required figure and style are included in the source package.

This was a document revision and artifact review, not a new experimental run. The remote repository and the uploaded originals were not changed.
