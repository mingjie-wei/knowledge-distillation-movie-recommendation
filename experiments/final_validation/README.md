# Final-model validation scripts

These scripts are read-only: they do not train, tune or select models. Each one writes into `reports/final_model_validation/`. The exact commands are in `reports/final_model_validation/reproducibility.json`.

| Script | Purpose |
|---|---|
| `audit_features.py` | Recompute every packed feature value from raw MovieLens (independent of `src.feature`) and count leakage violations |
| `verify_artifacts.py` | Check locks, final runs, checkpoint hashes and specs, seed separation, KD/student identity, code hash, test-after-lock order |
| `final_statistics.py` | Paired test statistics (reusing `src.evaluation.statistical_analysis`), popularity analysis, report-claim checks |
| `case_studies_final.py` | Rule-based, pseudonymised test case studies (reusing `src.evaluation.case_studies`) |
| `final_figures.py` | Figures 1–7 (PNG + PDF) |

Inputs: a local copy of the team Drive folder `ECE_661_Project/refactored_v1` and the raw `ml-1m.zip`. Neither is in Git.
