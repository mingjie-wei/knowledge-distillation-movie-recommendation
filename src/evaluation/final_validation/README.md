# Final evaluation analysis

Use these commands after notebook 05 to audit the saved artifacts and analyze the locked test results. They do not train or select models. Keep the same final checkpoints and settings.

| Module | Purpose |
| --- | --- |
| `audit_features` | Independently reconstruct historical features from raw MovieLens and check for mismatches |
| `verify_artifacts` | Check configuration locks, checkpoint hashes, seed matching, and recorded training code |
| `final_statistics` | Calculate paired test intervals, popularity metrics, and numerical report checks |
| `case_studies_final` | Produce representative examples and pseudonymised public tables |
| `final_figures` | Plot the saved statistical and case-study tables |
| `report_v2_tables` | Rebuild the three LaTeX tables for the version-2 report from committed results |

## Run sequence

Run from the repository root. Set `RUN_ROOT` to a local copy of the completed Drive run and `RAW_ZIP` to the MovieLens archive. `OUT` holds new analysis outputs; committed reports remain historical snapshots.

```bash
RUN_ROOT='/path/to/refactored_v1'
RAW_ZIP='/path/to/ml-1m.zip'
OUT='outputs/final_validation'
mkdir -p "$OUT"

python -m src.evaluation.final_validation.audit_features \
  --source "$RAW_ZIP" --processed "$RUN_ROOT/processed" \
  --features "$RUN_ROOT/features" --output "$OUT/feature_audit.json"

python -m src.evaluation.final_validation.verify_artifacts \
  --run-root "$RUN_ROOT/runs" --repo . --output "$OUT/artifact_verification.json"
```

Both audits return a failing exit status when their checks fail. The artifact verifier targets the reported experiment (seeds 7–9 and its recorded parameter counts). It checks the training files recorded by the tuner, not every file in the repository. Add `--drive-index /path/to/drive_index.json` to inspect recorded Drive modification times; these timestamps support the recorded artifact order, not proof of all earlier test access.

For a local Drive copy, create `outputs/final_validation/selection_local.json` from the saved `evaluation/test_final/selection.json`, updating checkpoint and feature paths to the local copy. Keep the selected models and seeds unchanged. The following command scores the fixed checkpoints to export per-user predictions and checks them against the saved test metrics; it is additional analysis of the completed test evaluation.

```bash
python -m src.evaluation.per_user_analysis \
  --checkpoint-dir "$RUN_ROOT/runs" --config "$OUT/selection_local.json" \
  --data-dir "$RUN_ROOT/processed" --reference-dir "$RUN_ROOT/evaluation/test_final" \
  --output-dir "$OUT/per_user" --device cpu --split test --allow-test --seeds 7 8 9

python -m src.evaluation.final_validation.final_statistics \
  --analysis-dir "$OUT/per_user" --test-eval "$RUN_ROOT/evaluation/test_final" \
  --val-eval "$RUN_ROOT/evaluation/val_v1" --catalog "$RUN_ROOT/processed/catalog.csv" \
  --output-dir "$OUT/tables"

python -m src.evaluation.final_validation.case_studies_final \
  --analysis-dir "$OUT/per_user" --features "$RUN_ROOT/features" \
  --catalog "$RUN_ROOT/processed/catalog.csv" --output-dir "$OUT/tables" \
  --private-dir "$OUT/private"

python -m src.evaluation.final_validation.final_figures \
  --tables "$OUT/tables" --analysis-dir "$OUT/per_user" --output "$OUT/figures"
```

The optional `--id-only-val reports/ordinary_student_hpo/tables/final_seed_results.csv` adds the historical ID-only comparison. That comparison uses different execution conditions and is descriptive.

## Reports

- [Final-model validation](../../../reports/final_model_validation/final_validation_report.md): saved audits, statistics, case studies, and figures.
- [Current project report (v3)](../../../reports/project_report/v3/): revised report, supplement, and LaTeX source.
- [Project report v2](../../../reports/project_report/v2/): earlier report with generated statistical tables.
- Regenerate the version-2 LaTeX tables with `python -m src.evaluation.final_validation.report_v2_tables`. This writes into the version-2 report folder.

The archived reports and `reproducibility.json` retain their original `experiments.final_validation` commands. For the current checkout, replace that module prefix with `src.evaluation.final_validation`. Their recorded results and source revision are unchanged.
