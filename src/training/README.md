# Training

Notebooks 02–04 use the same tuning workflow. Run commands from the repository root.

## Files

| File | Purpose |
| --- | --- |
| `model.py` | SASRec embeddings, attention blocks, and architecture presets |
| `feature_model.py` | Add movie, user, and context features to SASRec |
| `factory.py` | Build models and load saved checkpoints |
| `data.py` | Batch histories, targets, features, and exclusion masks |
| `loss.py` | Calculate ordinary and KD training losses |
| `train.py` | Train one model, apply early stopping, and save logs and checkpoints |
| `tuning.py` | Run model selection and final training |
| `validation_metric.py` | Calculate validation metrics and run the metric check |
| `popularity_baseline.py` | Independently calculate popularity metrics for that check |

## Tuning steps

1. `screen`: compare architectures and feature groups using baseline settings.
2. `tune`: search the shortlisted models’ hyperparameters.
3. `confirm`: compare candidates on the confirmation seeds using mean validation NDCG@10.
4. `lock`: save the selected settings in `selected_config.json`.
5. `final`: train the selected configuration on the final seeds and save `final_runs.json`.

Use `all` to run the full sequence. Edit the search settings in `configs/` before starting.

The teacher and ordinary student select their features independently. KD loads their selections and uses the ordinary student’s architecture, features, and optimizer settings. It trains against a frozen teacher with the matching seed and searches alpha and temperature.

```bash
python -m src.training.tuning screen --config configs/student.json \
  --data-dir outputs/workflow/example/processed \
  --feature-dir outputs/workflow/example/features \
  --output-dir outputs/workflow/example/runs/student --device cpu
```

Use the same arguments for later stages. KD also takes `--teacher-lock` and `--student-lock`, pointing to the saved selections. The tuner checks validation metrics before training and saves the best validation checkpoint.

## Loss and saved runs

Ordinary training averages the target losses within each hour, then averages across examples. KD combines that loss with teacher supervision:

`alpha * hard_loss + (1 - alpha) * temperature² * KL(teacher || student)`

Keep settings, checkpoints, and logs in the same run folder. Completed matching runs are reused. Start an interrupted fit in a new folder. Feature inputs use the last 50 positive movies.
