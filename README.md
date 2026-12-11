# Knowledge Distillation for Movie Recommendation

ECE 661 Team 22. Train and compare a SASRec teacher, an ordinary student, and a distilled student on MovieLens 1M.

## Run the notebooks

The notebooks include outputs from the completed experiment. For a new run, select a GPU runtime in Colab and set `BRANCH` and a new `RUN_NAME` in each notebook. Use the same settings and Google Drive folder throughout.

1. **[01_load_transform_data](notebooks/01_load_transform_data.ipynb):** load MovieLens, create the time splits, verify the data, and prepare the features.
2. **[02_teacher_model](notebooks/02_teacher_model.ipynb):** compare teacher architectures and features, tune the training settings, and save the selected models.
3. **[03_student_model](notebooks/03_student_model.ipynb):** select the ordinary student’s features and settings, then train its final models.
4. **[04_KD_student_model](notebooks/04_KD_student_model.ipynb):** train the student with teacher supervision and tune alpha and temperature.
5. **[05_evaluation](notebooks/05_evaluation.ipynb):** compare the saved models and export metrics and figures. Enable per-user analysis or Integrated Gradients for a closer look. Afterward, use the [final evaluation analysis](src/evaluation/final_validation/README.md) for artifact audits, paired test statistics, and final figures.

Use validation results to select settings. Run the final test evaluation once after selection is complete.

After Colab, share the executed notebooks, selected settings, epoch logs, and evaluation outputs for review. Keep the checkpoints on Drive.

## Prediction task

Split ratings by global time into training, validation, and test windows, aligned to UTC hours. Ratings of 4 or 5 are positive. Each example predicts the movies a user will rate positively during a target hour, using their earlier positive ratings. Ranking excludes every movie rated before that hour.

The training catalog contains movies with at least one positive training rating. Training examples start after each user’s first positive hour. Validation and test each use the first eligible hour per user: the user needs at least five positive training ratings and an unseen positive target in the catalog. Head movies are the top 20% of catalog items by training positive count.

## Code and settings

| Location | Purpose |
| --- | --- |
| `src/data/` | Load ratings, create splits and masks, and verify the data |
| [`src/feature/`](src/feature/README.md) | Prepare features; document each variable |
| [`src/training/`](src/training/README.md) | Build models, tune settings, and save checkpoints |
| `src/evaluation/` | Calculate metrics, create figures, and explain predictions |
| [`src/evaluation/final_validation/`](src/evaluation/final_validation/README.md) | Audit final artifacts and analyze the locked test results |
| `configs/` | Set architectures, search budgets, hyperparameters, and seeds |
| `tests/` | Check the implementation with synthetic examples |
| `reports/` | Existing team reports and results |

The teacher and ordinary student select their feature groups independently. The distilled student uses the ordinary student’s selected architecture, features, and optimizer settings. Its loss is:

`alpha * hard_loss + (1-alpha) * temperature² * KL(teacher || student)`

Alpha controls the observed-target loss; 1 − alpha controls teacher supervision. All three models use matching final seeds, and each KD run uses the teacher with that seed.

## Local use

Run from the repository root with Python 3.10+:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.data.prepare_data --help
python -m src.data.verify_outputs --help
python -m src.training.tuning --help
python -m src.evaluation.workflow --help
```

Local runs save to `outputs/`; Colab runs save to the configured Drive folder. Keep each run’s settings, logs, and checkpoints together. Use a new run folder when changing settings. Completed matching runs are reused; interrupted fits restart from the beginning in a new folder.

Evaluation saves per-seed metrics, mean and standard-deviation tables, training costs, and basic figures. Add `--analysis` for per-user statistics and case studies. Enable Integrated Gradients in notebook 05.

Download the official [MovieLens 1M release](https://grouplens.org/datasets/movielens/1m/). Raw data and generated checkpoints are excluded from Git. Existing team reports remain in `reports/`; our earlier exploratory files are stored locally outside the repository.

## Final results and reports

The [version-2 report and supplement](reports/project_report/v2/) incorporate the [final-model validation](reports/final_model_validation/final_validation_report.md), including paired test statistics and feature audits. [Version 1](reports/project_report/v1/) remains available for reference.

Across seeds 7–9, KD has 2.9% higher mean test NDCG@10 and 4.2% higher Recall@10 than the ordinary student. The paired 95% test intervals include zero for both differences, so these are observed mean gains rather than established improvements. All neural models exceed the popularity baseline; less-popular retrieval remains weak. See the [statistical analysis](reports/final_model_validation/statistical_analysis.md) for the uncertainty estimates.

The final-analysis commands read a local copy of the saved Drive artifacts and write new outputs under `outputs/final_validation/`. The repository includes the team's published reports and aggregate tables; checkpoints and per-user prediction exports remain in the run folder.
