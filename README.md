# Knowledge Distillation for Movie Recommendation

ECE 661 Team 22. We study knowledge distillation for compact movie recommendation by comparing a SASRec teacher, an ordinary student, and a distilled student on MovieLens 1M.

## Motivation and task

Movie recommendation models use a user’s past preferences to suggest movies they may like. Our goal is to build a compact recommender that maintains useful recommendation accuracy while requiring less memory and computation.

We investigate whether **knowledge distillation can improve a small model without increasing its size at inference time**. During training, a larger teacher provides predicted movie preferences alongside the observed ratings. We compare this distilled student with an ordinary student of the same architecture trained only on observed ratings. This comparison tests whether teacher guidance adds value beyond training a small model directly. We also examine whether any gains extend to less-popular movies.

Using MovieLens 1M, each model recommends ten previously unrated movies based on a user’s earlier positive ratings. We evaluate whether those recommendations retrieve the movies the user rates positively during a later target hour. We compare recommendation accuracy, model size, and inference latency.

## Final results

The distilled student combines a compact model with higher average test accuracy than the ordinary student. It uses **154,040 parameters**, approximately **78% fewer than the teacher**. Across seeds 7–9, it achieved mean test NDCG@10 of **0.1295** and Recall@10 of **0.1460**, compared with **0.1258** and **0.1401** for the ordinary student—relative gains of **2.9%** and **4.2%**.

All three neural models outperform the popularity baseline overall. The paired 95% confidence intervals for the KD–ordinary student differences include zero, so the observed gains are not statistically conclusive. Less-popular movie retrieval remains a challenge: distillation does not improve it over the ordinary student.

- [Final report (PDF)](reports/project_report/v3/ECE661_Team22_Report.pdf)
- [Supplementary material (PDF)](reports/project_report/v3/ECE661_Team22_Supplementary.pdf)
- [LaTeX source and build instructions](reports/project_report/v3/latex/README.md)
- [Supporting audits and statistical analysis](reports/final_model_validation/final_validation_report.md)

## Run the notebooks

The notebooks include outputs from the completed experiment. For a new run, select a GPU runtime in Colab and set `BRANCH` and a new `RUN_NAME` in each notebook. Use the same settings and Google Drive folder throughout.

1. **[01_load_transform_data](notebooks/01_load_transform_data.ipynb):** load MovieLens, create the time splits, verify the data, and prepare the features.
2. **[02_teacher_model](notebooks/02_teacher_model.ipynb):** compare teacher architectures and features, tune the training settings, and save the selected models.
3. **[03_student_model](notebooks/03_student_model.ipynb):** select the ordinary student’s features and settings, then train its final models.
4. **[04_KD_student_model](notebooks/04_KD_student_model.ipynb):** train the student with teacher supervision and tune alpha and temperature.
5. **[05_evaluation](notebooks/05_evaluation.ipynb):** compare the saved models and export metrics and figures. Enable per-user analysis or Integrated Gradients for a closer look. Afterward, use the [final evaluation analysis](src/evaluation/final_validation/README.md) for artifact audits, paired test statistics, and final figures.

Use validation results to select settings. Run the final test evaluation once after selection is complete.

After Colab, share the executed notebooks, selected settings, epoch logs, and evaluation outputs for review. Keep the checkpoints on Drive.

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
| `reports/` | Project reports and supporting results |

We select feature groups independently for the teacher and ordinary student using validation results. The distilled student uses the ordinary student’s selected architecture, features, and optimizer settings. Its loss is:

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

Download the official [MovieLens 1M release](https://grouplens.org/datasets/movielens/1m/). Raw data and generated checkpoints are excluded from Git. Project reports and supporting results are available in `reports/`.
