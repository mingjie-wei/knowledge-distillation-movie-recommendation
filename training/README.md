# Training guide

How to train the three models (teacher, ordinary student, distilled student), on your own
computer or on Google Colab. Run every command from the **repo root**.

## The three models

| Model | Size | Who | Due | Command |
|---|---|---|---|---|
| Teacher | 2 blocks, 128 features (~650k parameters) | Mingjie | 11/29 | `--model teacher` |
| Ordinary student | 1 block, 32 features (~119k parameters) | Farnoosh | 12/1 | `--model student` |
| Distilled student | same as the student, also learns from the teacher | Yuqian | 12/3 | `--model student --teacher <teacher .pt>` |

**Order:** the teacher and the ordinary student need only the data, so they can be trained at the
same time. The distilled student needs the **finished teacher**. Member 3's official evaluation
(test set, head / less-popular breakdown, efficiency) runs last, on the saved `.pt` files. The
evaluation code can be written in parallel.

**Use the test set only once, at the end.** All choices (best epoch, α, T, dropout, ...) are made
with **validation NDCG@10**, which is what `train.py` does. Don't change settings after looking at
test results.

## Commands

```bash
python -m training.train --model teacher --seed 0
python -m training.train --model student --seed 0
python -m training.train --model student --seed 0 \
    --teacher training/checkpoints/teacher_L50_seed0.pt --kd-alpha 0.5 --kd-temperature 2
python -m training.train --model student --seed 0 --L 100     # optional history-length ablation
```

Run each model with `--seed 0`, `--seed 1` and `--seed 2`. For the L = 100 ablation, the teacher
must also be trained with `--L 100`.

| Option | Default | Meaning |
|---|---|---|
| `--model` | (required) | `teacher` or `student` |
| `--seed` | 0 | random seed |
| `--L` | 50 | history length, 50 or 100 |
| `--epochs` | 200 | maximum epochs (early stopping usually ends sooner) |
| `--patience` | 10 | stop after this many epochs without a better validation NDCG@10 |
| `--batch-size` | 128 | |
| `--lr` | 0.001 | learning rate |
| `--dropout` | 0.2 | |
| `--weight-decay` | 0 | |
| `--device` | auto | `auto` picks cuda, then mps, then cpu |
| `--checkpoint-dir` | `training/checkpoints` | where models and logs are saved (use Drive on Colab) |
| `--teacher` | none | a saved teacher `.pt`; trains a distilled student |
| `--kd-alpha` | 0.5 | weight on the true targets: 1 = ordinary student, 0 = teacher only |
| `--kd-temperature` | 2 | T: softens both score lists |
| `--skip-check` | off | skip the validation self-check that runs before training |

### What happens in a run
1. **Self-check** (a few seconds): the popularity baseline is scored two ways and must match
   (Recall@10 0.0564, NDCG@10 0.0791). If not, the run stops before training.
2. Each epoch: train on all 10,532 examples, then score the validation set.
3. If validation NDCG@10 is the best so far, the model is saved.
4. Stop when NDCG@10 has not improved for `--patience` epochs.

### Distillation in short
`loss = alpha * hard + (1 - alpha) * T^2 * KL(teacher || student)`

- **hard**: the normal loss on the true movies of the target hour.
- **soft**: how far the student's chances are from the teacher's. Both models hide the same
  already-rated movies; the teacher is frozen (never trained).
- With the defaults the soft part is small, so also try smaller α (0.1-0.3) and larger T (4).
  Pick the setting with the best validation NDCG@10.

## Output

In `--checkpoint-dir`, each run writes two files named after its settings, e.g.
`distilled_student_L50_seed0_a0.5_T2`:

| File | Contents | Updated |
|---|---|---|
| `{name}.pt` | the best model: weights + the settings needed to rebuild it | when validation NDCG@10 improves |
| `{name}.json` | every epoch: train loss (hard / soft parts when distilling), validation Recall@10 / NDCG@10, time | after every epoch |

Load a saved model:
```python
from training.train import load_model
model = load_model("training/checkpoints/teacher_L50_seed0.pt", "cpu")   # or "cuda"
```

Checkpoints are git-ignored: **never push them**. Share them through Google Drive.

## Running on Google Colab

The repo is private and the MovieLens data must not be pushed, so Colab gets the code from
GitHub with a token and the data from your Google Drive.

### One-time setup
1. **GitHub token**: github.com → profile picture → Settings → Developer settings → Personal access
   tokens → **Tokens (classic)** → Generate new token (classic). Tick only **`repo`**, set an
   expiration (e.g. 30 days), copy it. Use the classic type: fine-grained tokens usually cannot open
   a repo owned by another person. Each teammate makes their own; never share tokens.
2. **Save it in Colab**: open a notebook → 🔑 **Secrets** (left sidebar) → Add new secret, name
   `GITHUB_TOKEN`, paste the token, turn on **Notebook access**. Never type the token into a cell.
3. **Data**: upload `ml-1m.zip` to Google Drive as `My Drive/kd/ml-1m.zip`.

### Every session
Runtime → Change runtime type → **T4 GPU**. Then run these cells in order.

```python
# Cell 1: connect Google Drive
from google.colab import drive
drive.mount('/content/drive')
```

```python
# Cell 2: get the code and prepare the data (about a minute)
from google.colab import userdata
token = userdata.get('GITHUB_TOKEN')
!git clone https://{token}@github.com/mingjie-wei/knowledge-distillation-movie-recommendation.git
%cd knowledge-distillation-movie-recommendation
!python scripts/prepare_data.py --source /content/drive/MyDrive/kd/ml-1m.zip
```

```python
# Cell 3: train (change --model / --seed / --teacher for your run)
!python -m training.train --model teacher --seed 0 \
    --checkpoint-dir /content/drive/MyDrive/kd/checkpoints
```

Distilled student (the teacher file must be in your Drive folder):
```python
!python -m training.train --model student --seed 0 \
    --teacher /content/drive/MyDrive/kd/checkpoints/teacher_L50_seed0.pt \
    --kd-alpha 0.5 --kd-temperature 2 \
    --checkpoint-dir /content/drive/MyDrive/kd/checkpoints
```

Check what was saved:
```python
!ls -lh /content/drive/MyDrive/kd/checkpoints
```

### Good to know
- **Always pass `--checkpoint-dir` on Drive.** Without it, models go to Colab's temporary disk and
  are lost when the session ends.
- **Colab uses the code on GitHub**, so push changes before running. Inside the repo folder,
  `!git pull` gets newer code without restarting.
- **If Colab disconnects**, the best model so far and the log are already in Drive. A run cannot
  resume: rerunning the same command starts at epoch 1 and **overwrites** that run's files, so
  rename them first if you want to keep them.
- **Sharing the teacher**: Mingjie shares `teacher_L50_seed0.pt` (Drive folder or file). Put it in
  your `My Drive/kd/checkpoints/` for `--teacher`.

### Common errors
| Error | Fix |
|---|---|
| `MovieLens source not found: .../ml-1m.zip` | The zip is not at that path. Find it with `!find /content/drive/MyDrive -maxdepth 4 -iname "*ml-1m*"` and pass that path to `--source` (in quotes if it has spaces). |
| `git clone` asks for a password / `Authentication failed` | The token is missing, expired or lacks the `repo` box; check the Secret is named `GITHUB_TOKEN` with Notebook access on. |
| `destination path ... already exists` | The repo is already cloned in this session; skip the clone, run `%cd knowledge-distillation-movie-recommendation`. |
| `self-check FAILED: not training` | Rerun `prepare_data.py`, then `python -m training.validation_metric`, and tell the team. |
| `teacher was trained with L=...` | The teacher and the student must use the same `--L`. |

## Files

```
training/data.py                 shuffled training batches + exclusion masks (from SeenIndex)
training/model.py                one configurable SASRec (teacher / student sizes); Log-Q hook off by default
training/loss.py                 bundle loss + distillation loss
training/train.py                training loop: self-check, early stopping on validation NDCG@10, saving
training/validation_metric.py    validation Recall@10 / NDCG@10, for model selection only
training/popularity_baseline.py  step-by-step popularity baseline used by the self-check
training/checkpoints/            saved models and logs (git-ignored)
```
