"""Shared training loop for the teacher, the ordinary student and the distilled student.

First, a quick self-check of the validation scoring (validation_metric.self_check;
skip with --skip-check). Then every epoch:
  1. train on all 10,532 examples in shuffled batches (src/training/data.py)
  2. score the validation set (src/training/validation_metric.py)
  3. if validation NDCG@10 is the best so far, save the model
  4. stop when NDCG@10 has not improved for `patience` epochs

NDCG@10 picks the best epoch because it is the project's primary metric (proposal).

Examples, run from the repo root:
    python -m src.training.train --model teacher --seed 0
    python -m src.training.train --model student --seed 0
    python -m src.training.train --model student --seed 0 --L 100      # optional ablation

Distilled student (same size as the student, also learns from a saved teacher):
    python -m src.training.train --model student --seed 0 \
        --teacher outputs/checkpoints/teacher_L50_seed0.pt --kd-alpha 0.5 --kd-temperature 2

On Google Colab, save to Google Drive so models survive the session ending:
    python -m src.training.train --model teacher --checkpoint-dir /content/drive/MyDrive/kd_checkpoints

Output, in outputs/checkpoints/ (git-ignored) or the folder given by --checkpoint-dir:
    {name}.pt        best model: weights + the settings needed to rebuild it
    {name}.json      one line per epoch: train loss (and its hard / soft parts when
                     distilling), validation Recall/NDCG, time
Load a saved model anywhere with:  model = load_model("outputs/checkpoints/teacher_L50_seed0.pt")
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.training.data import TrainingData, make_train_loader
from src.training.loss import bundle_loss, distillation_loss
from src.training.model import SASRec, STUDENT_CONFIG, TEACHER_CONFIG, TEACHER_LARGE_CONFIG, count_parameters
from src.training.validation_metric import ValidationSet, evaluate, self_check

CHECKPOINT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "checkpoints"
MODEL_CONFIGS = {"teacher": TEACHER_CONFIG, "teacher_large": TEACHER_LARGE_CONFIG, "student": STUDENT_CONFIG}


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def hard_loss(model, batch, device):
    """Ordinary training loss: the bundle loss on the true targets only."""
    scores = model(batch["history"].to(device))
    return bundle_loss(scores, batch["targets"].to(device), batch["target_mask"].to(device),
                       batch["exclusion_mask"].to(device))


def make_distillation_loss(teacher: SASRec, alpha: float, temperature: float):
    """Loss function for the distilled student. The teacher is frozen: eval mode
    (no dropout) and no gradient, so only the student learns."""
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    def loss_fn(model, batch, device):
        history = batch["history"].to(device)
        with torch.no_grad():
            teacher_scores = teacher(history)
        return distillation_loss(model(history), teacher_scores, batch["targets"].to(device),
                                 batch["target_mask"].to(device),
                                 batch["exclusion_mask"].to(device),
                                 alpha=alpha, temperature=temperature)
    return loss_fn


def save_model(model: SASRec, path: Path, model_kwargs: dict, extra: dict) -> None:
    payload = {"model_kwargs": model_kwargs, "state_dict": model.state_dict(), **extra}
    if hasattr(model, 'model_spec'):
        payload['model_spec'] = model.model_spec
    torch.save(payload, path)


def load_model(path: Path | str, device: str | torch.device = "cpu") -> SASRec:
    """Rebuild a saved SASRec from its .pt file, ready for scoring (eval mode)."""
    checkpoint = torch.load(path, map_location=device)
    from src.training.factory import from_checkpoint
    return from_checkpoint(checkpoint, device)


def train(model: SASRec, data: TrainingData, val: ValidationSet, name: str, model_kwargs: dict,
          loss_fn=hard_loss, seed: int = 0, epochs: int = 200, patience: int = 10,
          batch_size: int = 128, lr: float = 1e-3, weight_decay: float = 0.0,
          device: torch.device = torch.device("cpu"),
          checkpoint_dir: Path | str = CHECKPOINT_DIR) -> dict:
    """Train with early stopping on validation NDCG@10. Returns the best epoch's results.

    loss_fn(model, batch, device) -> scalar loss, or (loss, {part: number}) to also log
    the loss parts. The default is the hard-target bundle loss; the distilled student
    passes make_distillation_loss(...), which also uses the teacher.
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{name}.pt"
    log_path = checkpoint_dir / f"{name}.json"

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = make_train_loader(data, batch_size=batch_size, seed=seed)
    score_fn = lambda histories: model(histories)

    print(f"{name}: {count_parameters(model):,} parameters, device {device}")
    best = {"ndcg@10": -1.0, "epoch": 0}
    epochs_without_improvement = 0
    log = []

    for epoch in range(1, epochs + 1):
        # 1. Train for one epoch.
        model.train()
        start = time.time()
        total_loss, num_batches = 0.0, 0
        part_sums = {}
        for batch in loader:
            loss = loss_fn(model, batch, device)
            if isinstance(loss, tuple):                     # (loss, parts) from distillation
                loss, parts = loss
                for key, value in parts.items():
                    part_sums[key] = part_sums.get(key, 0.0) + value
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        train_seconds = time.time() - start

        # 2. Score validation.
        model.eval()
        metrics = evaluate(score_fn, val, device=device)
        row = {"epoch": epoch, "train_loss": total_loss / num_batches,
               **{f"train_{key}": value / num_batches for key, value in part_sums.items()},
               "val_recall@10": metrics["recall@10"], "val_ndcg@10": metrics["ndcg@10"],
               "train_seconds": train_seconds}
        log.append(row)

        # 3. Save the model if this is the best epoch so far.
        improved = metrics["ndcg@10"] > best["ndcg@10"]
        if improved:
            best = {"epoch": epoch, **metrics}
            epochs_without_improvement = 0
            save_model(model, checkpoint_path, model_kwargs,
                       {"name": name, "seed": seed, "epoch": epoch, "val_metrics": metrics})
        else:
            epochs_without_improvement += 1

        parts_text = "".join(f"({key} {row[f'train_{key}']:.4f}) " for key in part_sums)
        print(f"epoch {epoch:3d}  loss {row['train_loss']:.4f} {parts_text} "
              f"val Recall@10 {metrics['recall@10']:.4f}  NDCG@10 {metrics['ndcg@10']:.4f}  "
              f"{train_seconds:5.1f}s{'  *best' if improved else ''}")
        with open(log_path, "w") as f:
            json.dump({"name": name, "seed": seed, "best": best, "epochs": log}, f, indent=1)

        # 4. Early stopping.
        if epochs_without_improvement >= patience:
            print(f"stopped: no improvement for {patience} epochs")
            break

    print(f"best epoch {best['epoch']}: val Recall@10 {best['recall@10']:.4f}  "
          f"NDCG@10 {best['ndcg@10']:.4f}  -> {checkpoint_path}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a SASRec teacher or student.")
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--L", type=int, default=50, choices=[50, 100], help="history length")
    parser.add_argument("--epochs", type=int, default=200, help="maximum epochs")
    parser.add_argument("--patience", type=int, default=10, help="early-stopping patience")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    parser.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR),
                        help="where to save the model and log (e.g. a Google Drive folder on Colab)")
    parser.add_argument("--teacher", default=None,
                        help="saved teacher .pt; if given, train a distilled model")
    parser.add_argument("--kd-alpha", type=float, default=0.5,
                        help="weight of the hard (true target) loss; 1 - alpha goes to the teacher")
    parser.add_argument("--kd-temperature", type=float, default=2.0,
                        help="temperature T that softens both score lists")
    parser.add_argument("--skip-check", action="store_true",
                        help="skip the validation self-check that runs before training")
    args = parser.parse_args()

    # Before spending time on training, check that the validation scoring works on this
    # machine's data (a few seconds). Stops here if it does not.
    if not args.skip_check and not self_check():
        raise SystemExit("self-check FAILED: not src.training. Rerun src/data/prepare_data.py and "
                         "python -m src.training.validation_metric to investigate.")

    set_seed(args.seed)
    device = pick_device(args.device)
    data = TrainingData(L=args.L)
    val = ValidationSet(L=args.L)
    model_kwargs = {"num_items": data.catalog_size, "max_len": args.L,
                    "dropout": args.dropout, **MODEL_CONFIGS[args.model]}
    model = SASRec(**model_kwargs)

    loss_fn = hard_loss
    name = f"{args.model}_L{args.L}_seed{args.seed}"
    if args.teacher:
        teacher = load_model(args.teacher, device)
        if teacher.max_len != args.L or teacher.num_items != data.catalog_size:
            raise ValueError(f"teacher was trained with L={teacher.max_len}, "
                             f"{teacher.num_items} items; this run uses L={args.L}, "
                             f"{data.catalog_size} items")
        print(f"teacher: {args.teacher} ({count_parameters(teacher):,} parameters, frozen)")
        loss_fn = make_distillation_loss(teacher, args.kd_alpha, args.kd_temperature)
        name = (f"distilled_{args.model}_L{args.L}_seed{args.seed}"
                f"_a{args.kd_alpha:g}_T{args.kd_temperature:g}")

    train(model, data, val, name, model_kwargs, loss_fn=loss_fn, seed=args.seed,
          epochs=args.epochs, patience=args.patience, batch_size=args.batch_size, lr=args.lr,
          weight_decay=args.weight_decay, device=device, checkpoint_dir=args.checkpoint_dir)


if __name__ == "__main__":
    main()
