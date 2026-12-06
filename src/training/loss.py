"""Bundle loss: cross-entropy over the full catalog, averaged over the movies in a bundle.

For one training example (one user, one target hour):
  1. Hide movies the user rated before the hour (any stars) and padding 0, the same
     candidates validation ranks (exclusion_mask from src/training/data.py).
  2. Softmax over the remaining movies: the model's chance for each movie.
  3. For each movie in the bundle, penalty = -log(chance).
  4. Average the penalties over the bundle (padding slots skipped).
Then average over the examples in the batch, so every example counts equally,
whatever its bundle size.

This is the "hard target" loss used by all three models. The distilled student adds
a teacher (soft target) term on top of it: see distillation_loss below.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# Score for hidden movies. A large negative number rather than -inf, so softmax gives
# them probability 0 without producing NaN (same value as PAD_SCORE in model.py).
HIDDEN_SCORE = -1e9


def bundle_loss(scores: torch.Tensor, targets: torch.Tensor, target_mask: torch.Tensor,
                exclusion_mask: torch.Tensor) -> torch.Tensor:
    """
    scores          (B, N + 1)  model output
    targets         (B, maxT)   bundle item IDs, 0 = padding
    target_mask     (B, maxT)   True = real target
    exclusion_mask  (B, N + 1)  True = hide (rated before the hour, or padding 0)
    returns         scalar loss
    """
    scores = scores.masked_fill(exclusion_mask, HIDDEN_SCORE)              # step 1
    log_chance = F.log_softmax(scores, dim=1)                              # step 2
    target_log_chance = log_chance.gather(1, targets)                      # (B, maxT)
    penalty = -target_log_chance * target_mask                             # step 3, padding -> 0
    per_example = penalty.sum(dim=1) / target_mask.sum(dim=1)              # step 4
    return per_example.mean()


def distillation_loss(student_scores: torch.Tensor, teacher_scores: torch.Tensor,
                      targets: torch.Tensor, target_mask: torch.Tensor,
                      exclusion_mask: torch.Tensor, alpha: float = 0.5,
                      temperature: float = 2.0) -> tuple[torch.Tensor, dict]:
    """Loss for the distilled student: hard targets + the teacher's soft targets.

        loss = alpha * hard + (1 - alpha) * T^2 * KL(teacher || student)

    hard   the bundle loss above, on the true targets.
    soft   both score lists are divided by the temperature T, then turned into chances
           over the SAME candidates (movies the user already rated and padding are hidden
           for both). KL measures how far the student's chances are from the teacher's.
           A higher T flattens the teacher's chances, so the student also learns how the
           teacher ranks the less likely movies. T^2 keeps the soft part's size comparable
           when T changes (Hinton et al., 2015).
    alpha  weight of the hard part: 1 = ordinary student (no teacher), 0 = teacher only.

    teacher_scores must come from a frozen teacher (no gradient). Returns the total loss
    and the two parts (as numbers) for logging.
    """
    if not 0 <= alpha <= 1 or not temperature > 0:
        raise ValueError("KD alpha must be in [0, 1] and temperature must be positive")
    hard = bundle_loss(student_scores, targets, target_mask, exclusion_mask)

    student_log_chance = F.log_softmax(
        student_scores.masked_fill(exclusion_mask, HIDDEN_SCORE) / temperature, dim=1)
    teacher_chance = F.softmax(
        teacher_scores.masked_fill(exclusion_mask, HIDDEN_SCORE) / temperature, dim=1)
    # KL(teacher || student), summed over movies and averaged over the examples.
    soft = F.kl_div(student_log_chance, teacher_chance, reduction="batchmean")

    total = alpha * hard + (1 - alpha) * temperature ** 2 * soft
    return total, {"hard": hard.item(), "soft": soft.item()}
