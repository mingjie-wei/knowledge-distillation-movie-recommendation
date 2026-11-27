"""Bundle loss: cross-entropy over the full catalog, averaged over the movies in a bundle.

For one training example (one user, one target hour):
  1. Hide movies the user rated before the hour (any stars) and padding 0, the same
     candidates validation ranks (exclusion_mask from training/data.py).
  2. Softmax over the remaining movies: the model's chance for each movie.
  3. For each movie in the bundle, penalty = -log(chance).
  4. Average the penalties over the bundle (padding slots skipped).
Then average over the examples in the batch, so every example counts equally,
whatever its bundle size.

This is the "hard target" loss used by all three models. The distilled student adds
a teacher (soft target) term on top of it later.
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
