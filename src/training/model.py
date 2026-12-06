"""One configurable SASRec model for the teacher and both students.

Architecture follows SASRec (Kang and McAuley, "Self-Attentive Sequential
Recommendation", ICDM 2018): item embedding + position embedding, then a stack of
causal self-attention blocks. Only the size changes between models:

    teacher            num_blocks=2, hidden_size=128
    student / KD       num_blocks=1, hidden_size=32

Input:  history (B, L) item IDs, left-padded with 0 (most recent movie last)
Output: scores  (B, N + 1), one score per item ID; column 0 (padding) is never chosen

The score of a movie is the dot product between the user's vector (output at the
last history position) and that movie's embedding. The same embedding table is used
for input and output, as in the SASRec paper, which keeps the model small.

Run from the repo root to print parameter counts and run a few checks:
    python -m src.training.model
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

DEFAULT_PROCESSED_DIR = Path(__file__).resolve().parents[2] / "outputs" / "processed"

TEACHER_CONFIG = {"num_blocks": 2, "hidden_size": 128}
TEACHER_LARGE_CONFIG = {"num_blocks": 3, "hidden_size": 256, "num_heads": 2}
STUDENT_CONFIG = {"num_blocks": 1, "hidden_size": 32}

# Score given to the padding item 0. A large negative number rather than -inf, so that
# softmax gives it probability 0 without producing NaN in the distillation (KL) loss.
PAD_SCORE = -1e9


class AttentionBlock(nn.Module):
    """One Transformer block: self-attention, then a small feed-forward network.

    Each part has LayerNorm before it and a residual connection around it.
    """

    def __init__(self, hidden_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden_size)
        self.attention = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout,
                                               batch_first=True)
        self.feed_forward_norm = nn.LayerNorm(hidden_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.attention_norm(x)
        attended, _ = self.attention(h, h, h, attn_mask=attention_mask, need_weights=False)
        x = x + self.dropout(attended)
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x


class SASRec(nn.Module):
    def __init__(self, num_items: int, max_len: int = 50, hidden_size: int = 32,
                 num_blocks: int = 1, num_heads: int = 1, dropout: float = 0.2,
                 logit_adjust_tau: float = 0.0, log_item_popularity: torch.Tensor | None = None):
        super().__init__()
        self.num_items = num_items          # N; item IDs 1..N, 0 = padding
        self.max_len = max_len              # L
        self.hidden_size = hidden_size

        self.item_embedding = nn.Embedding(num_items + 1, hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, hidden_size)
        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [AttentionBlock(hidden_size, num_heads, dropout) for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(hidden_size)

        # Start movie and position vectors small. PyTorch's default (std 1) makes the
        # first scores huge: starting loss ~22 (student) / ~41 (teacher) instead of the
        # random-guess level log(~3,400) = 8.1.
        nn.init.normal_(self.item_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()                        # padding stays 0

        # Optional Log-Q / popularity correction (team sprint plan, for bias
        # experiments). OFF by default (logit_adjust_tau = 0): scores are unchanged.
        # All main runs (teacher, student, distilled student) keep it OFF so the
        # distillation comparison stays clean. Our loss already scores the full catalog,
        # so no correction is needed for sampling. Set tau > 0 only for an extra
        # popularity-bias experiment (needs log_item_popularity, see load_log_popularity).
        self.logit_adjust_tau = logit_adjust_tau
        if logit_adjust_tau > 0 and log_item_popularity is None:
            raise ValueError("logit_adjust_tau > 0 needs log_item_popularity")
        # persistent=False: not saved in checkpoints, so loading weights from another
        # model never overwrites these popularity values.
        self.register_buffer("log_item_popularity",
                             log_item_popularity if log_item_popularity is not None
                             else torch.zeros(num_items + 1), persistent=False)

    def encode(self, history: torch.Tensor) -> torch.Tensor:
        """(B, L) item IDs -> (B, L, hidden) vectors, one per history position."""
        B, L = history.shape
        is_item = history > 0                                            # (B, L) False at padding
        positions = torch.arange(L, device=history.device)

        x = self.item_embedding(history) * self.hidden_size ** 0.5
        x = x + self.position_embedding(positions)[None, :, :]
        x = self.embedding_dropout(x) * is_item[:, :, None]              # padding stays 0

        # Attention mask, True = "may NOT look at". Position i may look at position j only
        # if j <= i (causal: no peeking at later movies) and j is a real movie, not padding.
        # Every position may always look at itself, so no row is fully blocked (that would
        # give NaN); padding rows are zeroed below and never used.
        causal_block = torch.triu(torch.ones(L, L, dtype=torch.bool, device=history.device), 1)
        padding_block = ~is_item[:, None, :]                             # (B, 1, L)
        self_allowed = torch.eye(L, dtype=torch.bool, device=history.device)
        mask = (causal_block | padding_block) & ~self_allowed            # (B, L, L)
        mask = mask.repeat_interleave(self.blocks[0].attention.num_heads, dim=0)

        for block in self.blocks:
            x = block(x, mask) * is_item[:, :, None]
        return self.final_norm(x)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """(B, L) item IDs -> (B, N + 1) scores for every item."""
        user_vector = self.encode(history)[:, -1, :]                     # most recent position
        scores = user_vector @ self.item_embedding.weight.T             # (B, N + 1)
        if self.logit_adjust_tau > 0:
            scores = scores - self.logit_adjust_tau * self.log_item_popularity
        scores[:, 0] = PAD_SCORE                                         # never recommend padding
        return scores


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_log_popularity(processed_dir: Path | str = DEFAULT_PROCESSED_DIR) -> torch.Tensor:
    """log(positive training count) per item ID, from catalog.csv (training data only).

    Only needed for the optional Log-Q experiment. Index 0 (padding) is 0.
    """
    catalog = pd.read_csv(Path(processed_dir) / "catalog.csv")
    log_pop = np.zeros(len(catalog) + 1, dtype=np.float32)
    log_pop[catalog["item_id"].to_numpy()] = np.log(catalog["train_positive_count"].to_numpy())
    return torch.as_tensor(log_pop)


if __name__ == "__main__":
    from src.training.data import TrainingData, make_train_loader

    data = TrainingData(L=50)
    N = data.catalog_size
    teacher = SASRec(N, max_len=50, **TEACHER_CONFIG)
    student = SASRec(N, max_len=50, **STUDENT_CONFIG)
    print(f"teacher (2 blocks, 128): {count_parameters(teacher):,} parameters")
    print(f"student (1 block,  32):  {count_parameters(student):,} parameters")

    batch = next(iter(make_train_loader(data, batch_size=8, seed=0)))
    scores = student(batch["history"])
    print(f"scores shape {tuple(scores.shape)}  (batch 8, {N} movies + padding)")
