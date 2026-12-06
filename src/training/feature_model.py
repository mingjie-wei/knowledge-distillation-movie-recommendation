"""SASRec with separately addressable content, text, profile, location and context."""

import torch
from torch import nn
from src.training.model import SASRec, PAD_SCORE

from src.feature.schema import GROUPS


class FeatureSASRec(SASRec):
    def __init__(
        self,
        tables,
        schema,
        groups=GROUPS,
        hidden_size=32,
        num_blocks=1,
        num_heads=1,
        dropout=0.2,
    ):
        d = hidden_size
        super().__init__(
            len(tables["genre"]) - 1,
            max_len=50,
            hidden_size=d,
            num_blocks=num_blocks,
            num_heads=num_heads,
            dropout=dropout,
        )
        if not set(groups).issubset(GROUPS):
            raise ValueError("Unknown feature group")
        self.groups = tuple(groups)
        self.uses_features = True
        self.register_buffer(
            "genres", torch.as_tensor(tables["genre"], dtype=torch.float32)
        )
        self.register_buffer(
            "years", torch.as_tensor(tables["year"], dtype=torch.float32)
        )
        self.register_buffer(
            "title_tokens", torch.as_tensor(tables["text"], dtype=torch.long)
        )
        # Construct in a fixed order so surviving branches share initialization.
        self.genre_projection = nn.Linear(self.genres.shape[1], d, bias=False)
        self.year_projection = nn.Linear(2, d, bias=False)
        self.token_embedding = nn.Embedding(schema["vocab_size"], 8, padding_idx=0)
        self.text_projection = nn.Linear(8, d, bias=False)
        self.profile_embeddings = nn.ModuleList(
            [nn.Embedding(n, 4, padding_idx=0) for n in schema["profile_sizes"][:3]]
        )
        self.profile_projection = nn.Linear(12, d, bias=False)
        self.location_embedding = nn.Embedding(
            schema["profile_sizes"][3], 4, padding_idx=0
        )
        self.location_projection = nn.Linear(4, d, bias=False)
        self.context_embeddings = nn.ModuleList(
            [nn.Embedding(n, 4, padding_idx=0) for n in [3, 7, 7, 3]]
        )
        self.context_projection = nn.Linear(16, d, bias=False)
        for name in [
            "genre_projection",
            "year_projection",
            "token_embedding",
            "text_projection",
            "profile_embeddings",
            "profile_projection",
            "location_embedding",
            "location_projection",
            "context_embeddings",
            "context_projection",
        ]:
            for module in getattr(self, name).modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(module.weight, std=0.02)
                    if isinstance(module, nn.Embedding):
                        with torch.no_grad():
                            module.weight[0].zero_()
        branches = dict(
            content=["genre_projection", "year_projection"],
            text=["token_embedding", "text_projection"],
            profile=["profile_embeddings", "profile_projection"],
            location=["location_embedding", "location_projection"],
            context=["context_embeddings", "context_projection"],
        )
        for group, names in branches.items():
            if group not in self.groups:
                for name in names:
                    delattr(self, name)

    def item_parts(self):
        parts = {}
        if "content" in self.groups:
            parts["content"] = self.genre_projection(
                self.genres / self.genres.sum(-1, keepdim=True).clamp(min=1)
            ) + self.year_projection(self.years)
        if "text" in self.groups:
            word_mask = self.title_tokens.ne(0)
            text = (self.token_embedding(self.title_tokens) * word_mask[..., None]).sum(
                1
            ) / word_mask.sum(1, keepdim=True).clamp(min=1)
            parts["text"] = self.text_projection(text)
        return parts

    def components(self, packed, candidates=None):
        hist = packed[:, :50]
        ctx = packed[:, 50:250].reshape(-1, 50, 4)
        user = packed[:, 250:254]
        parts = {}
        item_parts = self.item_parts()
        for group, vectors in item_parts.items():
            parts[f"history_{group}"] = vectors[hist] * hist.ne(0)[..., None]
            parts[f"candidate_{group}"] = (
                vectors if candidates is None else vectors[candidates]
            )
        if "profile" in self.groups:
            parts["profile"] = self.profile_projection(
                torch.cat(
                    [e(user[:, i]) for i, e in enumerate(self.profile_embeddings)], -1
                )
            )
        if "location" in self.groups:
            parts["location"] = self.location_projection(
                self.location_embedding(user[:, 3])
            )
        if "context" in self.groups:
            parts["history_context"] = (
                self.context_projection(
                    torch.cat(
                        [
                            e(ctx[:, :, i])
                            for i, e in enumerate(self.context_embeddings)
                        ],
                        -1,
                    )
                )
                * hist.ne(0)[..., None]
            )
        return parts

    def score_components(self, packed, parts, candidates=None):
        hist = packed[:, :50]
        is_item = hist > 0
        x = self.item_embedding(hist)
        for name, values in parts.items():
            if name.startswith("history_"):
                x = x + values
        x = (
            x * self.hidden_size**0.5
            + self.position_embedding(torch.arange(50, device=hist.device))[None]
        )
        x = self.embedding_dropout(x) * is_item[..., None]
        causal = torch.triu(torch.ones(50, 50, dtype=torch.bool, device=hist.device), 1)
        mask = (causal | ~is_item[:, None, :]) & ~torch.eye(
            50, dtype=torch.bool, device=hist.device
        )
        mask = mask.repeat_interleave(self.blocks[0].attention.num_heads, dim=0)
        for block in self.blocks:
            x = block(x, mask) * is_item[..., None]
        user = self.final_norm(x)[:, -1]
        for name in ["profile", "location"]:
            if name in parts:
                user = user + parts[name]
        items = (
            self.item_embedding.weight
            if candidates is None
            else self.item_embedding(candidates)
        )
        for name, values in parts.items():
            if name.startswith("candidate_"):
                items = items + values
        if candidates is None:
            scores = user @ items.T
            scores[:, 0] = PAD_SCORE
            return scores
        return (user[:, None, :] * items).sum(-1)

    def forward(self, packed):
        return self.score_components(packed, self.components(packed))
