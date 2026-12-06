"""One builder and loader for plain, feature-aware, and historical checkpoints."""

import torch
from src.training.model import SASRec
from src.training.feature_model import FeatureSASRec


def build_model(spec, tables=None, schema=None):
    groups = spec.get("feature_groups", [])
    arch = {k: spec[k] for k in ("hidden_size", "num_blocks", "num_heads", "dropout")}
    if groups:
        if spec.get("max_len", 50) != 50:
            raise ValueError("Prepared feature layout currently requires L=50")
        model = FeatureSASRec(tables, schema, groups, **arch)
    else:
        model = SASRec(spec["num_items"], max_len=spec.get("max_len", 50), **arch)
    model.model_spec = dict(spec)
    return model


def from_checkpoint(checkpoint, device="cpu"):
    state = checkpoint["state_dict"]
    spec = checkpoint.get("model_spec")
    if "genres" not in state:
        model = build_model(spec) if spec else SASRec(**checkpoint["model_kwargs"])
    else:
        from src.feature.schema import GROUPS

        groups = (spec or checkpoint["model_kwargs"]).get(
            "feature_groups", list(GROUPS)
        )
        schema = dict(
            vocab_size=state.get(
                "token_embedding.weight",
                torch.empty(int(state["title_tokens"].max()) + 1, 8),
            ).shape[0],
            profile_sizes=[
                state.get(f"profile_embeddings.{i}.weight", torch.empty(1, 4)).shape[0]
                for i in range(3)
            ]
            + [state.get("location_embedding.weight", torch.empty(1, 4)).shape[0]],
        )
        if spec is None:
            spec = dict(
                feature_groups=groups,
                hidden_size=state["item_embedding.weight"].shape[1],
                num_items=state["item_embedding.weight"].shape[0] - 1,
                max_len=50,
                num_blocks=len(
                    {k.split(".")[1] for k in state if k.startswith("blocks.")}
                ),
                num_heads=1,
                dropout=0.2,
            )
        tables = {
            "genre": state["genres"],
            "year": state["years"],
            "text": state["title_tokens"],
        }
        model = build_model(spec, tables, schema)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()

