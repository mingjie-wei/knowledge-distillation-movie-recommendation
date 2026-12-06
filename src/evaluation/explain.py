"""Integrated Gradients on projected feature tensors, fixed validation candidates.

Uses PyTorch autograd and Gauss–Legendre quadrature; no categorical IDs are interpolated.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.training.train import load_model
from src.feature.pipeline import load_inputs
from src.evaluation.metrics import load_queries, load_catalog_cohorts


def integrated_gradients(function, inputs, references, steps=64):
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    totals = [torch.zeros_like(x) for x in inputs]
    for node, weight in zip((nodes + 1) / 2, weights / 2):
        point = [
            (b + float(node) * (x - b)).detach().requires_grad_()
            for x, b in zip(inputs, references)
        ]
        output = function(*point)
        gradients = torch.autograd.grad(output.sum(), point)
        for total, gradient in zip(totals, gradients):
            total.add_(gradient, alpha=float(weight))
    attributes = [(x - b) * g for x, b, g in zip(inputs, references, totals)]
    with torch.no_grad():
        difference = function(*inputs) - function(*references)
        error = sum(a.flatten(1).sum(1) for a in attributes) - difference
    return attributes, difference, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--role", choices=["teacher", "student", "kd"], default="student"
    )
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--queries-per-cohort", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    args.seeds = args.seeds or selection["seeds"]
    feature_dir = Path(selection["feature_dir"])
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    arrays = dict(np.load(feature_dir / "features.npz"))
    data_dir = args.data_dir
    arrays["train"] = load_inputs(data_dir, feature_dir, "train")
    arrays["val"] = load_inputs(data_dir, feature_dir, "val")
    q = load_queries(data_dir / "validation_queries.npz")
    head, tail = load_catalog_cohorts(data_dir / "catalog.csv")
    has_tail = (tail[q["targets"]] & q["target_mask"]).any(1)
    rng = np.random.default_rng(661)
    selected = np.r_[
        rng.choice(
            np.flatnonzero(has_tail),
            min(args.queries_per_cohort, int(has_tail.sum())),
            replace=False,
        ),
        rng.choice(
            np.flatnonzero(~has_tail),
            min(args.queries_per_cohort, int((~has_tail).sum())),
            replace=False,
        ),
    ]
    # Selection is balanced deliberately; pooled attribution is not a population estimate.
    pd.DataFrame(
        {"query_index": selected, "has_less_popular_target": has_tail[selected]}
    ).to_csv(out / "sample.csv", index=False)
    rows = []
    diagnostics = []
    for seed in args.seeds:
        model = load_model(selection["checkpoints"][str(seed)][args.role], "cpu")
        if not getattr(model, "uses_features", False):
            raise ValueError(
                "Selected ID-only model has no added feature groups to attribute"
            )
        load_inputs(data_dir, feature_dir, "val", model.model_spec.get("feature_id"))
        for param in model.parameters():
            param.requires_grad_(False)
        packed = torch.tensor(arrays["val"], dtype=torch.long)
        with torch.no_grad():
            scores = torch.cat(
                [model(packed[s : s + 128]) for s in range(0, len(packed), 128)]
            )
            scores.masked_fill_(torch.tensor(q["exclusion_mask"]), -torch.inf)
            top = scores.topk(10, dim=1).indices
        # Means use training examples and the frozen training catalog, not validation outcomes.
        training_indices = np.random.default_rng(661).choice(
            len(arrays["train"]), min(256, len(arrays["train"])), replace=False
        )
        training = torch.tensor(arrays["train"][training_indices], dtype=torch.long)
        with torch.no_grad():
            training_parts = model.components(training)
            means = {}
            for key, value in training_parts.items():
                if key.startswith("history_"):
                    means[key] = value[training[:, :50] > 0].mean(0)
                elif key.startswith("candidate_"):
                    means[key] = value[1:].mean(0)
                else:
                    means[key] = value.mean(0)
        for case in ["top_recommendation", "actual_target", "missed_target_margin"]:
            ids = selected.copy()
            targets = np.array(
                [int(q["targets"][i][q["target_mask"][i]].min()) for i in ids]
            )
            if case == "missed_target_margin":
                keep = np.array(
                    [t not in top[i].tolist() for i, t in zip(ids, targets)]
                )
                ids, targets = ids[keep], targets[keep]
            for start in range(0, len(ids), 16):
                idx = ids[start : start + 16]
                target = targets[start : start + 16]
                batch = packed[idx]
                if case == "top_recommendation":
                    candidates = top[idx, :1]
                elif case == "actual_target":
                    candidates = torch.tensor(target[:, None])
                else:
                    candidates = torch.tensor(
                        np.column_stack([target, top[idx, -1].numpy()])
                    )
                with torch.no_grad():
                    parts = model.components(batch, candidates)
                keys = list(parts)
                inputs = [parts[k].detach() for k in keys]

                def function(*values):
                    s = model.score_components(
                        batch, dict(zip(keys, values)), candidates
                    )
                    return (
                        s[:, 0] - s[:, 1] if case == "missed_target_margin" else s[:, 0]
                    )

                variants = [("zero", 64, len(idx))]
                # Repeat the first fixed batch for step-count and reference sensitivity.
                if start == 0:
                    variants += [
                        ("zero", 128, len(idx)),
                        ("training_mean", 64, len(idx)),
                    ]
                for reference, steps, _ in variants:
                    references = []
                    for key, x in zip(keys, inputs):
                        b = (
                            torch.zeros_like(x)
                            if reference == "zero"
                            else means[key].expand_as(x).clone()
                        )
                        if key.startswith("history_"):
                            b = b * batch[:, :50].ne(0)[..., None]
                        references.append(b)
                    attributes, difference, error = integrated_gradients(
                        function, inputs, references, steps
                    )
                    integration_steps = steps
                    if (error.abs() > 0.001 + 0.01 * difference.abs()).any():
                        integration_steps = 256
                        attributes, difference, error = integrated_gradients(
                            function, inputs, references, integration_steps
                        )
                    for j, i in enumerate(idx):
                        diagnostics.append(
                            dict(
                                seed=seed,
                                case=case,
                                query_index=int(i),
                                reference=reference,
                                steps=steps,
                                integration_steps=integration_steps,
                                convergence_ok=bool(
                                    error[j].abs() <= 0.001 + 0.01 * difference[j].abs()
                                ),
                                explained_difference=float(difference[j]),
                                completeness_error=float(error[j]),
                            )
                        )
                        for key, a in zip(keys, attributes):
                            rows.append(
                                dict(
                                    seed=seed,
                                    case=case,
                                    query_index=int(i),
                                    has_less_popular_target=bool(has_tail[i]),
                                    candidate=int(candidates[j, 0]),
                                    candidate_is_less_popular=bool(
                                        tail[candidates[j, 0]]
                                    ),
                                    group=key,
                                    reference=reference,
                                    steps=steps,
                                    signed=float(a[j].sum()),
                                    absolute=float(a[j].abs().sum()),
                                )
                            )
            print(f"IG seed {seed}: {case} complete", flush=True)
        pd.DataFrame(rows).to_csv(out / "attributions.csv", index=False)
        pd.DataFrame(diagnostics).to_csv(out / "diagnostics.csv", index=False)
    records = pd.DataFrame(rows)
    primary = records[(records.reference == "zero") & (records.steps == 64)]
    primary.groupby(["case", "group"])[["signed", "absolute"]].mean().to_csv(
        out / "group_means.csv"
    )
    (out / "settings.json").write_text(
        json.dumps(
            dict(
                sample_seed=661,
                queries_per_cohort=args.queries_per_cohort,
                actual_queries=len(selected),
                role=args.role,
                steps=64,
                reference="zero added feature contributions; IDs, positions, masks fixed",
                actual_target="smallest item ID among true targets; not selected by success",
                margin="selected missed target score minus fixed rank-10 candidate score",
                sensitivity="first batch per case: 128 steps and training-mean reference",
                convergence="If absolute error exceeds 0.001 + 1% of explained difference, retry batch at 256 points; retain diagnostic flags.",
                interpretation="Attribution explains score changes, not causal effects or generalization benefits.",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
