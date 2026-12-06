"""CLI entry point for offline model evaluation and efficiency benchmarking.

Example:
    python -m src.evaluation.run_eval \
        --split val --seed 0 --L 50 \
        --teacher /content/drive/MyDrive/ECE_661_Project/checkpoints/teacher_L50_seed0.pt \
        --checkpoints /content/drive/MyDrive/ECE_661_Project/checkpoints/student_L50_seed0.pt \
                      /content/drive/MyDrive/ECE_661_Project/checkpoints/distilled_student_L50_seed0_a0.5_T2.pt \
        --output /content/drive/MyDrive/ECE_661_Project/eval_val_L50.json
"""

from __future__ import annotations

import argparse
import json

import torch
from pathlib import Path

from src.evaluation.efficiency import measure_efficiency
from src.evaluation.metrics import (
    compute_ranking_metrics,
    compute_topk_overlap,
    get_topk_predictions,
    load_catalog_cohorts,
    load_queries,
)
from src.training.train import load_model, pick_device
from src.training.validation_metric import popularity_score_fn


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved SASRec checkpoints.")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--L", type=int, default=50, choices=[50, 100])
    parser.add_argument("--data-dir", default="outputs/processed", help="folder with catalog.csv and queries .npz")
    parser.add_argument("--teacher", default=None, help="optional teacher .pt for top-10 overlap")
    parser.add_argument('--feature-dir', default=None)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="one or more .pt checkpoints to evaluate")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--output", default=None, help="optional path to save JSON results")
    parser.add_argument("--seed", type=int, required=True, help="seed of this report and all neural checkpoints")
    args = parser.parse_args()

    device = pick_device(args.device)
    data_dir = Path(args.data_dir)
    catalog_path = data_dir / "catalog.csv"
    split_name = "validation" if args.split == "val" else "test"
    queries_path = data_dir / f"{split_name}_queries_L{args.L}.npz"
    if not queries_path.exists():
        queries_path = data_dir / f"{split_name}_queries.npz"

    head_mask, _ = load_catalog_cohorts(catalog_path)
    q = load_queries(queries_path, L=args.L)

    histories = q["history"]
    targets = q["targets"]
    target_masks = q["target_mask"]
    exclusion_masks = q["exclusion_mask"]
    num_items = len(head_mask) - 1

    def checked_model(path):
        checkpoint = torch.load(path, map_location="cpu")
        if checkpoint.get("seed") != args.seed:
            raise ValueError(f"{path}: checkpoint seed must equal --seed {args.seed}")
        model = load_model(path, device=device)
        if model.max_len != args.L or model.num_items != num_items:
            raise ValueError(f"{path}: context length or catalog size mismatch")
        return model

    def inputs(model):
        if not getattr(model,'uses_features',False): return histories
        if not args.feature_dir: raise ValueError('Feature checkpoint requires --feature-dir')
        from src.feature.pipeline import load_inputs
        return load_inputs(data_dir,args.feature_dir,args.split,getattr(model,'model_spec',{}).get('feature_id'))

    teacher_topk = None
    if args.teacher:
        teacher_model = checked_model(args.teacher)
        teacher_topk = get_topk_predictions(
            teacher_model, inputs(teacher_model), exclusion_masks, k=10, device=device
        )

    # Distinct training popularity ranks preserve the preprocessing tie-break rule.
    scores = popularity_score_fn(data_dir)(torch.as_tensor(histories)).clone()
    scores.masked_fill_(torch.as_tensor(exclusion_masks), float("-inf"))
    popularity_topk = torch.topk(scores, k=10, dim=1).indices.numpy()
    all_results = [{
        "checkpoint": "popularity", "split": args.split, "L": args.L, "seed": args.seed,
        **compute_ranking_metrics(popularity_topk, targets, target_masks, head_mask, k=10),
    }]
    print("Popularity baseline:", all_results[0]["ndcg@10"], "NDCG@10")
    for ckpt_str in args.checkpoints:
        ckpt_path = Path(ckpt_str)
        model = checked_model(ckpt_path)

        model_histories = inputs(model)
        topk = get_topk_predictions(model, model_histories, exclusion_masks, k=10, device=device)
        ranking = compute_ranking_metrics(
            topk, targets, target_masks=target_masks, head_mask=head_mask, k=10
        )
        efficiency = measure_efficiency(
            model,
            ckpt_path,
            sample_history=model_histories,
            sample_exclusion=exclusion_masks,
            seq_len=args.L,
            num_items=num_items,
            device=device,
        )

        row = {
            "checkpoint": ckpt_path.name,
            "seed": args.seed,
            "split": args.split,
            "L": args.L,
            **ranking,
            **efficiency,
        }
        if teacher_topk is not None:
            row["teacher_checkpoint"] = Path(args.teacher).name
            row["teacher_top10_overlap"] = compute_topk_overlap(topk, teacher_topk, k=10)

        all_results.append(row)

        print(
            f"\n[{ckpt_path.name}] "
            f"NDCG@10={row['ndcg@10']:.4f} | Recall@10={row['recall@10']:.4f} | "
            f"Head NDCG={row['head_ndcg@10']:.4f} | Tail NDCG={row['less_popular_ndcg@10']:.4f} | "
            f"Params={row['num_parameters']:,} | Latency={row['latency_median_ms']:.2f}ms (p95 {row['latency_p95_ms']:.2f}ms)"
        )
        if "teacher_top10_overlap" in row:
            print(f"  Teacher Top-10 Overlap: {row['teacher_top10_overlap']:.4f}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved evaluation report to {out_path}")


if __name__ == "__main__":
    main()
