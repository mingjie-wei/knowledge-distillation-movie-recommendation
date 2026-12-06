"""One selected-run evaluation entry point for notebook 05."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
from src.training.tuning import write_json
from src.feature.schema import digest, identity


def selection(run_root, feature_dir):
    root = Path(run_root)
    locks = {
        role: json.loads((root / role / "selected_config.json").read_text())
        for role in ("teacher", "student", "kd")
    }
    for role, lock in locks.items():
        if lock["role"] != role:
            raise ValueError(f"Wrong lock role for {role}")
    kd_protocol = json.loads((root / "kd/protocol.json").read_text())
    for role in ("teacher", "student"):
        path = (root / role / "selected_config.json").resolve()
        if kd_protocol["lock_hashes"].get(str(path)) != digest(path):
            raise ValueError(f"KD was trained against a different {role} selection")
    if len({x["feature_id"] for x in locks.values()}) != 1:
        raise ValueError("Different feature schemas")
    if locks["student"]["recipe"]["model"] != locks["kd"]["recipe"]["model"]:
        raise ValueError("KD student differs from ordinary student")
    if locks["student"]["recipe"]["optimizer"] != locks["kd"]["recipe"]["optimizer"]:
        raise ValueError("KD training recipe differs")
    schema = json.loads((Path(feature_dir) / "feature_schema.json").read_text())
    if identity(schema) != schema["feature_id"]:
        raise ValueError("Feature schema has changed")
    if schema["feature_id"] != locks["student"]["feature_id"]:
        raise ValueError("Selected feature directory differs from locks")
    runs = {
        role: json.loads((root / role / "final_runs.json").read_text())
        for role in locks
    }
    seeds = locks["student"]["final_seeds"]
    if any(x["final_seeds"] != seeds for x in locks.values()):
        raise ValueError("Final seeds must match")
    checkpoints = {str(seed): {} for seed in seeds}
    for role, rows in runs.items():
        if sorted(r["seed"] for r in rows) != sorted(seeds):
            raise ValueError("Missing or duplicate final seed")
        for row in rows:
            if row["recipe"] != locks[role]["recipe"]:
                raise ValueError("Final run does not match locked recipe")
            path = Path(row["checkpoint"])
            if not path.exists():
                raise FileNotFoundError(path)
            if digest(path) != row["checkpoint_sha256"]:
                raise ValueError("Checkpoint changed")
            checkpoints[str(row["seed"])][role] = str(path.resolve())
    return dict(
        checkpoints=checkpoints,
        seeds=seeds,
        feature_dir=str(Path(feature_dir).resolve()),
        locks=locks,
    )


def run(
    run_root,
    data_dir,
    feature_dir,
    output_dir,
    split="val",
    allow_test=False,
    device="cpu",
    analysis=False,
):
    if split not in ("val", "test"):
        raise ValueError("Evaluation split must be val or test")
    if split == "test" and not allow_test:
        raise ValueError("Explicit final-test enablement required")
    selected = selection(run_root, feature_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "selection.json", selected)
    for seed in selected["seeds"]:
        paths = selected["checkpoints"][str(seed)]
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.evaluation.run_eval",
                "--split",
                split,
                "--seed",
                str(seed),
                "--data-dir",
                str(data_dir),
                "--feature-dir",
                str(feature_dir),
                "--device",
                device,
                "--teacher",
                paths["teacher"],
                "--checkpoints",
                paths["teacher"],
                paths["student"],
                paths["kd"],
                "--output",
                str(out / f"eval_{split}_L50_seed{seed}.json"),
            ],
            check=True,
        )
    from src.evaluation.reports import load_selected_reports

    rows = load_selected_reports(out, selected, split, seeds=selected["seeds"])
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "per_seed_metrics.csv", index=False)
    frame.drop(columns=["seed", "L"]).groupby("model_type").mean(
        numeric_only=True
    ).to_csv(out / "summary_mean.csv")
    frame.drop(columns=["seed", "L"]).groupby("model_type").std(
        numeric_only=True
    ).to_csv(out / "summary_sd.csv")
    if analysis:
        command = [
            sys.executable,
            "-m",
            "src.evaluation.per_user_analysis",
            "--checkpoint-dir",
            str(run_root),
            "--config",
            str(out / "selection.json"),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(out / "per_user"),
            "--reference-dir",
            str(out),
            "--device",
            device,
            "--split",
            split,
            "--seeds",
            *[str(s) for s in selected["seeds"]],
        ]
        if split == "test":
            command.append("--allow-test")
        subprocess.run(command, check=True)
    # Preserve the actual selected logs and summarize their training cost.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cost = []
    for role in ("teacher", "student", "kd"):
        for seed in selected["seeds"]:
            checkpoint = Path(selected["checkpoints"][str(seed)][role])
            log = json.loads(checkpoint.with_suffix(".json").read_text())
            values = pd.DataFrame(log["epochs"])
            axes[0].plot(values.epoch, values.train_loss, label=f"{role} {seed}")
            axes[1].plot(values.epoch, values["val_ndcg@10"], label=f"{role} {seed}")
            cost.append(
                dict(
                    role=role,
                    seed=seed,
                    epochs=len(values),
                    training_seconds=values.train_seconds.sum(),
                )
            )
    axes[0].set_title("Training loss (KD has a different objective)")
    axes[1].set_title("Validation NDCG@10")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png")
    plt.close(fig)
    pd.DataFrame(cost).to_csv(out / "training_cost.csv", index=False)
    means = frame.groupby("model_type")[
        ["ndcg@10", "recall@10", "less_popular_recall@10"]
    ].mean()
    ax = means.plot.bar(figsize=(9, 4), rot=15)
    ax.set_ylabel("Score")
    ax.set_title(f"{split}: selected models and popularity baseline")
    ax.figure.tight_layout()
    ax.figure.savefig(out / "ranking_summary.png")
    plt.close(ax.figure)
    return frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "data-dir", "feature-dir", "output-dir"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--analysis", action="store_true", help="also generate per-user statistics, cases and figures")
    a = p.parse_args()
    run(
        a.run_root,
        a.data_dir,
        a.feature_dir,
        a.output_dir,
        a.split,
        a.allow_test,
        a.device,
        a.analysis,
    )


if __name__ == "__main__":
    main()
