"""Run the whole per-user analysis in one command: extraction -> statistics -> case
studies -> figures. No training; the checkpoint and reference folders are only read.

    python -m evaluation.run_per_user_analysis \
        --checkpoint-dir /content/drive/MyDrive/ECE_661_Project/checkpoints \
        --config /content/drive/MyDrive/ECE_661_Project/selected_config.json \
        --reference-dir /content/drive/MyDrive/ECE_661_Project \
        --seeds 0 1 2 \
        --output-dir /content/drive/MyDrive/ECE_661_Project/analysis/per_user_val_L50

Takes the same options as evaluation.per_user_analysis, plus --n-resamples / --rng-seed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation import case_studies, per_user_figures, statistical_analysis
from evaluation.per_user_analysis import prepare_output_dir, run_extraction
from evaluation.statistical_analysis import N_RESAMPLES, RNG_SEED


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Full per-user analysis (validation by default).")
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--L", type=int, default=50, choices=[50, 100])
    p.add_argument("--data-dir", default="outputs/processed")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--reference-dir", default=None)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--n-resamples", type=int, default=N_RESAMPLES)
    p.add_argument("--rng-seed", type=int, default=RNG_SEED)
    p.add_argument("--skip-figures", action="store_true")
    a = p.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("--split test needs --allow-test (final evaluation only)")
    if a.n_resamples < 10_000:
        print(f"warning: {a.n_resamples} bootstrap resamples (< 10,000): quick check only")

    protected = [Path(a.checkpoint_dir)] + ([Path(a.reference_dir)] if a.reference_dir else [])
    out = prepare_output_dir(Path(a.output_dir), protected, a.overwrite)
    config = json.loads(Path(a.config).read_text())

    print("1/4 per-user extraction")
    result = run_extraction(a.checkpoint_dir, config, a.seeds, a.data_dir, out, a.L, a.split,
                            a.reference_dir, a.device)
    checked = result["meta"]["reference_reports_checked"]
    print(f"    aggregates reproduced for {len(result['meta']['verification'])} (seed, model) "
          f"pairs; team reports cross-checked for seeds {checked or 'none'}")
    print("2/4 paired bootstrap statistics")
    stats = statistical_analysis.run(out, a.n_resamples, a.rng_seed)
    c = stats["comparisons"]
    print(c[c.method.str.startswith("user")][["comparison", "metric", "mean", "ci_low", "ci_high"]]
          .to_string(index=False))
    print("3/4 case studies")
    cases = case_studies.run(out, a.data_dir)
    for k, v in cases["qualifying"].items():
        print(f"    {k:3s} qualifying {len(v):4d}  shown {cases['chosen'][k]}")
    if not a.skip_figures:
        print("4/4 figures")
        per_user_figures.run(out)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
