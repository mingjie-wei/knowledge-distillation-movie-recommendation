"""Paired comparisons, bootstrap confidence intervals and cohort breakdowns.

Unit of analysis = validation user. Every comparison is paired: the same user's NDCG@10
(or Recall@10) under model A minus under model B.

Confidence intervals (percentile bootstrap, default 10,000 resamples, fixed RNG seed):
  * per seed            resample users; the model checkpoints are held fixed.
  * pooled over seeds   each user's difference is first averaged over the seeds, then users
                        are resampled ("user-clustered"): a user observed under 3 seeds is
                        ONE independent unit, never three.
  * users + seeds       two-stage bootstrap: resample seeds (with replacement) and users.
                        Adds training randomness to the interval, but with only 3 seeds it is
                        a crude estimate of that part; read it as a sensitivity check.
These intervals describe uncertainty about the mean difference over users like the 481
validation users, for these trained models (per seed / pooled) or for this training recipe
(users + seeds). They do not cover tuning-selection effects (see the audit report, H-1/H-2).

Run after per_user_analysis:
    python -m src.evaluation.statistical_analysis --analysis-dir <output dir of per_user_analysis>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.per_user_analysis import COMPARISONS, METRICS, MODEL_LABELS, MODELS

N_RESAMPLES = 10_000
RNG_SEED = 661
TIE_TOL = 1e-12
SMALL_COHORT = 30          # cohorts below this size are flagged and not interpreted


# ---------------------------------------------------------------------------------------------
# Bootstrap primitives
# ---------------------------------------------------------------------------------------------
def _percentile_ci(stats: np.ndarray, alpha: float) -> tuple[float, float]:
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap_ci(diff, n_resamples: int = N_RESAMPLES, seed: int = RNG_SEED,
                        alpha: float = 0.05) -> dict:
    """Percentile CI for the mean of per-user paired differences (resampling users)."""
    diff = np.asarray(diff, dtype=float)
    if diff.ndim != 1 or len(diff) == 0 or not np.isfinite(diff).all():
        raise ValueError("diff must be a non-empty 1-D array of finite values")
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, 2000):                 # bounded memory
        stop = min(start + 2000, n_resamples)
        idx = rng.integers(0, len(diff), size=(stop - start, len(diff)))
        means[start:stop] = diff[idx].mean(axis=1)
    lo, hi = _percentile_ci(means, alpha)
    return {"mean": float(diff.mean()), "ci_low": lo, "ci_high": hi,
            "bootstrap_se": float(means.std(ddof=1)), "n_resamples": n_resamples, "rng_seed": seed}


def two_stage_bootstrap_ci(diff_matrix, n_resamples: int = N_RESAMPLES, seed: int = RNG_SEED,
                           alpha: float = 0.05) -> dict:
    """diff_matrix (S seeds, U users). Each replicate resamples seeds and users with
    replacement and takes the mean over both."""
    D = np.asarray(diff_matrix, dtype=float)
    if D.ndim != 2 or not np.isfinite(D).all():
        raise ValueError("diff_matrix must be a finite (seeds, users) array")
    S, U = D.shape
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, 2000):
        b = min(start + 2000, n_resamples) - start
        seed_idx = rng.integers(0, S, size=(b, S))
        weights = np.zeros((b, S))
        np.add.at(weights, (np.repeat(np.arange(b), S), seed_idx.ravel()), 1.0 / S)
        per_user = np.einsum("bs,su->bu", weights, D)                # (b, U)
        user_idx = rng.integers(0, U, size=(b, U))
        means[start:start + b] = np.take_along_axis(per_user, user_idx, axis=1).mean(axis=1)
    lo, hi = _percentile_ci(means, alpha)
    return {"mean": float(D.mean()), "ci_low": lo, "ci_high": hi,
            "bootstrap_se": float(means.std(ddof=1)), "n_resamples": n_resamples, "rng_seed": seed}


def win_loss_tie(diff, tol: float = TIE_TOL) -> dict:
    """Share of users for whom A is better (diff > tol), worse (< -tol) or tied."""
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    better, worse = int((diff > tol).sum()), int((diff < -tol).sum())
    return {"n_users": n, "n_better": better, "n_worse": worse, "n_tie": n - better - worse,
            "pct_better": 100 * better / n, "pct_worse": 100 * worse / n,
            "pct_tie": 100 * (n - better - worse) / n}


def describe(diff) -> dict:
    diff = np.asarray(diff, dtype=float)
    return {"mean": float(diff.mean()), "median": float(np.median(diff)),
            "sd": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0}


# ---------------------------------------------------------------------------------------------
# Matrices from the wide per-user table
# ---------------------------------------------------------------------------------------------
def metric_matrix(wide: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(seeds, users) matrix of one column; raises if any seed lacks any user."""
    m = wide.pivot(index="seed", columns="user_id", values=column)
    if m.isna().any().any():
        raise ValueError(f"{column}: some users are missing for some seeds")
    return m.to_numpy(dtype=float), m.index.to_numpy(), m.columns.to_numpy()


def compare(wide: pd.DataFrame, a: str, b: str, metric: str, n_resamples: int = N_RESAMPLES,
            seed: int = RNG_SEED) -> list[dict]:
    """Per-seed rows + pooled rows for the paired difference a - b."""
    D, seeds, _ = metric_matrix(wide, f"{metric}_diff_{a}_minus_{b}")
    base = {"comparison": f"{MODEL_LABELS[a]} − {MODEL_LABELS[b]}", "model_a": a, "model_b": b,
            "metric": metric}
    rows = []
    for s, d in zip(seeds, D):
        ci = paired_bootstrap_ci(d, n_resamples, seed)
        rows.append({**base, "seed": str(int(s)), "method": "paired bootstrap over users",
                     **describe(d), "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                     "bootstrap_se": ci["bootstrap_se"], **win_loss_tie(d)})
    user_mean = D.mean(axis=0)
    ci = paired_bootstrap_ci(user_mean, n_resamples, seed)
    pooled = {**base, "seed": "pooled", "method": "user-clustered bootstrap (seed-averaged per user)",
              **describe(user_mean), "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
              "bootstrap_se": ci["bootstrap_se"], **win_loss_tie(user_mean),
              "n_seeds": len(seeds),
              "seed_means": json.dumps([round(float(x), 6) for x in D.mean(axis=1)]),
              "sd_of_seed_means": float(D.mean(axis=1).std(ddof=1)) if len(seeds) > 1 else 0.0,
              "pct_better_all_seeds": 100 * float((D > TIE_TOL).all(axis=0).mean()),
              "pct_worse_all_seeds": 100 * float((D < -TIE_TOL).all(axis=0).mean())}
    rows.append(pooled)
    if len(seeds) > 1:
        ci2 = two_stage_bootstrap_ci(D, n_resamples, seed)
        rows.append({**base, "seed": "pooled", "method": "two-stage bootstrap (seeds + users)",
                     **describe(user_mean), "ci_low": ci2["ci_low"], "ci_high": ci2["ci_high"],
                     "bootstrap_se": ci2["bootstrap_se"], "n_users": D.shape[1],
                     "n_seeds": len(seeds)})
    for r in rows:
        r["ci_excludes_zero"] = bool(r["ci_low"] > 0 or r["ci_high"] < 0)
    return rows


def all_comparisons(wide: pd.DataFrame, **kw) -> pd.DataFrame:
    return pd.DataFrame([r for a, b in COMPARISONS for m in METRICS for r in compare(wide, a, b, m, **kw)])


def model_means(wide: pd.DataFrame, n_resamples: int = N_RESAMPLES, seed: int = RNG_SEED) -> pd.DataFrame:
    """Mean metric per model with a user-bootstrap CI on seed-averaged per-user values."""
    rows = []
    for model in MODELS:
        for metric in METRICS:
            col = f"{metric}_{model}"
            if col not in wide:
                continue
            M, seeds, _ = metric_matrix(wide, col)
            user_mean = M.mean(axis=0)
            ci = paired_bootstrap_ci(user_mean, n_resamples, seed)
            rows.append({"model": model, "label": MODEL_LABELS[model], "metric": metric,
                         "mean": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                         "seed_means": json.dumps([round(float(x), 6) for x in M.mean(axis=1)]),
                         "n_users": M.shape[1], "n_seeds": len(seeds)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Cohorts (rules fixed in advance; none uses model outcomes)
# ---------------------------------------------------------------------------------------------
HISTORY_BINS = [(0, 20, "Short (≤20)"), (21, 100, "Medium (21–100)"), (101, np.inf, "Long (>100)")]
TARGET_BINS = [(1, 3, "Small (1–3)"), (4, 10, "Medium (4–10)"), (11, np.inf, "Large (>10)")]


def _bin(values, bins) -> pd.Series:
    out = pd.Series(index=values.index, dtype=object)
    for lo, hi, label in bins:
        out[(values >= lo) & (values <= hi)] = label
    if out.isna().any():
        raise ValueError("value outside cohort bins")
    return out


def assign_cohorts(queries: pd.DataFrame, L: int = 50) -> pd.DataFrame:
    """Cohort labels per user.

    history_length   positive ratings before the query hour (before truncation)
    truncation       history longer than the model input (L)
    target_size      movies in the target hour
    target_popularity  any target outside the head (top 20% of the training catalog)
    genre_diversity  normalised genre entropy of the input history, split at the median of
                     the evaluated users (a property of inputs only, not of any outcome)
    """
    q = queries[["user_id"]].copy()
    q["history_length"] = _bin(queries["history_length_full"], HISTORY_BINS)
    q["truncation"] = np.where(queries["history_length_full"] > L, f"Truncated (>{L})",
                               f"Not truncated (≤{L})")
    q["target_size"] = _bin(queries["target_size"], TARGET_BINS)
    q["target_popularity"] = np.where(queries["n_less_popular_targets"] > 0,
                                      "Has less-popular target", "Popular targets only")
    median = queries["history_genre_entropy"].median()
    q["genre_diversity"] = np.where(queries["history_genre_entropy"] > median,
                                    "Diverse genres (> median)", "Concentrated genres (≤ median)")
    return q


COHORT_ORDER = {
    "history_length": [b[2] for b in HISTORY_BINS],
    "truncation": ["Not truncated (≤50)", "Truncated (>50)"],
    "target_size": [b[2] for b in TARGET_BINS],
    "target_popularity": ["Popular targets only", "Has less-popular target"],
    "genre_diversity": ["Concentrated genres (≤ median)", "Diverse genres (> median)"],
}


def cohort_table(wide: pd.DataFrame, queries: pd.DataFrame, n_resamples: int = N_RESAMPLES,
                 seed: int = RNG_SEED, L: int = 50) -> pd.DataFrame:
    """Per cohort: size, seed-averaged mean NDCG@10 / Recall@10 per model with CIs, and the
    paired Distilled − Ordinary difference with a user-clustered CI."""
    cohorts = assign_cohorts(queries, L)
    rows = []
    for dim in COHORT_ORDER:
        for label in sorted(cohorts[dim].unique(), key=lambda x: (COHORT_ORDER[dim] + [x]).index(x)):
            users = set(cohorts.loc[cohorts[dim] == label, "user_id"])
            sub = wide[wide["user_id"].isin(users)]
            n = len(users)
            row = {"dimension": dim, "cohort": label, "n_users": n, "small_cohort": n < SMALL_COHORT}
            for metric in METRICS:
                for model in MODELS:
                    M, _, _ = metric_matrix(sub, f"{metric}_{model}")
                    ci = paired_bootstrap_ci(M.mean(axis=0), n_resamples, seed)
                    row[f"{metric}_{model}"] = ci["mean"]
                    row[f"{metric}_{model}_ci_low"] = ci["ci_low"]
                    row[f"{metric}_{model}_ci_high"] = ci["ci_high"]
                for a, b in COMPARISONS:
                    D, _, _ = metric_matrix(sub, f"{metric}_diff_{a}_minus_{b}")
                    d = D.mean(axis=0)
                    ci = paired_bootstrap_ci(d, n_resamples, seed)
                    wlt = win_loss_tie(d)
                    key = f"{metric}_diff_{a}_minus_{b}"
                    row[key] = ci["mean"]
                    row[f"{key}_ci_low"], row[f"{key}_ci_high"] = ci["ci_low"], ci["ci_high"]
                    row[f"{key}_pct_better"], row[f"{key}_pct_worse"] = wlt["pct_better"], wlt["pct_worse"]
            rows.append(row)
    return pd.DataFrame(rows)


def target_popularity_recall(long: pd.DataFrame, queries: pd.DataFrame,
                             n_resamples: int = N_RESAMPLES, seed: int = RNG_SEED) -> pd.DataFrame:
    """Fraction of head / less-popular TARGET movies retrieved in the top 10 (the proposal's
    popularity metric), pooled over seeds, with a user-clustered bootstrap CI for the ratio."""
    q = queries.set_index("user_id")
    rows = []
    for model in MODELS:
        g = long[long["model"] == model]
        for group, hit_col, n_col in [("Popular (top 20%)", "head_hits", "n_head_targets"),
                                      ("Less popular (bottom 80%)", "less_popular_hits",
                                       "n_less_popular_targets")]:
            hits = g.groupby("user_id")[hit_col].mean()                 # seed-averaged hits
            totals = q.loc[hits.index, n_col].astype(float)
            h, t = hits.to_numpy(), totals.to_numpy()
            rng = np.random.default_rng(seed)
            stats = np.empty(n_resamples)
            for start in range(0, n_resamples, 2000):
                stop = min(start + 2000, n_resamples)
                idx = rng.integers(0, len(h), size=(stop - start, len(h)))
                stats[start:stop] = h[idx].sum(1) / np.maximum(t[idx].sum(1), 1e-12)
            lo, hi = _percentile_ci(stats, 0.05)
            rows.append({"model": model, "label": MODEL_LABELS[model], "target_group": group,
                         "hit_rate": float(h.sum() / t.sum()) if t.sum() > 0 else float("nan"),
                         "ci_low": lo if t.sum() > 0 else float("nan"),
                         "ci_high": hi if t.sum() > 0 else float("nan"),
                         "n_target_occurrences": int(t.sum()),
                         "n_users_with_group": int((t > 0).sum())})
    return pd.DataFrame(rows)


SECONDARY = [  # (column stem, model a, model b, description)
    ("ndcg@10", "teacher", "popularity", "quality vs popularity baseline"),
    ("ndcg@10", "ordinary", "popularity", "quality vs popularity baseline"),
    ("ndcg@10", "distilled", "popularity", "quality vs popularity baseline"),
    ("popularity_overlap@10", "distilled", "ordinary", "top-10 overlap with the popularity list"),
    ("teacher_overlap@10", "distilled", "ordinary", "top-10 overlap with the teacher"),
    ("rec_head_share", "distilled", "ordinary", "share of popular (head) movies recommended"),
]


def secondary_comparisons(wide: pd.DataFrame, n_resamples: int = N_RESAMPLES,
                          seed: int = RNG_SEED) -> pd.DataFrame:
    """Paired, user-clustered differences in quality vs popularity and in properties of the
    recommendation lists (descriptive evidence for the case-study hypotheses)."""
    rows = []
    for stem, a, b, what in SECONDARY:
        if f"{stem}_{a}" not in wide or f"{stem}_{b}" not in wide:
            continue
        A, _, _ = metric_matrix(wide, f"{stem}_{a}")
        B, _, _ = metric_matrix(wide, f"{stem}_{b}")
        d = (A - B).mean(axis=0)
        ci = paired_bootstrap_ci(d, n_resamples, seed)
        rows.append({"quantity": stem, "description": what, "model_a": a, "model_b": b,
                     "mean_a": float(A.mean()), "mean_b": float(B.mean()), **describe(d),
                     "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                     "ci_excludes_zero": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                     **win_loss_tie(d)})
    return pd.DataFrame(rows)


def seed_consistency(wide: pd.DataFrame) -> pd.DataFrame:
    """Is a user's paired difference a stable property of the user, or does it change when
    the models are retrained? For each comparison: Pearson correlation of the per-user
    differences between every pair of seeds, and how many users keep the same non-zero sign
    in every seed."""
    rows = []
    for a, b in COMPARISONS:
        for metric in METRICS:
            if f"{metric}_diff_{a}_minus_{b}" not in wide:
                continue
            D, seeds, _ = metric_matrix(wide, f"{metric}_diff_{a}_minus_{b}")
            if len(seeds) < 2:
                continue
            corr = np.corrcoef(D)
            pairs = [(i, j) for i in range(len(seeds)) for j in range(i + 1, len(seeds))]
            nonzero = (np.abs(D) > TIE_TOL).any(axis=0)
            same = ((D > TIE_TOL).all(axis=0) | (D < -TIE_TOL).all(axis=0))
            rows.append({"comparison": f"{MODEL_LABELS[a]} − {MODEL_LABELS[b]}", "metric": metric,
                         "n_seeds": len(seeds),
                         "between_seed_correlations": json.dumps(
                             {f"{seeds[i]}-{seeds[j]}": round(float(corr[i, j]), 4) for i, j in pairs}),
                         "mean_between_seed_correlation": float(np.mean([corr[i, j] for i, j in pairs])),
                         "n_users_nonzero_in_any_seed": int(nonzero.sum()),
                         "n_users_same_sign_all_seeds": int(same.sum())})
    return pd.DataFrame(rows)


def run(analysis_dir: Path | str, n_resamples: int = N_RESAMPLES, seed: int = RNG_SEED) -> dict:
    d = Path(analysis_dir)
    wide = pd.read_csv(d / "per_user_wide.csv")
    long = pd.read_csv(d / "per_user_long.csv")
    queries = pd.read_csv(d / "per_user_queries.csv")
    L = json.loads((d / "extraction.json").read_text())["L"]
    out = {"comparisons": all_comparisons(wide, n_resamples=n_resamples, seed=seed),
           "model_means": model_means(wide, n_resamples, seed),
           "cohorts": cohort_table(wide, queries, n_resamples, seed, L),
           "target_popularity": target_popularity_recall(long, queries, n_resamples, seed),
           "secondary": secondary_comparisons(wide, n_resamples, seed),
           "seed_consistency": seed_consistency(wide)}
    assign_cohorts(queries, L).to_csv(d / "user_cohorts.csv", index=False)
    for name, df in out.items():
        df.to_csv(d / f"stats_{name}.csv", index=False)
    (d / "stats_settings.json").write_text(json.dumps(
        {"n_resamples": n_resamples, "rng_seed": seed, "tie_tolerance": TIE_TOL,
         "small_cohort_threshold": SMALL_COHORT, "ci": "95% percentile bootstrap",
         "history_bins": [b[2] for b in HISTORY_BINS], "target_bins": [b[2] for b in TARGET_BINS]},
        indent=2) + "\n")
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Paired bootstrap statistics on per-user results.")
    p.add_argument("--analysis-dir", required=True)
    p.add_argument("--n-resamples", type=int, default=N_RESAMPLES)
    p.add_argument("--rng-seed", type=int, default=RNG_SEED)
    args = p.parse_args(argv)
    if args.n_resamples < 10_000:
        print(f"warning: {args.n_resamples} resamples (< 10,000) — use only for quick checks")
    out = run(args.analysis_dir, args.n_resamples, args.rng_seed)
    c = out["comparisons"]
    print(c[c["seed"] == "pooled"][["comparison", "metric", "method", "mean", "ci_low", "ci_high",
                                     "pct_better", "pct_worse", "pct_tie"]].to_string(index=False))


if __name__ == "__main__":
    main()
