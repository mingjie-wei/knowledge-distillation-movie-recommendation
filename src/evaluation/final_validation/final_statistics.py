"""Final paired test statistics, popularity analysis and report-claim checks.

Input: the per-user tables written by ``python -m src.evaluation.per_user_analysis
--split test --allow-test`` for the locked final checkpoints (seeds 7, 8, 9), the team's
exported evaluation folders (test_final, val_v1), and the catalog.

The test split was already evaluated by the team. Everything here characterises that
evaluation statistically; nothing is used to choose or change a model.

The bootstrap primitives are reused from src.evaluation.statistical_analysis (10,000
resamples, RNG seed 661). Added here:
  * comparisons against the popularity baseline;
  * relative improvements (ratio of means - 1) with bootstrap CIs from the same
    resampling schemes;
  * Bonferroni-adjusted CIs for the secondary family and a sign-flip randomisation
    p-value for the primary comparison;
  * popularity-group metrics recomputed from the top-10 lists, recommendation-list
    composition, catalog coverage and overlaps;
  * seed-consistency of the users who benefit from distillation;
  * a table of report claims with the recomputed unrounded values.

    python -m src.evaluation.final_validation.final_statistics \
        --analysis-dir <per_user_test> --test-eval <run>/evaluation/test_final \
        --val-eval <run>/evaluation/val_v1 --catalog <run>/processed/catalog.csv \
        --id-only-val reports/ordinary_student_hpo/tables/final_seed_results.csv \
        --output-dir reports/final_model_validation/tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.statistical_analysis import (N_RESAMPLES, RNG_SEED, TIE_TOL, metric_matrix,
                                                 paired_bootstrap_ci, two_stage_bootstrap_ci,
                                                 win_loss_tie)

MODELS = ("teacher", "ordinary", "distilled", "popularity")
LABELS = {"teacher": "Teacher", "ordinary": "Ordinary Student", "distilled": "Distilled Student",
          "popularity": "Popularity"}
METRICS = ("ndcg@10", "recall@10")
# (a, b, family): differences are a - b. NDCG@10 of the first row is the primary test.
COMPARISONS = (
    ("distilled", "ordinary", "primary"),
    ("distilled", "teacher", "secondary"),
    ("ordinary", "teacher", "secondary"),
    ("teacher", "popularity", "secondary (baseline check)"),
    ("ordinary", "popularity", "secondary (baseline check)"),
    ("distilled", "popularity", "secondary (baseline check)"),
)
EVAL_LABEL = {"Teacher": "teacher", "Ordinary Student": "ordinary",
              "Distilled Student": "distilled", "Popularity": "popularity"}


# ---------------------------------------------------------------------------------------------
# Bootstrap of the relative improvement (same resampling schemes as the difference CIs)
# ---------------------------------------------------------------------------------------------
def _ratio_ci(ratios: np.ndarray, alpha: float) -> tuple[float, float]:
    lo, hi = np.percentile(ratios, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def relative_bootstrap(A: np.ndarray, B: np.ndarray, method: str, n: int = N_RESAMPLES,
                       seed: int = RNG_SEED, alpha: float = 0.05) -> tuple[float, float, float]:
    """100 * (mean(A) / mean(B) - 1) and its percentile CI.

    A, B: (S seeds, U users) metric matrices for the same users.
    method: 'seed' (A, B are 1 x U), 'users' (seed-averaged users) or 'two-stage'."""
    rng = np.random.default_rng(seed)
    S, U = A.shape
    point = 100 * (A.mean() / B.mean() - 1)
    out = np.empty(n)
    for start in range(0, n, 2000):
        b = min(start + 2000, n) - start
        if method == "two-stage":
            seed_idx = rng.integers(0, S, size=(b, S))
            w = np.zeros((b, S))
            np.add.at(w, (np.repeat(np.arange(b), S), seed_idx.ravel()), 1.0 / S)
            pa, pb = np.einsum("bs,su->bu", w, A), np.einsum("bs,su->bu", w, B)
        else:
            pa = np.broadcast_to(A.mean(axis=0), (b, U))
            pb = np.broadcast_to(B.mean(axis=0), (b, U))
        idx = rng.integers(0, U, size=(b, U))
        ma = np.take_along_axis(pa, idx, axis=1).mean(axis=1)
        mb = np.take_along_axis(pb, idx, axis=1).mean(axis=1)
        out[start:start + b] = 100 * (ma / mb - 1)
    lo, hi = _ratio_ci(out, alpha)
    return float(point), lo, hi


def sign_flip_p(diff: np.ndarray, n: int = N_RESAMPLES, seed: int = RNG_SEED) -> float:
    """Two-sided paired randomisation test of mean(diff) = 0 (signs flipped per user)."""
    rng = np.random.default_rng(seed)
    obs = abs(diff.mean())
    count = 0
    for start in range(0, n, 2000):
        b = min(start + 2000, n) - start
        signs = rng.choice([-1.0, 1.0], size=(b, len(diff)))
        count += int((np.abs((signs * diff).mean(axis=1)) >= obs - 1e-15).sum())
    return (count + 1) / (n + 1)


def paired_table(wide: pd.DataFrame, n: int = N_RESAMPLES, seed: int = RNG_SEED) -> pd.DataFrame:
    n_secondary = sum(1 for a, b, f in COMPARISONS for m in METRICS) - 1
    adj_alpha = 0.05 / n_secondary
    rows = []
    for a, b, family in COMPARISONS:
        for metric in METRICS:
            A, seeds, users = metric_matrix(wide, f"{metric}_{a}")
            B, _, _ = metric_matrix(wide, f"{metric}_{b}")
            D = A - B
            fam = "primary" if (family == "primary" and metric == "ndcg@10") else (
                "secondary" if family == "primary" else family)
            base = dict(comparison=f"{LABELS[a]} − {LABELS[b]}", model_a=a, model_b=b,
                        metric=metric, family=fam, n_users=len(users))
            for i, s in enumerate(seeds):
                ci = paired_bootstrap_ci(D[i], n, seed)
                rel = relative_bootstrap(A[i:i + 1], B[i:i + 1], "seed", n, seed)
                rows.append({**base, "seed": str(int(s)), "method": "per-seed paired user bootstrap",
                             "mean_a": A[i].mean(), "mean_b": B[i].mean(), "diff": D[i].mean(),
                             "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                             "rel_pct": rel[0], "rel_ci_low": rel[1], "rel_ci_high": rel[2],
                             **win_loss_tie(D[i])})
            um = D.mean(axis=0)
            ci = paired_bootstrap_ci(um, n, seed)
            rel = relative_bootstrap(A, B, "users", n, seed)
            row = {**base, "seed": "7-9", "method": "user-clustered bootstrap (seed-averaged)",
                   "mean_a": A.mean(), "mean_b": B.mean(), "diff": um.mean(),
                   "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "rel_pct": rel[0],
                   "rel_ci_low": rel[1], "rel_ci_high": rel[2], **win_loss_tie(um),
                   "seeds_positive": int((D.mean(axis=1) > 0).sum()),
                   "per_seed_diffs": json.dumps([round(float(x), 6) for x in D.mean(axis=1)]),
                   "sd_of_seed_diffs": float(D.mean(axis=1).std(ddof=1))}
            if fam != "primary":
                adj = paired_bootstrap_ci(um, n, seed, alpha=adj_alpha)
                row.update(adj_ci_low=adj["ci_low"], adj_ci_high=adj["ci_high"],
                           adj_level=f"{100 * (1 - adj_alpha):.2f}% (Bonferroni, {n_secondary} tests)")
            else:
                row["sign_flip_p"] = sign_flip_p(um, n, seed)
            rows.append(row)
            if True:  # popularity has no seed variation; the two-stage CI then reflects the neural model only
                ci2 = two_stage_bootstrap_ci(D, n, seed)
                rel2 = relative_bootstrap(A, B, "two-stage", n, seed)
                rows.append({**base, "seed": "7-9", "method": "two-stage bootstrap (seeds + users)",
                             "mean_a": A.mean(), "mean_b": B.mean(), "diff": um.mean(),
                             "ci_low": ci2["ci_low"], "ci_high": ci2["ci_high"],
                             "rel_pct": rel2[0], "rel_ci_low": rel2[1], "rel_ci_high": rel2[2]})
    df = pd.DataFrame(rows)
    df["ci_excludes_zero"] = (df.ci_low > 0) | (df.ci_high < 0)
    df["n_resamples"], df["rng_seed"] = n, seed
    return df


# ---------------------------------------------------------------------------------------------
# Popularity groups and list composition, recomputed from the top-10 lists
# ---------------------------------------------------------------------------------------------
def _ndcg(hits: np.ndarray, n_rel: int) -> float:
    disc = 1 / np.log2(np.arange(2, 12))
    return float((hits * disc).sum() / disc[:min(n_rel, 10)].sum())


def group_rows(long: pd.DataFrame, queries: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """One row per (seed, model, user) with group metrics and list properties."""
    head = set(catalog.loc[catalog.cohort == "head", "item_id"])
    rank = catalog.set_index("item_id").popularity_rank
    tgt = {u: json.loads(t) for u, t in zip(queries.user_id, queries.target_ids)}
    rows = []
    for r in long.to_dict("records"):
        top = json.loads(r["top10_ids"])
        t = tgt[r["user_id"]]
        row = dict(seed=r["seed"], model=r["model"], user_id=r["user_id"],
                   rec_lp_share=float(np.mean([i not in head for i in top])),
                   rec_mean_pop_rank=float(rank.loc[top].mean()),
                   popularity_overlap=r["popularity_overlap@10"],
                   teacher_overlap=r["teacher_overlap@10"])
        for g, members in (("head", [i for i in t if i in head]),
                           ("lp", [i for i in t if i not in head])):
            if members:
                hits = np.array([i in set(members) for i in top], float)
                row[f"{g}_n"] = len(members)
                row[f"{g}_hits"] = int(hits.sum())
                row[f"{g}_recall"] = hits.sum() / len(members)
                row[f"{g}_ndcg"] = _ndcg(hits, len(members))
        rows.append(row)
    return pd.DataFrame(rows)


def popularity_tables(g: pd.DataFrame, long: pd.DataFrame, catalog: pd.DataFrame,
                      test_eval: Path, n: int, seed: int) -> dict[str, pd.DataFrame]:
    lp_items = set(catalog.loc[catalog.cohort != "head", "item_id"])
    per_seed = []
    for (s, m), d in g.groupby(["seed", "model"]):
        tops = long[(long.seed == s) & (long.model == m)].top10_ids.map(json.loads)
        unique = set(i for t in tops for i in t)
        per_seed.append(dict(
            seed=s, model=m,
            head_ndcg=d.head_ndcg.mean(), head_macro_recall=d.head_recall.mean(),
            head_micro_recall=d.head_hits.sum() / d.head_n.sum(), head_hits=d.head_hits.sum(),
            lp_ndcg=d.lp_ndcg.mean(), lp_macro_recall=d.lp_recall.mean(),
            lp_micro_recall=d.lp_hits.sum() / d.lp_n.sum(), lp_hits=d.lp_hits.sum(),
            head_users=int(d.head_n.notna().sum()), lp_users=int(d.lp_n.notna().sum()),
            rec_lp_share=d.rec_lp_share.mean(), rec_mean_pop_rank=d.rec_mean_pop_rank.mean(),
            coverage_items=len(unique), coverage_pct=100 * len(unique) / len(catalog),
            lp_items_recommended=len(unique & lp_items),
            popularity_overlap=d.popularity_overlap.mean(), teacher_overlap=d.teacher_overlap.mean()))
    per_seed = pd.DataFrame(per_seed)
    # cross-check against the team's exported evaluation
    official = []
    for s in sorted(g.seed.unique()):
        for r in json.loads((test_eval / f"eval_test_L50_seed{s}.json").read_text()):
            m = {"teacher.pt": "teacher", "student.pt": "ordinary", "kd.pt": "distilled",
                 "popularity": "popularity"}[r["checkpoint"]]
            official.append(dict(seed=s, model=m, o_head_ndcg=r["head_ndcg@10"],
                                 o_lp_ndcg=r["less_popular_ndcg@10"],
                                 o_lp_micro=r["less_popular_micro_recall@10"],
                                 o_head_macro=r["head_recall@10"]))
    chk = per_seed.merge(pd.DataFrame(official), on=["seed", "model"])
    max_err = float(np.max(np.abs(np.r_[chk.head_ndcg - chk.o_head_ndcg, chk.lp_ndcg - chk.o_lp_ndcg,
                                         chk.lp_micro_recall - chk.o_lp_micro,
                                         chk.head_macro_recall - chk.o_head_macro])))
    summary = per_seed.drop(columns="seed").groupby("model").agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reindex(list(MODELS)).reset_index()
    # Paired user-clustered differences on popularity quantities (exploratory)
    paired = []
    for a, b in (("distilled", "ordinary"), ("distilled", "teacher"), ("ordinary", "teacher")):
        for q, users in (("lp_recall", "lp"), ("lp_ndcg", "lp"), ("head_ndcg", "head"),
                         ("head_recall", "head"), ("rec_lp_share", None),
                         ("rec_mean_pop_rank", None), ("popularity_overlap", None)):
            pa = g[g.model == a].pivot(index="seed", columns="user_id", values=q)
            pb = g[g.model == b].pivot(index="seed", columns="user_id", values=q)
            keep = pa.columns[pa.notna().all() & pb.notna().all()]
            d = (pa[keep] - pb[keep]).to_numpy().mean(axis=0)
            ci = paired_bootstrap_ci(d, n, seed)
            paired.append(dict(comparison=f"{LABELS[a]} − {LABELS[b]}", quantity=q,
                               users=("users with targets in group" if users else "all users"),
                               mean_a=float(pa[keep].to_numpy().mean()),
                               mean_b=float(pb[keep].to_numpy().mean()), diff=float(d.mean()),
                               ci_low=ci["ci_low"], ci_high=ci["ci_high"],
                               ci_excludes_zero=bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                               **win_loss_tie(d)))
    return dict(popularity_per_seed=per_seed, popularity_summary=summary,
                popularity_paired=pd.DataFrame(paired),
                popularity_crosscheck=pd.DataFrame([dict(max_abs_error_vs_team_export=max_err)]))


# ---------------------------------------------------------------------------------------------
# Who benefits, and is it stable across seeds?
# ---------------------------------------------------------------------------------------------
def benefit_consistency(wide: pd.DataFrame, metric: str = "ndcg@10") -> pd.DataFrame:
    D, seeds, users = metric_matrix(wide, f"{metric}_diff_distilled_minus_ordinary")
    pos, neg = (D > TIE_TOL), (D < -TIE_TOL)
    p_pos, p_neg = pos.mean(axis=1), neg.mean(axis=1)
    rows = []
    for k in range(len(seeds) + 1):
        # expected count if each seed's win/loss pattern were independent across seeds
        from itertools import combinations
        exp_pos = sum(np.prod([p_pos[i] if i in c else 1 - p_pos[i] for i in range(len(seeds))])
                      for c in combinations(range(len(seeds)), k)) * len(users)
        exp_neg = sum(np.prod([p_neg[i] if i in c else 1 - p_neg[i] for i in range(len(seeds))])
                      for c in combinations(range(len(seeds)), k)) * len(users)
        rows.append(dict(metric=metric, seeds_count=k,
                         users_distilled_better_in_k_seeds=int((pos.sum(axis=0) == k).sum()),
                         expected_if_independent_better=float(exp_pos),
                         users_distilled_worse_in_k_seeds=int((neg.sum(axis=0) == k).sum()),
                         expected_if_independent_worse=float(exp_neg)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Unrounded metrics and claim checks
# ---------------------------------------------------------------------------------------------
def final_metrics(test_eval: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_seed = pd.read_csv(test_eval / "per_seed_metrics.csv")
    per_seed["model"] = per_seed.model_type.map(EVAL_LABEL)
    cols = ["ndcg@10", "recall@10", "teacher_top10_overlap", "num_parameters", "estimated_macs",
            "checkpoint_size_mb", "latency_median_ms", "latency_p95_ms"]
    summ = per_seed.groupby("model")[cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    return per_seed[["model", "seed", *cols]], summ.reindex(list(MODELS)).reset_index()


def claim_checks(summary: pd.DataFrame, paired: pd.DataFrame, pop: pd.DataFrame,
                 cost: pd.DataFrame) -> pd.DataFrame:
    s = summary.set_index("model")
    p = pop.set_index("model")
    rel = lambda a, b, m: 100 * (s.loc[a, f"{m}_mean"] / s.loc[b, f"{m}_mean"] - 1)
    tc = cost.groupby("role").training_seconds.mean()
    claims = [
        ("Abstract/Table 2", "Popularity NDCG@10", 0.0768, s.loc["popularity", "ndcg@10_mean"], 4),
        ("Abstract/Table 2", "Popularity Recall@10", 0.0603, s.loc["popularity", "recall@10_mean"], 4),
        ("Table 2", "Teacher NDCG@10", 0.1246, s.loc["teacher", "ndcg@10_mean"], 4),
        ("Table 2", "Teacher Recall@10", 0.1385, s.loc["teacher", "recall@10_mean"], 4),
        ("Table 2", "Ordinary NDCG@10", 0.1258, s.loc["ordinary", "ndcg@10_mean"], 4),
        ("Table 2", "Ordinary Recall@10", 0.1401, s.loc["ordinary", "recall@10_mean"], 4),
        ("Abstract/Table 2", "Distilled NDCG@10", 0.1295, s.loc["distilled", "ndcg@10_mean"], 4),
        ("Abstract/Table 2", "Distilled Recall@10", 0.1460, s.loc["distilled", "recall@10_mean"], 4),
        ("Abstract/Table 2", "Distilled NDCG SD", 0.0028, s.loc["distilled", "ndcg@10_std"], 4),
        ("Abstract/Table 2", "Distilled Recall SD", 0.0029, s.loc["distilled", "recall@10_std"], 4),
        ("Table 2", "Teacher NDCG SD", 0.0025, s.loc["teacher", "ndcg@10_std"], 4),
        ("Table 2", "Ordinary NDCG SD", 0.0024, s.loc["ordinary", "ndcg@10_std"], 4),
        ("Table 2 / §5.1", "Ordinary Recall SD", 0.0071, s.loc["ordinary", "recall@10_std"], 4),
        ("Table 2", "Teacher Recall SD", 0.0015, s.loc["teacher", "recall@10_std"], 4),
        ("Abstract/§5.1/§6", "KD vs ordinary NDCG relative %", 2.9, rel("distilled", "ordinary", "ndcg@10"), 1),
        ("Abstract/§5.1/§6", "KD vs ordinary Recall relative %", 4.2, rel("distilled", "ordinary", "recall@10"), 1),
        ("§5.1", "KD vs teacher NDCG relative %", 3.9, rel("distilled", "teacher", "ndcg@10"), 1),
        ("§5.1", "KD vs teacher Recall relative %", 5.4, rel("distilled", "teacher", "recall@10"), 1),
        ("Table 2", "Ordinary teacher overlap", 0.5746, s.loc["ordinary", "teacher_top10_overlap_mean"], 4),
        ("Table 2", "KD teacher overlap", 0.7483, s.loc["distilled", "teacher_top10_overlap_mean"], 4),
        ("Table 2", "Ordinary overlap SD", 0.0327, s.loc["ordinary", "teacher_top10_overlap_std"], 4),
        ("Table 2", "KD overlap SD", 0.0073, s.loc["distilled", "teacher_top10_overlap_std"], 4),
        ("Abstract/§5.2", "Parameter reduction %", 78, 100 * (1 - 154040 / 688056), 0),
        ("§5.2/Table 3", "Teacher MACs (M)", 15.21, s.loc["teacher", "estimated_macs_mean"] / 1e6, 2),
        ("§5.2/Table 3", "Student MACs (M)", 3.71, s.loc["ordinary", "estimated_macs_mean"] / 1e6, 2),
        ("Table 3", "Teacher median latency ms", 2.90, s.loc["teacher", "latency_median_ms_mean"], 2),
        ("Table 3", "Ordinary median latency ms", 2.68, s.loc["ordinary", "latency_median_ms_mean"], 2),
        ("Table 3", "KD median latency ms", 2.74, s.loc["distilled", "latency_median_ms_mean"], 2),
        ("Table 3", "Teacher p95 ms", 3.78, s.loc["teacher", "latency_p95_ms_mean"], 2),
        ("Table 3", "Ordinary p95 ms", 3.63, s.loc["ordinary", "latency_p95_ms_mean"], 2),
        ("Table 3", "KD p95 ms", 3.77, s.loc["distilled", "latency_p95_ms_mean"], 2),
        ("Table 3", "Teacher train s", 52.3, tc["teacher"], 1),
        ("Table 3", "Ordinary train s", 62.3, tc["student"], 1),
        ("Table 3", "KD train s", 79.9, tc["kd"], 1),
        ("§5.2", "KD minus ordinary train s", 17.6, tc["kd"] - tc["student"], 1),
        ("Table 4", "KD head NDCG", 0.1820, p.loc["distilled", "head_ndcg_mean"], 4),
        ("Table 4", "Ordinary head NDCG", 0.1740, p.loc["ordinary", "head_ndcg_mean"], 4),
        ("Table 4", "Teacher head NDCG", 0.1743, p.loc["teacher", "head_ndcg_mean"], 4),
        ("Table 4", "KD less-popular NDCG", 0.0055, p.loc["distilled", "lp_ndcg_mean"], 4),
        ("Table 4", "Ordinary less-popular NDCG", 0.0058, p.loc["ordinary", "lp_ndcg_mean"], 4),
        ("Table 4", "Teacher less-popular NDCG", 0.0048, p.loc["teacher", "lp_ndcg_mean"], 4),
        ("Table 4", "KD less-popular micro recall", 0.0077, p.loc["distilled", "lp_micro_recall_mean"], 4),
        ("Table 4", "Ordinary less-popular micro recall", 0.0080, p.loc["ordinary", "lp_micro_recall_mean"], 4),
        ("§5.4", "KD less-popular hits per seed", 18.3, p.loc["distilled", "lp_hits_mean"], 1),
        ("§5.4", "Ordinary less-popular hits per seed", 19.0, p.loc["ordinary", "lp_hits_mean"], 1),
        ("§5.4", "Teacher less-popular hits per seed", 17.0, p.loc["teacher", "lp_hits_mean"], 1),
        ("§5.4", "KD total hits per seed", 645, p.loc["distilled", "lp_hits_mean"] + p.loc["distilled", "head_hits_mean"], 0),
        ("§5.4", "Ordinary total hits per seed", 645, p.loc["ordinary", "lp_hits_mean"] + p.loc["ordinary", "head_hits_mean"], 0),
    ]
    out = pd.DataFrame(claims, columns=["section", "claim", "reported", "recomputed", "decimals"])
    out["matches_at_reported_precision"] = [
        round(float(r.recomputed), int(r.decimals)) == round(float(r.reported), int(r.decimals))
        for r in out.itertuples()]
    return out


def id_only_comparison(val_eval: Path, id_only: Path) -> pd.DataFrame:
    """Validation-only, descriptive: enriched vs ID-only ordinary student on seeds 7-9."""
    enr = pd.read_csv(val_eval / "per_seed_metrics.csv")
    enr = enr[enr.model_type == "Ordinary Student"]
    ido = pd.read_csv(id_only)
    ido = ido[ido.seed.astype(str).isin(["7", "8", "9"])]
    rows = []
    for name, d, note in (
        ("Enriched ordinary student (team, final)", enr,
         "GPU (T4), refactored code, five feature groups; features chosen on this validation split"),
        ("ID-only ordinary student (earlier HPO, final seeds)", ido,
         "CPU (Apple M4), pre-refactor code, no added features; settings chosen on this validation split")):
        rows.append(dict(model=name, n_seeds=len(d), ndcg_mean=d["ndcg@10"].astype(float).mean(),
                         ndcg_sd=d["ndcg@10"].astype(float).std(),
                         recall_mean=d["recall@10"].astype(float).mean(),
                         recall_sd=d["recall@10"].astype(float).std(),
                         lp_ndcg_mean=d["less_popular_ndcg@10"].astype(float).mean(),
                         lp_micro_recall_mean=d["less_popular_micro_recall@10"].astype(float).mean(),
                         head_ndcg_mean=d["head_ndcg@10"].astype(float).mean(), conditions=note))
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis-dir", type=Path, required=True)
    p.add_argument("--test-eval", type=Path, required=True)
    p.add_argument("--val-eval", type=Path, required=True)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--id-only-val", type=Path, help="Optional historical ID-only comparison CSV")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--n-resamples", type=int, default=N_RESAMPLES)
    p.add_argument("--rng-seed", type=int, default=RNG_SEED)
    a = p.parse_args(argv)
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    wide = pd.read_csv(a.analysis_dir / "per_user_wide.csv")
    long = pd.read_csv(a.analysis_dir / "per_user_long.csv")
    queries = pd.read_csv(a.analysis_dir / "per_user_queries.csv")
    catalog = pd.read_csv(a.catalog)

    per_seed, summary = final_metrics(a.test_eval)
    per_seed.to_csv(out / "final_test_metrics_per_seed.csv", index=False)
    summary.to_csv(out / "final_test_metrics_summary.csv", index=False)
    paired = paired_table(wide, a.n_resamples, a.rng_seed)
    paired.to_csv(out / "paired_test_differences.csv", index=False)
    g = group_rows(long, queries, catalog)
    pop = popularity_tables(g, long, catalog, a.test_eval, a.n_resamples, a.rng_seed)
    for name, df in pop.items():
        df.to_csv(out / f"{name}.csv", index=False)
    pd.concat([benefit_consistency(wide, m) for m in METRICS]).to_csv(
        out / "benefit_seed_consistency.csv", index=False)
    cost = pd.read_csv(a.test_eval / "training_cost.csv")
    claim_checks(summary, paired, pop["popularity_summary"], cost).to_csv(
        out / "report_claim_checks.csv", index=False)
    if a.id_only_val is not None:
        id_only_comparison(a.val_eval, a.id_only_val).to_csv(
            out / "id_only_vs_enriched_validation.csv", index=False)
    (out / "statistics_settings.json").write_text(json.dumps(dict(
        n_resamples=a.n_resamples, rng_seed=a.rng_seed, ci="95% percentile bootstrap",
        tie_tolerance=TIE_TOL, primary="Distilled − Ordinary Student, NDCG@10, user-clustered",
        secondary_adjustment="Bonferroni over the 11 non-primary (comparison, metric) pairs",
        relative_improvement="100 * (mean_a / mean_b - 1), same resampling scheme as the difference",
        test_use="characterisation of an evaluation the team already ran; not used for selection"),
        indent=2) + "\n")
    c = paired[paired.method != "per-seed paired user bootstrap"]
    print(c[["comparison", "metric", "method", "diff", "ci_low", "ci_high", "rel_pct",
             "rel_ci_low", "rel_ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
