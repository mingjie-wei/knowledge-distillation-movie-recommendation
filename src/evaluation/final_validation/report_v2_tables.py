"""Write the LaTeX tables that the v2 supplementary report includes.

Every number comes from the committed validation outputs in
reports/final_model_validation/tables/, so the report tables can be regenerated
and checked against them. No model is loaded and no metric is recomputed.

Usage:
    python -m src.evaluation.final_validation.report_v2_tables
"""
from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
TABLES = REPO / "reports" / "final_model_validation" / "tables"
OUT = REPO / "reports" / "project_report" / "v2" / "latex"

PAIRS = [
    ("Distilled Student − Ordinary Student", "Distilled $-$ ordinary"),
    ("Distilled Student − Teacher", "Distilled $-$ teacher"),
    ("Ordinary Student − Teacher", "Ordinary $-$ teacher"),
    ("Teacher − Popularity", "Teacher $-$ popularity"),
    ("Ordinary Student − Popularity", "Ordinary $-$ popularity"),
    ("Distilled Student − Popularity", "Distilled $-$ popularity"),
]
METRICS = [("ndcg@10", "NDCG@10"), ("recall@10", "Recall@10")]


def s(x: float, d: int = 4) -> str:
    """Signed fixed-point number in math mode."""
    return f"${x:+.{d}f}$"


def ci(lo: float, hi: float, d: int = 4) -> str:
    return f"$[{lo:+.{d}f}, {hi:+.{d}f}]$"


def test_paired() -> str:
    d = pd.read_csv(TABLES / "paired_test_differences.csv")
    d = d[d["seed"] == "7-9"]
    users = d[d["method"].str.startswith("user-clustered")]
    rows = []
    for key, label in PAIRS:
        for metric, mlabel in METRICS:
            u = users[(users.comparison == key) & (users.metric == metric)].iloc[0]
            seeds = ast.literal_eval(u.per_seed_diffs)
            primary = key.startswith("Distilled Student − Ordinary") and metric == "ndcg@10"
            adj = "primary" if primary else ci(u.adj_ci_low, u.adj_ci_high)
            name = label if metric == "ndcg@10" else ""
            rows.append(
                f"{name} & {mlabel} & " + " & ".join(s(v) for v in seeds)
                + f" & {ci(u.ci_low, u.ci_high)} & {adj}\\\\"
            )
        if key == "Ordinary Student − Teacher":
            rows.append("\\midrule")
    body = "\n".join(rows)
    return (
        "\\begin{table}[ht]\\centering\\footnotesize\n"
        "\\caption{Paired test differences on 954 users: per-seed mean differences, the seed-averaged "
        "user bootstrap 95\\% interval, and Bonferroni-adjusted (99.55\\%) intervals for the 11 secondary "
        "comparisons. 10,000 resamples, seed 661.}\\label{tab:testpaired}\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{@{}llrrrcc@{}}\\toprule\n"
        "Comparison & Metric & Seed 7 & Seed 8 & Seed 9 & 95\\% CI & Adjusted CI\\\\\\midrule\n"
        f"{body}\n\\bottomrule\\end{{tabular}}\\end{{table}}\n"
    )


POP_QUANTITIES = [
    ("head_ndcg", "Head NDCG@10", 4, 1.0),
    ("head_recall", "Head Recall@10", 4, 1.0),
    ("lp_ndcg", "Less-popular NDCG@10", 4, 1.0),
    ("lp_recall", "Less-popular Recall@10", 4, 1.0),
    ("rec_lp_share", "Less-popular share of top-10 (pp)", 2, 100.0),
]


def popularity_paired() -> str:
    d = pd.read_csv(TABLES / "popularity_paired.csv")
    rows = []
    for q, label, dec, scale in POP_QUANTITIES:
        cells = []
        for key in ("Distilled Student − Ordinary Student", "Distilled Student − Teacher"):
            r = d[(d.comparison == key) & (d.quantity == q)].iloc[0]
            cells.append(f"{s(r['diff'] * scale, dec)} & {ci(r.ci_low * scale, r.ci_high * scale, dec)}")
        n = int(d[d.quantity == q].iloc[0].n_users)
        rows.append(f"{label} & {n} & " + " & ".join(cells) + "\\\\")
    body = "\n".join(rows)
    return (
        "\\begin{table}[ht]\\centering\\small\n"
        "\\caption{Paired popularity-group differences on test (seed-averaged, users resampled, 95\\% "
        "intervals). Group metrics average over users with targets in the group ($n$). These are "
        "secondary, unadjusted comparisons.}\\label{tab:poppaired}\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{@{}lrrcrc@{}}\\toprule\n"
        "& & \\multicolumn{2}{c}{Distilled $-$ ordinary} & \\multicolumn{2}{c}{Distilled $-$ teacher}\\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\n"
        "Quantity & $n$ & Diff. & 95\\% CI & Diff. & 95\\% CI\\\\\\midrule\n"
        f"{body}\n\\bottomrule\\end{{tabular}}\\end{{table}}\n"
    )


BINS = [
    ("last_1h-1d", "1 hour -- 1 day"),
    ("last_1-7d", "1 -- 7 days"),
    ("last_7-30d", "7 -- 30 days"),
    ("last_30-365d", "30 -- 365 days"),
    ("last_>=365d", "$\\geq$365 days"),
]


def context_shift() -> str:
    d = pd.read_csv(TABLES / "context_feature_shift.csv").set_index("split")
    assert (d["last_<1h"] == 0).all() and (d["all_<1h"] == 0).all()
    pct = lambda v: f"{100 * v:.1f}\\%"
    rows = [f"{label} & " + " & ".join(pct(d.loc[sp, col]) for sp in ("train", "val", "test")) + "\\\\"
            for col, label in BINS]
    rows.append("\\midrule")
    rows.append("All history positions $\\geq$365 days & "
                + " & ".join(pct(d.loc[sp, "all_>=365d"]) for sp in ("train", "val", "test")) + "\\\\")
    rows.append("Queries / examples & " + " & ".join(f"{int(d.loc[sp, 'n']):,}" for sp in ("train", "val", "test")) + "\\\\")
    body = "\n".join(rows)
    return (
        "\\begin{table}[ht]\\centering\\small\n"
        "\\caption{Recency of the most recent input before the target hour, by split. The $<$1-hour bin "
        "cannot occur because history hours end before the target hour.}\\label{tab:shift}\n"
        "\\begin{tabular}{@{}lrrr@{}}\\toprule\n"
        "Most recent input before target & Training & Validation & Test\\\\\\midrule\n"
        f"{body}\n\\bottomrule\\end{{tabular}}\\end{{table}}\n"
    )


GENERATED = {"test_paired.tex": test_paired, "popularity_paired.tex": popularity_paired,
             "context_shift.tex": context_shift}


def main(out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in GENERATED.items():
        (out / name).write_text(fn())
        print("wrote", out / name)


if __name__ == "__main__":
    main()
