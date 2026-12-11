"""Figures for the final validation report and poster (PNG + PDF).

Reads only the tables written by final_statistics.py / case_studies_final.py and the
per-user statistics folder; no model is loaded.

    python -m src.evaluation.final_validation.final_figures \
        --tables reports/final_model_validation/tables \
        --analysis-dir <per_user_test> --output reports/final_model_validation/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODELS = ["popularity", "teacher", "ordinary", "distilled"]
LABEL = {"popularity": "Popularity", "teacher": "Teacher", "ordinary": "Ordinary\nstudent",
         "distilled": "Distilled\nstudent"}
FLAT = {k: v.replace("\n", " ") for k, v in LABEL.items()}
COLOR = {"teacher": "#257de0", "ordinary": "#f47230", "distilled": "#00b894", "popularity": "#8c8c8c"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEEDS = [7, 8, 9]
MARK = {7: "o", 8: "s", 9: "^"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": "#b3b3b3",
    "axes.linewidth": 0.6, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 200, "pdf.fonttype": 42})


def save(fig, out: Path, name: str, note: str | None = None) -> None:
    if note:
        fig.text(0.01, -0.02, note, ha="left", va="top", fontsize=7.5, color=MUTED, wrap=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig1_performance(tables: Path, analysis: Path, out: Path) -> None:
    per_seed = pd.read_csv(tables / "final_test_metrics_per_seed.csv")
    means = pd.read_csv(analysis / "stats_model_means.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    for ax, metric, title in zip(axes, ["ndcg@10", "recall@10"], ["NDCG@10", "Recall@10"]):
        for x, m in enumerate(MODELS):
            row = means[(means.model == m) & (means.metric == metric)].iloc[0]
            ax.bar(x, row["mean"], width=0.55, color=COLOR[m], alpha=0.85, zorder=2)
            ax.errorbar(x, row["mean"], yerr=[[row["mean"] - row.ci_low], [row.ci_high - row["mean"]]],
                        color=INK, lw=1, capsize=3, zorder=3)
            if m != "popularity":
                vals = per_seed[per_seed.model == m].sort_values("seed")
                for j, (s, v) in enumerate(zip(vals.seed, vals[metric])):
                    ax.scatter(x + (j - 1) * 0.12, v, s=14, marker=MARK[int(s)], facecolor="white",
                               edgecolor=INK, lw=0.7, zorder=4)
            ax.text(x, row.ci_high + 0.004, f"{row['mean']:.4f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(4), [LABEL[m] for m in MODELS])
        ax.set_title(title)
        ax.set_ylim(0, max(means[means.metric == metric].ci_high) * 1.18)
    handles = [plt.Line2D([], [], marker=MARK[s], ls="", mfc="white", mec=INK, label=f"seed {s}")
               for s in SEEDS] + [plt.Line2D([], [], color=INK, lw=1, label="95% CI over users")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06), fontsize=8)
    fig.tight_layout()
    save(fig, out, "fig1_final_test_performance",
         "Test split, 954 users. Bars: mean over seeds 7–9; whiskers: user bootstrap on seed-averaged "
         "per-user values (10,000 resamples). The intervals describe the spread of user-level "
         "performance; they are not tests of differences between models (see Figure 2).")


def fig2_paired(tables: Path, out: Path) -> None:
    d = pd.read_csv(tables / "paired_test_differences.csv")
    comps = [("distilled", "ordinary"), ("distilled", "teacher"), ("ordinary", "teacher")]
    names = ["Distilled − Ordinary\n(primary for NDCG)", "Distilled − Teacher", "Ordinary − Teacher"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), sharey=True)
    for ax, metric, title in zip(axes, ["ndcg@10", "recall@10"], ["NDCG@10 difference", "Recall@10 difference"]):
        for i, (a, b) in enumerate(comps):
            y = len(comps) - 1 - i
            sub = d[(d.model_a == a) & (d.model_b == b) & (d.metric == metric)]
            uc = sub[sub.method.str.startswith("user-clustered")].iloc[0]
            ts = sub[sub.method.str.startswith("two-stage")].iloc[0]
            ax.plot([ts.ci_low, ts.ci_high], [y - 0.16] * 2, color=MUTED, lw=1.2)
            ax.plot([uc.ci_low, uc.ci_high], [y + 0.12] * 2, color=COLOR[a], lw=2.4,
                    solid_capstyle="round")
            ax.scatter(uc["diff"], y + 0.12, s=26, color=COLOR[a], zorder=3, edgecolor="white", lw=0.8)
            for s in SEEDS:
                v = sub[sub.seed.astype(str) == str(s)]["diff"].iloc[0]
                ax.scatter(v, y - 0.34, marker=MARK[s], s=14, facecolor="white", edgecolor=INK, lw=0.7)
            ax.text(uc.ci_high, y + 0.12, f"  {uc['diff']:+.4f} ({uc.rel_pct:+.1f}%)", va="center",
                    fontsize=7.5)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(title)
        ax.set_yticks(range(len(comps))[::-1], names)
        ax.set_ylim(-0.6, len(comps) - 0.4)
        lo = min(d[d.metric == metric].query("model_b != 'popularity'").ci_low)
        hi = max(d[d.metric == metric].query("model_b != 'popularity'").ci_high)
        ax.set_xlim(lo * 1.15, hi * 1.6)
    handles = [plt.Line2D([], [], color=INK, lw=2.4, label="95% CI, users (seed-averaged)"),
               plt.Line2D([], [], color=MUTED, lw=1.2, label="95% CI, seeds + users (two-stage)")] + [
        plt.Line2D([], [], marker=MARK[s], ls="", mfc="white", mec=INK, label=f"seed {s} difference")
        for s in SEEDS]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07), fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "fig2_paired_test_differences",
         "Paired differences on the same 954 test users; 10,000 bootstrap resamples, RNG seed 661. "
         "Labels: mean difference (relative change of the mean). Only Distilled − Ordinary NDCG@10 is "
         "the designated primary comparison (research question 1); the others are secondary. An interval that includes "
         "zero does not show that two models are equivalent. Three training seeds give little "
         "information about retraining variability.")


def fig3_per_seed(tables: Path, out: Path) -> None:
    per_seed = pd.read_csv(tables / "final_test_metrics_per_seed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for ax, metric, title in zip(axes, ["ndcg@10", "recall@10"], ["NDCG@10", "Recall@10"]):
        for m in ["teacher", "ordinary", "distilled"]:
            v = per_seed[per_seed.model == m].sort_values("seed")
            ax.plot(v.seed, v[metric], color=COLOR[m], lw=2, marker="o", ms=5, label=FLAT[m])
            ax.text(9.08, v[metric].iloc[-1], FLAT[m], color=INK, fontsize=7.5, va="center")
        ax.set_xticks(SEEDS, [f"seed {s}" for s in SEEDS])
        ax.set_xlim(6.8, 9.9)
        ax.set_title(title)
    fig.tight_layout()
    save(fig, out, "fig3_per_seed_test_performance",
         "Each final training seed trains all three models; each distilled student uses the teacher with "
         "the same seed. Popularity (deterministic): NDCG@10 0.0768, Recall@10 0.0603 (not drawn).")


def fig4_wins(tables: Path, out: Path) -> None:
    d = pd.read_csv(tables / "paired_test_differences.csv")
    comps = [("distilled", "ordinary"), ("distilled", "teacher"), ("ordinary", "teacher")]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
    better, worse, tie = "#6a4ce2", "#f2a600", "#d9d9d9"
    for ax, metric, title in zip(axes, ["ndcg@10", "recall@10"], ["NDCG@10", "Recall@10"]):
        labels = []
        rows = []
        for a, b in comps:
            for s in ["7", "8", "9", "7-9"]:
                r = d[(d.model_a == a) & (d.model_b == b) & (d.metric == metric) & (d.seed.astype(str) == s)
                      & ~d.method.str.startswith("two-stage")].iloc[0]
                rows.append(r)
                labels.append(f"{FLAT[a].split()[0]} vs {FLAT[b].split()[0]} — "
                              + ("seed-avg" if s == "7-9" else f"seed {s}"))
        y = np.arange(len(rows))[::-1]
        for yi, r in zip(y, rows):
            ax.barh(yi, r.pct_better, color=better, height=0.7)
            ax.barh(yi, r.pct_tie, left=r.pct_better, color=tie, height=0.7)
            ax.barh(yi, r.pct_worse, left=r.pct_better + r.pct_tie, color=worse, height=0.7)
            ax.text(r.pct_better / 2, yi, f"{r.pct_better:.0f}", ha="center", va="center",
                    color="white", fontsize=7)
            ax.text(100 - r.pct_worse / 2, yi, f"{r.pct_worse:.0f}", ha="center", va="center",
                    color=INK, fontsize=7)
        ax.set_yticks(y, labels, fontsize=7)
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of 954 users")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in
               [(better, "first model better"), (tie, "tie"), (worse, "second model better")]]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.05), fontsize=8)
    fig.tight_layout()
    save(fig, out, "fig4_user_wins_losses_ties",
         "Per-user comparison on the test split. Ties are mostly users for whom neither model "
         "retrieves a target. Seed-averaged rows compare each user's mean over seeds 7–9.")


def fig5_popularity(tables: Path, out: Path) -> None:
    ps = pd.read_csv(tables / "popularity_per_seed.csv")
    panels = [("head_ndcg", "Popular (head) targets\nNDCG@10"),
              ("lp_ndcg", "Less-popular targets\nNDCG@10"),
              ("rec_lp_share", "Less-popular share of\nrecommended slots"),
              ("coverage_items", "Distinct movies recommended\n(of 3,469)")]
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.0))
    for ax, (col, title) in zip(axes, panels):
        for x, m in enumerate(MODELS):
            v = ps[ps.model == m].sort_values("seed")[col]
            ax.bar(x, v.mean(), color=COLOR[m], width=0.6, alpha=0.85)
            if m != "popularity":
                for j, val in enumerate(v):
                    ax.scatter(x + (j - 1) * 0.13, val, marker=MARK[SEEDS[j]], s=12, facecolor="white",
                               edgecolor=INK, lw=0.6, zorder=3)
            fmt = "{:.0f}" if col == "coverage_items" else ("{:.1%}" if col == "rec_lp_share" else "{:.4f}")
            ax.text(x, v.max() * 1.03 + (1e-4 if col != "coverage_items" else 0), fmt.format(v.mean()),
                    ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(4), [LABEL[m] for m in MODELS], fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, ps[col].max() * 1.25 if ps[col].max() > 0 else 1)
        if col == "rec_lp_share":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.tight_layout()
    save(fig, out, "fig5_popularity_groups",
         "Test split. Head = top 20% of the training catalog by positive training count. Group NDCG "
         "averages over users with at least one target in the group (776 head, 670 less-popular). "
         "Less-popular targets are 28% of test target occurrences; all neural models retrieve under 1% of them. "
         "Markers: seeds 7 (○), 8 (□), 9 (△).")


def fig6_cases(tables: Path, out: Path) -> None:
    c = pd.read_csv(tables / "case_studies_test.csv")
    c = c[c.case_id.isin(["A-1", "A-2", "B-1", "B-2", "C-1", "D1-2", "D3-1", "E-1"])]
    names = {"A": "Distillation helps", "B": "Distillation hurts", "C": "All models fail",
             "D1": "Teacher beats students", "D3": "Distilled beats teacher", "E": "Median user"}
    rows = []
    for r in c.to_dict("records"):
        mean = lambda m: np.mean(json.loads(r[f"ndcg_by_seed_{m}"]))
        rows.append([r["case_id"], names[r["scenario"]], f"{r['target_size']} ({r['n_less_popular_targets']})",
                     f"{mean('teacher'):.2f}", f"{mean('ordinary'):.2f}", f"{mean('distilled'):.2f}",
                     f"{r['ndcg_popularity']:.2f}",
                     f"{r['seeds_distilled_gt_ordinary']} / {r['seeds_ordinary_gt_distilled']}",
                     r["targets"].split(" | ")[0][:44]])
    cols = ["Case", "Rule-based scenario", "Targets (less\npopular)", "Teacher", "Ordinary",
            "Distilled", "Popularity", "Seeds\nD>O / O>D", "First target"]
    fig, ax = plt.subplots(figsize=(11.5, 0.33 * len(rows) + 0.6))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center",
                 colWidths=[0.05, 0.17, 0.09, 0.07, 0.07, 0.07, 0.08, 0.08, 0.3])
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 1.6)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if i == 0:
            cell.set_facecolor("#f2f2f2")
            cell.set_text_props(weight="bold")
        elif j in (3, 4, 5):
            cell.set_text_props(color=COLOR[["teacher", "ordinary", "distilled"][j - 3]], weight="bold")
    ax.set_title("Representative test users (seed-averaged NDCG@10; pseudonymised)", fontsize=10, pad=4)
    save(fig, out, "fig6_case_studies",
         "Cases chosen by fixed rules before inspection (src/evaluation/case_studies.py): seed-averaged "
         "NDCG@10 difference ≥ 0.10 holding in a majority of seeds; the median-position and most extreme "
         "qualifying user are shown. 432 of 954 users (45%) get no hit from any neural model in any seed.")


def fig7_cost(tables: Path, out: Path) -> None:
    s = pd.read_csv(tables / "final_test_metrics_summary.csv").set_index("model")
    panels = [("num_parameters_mean", "Parameters", 1e3, "thousand"),
              ("estimated_macs_mean", "Estimated MACs per query", 1e6, "million"),
              ("latency_median_ms_mean", "Median single-query latency (T4)", 1, "ms")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    for ax, (col, title, scale, unit) in zip(axes, panels):
        for m in ["teacher", "ordinary", "distilled"]:
            x, y, e = s.loc[m, col] / scale, s.loc[m, "ndcg@10_mean"], s.loc[m, "ndcg@10_std"]
            ax.errorbar(x, y, yerr=e, fmt="o", color=COLOR[m], ms=7, capsize=3, lw=1.2)
            dy = {"teacher": 0, "ordinary": -0.0016, "distilled": 0.0016}[m]
            left = col == "latency_median_ms_mean" and m == "ordinary"
            ax.annotate(FLAT[m], (x, y + dy), xytext=(-8 if left else 8, 0), textcoords="offset points",
                        fontsize=7.5, va="center", ha="right" if left else "left")
        ax.set_title(title)
        ax.set_xlabel(unit)
        lo, hi = ax.get_xlim()
        ax.set_xlim(0, hi * 1.25) if col != "latency_median_ms_mean" else ax.set_xlim(2.3, 3.2)
    axes[0].set_ylabel("Test NDCG@10 (mean ± SD, 3 seeds)")
    fig.tight_layout()
    save(fig, out, "fig7_accuracy_vs_cost",
         "Parameters fall by 77.6% and estimated MACs by 75.6%, but measured median latency falls by only "
         "about 6–8% on a Tesla T4 (batch of one, float32, including masking and top-10). Latency "
         "was measured once per seed; GPU timings at this scale are dominated by fixed overheads.")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--analysis-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    fig1_performance(a.tables, a.analysis_dir, a.output)
    fig2_paired(a.tables, a.output)
    fig3_per_seed(a.tables, a.output)
    fig4_wins(a.tables, a.output)
    fig5_popularity(a.tables, a.output)
    fig6_cases(a.tables, a.output)
    fig7_cost(a.tables, a.output)
    print("figures written to", a.output)


if __name__ == "__main__":
    main()
