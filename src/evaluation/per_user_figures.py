"""Report / poster figures from the per-user analysis outputs (PNG 300 dpi + vector PDF).

Colours are fixed per model everywhere (validated categorical slots 1-3 plus a neutral gray
for the non-neural baseline); model names are always written on the axis or legend, never
carried by colour alone.

    python -m src.evaluation.per_user_figures --analysis-dir <dir>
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

from src.evaluation.per_user_analysis import COMPARISONS, MODEL_LABELS, MODELS  # noqa: E402
from src.evaluation.statistical_analysis import COHORT_ORDER  # noqa: E402

COLORS = {"teacher": "#257de0", "ordinary": "#f47230", "distilled": "#00b894",
          "popularity": "#8c8c8c"}
BETTER, WORSE, TIE = "#2f6db5", "#d64545", "#d9d9d9"     # diverging poles + neutral
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METRIC_LABELS = {"ndcg@10": "NDCG@10", "recall@10": "Recall@10"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.bbox": "tight", "font.family": "DejaVu Sans", "pdf.fonttype": 42,
})


def save(fig, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=300)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def _subtitle(fig, text, bottom: float = 0.13, top: float = 0.88):
    """Footnote in its own strip below the axes; the title strip stays above them."""
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=7, color=INK2, wrap=True)


def fig_model_means(means: pd.DataFrame, out: Path, note: str):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    order = [m for m in MODELS if m in set(means["model"])][::-1]
    for ax, metric in zip(axes, ["ndcg@10", "recall@10"]):
        for y, model in enumerate(order):
            r = means[(means.model == model) & (means.metric == metric)].iloc[0]
            ax.plot([r.ci_low, r.ci_high], [y, y], color=COLORS[model], lw=2.5, solid_capstyle="round")
            ax.plot(r["mean"], y, "o", ms=8, color=COLORS[model], mec="white", mew=1.5)
            seeds = json.loads(r.seed_means)
            if len(seeds) > 1:
                ax.plot(seeds, [y + 0.22] * len(seeds), "|", ms=7, color=INK2)
            ax.annotate(f"{r['mean']:.3f}", (r.ci_high, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(order)), [MODEL_LABELS[m] for m in order])
        ax.set_xlabel(f"Mean {METRIC_LABELS[metric]} (95% CI)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(left=0, right=max(means[means.metric == metric].ci_high) * 1.25)
    fig.suptitle("Validation performance by model", x=0.01, ha="left", fontweight="bold")
    _subtitle(fig, note + " Ticks above each dot: per-seed means.")
    return save(fig, out, "fig1_model_means_ci")


def fig_paired_forest(comp: pd.DataFrame, out: Path, note: str):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    labels = [f"{MODEL_LABELS[a]}\n− {MODEL_LABELS[b]}" for a, b in COMPARISONS][::-1]
    for ax, metric in zip(axes, ["ndcg@10", "recall@10"]):
        for y, (a, b) in enumerate(COMPARISONS[::-1]):
            c = comp[(comp.model_a == a) & (comp.model_b == b) & (comp.metric == metric)]
            pooled = c[c.method.str.startswith("user-clustered")].iloc[0]
            two = c[c.method.str.startswith("two-stage")]
            if len(two):
                t = two.iloc[0]
                ax.plot([t.ci_low, t.ci_high], [y - 0.18] * 2, color=INK2, lw=1.2)
            ax.plot([pooled.ci_low, pooled.ci_high], [y, y], color=INK, lw=2.5, solid_capstyle="round")
            ax.plot(pooled["mean"], y, "o", ms=7, color=INK, mec="white", mew=1.5)
            per_seed = c[~c.seed.isin(["pooled"])]
            ax.plot(per_seed["mean"], [y + 0.2] * len(per_seed), "|", ms=7, color=INK2)
        ax.axvline(0, color=INK2, lw=1, ls="--")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, symmetric=True))
        ax.set_yticks(range(3), labels)
        ax.set_xlabel(f"Paired difference in {METRIC_LABELS[metric]}")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Paired differences with 95% bootstrap CIs", x=0.01, ha="left", fontweight="bold")
    _subtitle(fig, note + " Thick bar: user-clustered CI (seeds averaged per user); thin bar below: "
              "two-stage CI (users + seeds); ticks: per-seed means.")
    return save(fig, out, "fig2_paired_differences_ci")


def fig_difference_distributions(wide: pd.DataFrame, comp: pd.DataFrame, out: Path, note: str):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    lim = max(wide.groupby("user_id")[f"ndcg@10_diff_{a}_minus_{b}"].mean().abs().max()
              for a, b in COMPARISONS)
    lim = min(1.0, np.ceil(lim * 10) / 10)
    bins = np.linspace(-lim, lim, 33)
    for ax, (a, b) in zip(axes, COMPARISONS):
        d = wide.groupby("user_id")[f"ndcg@10_diff_{a}_minus_{b}"].mean()
        nonzero = d[d.abs() > 1e-12]
        ax.hist(nonzero, bins=bins, color=INK2, edgecolor="white", linewidth=0.8)
        ax.axvline(0, color=INK, lw=1, ls="--")
        p = comp[(comp.model_a == a) & (comp.model_b == b) & (comp.metric == "ndcg@10")
                 & comp.method.str.startswith("user")].iloc[0]
        ax.set_title(f"{MODEL_LABELS[a]}\n− {MODEL_LABELS[b]}", fontsize=8.5)
        ax.set_xlim(-lim, lim)
        ax.text(0.02, 0.97, f"better {p.pct_better:.0f}% · worse {p.pct_worse:.0f}%\n"
                f"exactly tied {p.pct_tie:.0f}% (not drawn)\nmean {p['mean']:+.4f} "
                f"[{p.ci_low:+.4f}, {p.ci_high:+.4f}]",
                transform=ax.transAxes, va="top", fontsize=7, color=INK, zorder=5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
        ax.set_xlabel("Per-user NDCG@10 difference\n(seed-averaged)")
    axes[0].set_ylabel("Users")
    top = max(ax.get_ylim()[1] for ax in axes)
    axes[0].set_ylim(0, top * 1.7)                    # headroom for the stats text
    fig.suptitle("Distribution of per-user NDCG@10 differences",
                 x=0.01, ha="left", fontweight="bold")
    _subtitle(fig, note, bottom=0.08, top=0.92)
    return save(fig, out, "fig3_difference_distributions")


def fig_win_loss_tie(comp: pd.DataFrame, out: Path, note: str):
    rows = comp[comp.method.str.startswith("user")]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    labels, y = [], 0
    for a, b in COMPARISONS[::-1]:
        for metric in ["recall@10", "ndcg@10"]:
            r = rows[(rows.model_a == a) & (rows.model_b == b) & (rows.metric == metric)].iloc[0]
            left = 0
            for val, color, txt in [(r.pct_better, BETTER, "better"), (r.pct_tie, TIE, "tied"),
                                    (r.pct_worse, WORSE, "worse")]:
                ax.barh(y, val, left=left, color=color, edgecolor="white", linewidth=2, height=0.7)
                if val >= 6:
                    ax.text(left + val / 2, y, f"{val:.0f}%", ha="center", va="center", fontsize=7.5,
                            color="white" if color != TIE else INK)
                left += val
            labels.append(f"{MODEL_LABELS[a]} vs {MODEL_LABELS[b]} · {METRIC_LABELS[metric]}")
            y += 1
    ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of validation users (first-named model better / tied / worse)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BETTER, TIE, WORSE)]
    ax.legend(handles, ["First model better", "Tied", "First model worse"], ncol=3,
              loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.suptitle("User-level wins, ties and losses", x=0.01, y=1.0, ha="left", fontweight="bold")
    _subtitle(fig, note + " Based on each user's seed-averaged difference.")
    return save(fig, out, "fig4_wins_losses_ties")


def _cohort_panel(ax, cohorts, dim, metric="ndcg@10"):
    sub = cohorts[cohorts.dimension == dim]
    order = [c for c in COHORT_ORDER[dim] if c in set(sub.cohort)]
    models = [m for m in MODELS]
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        for x, label in enumerate(order):
            r = sub[sub.cohort == label].iloc[0]
            xi = x - 0.4 + width * (i + 0.5)
            ax.plot([xi, xi], [r[f"{metric}_{model}_ci_low"], r[f"{metric}_{model}_ci_high"]],
                    color=COLORS[model], lw=2, solid_capstyle="round")
            ax.plot(xi, r[f"{metric}_{model}"], "o", ms=6, color=COLORS[model], mec="white", mew=1,
                    label=MODEL_LABELS[model] if x == 0 else None)
    ax.set_xticks(range(len(order)),
                  [f"{c}\nn = {int(sub[sub.cohort == c].n_users.iloc[0])}"
                   + (" (small)" if sub[sub.cohort == c].small_cohort.iloc[0] else "") for c in order])
    ax.set_ylabel(f"Mean {METRIC_LABELS[metric]} (95% CI)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(bottom=0)


def fig_cohorts(cohorts: pd.DataFrame, out: Path, note: str):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    _cohort_panel(axes[0], cohorts, "history_length")
    axes[0].set_title("By history length (positives before the query)", fontsize=8.5)
    _cohort_panel(axes[1], cohorts, "target_size")
    axes[1].set_title("By target-group size (movies in the target hour)", fontsize=8.5)
    axes[1].set_ylabel("")
    fig.suptitle("Performance by user history length and target-group size", x=0.01, ha="left",
                 fontweight="bold")
    _subtitle(fig, note + " Cohort bins fixed before analysis.", top=0.84)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper left", bbox_to_anchor=(0.01, 0.93), fontsize=7.5)
    return save(fig, out, "fig5_by_history_and_target_size")


def fig_target_popularity(tp: pd.DataFrame, out: Path, note: str):
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    groups = ["Popular (top 20%)", "Less popular (bottom 80%)"]
    width = 0.8 / len(MODELS)
    for i, model in enumerate(MODELS):
        for x, g in enumerate(groups):
            r = tp[(tp.model == model) & (tp.target_group == g)].iloc[0]
            xi = x - 0.4 + width * (i + 0.5)
            ax.bar(xi, r.hit_rate, width * 0.85, color=COLORS[model], edgecolor="white", linewidth=2,
                   label=MODEL_LABELS[model] if x == 0 else None)
            ax.plot([xi, xi], [r.ci_low, r.ci_high], color=INK, lw=1)
            ax.annotate(f"{100 * r.hit_rate:.1f}%", (xi, r.ci_high), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7)
    counts = [int(tp[(tp.target_group == g)].n_target_occurrences.iloc[0]) for g in groups]
    ax.set_xticks(range(2), [f"{g}\n{c:,} target occurrences" for g, c in zip(groups, counts)])
    ax.set_ylabel("Targets retrieved in top 10")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)
    fig.suptitle("Share of target movies retrieved, by target popularity", x=0.01, ha="left", fontweight="bold")
    _subtitle(fig, note + " Popular = top 20% of the training catalog by positive ratings. "
              "Pooled hit rate (hits / targets), user-clustered 95% CI.", bottom=0.16, top=0.82)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper left", bbox_to_anchor=(0.01, 0.92), fontsize=7.5)
    return save(fig, out, "fig6_by_target_popularity")


def fig_scatter(wide: pd.DataFrame, cases: pd.DataFrame | None, out: Path, note: str):
    u = wide.groupby("user_id")[["ndcg@10_ordinary", "ndcg@10_distilled"]].mean()
    x, y = u["ndcg@10_ordinary"], u["ndcg@10_distilled"]
    fig, ax = plt.subplots(figsize=(3.8, 3.8))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", zorder=1)
    ax.scatter(x, y, s=14, color=COLORS["distilled"], alpha=0.55, edgecolor="white", linewidth=0.4, zorder=2)
    above, below = int((y > x + 1e-12).sum()), int((y < x - 1e-12).sum())
    zero = int(((x == 0) & (y == 0)).sum())
    ax.text(0.03, 0.97, f"Distilled higher: {above} users", transform=ax.transAxes, va="top", fontsize=7.5)
    ax.text(0.97, 0.03, f"Ordinary higher: {below} users\n{zero} users at (0, 0): no hit for either",
            transform=ax.transAxes, ha="right", fontsize=7.5)
    if cases is not None:
        offsets = {"A": [(-8, 6, "right"), (-8, 6, "right")],
                   "B": [(-8, -14, "right"), (10, -12, "left")]}
        seen = {"A": 0, "B": 0}
        for _, r in cases[cases.scenario.isin(["A", "B"])].iterrows():
            dx, dy, ha = offsets[r.scenario][seen[r.scenario] % 2]
            seen[r.scenario] += 1
            px, py = u.loc[r.user_id, "ndcg@10_ordinary"], u.loc[r.user_id, "ndcg@10_distilled"]
            ax.scatter([px], [py], s=40, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=3)
            ax.annotate(f"{r.scenario}: u{r.user_id}", (px, py), xytext=(dx, dy),
                        textcoords="offset points", fontsize=6.5, ha=ha,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Ordinary Student NDCG@10 (seed avg.)")
    ax.set_ylabel("Distilled Student NDCG@10 (seed avg.)")
    ax.set_title("Per-user NDCG@10: Ordinary vs Distilled", loc="left", fontweight="bold")
    _subtitle(fig, note, bottom=0.06, top=0.95)
    return save(fig, out, "fig7_ordinary_vs_distilled_scatter")


def fig_case_table(cases: pd.DataFrame, out: Path, note: str):
    cols = ["Case", "User", "History\n(input)", "Target\nmovies", "Less-\npopular",
            "Teacher\nNDCG", "Ordinary\nNDCG", "Distilled\nNDCG"]
    rows = [[r.scenario, str(r.user_id), f"{r.history_length_full} ({r.input_length})",
             str(r.target_size), str(r.n_less_popular_targets), f"{r.mean_ndcg_teacher:.3f}",
             f"{r.mean_ndcg_ordinary:.3f}", f"{r.mean_ndcg_distilled:.3f}"]
            for r in cases.itertuples()]
    fig, ax = plt.subplots(figsize=(7.2, 0.24 * len(rows) + 1.1))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=cols, loc="upper left", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.35)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        if i == 0:
            cell.set_height(cell.get_height() * 1.9)
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#f5f5f5")
    ax.set_title("Rule-selected case studies (NDCG@10 averaged over seeds)", loc="left",
                 fontweight="bold")
    _subtitle(fig, note + " A: distillation helps · B: hurts · C: both students fail · "
              "D1–D3: teacher vs students · E: typical (median difference).", bottom=0.07, top=0.93)
    return save(fig, out, "fig8_case_study_table")


def run(analysis_dir: Path | str) -> list[Path]:
    d = Path(analysis_dir)
    meta = json.loads((d / "extraction.json").read_text())
    note = (f"{meta['split'].capitalize()} split, {meta['num_users']} users, seeds "
            f"{', '.join(map(str, meta['seeds']))}, L = {meta['L']}. Preliminary.")
    wide = pd.read_csv(d / "per_user_wide.csv")
    comp = pd.read_csv(d / "stats_comparisons.csv", dtype={"seed": str})
    means = pd.read_csv(d / "stats_model_means.csv")
    cohorts = pd.read_csv(d / "stats_cohorts.csv")
    tp = pd.read_csv(d / "stats_target_popularity.csv")
    cases = pd.read_csv(d / "case_studies.csv") if (d / "case_studies.csv").exists() else None
    out = d / "figures"
    paths = []
    paths += fig_model_means(means, out, note)
    paths += fig_paired_forest(comp, out, note)
    paths += fig_difference_distributions(wide, comp, out, note)
    paths += fig_win_loss_tie(comp, out, note)
    paths += fig_cohorts(cohorts, out, note)
    paths += fig_target_popularity(tp, out, note)
    paths += fig_scatter(wide, cases, out, note)
    if cases is not None and len(cases):
        paths += fig_case_table(cases, out, note)
    return paths


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Figures for the per-user analysis.")
    p.add_argument("--analysis-dir", required=True)
    args = p.parse_args(argv)
    for path in run(args.analysis_dir):
        print(path)


if __name__ == "__main__":
    main()
