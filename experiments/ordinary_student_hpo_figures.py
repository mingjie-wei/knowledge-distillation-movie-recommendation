"""Figures for the Ordinary Student hyperparameter optimisation (PNG 300 dpi + PDF).

Reads only the tables written by experiments/ordinary_student_hpo.py, so figures can be
redrawn without retraining:

    python -m experiments.ordinary_student_hpo_figures <experiment-dir>

Colour: the selected configuration is orange, the baseline grey, other shortlisted
configurations blue / green; every one also has its own marker and a text label.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HP = ("lr", "dropout", "weight_decay")
HP_LABEL = {"lr": "Learning rate", "dropout": "Dropout", "weight_decay": "Weight decay"}
SELECTED, BASELINE, OTHER, MUTED = "#f47230", "#6b6b6b", "#b8b8b8", "#d9d9d9"
EXTRA = ["#257de0", "#00b894"]
INK, GRID = "#222222", "#e6e6e6"
PHASE_STYLE = {"enqueued": ("s", BASELINE, "Baseline (enqueued)"),
               "random_startup": ("o", "#8fb3e0", "Random start-up"),
               "tpe": ("o", "#2f6db5", "TPE-guided")}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": "#888888",
    "axes.linewidth": 0.6, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
    "pdf.fonttype": 42})


def _fmt(value: float) -> str:
    return f"{value:g}"


def _save(fig, out: Path, name: str) -> list[Path]:
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=300)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def _note(fig, text: str, y: float = -0.02) -> None:
    fig.text(0.0, y, text, ha="left", va="top", fontsize=7.5, color="#555555", wrap=True)


def load(exp_dir: Path) -> dict:
    exp_dir = Path(exp_dir)
    read = lambda n: pd.read_csv(exp_dir / n) if (exp_dir / n).exists() else None  # noqa: E731
    meta = json.loads((exp_dir / "experiment.json").read_text())
    lock = (json.loads((exp_dir / "best_config.json").read_text())
            if (exp_dir / "best_config.json").exists() else None)
    imp = (json.loads((exp_dir / "param_importance.json").read_text())
           if (exp_dir / "param_importance.json").exists() else None)
    baseline = meta["protocol"]["baseline"]
    return {"trials": read("trials.csv"), "runs": read("training_runs.csv"),
            "robust": read("robustness_results.csv"), "final": read("final_seed_results.csv"),
            "epochs": read("epoch_logs.csv"), "lock": lock, "importance": imp, "meta": meta,
            "baseline_id": _cid(baseline),
            "selected_id": lock["config_id"] if lock else None}


def _cid(cfg) -> str:
    return f"lr{float(cfg['lr']):g}_do{float(cfg['dropout']):g}_wd{float(cfg['weight_decay']):g}"


def _style(cid: str, d: dict, others: list[str]) -> tuple[str, str, str]:
    if cid == d["selected_id"]:
        return SELECTED, "D", "selected"
    if cid == d["baseline_id"]:
        return BASELINE, "s", "baseline"
    i = others.index(cid) if cid in others else 0
    return EXTRA[i % len(EXTRA)], "o^"[i % 2], "shortlisted"


def unique_trials(trials: pd.DataFrame) -> pd.DataFrame:
    keep = (trials["state"] == "COMPLETE") & ~trials["is_duplicate"].astype(bool)
    return trials[keep].copy()


# ---------------------------------------------------------------------------------------------
def fig_history(d, out):
    t = d["trials"]
    u = unique_trials(t)
    dup = t[(t["state"] == "COMPLETE") & t["is_duplicate"].astype(bool)]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for phase, (marker, color, label) in PHASE_STYLE.items():
        s = u[u["sampler_phase"] == phase]
        if len(s):
            ax.scatter(s["trial"], s["objective_mean_ndcg@10"], marker=marker, s=34, color=color,
                       edgecolor="white", linewidth=0.6, label=label, zorder=3)
    if len(dup):
        ax.scatter(dup["trial"], dup["objective_mean_ndcg@10"], marker="o", s=34,
                   facecolor="none", edgecolor="#555555", linewidth=0.8,
                   label="Duplicate suggestion (score reused)", zorder=3)
    done = t[t["state"] == "COMPLETE"].sort_values("trial")
    ax.step(done["trial"], done["objective_mean_ndcg@10"].cummax(), where="post", color=INK,
            linewidth=1.2, label="Best so far", zorder=2)
    base = u.loc[u["config_id"] == d["baseline_id"], "objective_mean_ndcg@10"]
    if len(base):
        ax.axhline(base.iloc[0], color=BASELINE, linestyle="--", linewidth=0.9, zorder=1)
        ax.text(ax.get_xlim()[1], base.iloc[0], " baseline", va="center", fontsize=7.5,
                color=BASELINE)
    ax.set_xlabel("Optuna trial number")
    ax.set_ylabel("Mean validation NDCG@10\n(seeds 0 and 4)")
    ax.set_title("Stage 1: optimisation history")
    ax.legend(loc="lower right", fontsize=7.5)
    return _save(fig, out, "fig1_optimization_history")


def fig_importance(d, out):
    imp = d["importance"]
    if not imp or not imp.get("importance"):
        return []
    items = sorted(imp["importance"].items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(5.2, 2.2))
    ax.barh([HP_LABEL[k] for k, _ in items], [v for _, v in items], color="#2f6db5", height=0.5)
    for i, (_, v) in enumerate(items):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Normalised fANOVA importance")
    ax.set_title("Hyperparameter importance (exploratory)")
    ax.grid(axis="y", visible=False)
    _note(fig, f"Estimated from {imp['n_configurations']} unique Stage-1 configurations; "
               "not a reliable ranking with this few points.", y=-0.1)
    return _save(fig, out, "fig2_param_importance")


def fig_interactions(d, out):
    u = unique_trials(d["trials"])
    space = d["meta"]["protocol"]["search_space"]
    pairs = [("lr", "dropout"), ("lr", "weight_decay"), ("dropout", "weight_decay")]
    obj = "objective_mean_ndcg@10"
    vmin, vmax = u[obj].min(), u[obj].max()
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))
    fig.subplots_adjust(wspace=0.55)
    for ax, (a, b) in zip(axes, pairs):
        xs, ys = space[a], space[b]
        grid = np.full((len(ys), len(xs)), np.nan)
        count = np.zeros_like(grid, dtype=int)
        for i, yv in enumerate(ys):
            for j, xv in enumerate(xs):
                cell = u[np.isclose(u[a], xv) & np.isclose(u[b], yv)]
                count[i, j] = len(cell)
                if len(cell):
                    grid[i, j] = cell[obj].max()
        ax.set_facecolor("#f4f4f4")                                 # not evaluated
        im = ax.imshow(grid, cmap="Blues", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
        for i in range(len(ys)):
            for j in range(len(xs)):
                if count[i, j]:
                    dark = (grid[i, j] - vmin) / max(vmax - vmin, 1e-12) > 0.6
                    ax.text(j, i, f"{grid[i, j]:.3f}\n(n={count[i, j]})", ha="center",
                            va="center", fontsize=6.5, color="white" if dark else INK)
        ax.set_xticks(range(len(xs)), [_fmt(v) for v in xs], fontsize=7.5)
        ax.set_yticks(range(len(ys)), [_fmt(v) for v in ys], fontsize=7.5)
        ax.set_xlabel(HP_LABEL[a])
        ax.set_ylabel(HP_LABEL[b])
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.85, label="Best mean NDCG@10 in cell")
    fig.suptitle("Hyperparameter interactions (exploratory; grey = not evaluated)", y=1.02)
    _note(fig, "Each cell shows the best Stage-1 objective among evaluated configurations with "
               "that pair of values (n = how many); the third hyperparameter varies within a cell.")
    return _save(fig, out, "fig3_interactions")


def fig_marginal(d, out, name: str, number: int):
    u = unique_trials(d["trials"])
    seeds = sorted(int(c.split("seed")[1]) for c in u.columns if c.startswith("ndcg@10_seed"))
    values = d["meta"]["protocol"]["search_space"][name]
    pos = {v: i for i, v in enumerate(values)}
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for _, r in u.iterrows():
        x = pos[min(values, key=lambda v: abs(v - r[name]))] + rng.uniform(-0.12, 0.12)
        for s in seeds:
            ax.scatter(x, r[f"ndcg@10_seed{s}"], s=9, color=MUTED, zorder=2)
        is_sel, is_base = r["config_id"] == d["selected_id"], r["config_id"] == d["baseline_id"]
        color = SELECTED if is_sel else BASELINE if is_base else "#2f6db5"
        ax.scatter(x, r["objective_mean_ndcg@10"], s=46 if (is_sel or is_base) else 26,
                   marker="D" if is_sel else "s" if is_base else "o", color=color,
                   edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xticks(range(len(values)), [_fmt(v) for v in values])
    ax.set_xlabel(HP_LABEL[name])
    ax.set_ylabel("Validation NDCG@10")
    ax.set_title(f"{HP_LABEL[name]} vs validation performance (Stage 1)")
    handles = [plt.Line2D([], [], marker="o", ls="", color="#2f6db5", label="Configuration mean"),
               plt.Line2D([], [], marker="o", ls="", color=MUTED, markersize=4,
                          label="Single seed"),
               plt.Line2D([], [], marker="s", ls="", color=BASELINE, label="Baseline")]
    if d["selected_id"]:
        handles.append(plt.Line2D([], [], marker="D", ls="", color=SELECTED, label="Selected"))
    ax.legend(handles=handles, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _note(fig, "Other hyperparameters vary between points; this is a marginal view, not a "
               "controlled one-factor experiment.")
    return _save(fig, out, f"fig{number}_{name}_vs_ndcg")


def fig_curves(d, out):
    e = d["epochs"]
    if e is None or not len(e):
        return []
    ids = [c for c in (d["baseline_id"], d["selected_id"]) if c]
    ids = list(dict.fromkeys(ids))
    fig, axes = plt.subplots(2, len(ids), figsize=(4.3 * len(ids), 5.6), squeeze=False,
                             sharex=True, sharey="row")
    for col, cid in enumerate(ids):
        sub = e[e["config_id"] == cid]
        color = SELECTED if cid == d["selected_id"] else BASELINE
        role = "Selected" if cid == d["selected_id"] else "Baseline"
        if d["selected_id"] == d["baseline_id"]:
            role = "Selected = baseline"
        for seed, g in sub.groupby("seed"):
            final = g["stage"].iloc[0] == "stage4"
            kw = dict(color=color, linewidth=1.3 if final else 0.9, alpha=1.0 if final else 0.55,
                      linestyle="-" if final else "--")
            axes[0, col].plot(g["epoch"], g["train_loss"], **kw)
            axes[1, col].plot(g["epoch"], g["val_ndcg@10"], **kw)
            best = g.loc[g["val_ndcg@10"].idxmax()]
            axes[1, col].scatter(best["epoch"], best["val_ndcg@10"], s=14, color=color, zorder=3)
        axes[0, col].set_title(f"{role}\n{cid}")
        axes[1, col].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Training loss")
    axes[1, 0].set_ylabel("Validation NDCG@10")
    _note(fig, "Solid = final seeds 7-9, dashed = selection seeds (0, 4, 5, 6); dot = best epoch "
               "(saved checkpoint). Each run stops 20 epochs after its best epoch.")
    fig.suptitle("Learning curves", y=1.0)
    return _save(fig, out, "fig7_learning_curves")


def fig_matched(d, out):
    r = d["robust"]
    if r is None or not len(r):
        return []
    seeds = sorted(int(c.split("seed")[1]) for c in r.columns
                   if c.startswith("diff_vs_baseline_ndcg@10_seed"))
    runs = d["runs"]
    others = [c for c in r["config_id"] if c not in (d["selected_id"], d["baseline_id"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1, 1]})
    for _, row in r.iterrows():
        cid = row["config_id"]
        color, marker, _ = _style(cid, d, others)
        sub = runs[(runs["config_id"] == cid) & runs["seed"].isin(seeds)].set_index("seed")
        ys = [sub.loc[s, "ndcg@10"] for s in seeds]
        a1.plot(range(len(seeds)), ys, color=color, marker=marker, linewidth=1.0,
                markersize=5, label=cid)
        if cid != d["baseline_id"]:
            diffs = [row[f"diff_vs_baseline_ndcg@10_seed{s}"] for s in seeds]
            a2.plot(range(len(seeds)), diffs, color=color, marker=marker, linewidth=1.0,
                    markersize=5, label=cid)
    for ax in (a1, a2):
        ax.set_xticks(range(len(seeds)), [f"seed {s}" for s in seeds])
        ax.axvline(1.5, color="#999999", linewidth=0.6)
    a1.text(0.5, 1.0, "Stage 1 seeds", transform=a1.get_xaxis_transform(), ha="center",
            va="bottom", fontsize=7.5, color="#555555")
    a1.text(2.5, 1.0, "Stage 2 seeds", transform=a1.get_xaxis_transform(), ha="center",
            va="bottom", fontsize=7.5, color="#555555")
    a2.axhline(0, color=INK, linewidth=0.8)
    a1.set_ylabel("Validation NDCG@10")
    a2.set_ylabel("Difference from baseline (NDCG@10)")
    a1.set_title("Shortlisted configurations, matched seeds", pad=14)
    a2.set_title("Difference from baseline on the same seed", pad=14)
    a1.legend(fontsize=7, loc="lower left")
    _note(fig, "Seeds 5 and 6 also chose the winner, so its Stage-2 advantage is optimistic "
               "(winner's curse). Matched seeds share data order and initialisation per seed.")
    return _save(fig, out, "fig8_baseline_vs_optimized")


def fig_final(d, out):
    f = d["final"]
    if f is None or not len(f):
        return []
    per = f[~f["seed"].astype(str).isin(["mean", "sd (ddof=1)"])].copy()
    per["seed"] = per["seed"].astype(int)
    panels = [("ndcg@10", "NDCG@10\nall targets"), ("recall@10", "Recall@10\nall targets")]
    if "head_ndcg@10" in per:
        panels += [("head_ndcg@10", "NDCG@10\npopular targets"),
                   ("less_popular_ndcg@10", "NDCG@10\nless-popular targets")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.4))
    fig.subplots_adjust(wspace=0.55)
    markers = ["o", "s", "^", "D", "v"]
    for ax, (col, label) in zip(np.atleast_1d(axes), panels):
        vals = per[col].to_numpy(float)
        for i, (v, s) in enumerate(zip(vals, per["seed"])):
            ax.scatter(0.08 * i, v, color=SELECTED, s=30, zorder=3,
                       marker=markers[i % len(markers)], label=f"seed {s}")
        m, sd = vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0
        ax.errorbar(-0.18, m, yerr=sd, fmt="_", color=INK, capsize=4, markersize=12)
        ax.text(-0.24, m, f"{m:.4f}\n±{sd:.4f}", fontsize=7, ha="right", va="center")
        ax.set_xlim(-0.6, 0.5)
        ax.set_xticks([])
        ax.set_title(label, fontsize=9)
        pad = max((vals.max() - vals.min()) * 0.6, abs(m) * 0.02, 1e-4)
        ax.set_ylim(vals.min() - pad, vals.max() + pad)
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower right", handletextpad=0.2)
    fig.suptitle(f"Final independent training seeds: {d['selected_id']}", y=1.1)
    _note(fig, "Mean ± sample SD over training seeds 7-9 on the validation users (training "
               "replicates, not an independent data evaluation).")
    return _save(fig, out, "fig9_final_seeds")


def make_all(exp_dir: Path | str) -> list[Path]:
    exp_dir = Path(exp_dir)
    out = exp_dir / "figures"
    out.mkdir(exist_ok=True)
    d = load(exp_dir)
    paths = []
    if d["trials"] is not None:
        paths += fig_history(d, out) + fig_importance(d, out) + fig_interactions(d, out)
        for i, name in enumerate(HP, start=4):
            paths += fig_marginal(d, out, name, i)
    paths += fig_curves(d, out) + fig_matched(d, out) + fig_final(d, out)
    return paths


if __name__ == "__main__":
    for p in make_all(sys.argv[1]):
        print(p)
