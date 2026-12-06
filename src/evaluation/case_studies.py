"""Rule-based selection of case-study users, plus group-level evidence for each scenario.

Selection is fixed in CRITERIA before looking at any user and is applied to seed-averaged
NDCG@10, so one lucky seed cannot make a case. Within a scenario, users are chosen at fixed
positions of the qualifying set (the median and the most extreme), never by hand, and ties
are broken by user ID. Every qualifying user (not only the shown ones) enters the
scenario's evidence table, so the shown examples can be checked against their group.

Scenarios (m_X = seed-averaged NDCG@10 of model X for the user, d = m_A - m_B):
  A  distillation helps     d(distilled, ordinary) >= +TAU and distilled > ordinary in a
                            majority of seeds
  B  distillation hurts     d(distilled, ordinary) <= -TAU and ordinary > distilled in a
                            majority of seeds
  C  both students fail     m_ordinary == 0 and m_distilled == 0 (no hit in any seed)
  D1 teacher best           m_teacher - max(m_ordinary, m_distilled) >= TAU, majority of seeds
  D2 ordinary beats teacher d(ordinary, teacher) >= TAU, majority of seeds
  D3 distilled beats teacher d(distilled, teacher) >= TAU, majority of seeds
  E  typical                closest to the median d(distilled, ordinary) over ALL users,
                            ties broken by closeness of mean(m_ordinary, m_distilled) to its
                            median, then by user ID

Observable evidence only: overlaps, ranks, popularity of the lists. Explanations such as
"teacher transfer" are hypotheses the evidence is consistent (or not) with.

    python -m src.evaluation.case_studies --analysis-dir <output dir of per_user_analysis>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.per_user_analysis import MODEL_LABELS, NEURAL_MODELS, load_catalog

CRITERIA = {
    "tau_ndcg": 0.10,               # "substantial" seed-averaged NDCG@10 difference
    "majority_of_seeds": True,      # direction must hold in > half of the seeds
    "cases_per_scenario": 2,        # median-position and most extreme qualifying user
    "typical_cases": 2,
    "metric": "ndcg@10",
}

SCENARIOS = {
    "A": "Distillation helps (Distilled ≫ Ordinary)",
    "B": "Distillation hurts (Ordinary ≫ Distilled)",
    "C": "Both students fail (no hit in any seed)",
    "D1": "Teacher beats both students",
    "D2": "Ordinary Student beats Teacher",
    "D3": "Distilled Student beats Teacher",
    "E": "Typical user (median Distilled − Ordinary difference)",
}


def user_summary(wide: pd.DataFrame, metric: str = "ndcg@10") -> pd.DataFrame:
    """Per user: seed-averaged metric per model and the number of seeds each pairwise
    direction holds in."""
    g = wide.groupby("user_id")
    s = pd.DataFrame({f"m_{m}": g[f"{metric}_{m}"].mean() for m in NEURAL_MODELS})
    s["n_seeds"] = g["seed"].nunique()
    v = {m: wide[f"{metric}_{m}"] for m in NEURAL_MODELS}
    wins = {
        "seeds_distilled_gt_ordinary": v["distilled"] > v["ordinary"],
        "seeds_ordinary_gt_distilled": v["ordinary"] > v["distilled"],
        "seeds_teacher_gt_both": v["teacher"] > np.maximum(v["ordinary"], v["distilled"]),
        "seeds_ordinary_gt_teacher": v["ordinary"] > v["teacher"],
        "seeds_distilled_gt_teacher": v["distilled"] > v["teacher"],
    }
    for name, flag in wins.items():
        s[name] = flag.groupby(wide["user_id"]).sum()
    s["d_distilled_ordinary"] = s["m_distilled"] - s["m_ordinary"]
    s["d_ordinary_teacher"] = s["m_ordinary"] - s["m_teacher"]
    s["d_distilled_teacher"] = s["m_distilled"] - s["m_teacher"]
    s["d_teacher_best_student"] = s["m_teacher"] - s[["m_ordinary", "m_distilled"]].max(axis=1)
    s["m_students"] = s[["m_ordinary", "m_distilled"]].mean(axis=1)
    return s.reset_index()


def _majority(count: pd.Series, n_seeds: pd.Series) -> pd.Series:
    return count > n_seeds / 2


def qualifying_users(summary: pd.DataFrame, criteria: dict = CRITERIA) -> dict[str, pd.DataFrame]:
    """Scenario -> qualifying users, sorted so the most extreme comes LAST."""
    tau, s = criteria["tau_ndcg"], summary
    maj = (lambda col: _majority(s[col], s["n_seeds"])) if criteria["majority_of_seeds"] \
        else (lambda col: s[col] > 0)
    sets = {
        "A": (s[(s.d_distilled_ordinary >= tau) & maj("seeds_distilled_gt_ordinary")], "d_distilled_ordinary", False),
        "B": (s[(s.d_distilled_ordinary <= -tau) & maj("seeds_ordinary_gt_distilled")], "d_distilled_ordinary", True),
        "C": (s[(s.m_ordinary == 0) & (s.m_distilled == 0)], None, None),
        "D1": (s[(s.d_teacher_best_student >= tau) & maj("seeds_teacher_gt_both")], "d_teacher_best_student", False),
        "D2": (s[(s.d_ordinary_teacher >= tau) & maj("seeds_ordinary_gt_teacher")], "d_ordinary_teacher", False),
        "D3": (s[(s.d_distilled_teacher >= tau) & maj("seeds_distilled_gt_teacher")], "d_distilled_teacher", False),
    }
    out = {}
    for name, (df, col, descending) in sets.items():
        if col is None:
            out[name] = df.sort_values("user_id")
        else:
            key = -df[col] if descending else df[col]
            out[name] = df.assign(_k=key).sort_values(["_k", "user_id"]).drop(columns="_k")
    return out


def pick_positions(df: pd.DataFrame, n: int) -> list[int]:
    """User IDs at the median position and the end (most extreme) of a sorted set."""
    if df.empty or n <= 0:
        return []
    ids = df["user_id"].tolist()
    positions = [len(ids) - 1] if n == 1 else sorted({(len(ids) - 1) // 2, len(ids) - 1})
    if n > 2:
        positions = sorted({round(q * (len(ids) - 1)) for q in np.linspace(0.5, 1.0, n)})
    return [ids[p] for p in positions]


def pick_representative(df: pd.DataFrame, queries: pd.DataFrame, n: int) -> list[int]:
    """Scenario C: users closest to the group's median log target size and log history
    length (standardised), ties by user ID."""
    if df.empty:
        return []
    q = queries.set_index("user_id").loc[df["user_id"]]
    feats = np.log(q[["target_size", "history_length_full"]].astype(float))
    z = (feats - feats.median()) / feats.std(ddof=0).replace(0, 1)
    dist = np.sqrt((z ** 2).sum(axis=1))
    order = pd.DataFrame({"user_id": dist.index, "dist": dist.to_numpy()}).sort_values(["dist", "user_id"])
    return order["user_id"].head(n).tolist()


def pick_typical(summary: pd.DataFrame, n: int) -> list[int]:
    d, m = summary["d_distilled_ordinary"], summary["m_students"]
    order = summary.assign(_a=(d - d.median()).abs(), _b=(m - m.median()).abs())
    return order.sort_values(["_a", "_b", "user_id"])["user_id"].head(n).tolist()


def select_cases(wide: pd.DataFrame, queries: pd.DataFrame, criteria: dict = CRITERIA):
    summary = user_summary(wide, criteria["metric"])
    qualifying = qualifying_users(summary, criteria)
    n = criteria["cases_per_scenario"]
    chosen = {k: (pick_representative(v, queries, n) if k == "C" else pick_positions(v, n))
              for k, v in qualifying.items()}
    chosen["E"] = pick_typical(summary, criteria["typical_cases"])
    return summary, qualifying, chosen


# ---------------------------------------------------------------------------------------------
# Evidence tables
# ---------------------------------------------------------------------------------------------
def scenario_evidence(wide: pd.DataFrame, queries: pd.DataFrame, summary: pd.DataFrame,
                      qualifying: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Group means for every qualifying user of each scenario, next to all users."""
    per_user = wide.groupby("user_id").agg(
        overlap_distilled_teacher=("teacher_overlap@10_distilled", "mean"),
        overlap_ordinary_teacher=("teacher_overlap@10_ordinary", "mean"),
        rec_head_share_distilled=("rec_head_share_distilled", "mean"),
        rec_head_share_ordinary=("rec_head_share_ordinary", "mean"),
        rec_head_share_teacher=("rec_head_share_teacher", "mean"),
        popularity_overlap_distilled=("popularity_overlap@10_distilled", "mean"),
        popularity_overlap_ordinary=("popularity_overlap@10_ordinary", "mean"),
        best_rank_teacher=("best_target_rank_teacher", "median"),
        best_rank_ordinary=("best_target_rank_ordinary", "median"),
        best_rank_distilled=("best_target_rank_distilled", "median"),
    )
    q = queries.set_index("user_id")
    groups = {"All users": summary["user_id"]} | {f"{k}: {SCENARIOS[k]}": v["user_id"]
                                                  for k, v in qualifying.items()}
    rows = []
    for name, users in groups.items():
        users = list(users)
        row = {"group": name, "n_users": len(users)}
        if users:
            s = summary.set_index("user_id").loc[users]
            p, qq = per_user.loc[users], q.loc[users]
            row |= {f"mean_ndcg_{m}": s[f"m_{m}"].mean() for m in NEURAL_MODELS}
            row |= p.mean().to_dict()
            row |= {"median_history_length": qq["history_length_full"].median(),
                    "share_truncated": qq["truncated"].mean(),
                    "median_target_size": qq["target_size"].median(),
                    "mean_target_less_popular_share": qq["target_less_popular_share"].mean(),
                    "mean_history_genre_entropy": qq["history_genre_entropy"].mean(),
                    "mean_history_target_genre_cosine": qq["history_target_genre_cosine"].mean()}
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Case write-ups
# ---------------------------------------------------------------------------------------------
def display_seed(long_user: pd.DataFrame, a: str, b: str) -> int:
    """Seed whose A - B NDCG difference is closest to the user's seed average (ties: lowest
    seed), so the shown lists are representative of that user, not the best seed."""
    piv = long_user.pivot(index="seed", columns="model", values="ndcg@10")
    d = piv[a] - piv[b]
    return int((d - d.mean()).abs().sort_values(kind="stable").index[0])


SCENARIO_PAIR = {"A": ("distilled", "ordinary"), "B": ("distilled", "ordinary"),
                 "C": ("distilled", "ordinary"), "E": ("distilled", "ordinary"),
                 "D1": ("teacher", "distilled"), "D2": ("ordinary", "teacher"),
                 "D3": ("distilled", "teacher")}


def case_record(scenario: str, user_id: int, long: pd.DataFrame, queries: pd.DataFrame,
                summary: pd.DataFrame, catalog_titles: dict[int, str]) -> dict:
    lu = long[long["user_id"] == user_id]
    a, b = SCENARIO_PAIR[scenario]
    seed = display_seed(lu[lu["model"].isin(NEURAL_MODELS)], a, b)
    q = queries.set_index("user_id").loc[user_id]
    s = summary.set_index("user_id").loc[user_id]
    targets = json.loads(q["target_ids"])
    rec = {"scenario": scenario, "user_id": int(user_id), "display_seed": seed,
           "history_length_full": int(q["history_length_full"]), "input_length": int(q["input_length"]),
           "n_prior_rated": int(q["n_prior_rated"]), "target_size": int(q["target_size"]),
           "n_less_popular_targets": int(q["n_less_popular_targets"]),
           "history_recent_titles": q["history_recent_titles"], "target_titles": q["target_titles"]}
    for m in NEURAL_MODELS:
        rec[f"mean_ndcg_{m}"] = float(s[f"m_{m}"])
        per_seed = lu[lu["model"] == m].sort_values("seed")
        rec[f"ndcg_by_seed_{m}"] = json.dumps([round(x, 4) for x in per_seed["ndcg@10"]])
    shown = lu[lu["seed"] == seed].set_index("model")
    for m in shown.index:
        rec[f"top10_{m}"] = shown.at[m, "top10_ids"]
        rec[f"ndcg_{m}"] = float(shown.at[m, "ndcg@10"])
        rec[f"recall_{m}"] = float(shown.at[m, "recall@10"])
        rec[f"hits_{m}"] = int(shown.at[m, "hits@10"])
        rec[f"target_ranks_{m}"] = shown.at[m, "target_ranks"]
    rec["target_ids"] = json.dumps(targets)
    return rec


def _fmt_list(ids, targets, titles, limit=10) -> str:
    out = []
    for i in ids[:limit]:
        mark = "**✓** " if i in targets else ""
        out.append(f"{mark}{titles.get(i, str(i))}")
    return "; ".join(out)


def case_markdown(rec: dict, titles: dict[int, str]) -> str:
    targets = json.loads(rec["target_ids"])
    lines = [f"#### Case {rec['scenario']} — user {rec['user_id']} (lists shown for seed "
             f"{rec['display_seed']})",
             f"- History: {rec['history_length_full']} earlier positives "
             f"({rec['input_length']} used as input); {rec['n_prior_rated']} movies rated before "
             f"(all excluded). Most recent input: {rec['history_recent_titles']}",
             f"- Target hour ({rec['target_size']} movies, {rec['n_less_popular_targets']} less "
             f"popular): {rec['target_titles']}",
             "",
             "| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |",
             "|---|---|---|---|---|---|"]
    for m in ("teacher", "ordinary", "distilled", "popularity"):
        if f"top10_{m}" not in rec:
            continue
        ranks = json.loads(rec[f"target_ranks_{m}"])
        by_seed = rec.get(f"ndcg_by_seed_{m}", "—")
        lines.append(f"| {MODEL_LABELS[m]} | {by_seed} | {rec[f'ndcg_{m}']:.3f} | "
                     f"{rec[f'hits_{m}']}/{rec['target_size']} | {min(ranks)} | "
                     f"{_fmt_list(json.loads(rec[f'top10_{m}']), targets, titles)} |")
    return "\n".join(lines)


def run(analysis_dir: Path | str, data_dir: Path | str, criteria: dict = CRITERIA) -> dict:
    d = Path(analysis_dir)
    wide = pd.read_csv(d / "per_user_wide.csv")
    long = pd.read_csv(d / "per_user_long.csv")
    queries = pd.read_csv(d / "per_user_queries.csv")
    catalog, _ = load_catalog(data_dir)
    titles = catalog["title"].to_dict()
    (d / "case_criteria.json").write_text(json.dumps({"criteria": criteria, "scenarios": SCENARIOS},
                                                     indent=2, ensure_ascii=False) + "\n")
    summary, qualifying, chosen = select_cases(wide, queries, criteria)
    evidence = scenario_evidence(wide, queries, summary, qualifying)
    records = [case_record(k, u, long, queries, summary, titles)
               for k in SCENARIOS for u in chosen.get(k, [])]
    summary.to_csv(d / "case_user_summary.csv", index=False)
    evidence.to_csv(d / "case_scenario_evidence.csv", index=False)
    pd.DataFrame(records).to_csv(d / "case_studies.csv", index=False)

    md = ["# Case studies (generated)", "",
          f"Selection rules: see `case_criteria.json` (τ = {criteria['tau_ndcg']} seed-averaged "
          f"NDCG@10; direction must hold in a majority of seeds). Counts are qualifying users.", ""]
    for k, title in SCENARIOS.items():
        n = len(summary) if k == "E" else len(qualifying[k])
        md += [f"### {k}. {title} — {n} qualifying users", ""]
        for r in [r for r in records if r["scenario"] == k]:
            md += [case_markdown(r, titles), ""]
        if not any(r["scenario"] == k for r in records):
            md += ["_No user meets this rule._", ""]
    (d / "case_studies.md").write_text("\n".join(md))
    return {"summary": summary, "qualifying": qualifying, "chosen": chosen,
            "evidence": evidence, "records": records}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Rule-based case-study selection.")
    p.add_argument("--analysis-dir", required=True)
    p.add_argument("--data-dir", default="outputs/processed")
    args = p.parse_args(argv)
    out = run(args.analysis_dir, args.data_dir)
    for k, v in out["qualifying"].items():
        print(f"{k:3s} {SCENARIOS[k]:55s} qualifying {len(v):4d}  shown {out['chosen'][k]}")
    print(f"E   {SCENARIOS['E']:55s} shown {out['chosen']['E']}")


if __name__ == "__main__":
    main()
