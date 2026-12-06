"""Test-set case studies for the final models, using the earlier rule-based selection.

Reuses src.evaluation.case_studies (rules fixed in CRITERIA: seed-averaged NDCG@10,
tau = 0.10, direction in a majority of seeds, median-position and most-extreme user per
scenario). Adds:
  * scenario C*: all three neural models fail for the user in every seed (the existing
    scenario C only requires both students to fail), picked with the same
    representative-user rule as C;
  * non-sensitive enriched-feature descriptors for each case, read from the saved test
    feature rows (rating strength, recency, gap and hour-membership of the input window);
  * popularity descriptors of targets and lists.

The committed output is pseudonymised: no MovieLens user IDs, timestamps, or profile/ZIP
values; history is limited to the five most recent input titles. The full table with
user IDs is written only to --private-dir (kept outside Git).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.case_studies import (CRITERIA, SCENARIOS, pick_representative,
                                         qualifying_users, select_cases, user_summary)

L = 50
RECENCY = {1: "< 1 hour", 2: "1 hour – 1 day", 3: "1 – 7 days", 4: "7 – 30 days",
           5: "30 – 365 days", 6: "≥ 365 days"}
MODELS = ("teacher", "ordinary", "distilled", "popularity")
LABEL = {"teacher": "Teacher", "ordinary": "Ordinary", "distilled": "Distilled",
         "popularity": "Popularity"}


def context_descriptors(packed_row: np.ndarray) -> dict:
    hist = packed_row[:L]
    ctx = packed_row[L:5 * L].reshape(L, 4)
    valid = hist > 0
    c = ctx[valid]
    last = ctx[np.flatnonzero(valid)[-1]] if valid.any() else np.zeros(4, int)
    return dict(input_items=int(valid.sum()),
                share_five_star=float((c[:, 0] == 2).mean()) if len(c) else np.nan,
                share_in_multi_item_hours=float((c[:, 3] == 2).mean()) if len(c) else np.nan,
                last_input_recency=RECENCY.get(int(last[1]), "n/a"),
                last_input_gap_to_previous_hour=RECENCY.get(int(last[2]), "first hour"))


def build(analysis_dir: Path, features: Path, catalog_path: Path) -> tuple[pd.DataFrame, dict]:
    wide = pd.read_csv(analysis_dir / "per_user_wide.csv")
    long = pd.read_csv(analysis_dir / "per_user_long.csv")
    queries = pd.read_csv(analysis_dir / "per_user_queries.csv")
    catalog = pd.read_csv(catalog_path).set_index("item_id")
    test = np.load(features / "test_features.npz")
    row_of = {int(u): i for i, u in enumerate(test["test_user_ids"])}
    summary = user_summary(wide)
    qual = qualifying_users(summary, CRITERIA)
    _, _, chosen = select_cases(wide, queries, CRITERIA)
    all_fail = summary[(summary.m_teacher == 0) & (summary.m_ordinary == 0)
                       & (summary.m_distilled == 0)].sort_values("user_id")
    qual["C*"] = all_fail
    picks = {k: list(v) for k, v in chosen.items()}
    picks["C*"] = pick_representative(all_fail, queries, CRITERIA["cases_per_scenario"])
    s = summary.set_index("user_id")
    q = queries.set_index("user_id")
    rows = []
    for scen in ["A", "B", "C", "C*", "D1", "D2", "D3", "E"]:
        for k, uid in enumerate(picks.get(scen, []), 1):
            lu = long[long.user_id == uid]
            # show the seed whose distilled-minus-ordinary difference is closest to the mean
            d = wide[wide.user_id == uid].set_index("seed")
            diff = d["ndcg@10_distilled"] - d["ndcg@10_ordinary"]
            seed = int((diff - diff.mean()).abs().sort_values(kind="stable").index[0])
            targets = json.loads(q.loc[uid, "target_ids"])
            row = dict(case_id=f"{scen}-{k}", scenario=scen, user_id=int(uid), display_seed=seed,
                       n_qualifying=len(qual[scen]) if scen in qual else len(s),
                       history_length=int(q.loc[uid, "history_length_full"]),
                       recent_history=" | ".join(str(q.loc[uid, "history_recent_titles"]).split(" | ")[-5:]),
                       target_size=len(targets),
                       targets=" | ".join(catalog.loc[t, "title"] for t in targets[:6])
                       + (f" (+{len(targets) - 6} more)" if len(targets) > 6 else ""),
                       n_less_popular_targets=int(sum(catalog.loc[t, "cohort"] != "head" for t in targets)),
                       target_median_pop_rank=float(np.median([catalog.loc[t, "popularity_rank"] for t in targets])),
                       **context_descriptors(test["test"][row_of[int(uid)]]))
            for m in MODELS:
                r = lu[(lu.model == m) & (lu.seed == seed)].iloc[0]
                top = json.loads(r["top10_ids"])
                row[f"top10_{m}"] = "; ".join(("✓ " if i in targets else "") + catalog.loc[i, "title"]
                                              for i in top)
                row[f"ndcg_{m}"] = float(r["ndcg@10"])
                row[f"recall_{m}"] = float(r["recall@10"])
                row[f"target_ranks_{m}"] = r["target_ranks"]
                row[f"rec_head_share_{m}"] = float(r["rec_head_share"])
                if m != "popularity":
                    row[f"ndcg_by_seed_{m}"] = json.dumps(
                        [round(float(x), 3) for x in d[f"ndcg@10_{m}"].tolist()])
            for col in ("seeds_distilled_gt_ordinary", "seeds_ordinary_gt_distilled",
                        "seeds_teacher_gt_both", "seeds_ordinary_gt_teacher",
                        "seeds_distilled_gt_teacher"):
                row[col] = int(s.loc[uid, col])
            rows.append(row)
    counts = {k: len(v) for k, v in qual.items()}
    # Group-level context descriptors for every qualifying user (not only the shown cases)
    desc = pd.DataFrame([dict(user_id=int(u), **context_descriptors(test["test"][i]))
                         for u, i in row_of.items()]).set_index("user_id")
    groups = [("All users", desc.index)] + [(f"{k}: {({**SCENARIOS, 'C*': 'All neural models fail'})[k]}",
                                             v.user_id) for k, v in qual.items()]
    evidence = []
    for name, ids in groups:
        d = desc.loc[list(ids)]
        rec = d.last_input_recency.value_counts(normalize=True)
        evidence.append(dict(group=name, n_users=len(d), share_five_star=d.share_five_star.mean(),
                             share_in_multi_item_hours=d.share_in_multi_item_hours.mean(),
                             median_input_items=d.input_items.median(),
                             **{f"last_input_{k}": float(rec.get(k, 0.0)) for k in RECENCY.values()}))
    return pd.DataFrame(rows), counts, pd.DataFrame(evidence)


def markdown(cases: pd.DataFrame, counts: dict) -> str:
    title = {**SCENARIOS, "C*": "All three neural models fail (no hit in any seed)"}
    out = ["# Test-set case studies (generated, pseudonymised)", "",
           "Selection rules: `src/evaluation/case_studies.py` CRITERIA (seed-averaged NDCG@10, "
           "τ = 0.10, direction in a majority of the three seeds; the median-position and the most "
           "extreme qualifying user are shown). C* uses the representative-user rule of C. "
           "User IDs, timestamps and profile values are omitted; history shows the five most recent "
           "input titles. ✓ marks a target.", ""]
    for scen in ["A", "B", "C", "C*", "D1", "D2", "D3", "E"]:
        sub = cases[cases.scenario == scen]
        n = counts.get(scen, "all 954")
        out += [f"## {scen}. {title[scen]} — {n} qualifying users", ""]
        for r in sub.to_dict("records"):
            out += [f"### Case {r['case_id']} (lists from seed {r['display_seed']})", "",
                    f"- History: {r['history_length']} earlier positives ({r['input_items']} used). "
                    f"Five most recent inputs (oldest first): {r['recent_history']}",
                    f"- Input context: {100 * r['share_five_star']:.0f}% five-star; "
                    f"{100 * r['share_in_multi_item_hours']:.0f}% in multi-movie hours; most recent "
                    f"input {r['last_input_recency']} before the target hour.",
                    f"- Target hour: {r['target_size']} movies, {r['n_less_popular_targets']} less popular "
                    f"(median popularity rank {r['target_median_pop_rank']:.0f}): {r['targets']}",
                    f"- Seeds (of 3) where Distilled > Ordinary: {r['seeds_distilled_gt_ordinary']}; "
                    f"Ordinary > Distilled: {r['seeds_ordinary_gt_distilled']}; Teacher > both: "
                    f"{r['seeds_teacher_gt_both']}", "",
                    "| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |",
                    "|---|---|---|---|---|---|"]
            for m in MODELS:
                by_seed = r.get(f"ndcg_by_seed_{m}", "deterministic")
                out.append(f"| {LABEL[m]} | {by_seed} | {r[f'ndcg_{m}']:.3f} / {r[f'recall_{m}']:.3f} | "
                           f"{r[f'target_ranks_{m}']} | {r[f'rec_head_share_{m}']:.2f} | {r[f'top10_{m}']} |")
            out.append("")
    return "\n".join(out) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis-dir", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--private-dir", type=Path, required=True)
    a = p.parse_args(argv)
    cases, counts, evidence = build(a.analysis_dir, a.features, a.catalog)
    a.private_dir.mkdir(parents=True, exist_ok=True)
    cases.to_csv(a.private_dir / "case_studies_with_user_ids.csv", index=False)
    public = cases.drop(columns=["user_id"])
    a.output_dir.mkdir(parents=True, exist_ok=True)
    public.to_csv(a.output_dir / "case_studies_test.csv", index=False)
    (a.output_dir / "case_studies_test.md").write_text(markdown(public, counts))
    evidence.to_csv(a.output_dir / "case_scenario_context.csv", index=False)
    (a.output_dir / "case_scenario_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
