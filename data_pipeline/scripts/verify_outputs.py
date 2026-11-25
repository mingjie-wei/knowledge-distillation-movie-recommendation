#!/usr/bin/env python3
"""Independently verify the processed outputs against the raw MovieLens archive.

    python scripts/verify_outputs.py                     # writes outputs/reports/validation_report.md

This script deliberately does NOT import src/. It re-parses the raw zip with plain Python and
recomputes every expectation with naive, per-user logic (direct filtering of raw ratings).
Exit status is non-zero if any check fails. Reference counts from the team EDA are compared
and reported; they are never used to produce outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_MD5 = "c4d9eecfca2ab87c1945afe126590906"
EDA_REFERENCE = {  # from ~/ece661-kd-recsys outputs/eda (team EDA); comparison only
    "ratings": 1_000_209, "positive_ratings_all_periods": 575_281, "train_records": 800_168,
    "train_positive_ratings": 463_021, "catalog_size": 3_469, "head_movies": 694,
    "training_examples": 252_451, "validation_queries": 481, "validation_targets": 643,
    "test_queries": 954, "test_targets": 1_250,
    "train_cut_utc": "2000-12-02 14:52:18 UTC", "validation_cut_utc": "2000-12-29 23:43:34 UTC",
}

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "passed": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return bool(ok)


def utc(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def csr(values, offsets, i):
    return values[offsets[i]:offsets[i + 1]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=ROOT / "data/raw/ml-1m.zip")
    ap.add_argument("--processed", type=Path, default=ROOT / "outputs/processed")
    ap.add_argument("--report", type=Path, default=ROOT / "outputs/reports/validation_report.md")
    ap.add_argument("--sample", type=int, default=5000, help="training examples checked row-by-row")
    ap.add_argument("--seed", type=int, default=661)
    ap.add_argument("--skip-tests", action="store_true", help="do not run the pytest suite")
    args = ap.parse_args()
    P = args.processed

    # ---- 1. raw data, parsed independently ---------------------------------------------------
    md5 = hashlib.md5(args.source.read_bytes()).hexdigest()
    check("archive MD5 equals official MovieLens 1M", md5 == OFFICIAL_MD5, md5)
    with zipfile.ZipFile(args.source) as zf:
        lines = zf.read("ml-1m/ratings.dat").decode("latin-1").splitlines()
        movie_lines = zf.read("ml-1m/movies.dat").decode("latin-1").splitlines()
    raw = [tuple(int(x) for x in ln.split("::")) for ln in lines if ln]
    titles = {int(ln.split("::")[0]): ln.split("::")[1] for ln in movie_lines if ln}
    n = len(raw)
    ts_sorted = sorted(r[3] for r in raw)
    train_cut = ts_sorted[math.ceil(n * 8 / 10) - 1]
    val_cut = ts_sorted[math.ceil(n * 9 / 10) - 1]
    split_of = lambda t: "train" if t <= train_cut else ("validation" if t <= val_cut else "test")

    by_user: dict[int, list[tuple]] = defaultdict(list)          # (ts, movie, rating)
    for u, m, rt, t in raw:
        by_user[u].append((t, m, rt))
    for u in by_user:
        by_user[u].sort()

    train_pos_count: dict[int, int] = defaultdict(int)
    user_train_pos: dict[int, int] = defaultdict(int)
    for u, m, rt, t in raw:
        if rt >= 4 and t <= train_cut:
            train_pos_count[m] += 1
            user_train_pos[u] += 1
    catalog_raw = sorted(train_pos_count)
    m2i = {m: i + 1 for i, m in enumerate(catalog_raw)}
    N = len(catalog_raw)

    manifest = json.loads((P / "manifest.json").read_text())
    c = manifest["counts"]
    check("manifest cutoffs equal independently computed cutoffs",
          manifest["cutoffs"]["train_cut_unix"] == train_cut
          and manifest["cutoffs"]["validation_cut_unix"] == val_cut,
          f"train {utc(train_cut)}, validation {utc(val_cut)}")
    ties = sum(1 for t in ts_sorted if t == train_cut), sum(1 for t in ts_sorted if t == val_cut)
    check("records at each cutoff timestamp kept in the earlier split",
          c["records"]["train"] == sum(1 for t in ts_sorted if t <= train_cut)
          and c["records"]["validation"] == sum(1 for t in ts_sorted if train_cut < t <= val_cut),
          f"{ties[0]} record(s) at train cut, {ties[1]} at validation cut")

    # ---- 2. outputs exist and match manifest checksums ---------------------------------------
    for name, meta in manifest["outputs"].items():
        p = P / name
        ok = p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"]
        check(f"output {name} present and sha256 matches manifest", ok)

    # ---- 3. catalog ---------------------------------------------------------------------------
    import csv
    with open(P / "catalog.csv", newline="", encoding="utf-8") as f:
        cat = list(csv.DictReader(f))
    check("catalog = movies with >=1 positive training rating", [int(r["movie_id"]) for r in cat] == catalog_raw,
          f"N = {N}")
    check("item IDs contiguous 1..N by ascending raw movie ID; 0 unused (padding)",
          [int(r["item_id"]) for r in cat] == list(range(1, N + 1)))
    check("train_positive_count matches raw", all(int(r["train_positive_count"]) == train_pos_count[int(r["movie_id"])] for r in cat))
    ranked = sorted(catalog_raw, key=lambda m: (-train_pos_count[m], m))
    head = set(ranked[:math.ceil(N / 5)])
    check("head = top ceil(20% N) by count, ties by movie ID",
          {int(r["movie_id"]) for r in cat if r["cohort"] == "head"} == head, f"{len(head)} head movies")
    check("titles match movies.dat", all(r["title"] == titles[int(r["movie_id"])] for r in cat))

    # ---- 4. training examples -----------------------------------------------------------------
    t50, t100 = load(P / "train_L50.npz"), load(P / "train_L100.npz")
    expected = {}  # (user, ts) -> (history_full_len, frozenset targets)
    for u, evs in by_user.items():
        hist_len, groups = 0, defaultdict(list)
        for t, m, rt in evs:
            if t <= train_cut and rt >= 4:
                groups[t].append(m)
        for k, t in enumerate(sorted(groups)):
            if k > 0:
                expected[(u, t)] = (hist_len, frozenset(m2i[m] for m in groups[t]))
            hist_len += len(groups[t])
    got = {}
    for i in range(len(t50["sample_id"])):
        got[(int(t50["user_id"][i]), int(t50["target_timestamp"][i]))] = (
            int(t50["history_length_full"][i]),
            frozenset(csr(t50["target_item_ids"], t50["target_offsets"], i).tolist()))
    check("training example keys (user, target timestamp) match raw recomputation",
          set(got) == set(expected), f"{len(got):,} examples")
    check("training target sets and uncapped history lengths match raw for ALL examples", got == expected)
    check("no duplicate (user, timestamp) examples; each simultaneous group is one example",
          len(got) == len(t50["sample_id"]))
    check("training examples contain no held-out interactions (targets and inputs <= train cut)",
          int(t50["target_timestamp"].max()) <= train_cut
          and int(t100["history_timestamps"].max()) <= train_cut)
    for L, d in ((50, t50), (100, t100)):
        h, ht = d["history"], d["history_timestamps"]
        strictly = np.all((ht < d["target_timestamp"][:, None]) | (h == 0))
        check(f"L={L}: every input item is strictly earlier than its target timestamp", bool(strictly))
        check(f"L={L}: padding is 0 and left-aligned; input_length = min(full, L)",
              bool(np.all((h > 0).sum(1) == d["input_length"]))
              and bool(np.all(d["input_length"] == np.minimum(d["history_length_full"], L)))
              and bool(np.all(np.diff((h > 0).astype(np.int8), axis=1) >= 0))
              and bool(np.all(ht[h == 0] == 0)))
        check(f"L={L}: item IDs within [0, N]", int(h.max()) <= N and int(d["target_item_ids"].max()) <= N
              and int(d["target_item_ids"].min()) >= 1)
    shared = ("sample_id", "user_id", "target_timestamp", "history_length_full",
              "target_offsets", "target_item_ids", "target_size")
    check("50/100 variants share identical sample IDs, users, timestamps, targets",
          all(np.array_equal(t50[k], t100[k]) for k in shared))
    check("50-item window equals last 50 positions of the 100-item window",
          np.array_equal(t50["history"], t100["history"][:, -50:])
          and np.array_equal(t50["history_timestamps"], t100["history_timestamps"][:, -50:]))
    # Row-by-row raw check on a random sample (direct filtering of raw ratings).
    rng = random.Random(args.seed)
    sample = rng.sample(range(len(t50["sample_id"])), min(args.sample, len(t50["sample_id"])))
    bad = 0
    for i in sample:
        u, t = int(t100["user_id"][i]), int(t100["target_timestamp"][i])
        prior = [(tt, m) for tt, m, rt in by_user[u] if tt < t and rt >= 4 and m in m2i]
        prior.sort()
        for L, d in ((50, t50), (100, t100)):
            exp_items = [m2i[m] for _, m in prior][-L:]
            exp_ts = [tt for tt, _ in prior][-L:]
            row = d["history"][i]
            if row[L - len(exp_items):].tolist() != exp_items or \
               d["history_timestamps"][i][L - len(exp_ts):].tolist() != exp_ts:
                bad += 1
    check(f"histories of {len(sample):,} random examples equal direct raw filtering (both L)", bad == 0,
          f"{bad} mismatches")
    tie_rows = int(np.sum((np.diff(t50["history_timestamps"], axis=1) == 0) & (t50["history"][:, 1:] > 0)))
    check("tied history items identifiable via equal history_timestamps", tie_rows > 0,
          f"{tie_rows:,} adjacent tied pairs in L=50 windows")

    # ---- 5. evaluation queries -----------------------------------------------------------------
    query_stats = {}
    for split, lo, hi in (("validation", train_cut, val_cut), ("test", val_cut, float("inf"))):
        q = load(P / f"{split}_queries.npz")
        exp_q = {}
        for u, evs in by_user.items():
            if user_train_pos[u] < 5:
                continue
            seen_before: set = set()
            i = 0
            while i < len(evs):
                t = evs[i][0]
                grp = [e for e in evs[i:] if e[0] == t]
                if lo < t <= hi:
                    tg = {m2i[m] for _, m, rt in grp if rt >= 4 and m in m2i and m not in seen_before}
                    if tg:
                        exp_q[u] = (t, frozenset(tg))
                        break
                if t > hi:
                    break
                seen_before.update(m for _, m, _ in grp)
                i += len(grp)
        got_q = {int(q["user_id"][k]): (int(q["target_timestamp"][k]),
                                        frozenset(csr(q["target_item_ids"], q["target_offsets"], k).tolist()))
                 for k in range(len(q["query_id"]))}
        check(f"{split}: query users are exactly the eligible users (>=5 train positives, eligible target)",
              set(got_q) == set(exp_q), f"{len(got_q)} queries")
        check(f"{split}: target timestamp = first eligible group; target set matches raw", got_q == exp_q,
              f"{len(q['target_item_ids'])} target occurrences")
        mism = {"hist": 0, "seen": 0, "seen_raw": 0, "cand": 0, "mask": 0}
        trunc_complete = low_rated = low_bad = future_after = 0
        for k in range(len(q["query_id"])):
            u, t = int(q["user_id"][k]), int(q["target_timestamp"][k])
            prior_pos = [m2i[m] for tt, m, rt in by_user[u] if tt < t and rt >= 4 and m in m2i]
            hl = int(q["history_length_full"][k])
            if hl != len(prior_pos):
                mism["hist"] += 1
            for L in (50, 100):
                row = q[f"history_L{L}"][k]
                exp = prior_pos[-L:]
                if row[L - len(exp):].tolist() != exp or (row[:L - len(exp)] != 0).any():
                    mism["hist"] += 1
            seen_raw = sorted({m for tt, m, _ in by_user[u] if tt < t})
            seen_cat = sorted({m2i[m] for m in seen_raw if m in m2i})
            s = csr(q["seen_item_ids"], q["seen_offsets"], k).tolist()
            mism["seen"] += s != seen_cat
            mism["seen_raw"] += csr(q["seen_movie_ids_raw"], q["seen_movie_offsets"], k).tolist() != seen_raw
            mism["cand"] += int(q["candidate_count"][k]) != N - len(seen_cat)
            tg = csr(q["target_item_ids"], q["target_offsets"], k)
            mask = np.zeros(N + 1, bool)
            mask[0] = True
            mask[s] = True
            mism["mask"] += bool(mask[tg].any())
            if len(seen_cat) > 50 and not set(seen_cat) <= set(q["history_L50"][k].tolist()):
                trunc_complete += 1
            low = {m2i[m] for tt, m, rt in by_user[u] if tt < t and rt <= 3 and m in m2i}
            hist100 = set(q["history_L100"][k].tolist())
            if low and (not low <= set(s) or low & hist100):
                low_bad += 1
            low_rated += bool(low)
            later = {m2i[m] for tt, m, _ in by_user[u] if tt >= t and m in m2i}
            future_after += bool(later & set(s))
        for key, label in (("hist", "histories (full length, L=50, L=100)"), ("seen", "prior-seen catalog items"),
                           ("seen_raw", "prior-seen raw movie IDs incl. out-of-catalog"),
                           ("cand", "candidate_count = N - |prior-seen|"),
                           ("mask", "no target is excluded by the mask")):
            check(f"{split}: {label} match raw", mism[key] == 0, f"{mism[key]} mismatches")
        check(f"{split}: ratings at/after query time never appear in the exclusion set", future_after == 0)
        check(f"{split}: exclusions complete beyond the 50-item window", trunc_complete > 0,
              f"{trunc_complete} queries exclude items outside their 50-item input")
        check(f"{split}: earlier low-rated (1-3) catalog items are excluded and absent from inputs",
              low_rated > 0 and low_bad == 0,
              f"{low_rated} queries have earlier low-rated catalog items; {low_bad} violations")
        tg_all = q["target_item_ids"]
        head_items = {m2i[m] for m in head}
        query_stats[split] = {"queries": len(q["query_id"]), "targets": int(len(tg_all)),
                              "head_targets": int(sum(int(x) in head_items for x in tg_all)),
                              "mean_candidates": float(q["candidate_count"].mean())}
        if split == "test":
            n_val_hist = sum(1 for k in range(len(q["query_id"]))
                             for tt, m, rt in by_user[int(q["user_id"][k])]
                             if train_cut < tt <= val_cut and rt >= 4 and m in m2i
                             and tt < int(q["target_timestamp"][k]))
            check("test: histories include already-observed validation positives", n_val_hist > 0,
                  f"{n_val_hist:,} validation-period positives inside test histories")

    # Held-out out-of-catalog items never appear in inputs or targets.
    ooc = {m for u, m, rt, t in raw if m not in m2i}
    check("out-of-catalog movies exist in held-out data and never receive item IDs",
          len(ooc) > 0 and max(m2i.get(m, 0) for m in ooc) == 0, f"{len(ooc)} rated movies outside catalog")

    # ---- 6. seen index spot checks -------------------------------------------------------------
    si = load(P / "seen_index.npz")
    users, offs = si["user_ids"], si["offsets"]
    bad = 0
    for i in sample[:1000]:
        u, t = int(t50["user_id"][i]), int(t50["target_timestamp"][i])
        k = int(np.searchsorted(users, u))
        lo_, hi_ = offs[k], offs[k + 1]
        n_prior = np.searchsorted(si["timestamps"][lo_:hi_], t, side="left")
        got_items = sorted(set(int(x) for x in si["item_ids"][lo_:lo_ + n_prior] if x > 0))
        exp_items = sorted({m2i[m] for tt, m, _ in by_user[u] if tt < t and m in m2i})
        bad += got_items != exp_items
    check("seen_index lookups equal raw prior-rated sets for 1,000 training examples", bad == 0,
          f"{bad} mismatches")
    check("seen_index stores every rating (all 1-5, in and out of catalog)", len(si["movie_ids"]) == n)

    # ---- 7. compare with team EDA reference -----------------------------------------------------
    computed = {
        "ratings": c["ratings"], "positive_ratings_all_periods": c["positive_ratings_all_periods"],
        "train_records": c["records"]["train"], "train_positive_ratings": c["positive_records"]["train"],
        "catalog_size": c["catalog_size"], "head_movies": c["head_movies"],
        "training_examples": c["training_examples"], "validation_queries": c["validation_queries"],
        "validation_targets": c["validation_target_occurrences"], "test_queries": c["test_queries"],
        "test_targets": c["test_target_occurrences"],
        "train_cut_utc": manifest["cutoffs"]["train_cut_utc"],
        "validation_cut_utc": manifest["cutoffs"]["validation_cut_utc"],
    }
    diffs = {k: (computed[k], v) for k, v in EDA_REFERENCE.items() if computed[k] != v}
    check("all computed counts equal the team EDA reference", not diffs, json.dumps(diffs) if diffs else "")

    if not args.skip_tests:
        import subprocess
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                               str(ROOT / "tests")], capture_output=True, text=True, cwd=ROOT)
        last = (proc.stdout.strip().splitlines() or ["(no output)"])[-1]
        check("synthetic edge-case unit tests (pytest tests/)", proc.returncode == 0, last)

    write_report(args.report, manifest, computed, query_stats, ties)
    n_fail = sum(not r["passed"] for r in results)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed. Report: {args.report}")
    return 1 if n_fail else 0


def write_report(path: Path, manifest: dict, computed: dict, qs: dict, ties) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = manifest["counts"]
    n_fail = sum(not r["passed"] for r in results)
    L = [f"# Validation report: Member 1 data pipeline",
         "",
         f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by `scripts/verify_outputs.py` "
         f"against `{manifest['source']['path']}` (MD5 `{manifest['source'].get('md5', 'n/a')}`).",
         "",
         f"**Result: {len(results) - n_fail}/{len(results)} checks passed.** The verifier re-parses the raw "
         "archive without importing `src/` and recomputes expectations with naive per-user logic.",
         "",
         "## Counts vs team EDA reference",
         "",
         "| Quantity | Computed | EDA reference | Match |",
         "|---|---:|---:|:---:|"]
    for k, ref in EDA_REFERENCE.items():
        v = computed[k]
        fmt = (lambda x: f"{x:,}") if isinstance(v, int) else str
        L.append(f"| {k} | {fmt(v)} | {fmt(ref)} | {'yes' if v == ref else '**NO**'} |")
    L += ["",
          "## Additional computed statistics",
          "",
          f"- Split records: train {c['records']['train']:,} / validation {c['records']['validation']:,} / "
          f"test {c['records']['test']:,}; {ties[0]} record(s) share the train cutoff timestamp, {ties[1]} the "
          "validation cutoff (all kept in the earlier split).",
          f"- Head cohort: {c['head_movies']} movies with >= {c['head_min_train_positive_count']} positive training ratings.",
          f"- Training target occurrences: {c['training_target_occurrences']:,}; multi-target examples: "
          f"{c['training_multi_target_examples']:,} ({c['training_multi_target_examples'] / c['training_examples']:.1%}).",
          f"- Examples with history longer than the window: L=50 {c['training_examples_truncated']['50']:,}, "
          f"L=100 {c['training_examples_truncated']['100']:,}.",
          f"- Held-out positive ratings of out-of-catalog movies: validation "
          f"{c['heldout_positive_out_of_catalog']['validation']:,}, test {c['heldout_positive_out_of_catalog']['test']:,}.",
          ]
    for s in ("validation", "test"):
        f = c[f"{s}_funnel"]
        L.append(f"- {s.capitalize()}: {qs[s]['queries']} queries, {qs[s]['targets']} targets "
                 f"({qs[s]['head_targets']} head / {qs[s]['targets'] - qs[s]['head_targets']} less popular), "
                 f"mean candidates {qs[s]['mean_candidates']:.1f}. Funnel: {f['users_with_positive_in_window']} users "
                 f"with a positive in the window; {f['excluded_fewer_than_min_train_positives']} with < 5 positive "
                 f"training ratings (of which {f['excluded_no_training_ratings']} had no training ratings); "
                 f"{f['excluded_no_eligible_in_catalog_target']} with no unseen in-catalog positive.")
    L += ["", "## Checks", "", "| # | Check | Result | Detail |", "|---:|---|:---:|---|"]
    for i, r in enumerate(results, 1):
        L.append(f"| {i} | {r['check']} | {'PASS' if r['passed'] else '**FAIL**'} | {r['detail']} |")
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")
    (path.parent / "validation_results.json").write_text(
        json.dumps({"checks": results, "computed_vs_reference": {k: {"computed": computed[k],
                    "reference": EDA_REFERENCE[k]} for k in EDA_REFERENCE}}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
