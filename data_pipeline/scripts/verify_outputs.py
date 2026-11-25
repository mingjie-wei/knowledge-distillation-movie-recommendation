#!/usr/bin/env python3
"""Independently verify the processed (hourly-protocol) outputs against the raw MovieLens archive.

    python scripts/verify_outputs.py                     # writes outputs/reports/validation_report.md

This script deliberately does NOT import src/. It re-parses the raw zip with plain Python and
recomputes every expectation with naive per-user loops over fixed UTC hours
(hour_start = timestamp // 3600 * 3600). Exit status is non-zero if any check fails.
The second-level EDA counts are shown for reference only; they are not expected to match.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_MD5 = "c4d9eecfca2ab87c1945afe126590906"
H = 3600
SECOND_LEVEL_REFERENCE = {  # historical exact-second protocol (team EDA); informational only
    "train_records": 800_168, "catalog_size": 3_469, "training_examples": 252_451,
    "validation_queries": 481, "validation_targets": 643, "test_queries": 954, "test_targets": 1_250,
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
    ap.add_argument("--sample", type=int, default=5000, help="training rows checked against raw filtering")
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
    raw_train_cut = ts_sorted[math.ceil(n * 8 / 10) - 1]
    raw_val_cut = ts_sorted[math.ceil(n * 9 / 10) - 1]
    train_end = (raw_train_cut // H + 1) * H
    val_end = (raw_val_cut // H + 1) * H
    split_of = lambda t: "train" if t < train_end else ("validation" if t < val_end else "test")
    hour = lambda t: t // H * H

    by_user: dict[int, list[tuple]] = defaultdict(list)          # (hour, movie, ts, rating)
    for u, m, rt, t in raw:
        by_user[u].append((hour(t), m, t, rt))
    for u in by_user:
        by_user[u].sort()

    train_pos_count: dict[int, int] = defaultdict(int)
    user_train_pos: dict[int, int] = defaultdict(int)
    for u, m, rt, t in raw:
        if rt >= 4 and split_of(t) == "train":
            train_pos_count[m] += 1
            user_train_pos[u] += 1
    catalog_raw = sorted(train_pos_count)
    m2i = {m: i + 1 for i, m in enumerate(catalog_raw)}
    N = len(catalog_raw)

    manifest = json.loads((P / "manifest.json").read_text())
    c, cut = manifest["counts"], manifest["cutoffs"]
    check("manifest raw percentile cutoffs and hour-aligned boundaries equal independent values",
          (cut["raw_train_cut"], cut["raw_validation_cut"], cut["train_end_exclusive"],
           cut["validation_end_exclusive"]) == (raw_train_cut, raw_val_cut, train_end, val_end)
          and manifest["config"]["group_seconds"] == H,
          f"raw {utc(raw_train_cut)} / {utc(raw_val_cut)} -> ends {utc(train_end)} / {utc(val_end)}")
    labels_per_hour = defaultdict(set)
    for _, _, _, t in raw:
        labels_per_hour[hour(t)].add(split_of(t))
    straddle = sum(len(v) > 1 for v in labels_per_hour.values())
    check("no UTC hour straddles two partitions", straddle == 0,
          f"{len(labels_per_hour):,} distinct hours, {straddle} straddling")
    exp_records = {s: sum(1 for t in ts_sorted if split_of(t) == s) for s in ("train", "validation", "test")}
    check("split record counts match t < train_end / t < validation_end rule", c["records"] == exp_records,
          json.dumps(exp_records))

    # ---- 2. outputs exist and match manifest checksums ---------------------------------------
    for name, meta in manifest["outputs"].items():
        p = P / name
        ok = p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"]
        check(f"output {name} present and sha256 matches manifest", ok)

    # ---- 3. catalog ---------------------------------------------------------------------------
    with open(P / "catalog.csv", newline="", encoding="utf-8") as f:
        cat = list(csv.DictReader(f))
    check("catalog = movies with >=1 positive training rating", [int(r["movie_id"]) for r in cat] == catalog_raw,
          f"N = {N}")
    check("item IDs contiguous 1..N by ascending raw movie ID; 0 unused (padding)",
          [int(r["item_id"]) for r in cat] == list(range(1, N + 1)))
    check("train_positive_count matches raw",
          all(int(r["train_positive_count"]) == train_pos_count[int(r["movie_id"])] for r in cat))
    ranked = sorted(catalog_raw, key=lambda m: (-train_pos_count[m], m))
    head = set(ranked[:math.ceil(N / 5)])
    check("head = top ceil(20% N) by count, ties by movie ID",
          {int(r["movie_id"]) for r in cat if r["cohort"] == "head"} == head, f"{len(head)} head movies")
    check("titles match movies.dat", all(r["title"] == titles[int(r["movie_id"])] for r in cat))

    # ---- 4. training examples -----------------------------------------------------------------
    t50, t100 = load(P / "train_L50.npz"), load(P / "train_L100.npz")
    expected = {}   # (user, hour) -> (history_full_len, frozenset targets, sorted raw target times)
    one_hour_users = 0
    for u, evs in by_user.items():
        groups = defaultdict(list)
        for h, m, t, rt in evs:
            if rt >= 4 and split_of(t) == "train":
                groups[h].append((m, t))
        hours = sorted(groups)
        one_hour_users += len(hours) == 1
        hist_len = 0
        for k, h in enumerate(hours):
            if k > 0:
                expected[(u, h)] = (hist_len, frozenset(m2i[m] for m, _ in groups[h]),
                                    tuple(sorted(t for _, t in groups[h])))
            hist_len += len(groups[h])
    got = {}
    for i in range(len(t50["sample_id"])):
        tg_ts = csr(t50["target_event_timestamps"], t50["target_offsets"], i)
        got[(int(t50["user_id"][i]), int(t50["hour_start"][i]))] = (
            int(t50["history_length_full"][i]),
            frozenset(csr(t50["target_item_ids"], t50["target_offsets"], i).tolist()),
            tuple(sorted(tg_ts.tolist())))
    check("training keys (user, hour_start) match raw hourly recomputation", set(got) == set(expected),
          f"{len(got):,} examples")
    check("training target sets, raw target times and uncapped history lengths match raw (ALL rows)",
          got == expected)
    check("each (user, hour) is exactly one example (no within-hour split)", len(got) == len(t50["sample_id"]))
    check("users with exactly one positive training hour (no examples) match manifest",
          c["users_with_exactly_one_positive_training_group"] == one_hour_users, f"{one_hour_users:,} users")
    hs, tt = t50["hour_start"], t50["target_timestamp"]
    tg_rows = np.repeat(np.arange(len(hs)), t50["target_size"])
    tg_ts = t50["target_event_timestamps"]
    check("prediction time = hour_start (multiple of 3600); target ratings lie inside [h, h+3600)",
          bool(np.array_equal(hs, tt) and np.all(hs % H == 0)
               and np.all((tg_ts >= hs[tg_rows]) & (tg_ts < hs[tg_rows] + H))))
    check("training examples contain no held-out interactions (targets and inputs < train_end)",
          int(tg_ts.max()) < train_end and int(t100["history_timestamps"].max()) < train_end)
    for L, d in ((50, t50), (100, t100)):
        h, ht, hh = d["history"], d["history_timestamps"], d["history_hour_start"]
        nonpad = h > 0
        check(f"L={L}: every input rating is strictly before its prediction hour (raw ts < h)",
              bool(np.all((ht < d["hour_start"][:, None]) | ~nonpad)))
        check(f"L={L}: history_hour_start = hour of raw time; non-decreasing within rows",
              bool(np.all((hh == ht // H * H) | ~nonpad))
              and bool(np.all((np.diff(hh, axis=1) >= 0) | ~nonpad[:, :-1])))
        check(f"L={L}: padding 0 and left-aligned; input_length = min(full, L)",
              bool(np.all(nonpad.sum(1) == d["input_length"]))
              and bool(np.all(d["input_length"] == np.minimum(d["history_length_full"], L)))
              and bool(np.all(np.diff(nonpad.astype(np.int8), axis=1) >= 0))
              and bool(np.all(ht[~nonpad] == 0)) and bool(np.all(hh[~nonpad] == 0)))
        check(f"L={L}: item IDs within [0, N]", int(h.max()) <= N and int(d["target_item_ids"].min()) >= 1
              and int(d["target_item_ids"].max()) <= N)
    shared = ("sample_id", "user_id", "hour_start", "target_timestamp", "history_length_full",
              "target_offsets", "target_item_ids", "target_event_timestamps", "target_size")
    check("50/100 variants share identical sample IDs, users, hours, targets",
          all(np.array_equal(t50[k], t100[k]) for k in shared))
    check("50-item window equals last 50 positions of the 100-item window",
          all(np.array_equal(t50[k], t100[k][:, -50:]) for k in ("history", "history_timestamps",
                                                                  "history_hour_start")))
    rng = random.Random(args.seed)
    sample = rng.sample(range(len(t50["sample_id"])), min(args.sample, len(t50["sample_id"])))
    bad = 0
    for i in sample:
        u, h0 = int(t100["user_id"][i]), int(t100["hour_start"][i])
        prior = [(hh, m, t) for hh, m, t, rt in by_user[u] if t < h0 and rt >= 4 and m in m2i]
        prior.sort()  # (hour, movie): deterministic within-hour order
        for L, d in ((50, t50), (100, t100)):
            p = prior[-L:]
            k = L - len(p)
            if (d["history"][i][k:].tolist() != [m2i[m] for _, m, _ in p]
                    or d["history_timestamps"][i][k:].tolist() != [t for _, _, t in p]
                    or d["history_hour_start"][i][k:].tolist() != [hh for hh, _, _ in p]):
                bad += 1
    check(f"histories of {len(sample):,} random rows equal direct raw filtering (items, raw times, hours)",
          bad == 0, f"{bad} mismatches")
    within = int(np.sum((np.diff(t50["history_hour_start"], axis=1) == 0) & (t50["history"][:, :-1] > 0)))
    check("hourly groups identifiable in histories via equal history_hour_start", within > 0,
          f"{within:,} adjacent same-hour pairs in L=50 windows")

    # ---- 5. evaluation queries -----------------------------------------------------------------
    query_stats = {}
    for split in ("validation", "test"):
        q = load(P / f"{split}_queries.npz")
        exp_q = {}
        for u, evs in by_user.items():
            if user_train_pos[u] < 5:
                continue
            seen_before: set = set()
            hours = sorted({e[0] for e in evs})
            for h0 in hours:
                grp = [e for e in evs if e[0] == h0]
                if split_of(h0) == split:
                    tg = {m2i[m] for _, m, _, rt in grp if rt >= 4 and m in m2i and m not in seen_before}
                    if tg:
                        exp_q[u] = (h0, frozenset(tg))
                        break
                seen_before.update(m for _, m, _, _ in grp)     # whole hour added after the decision
        got_q = {int(q["user_id"][k]): (int(q["hour_start"][k]),
                                        frozenset(csr(q["target_item_ids"], q["target_offsets"], k).tolist()))
                 for k in range(len(q["query_id"]))}
        check(f"{split}: query users = users with >=5 positive training ratings and an eligible hour",
              set(got_q) == set(exp_q), f"{len(got_q)} queries")
        check(f"{split}: query hour = first eligible hour; target set matches raw", got_q == exp_q,
              f"{len(q['target_item_ids']):,} target occurrences")
        check(f"{split}: target_timestamp = hour_start", bool(np.array_equal(q["hour_start"], q["target_timestamp"])))
        mism = {"hist": 0, "seen": 0, "seen_raw": 0, "cand": 0, "mask": 0}
        trunc_complete = low_rated = low_bad = same_hour_leak = 0
        for k in range(len(q["query_id"])):
            u, h0 = int(q["user_id"][k]), int(q["hour_start"][k])
            prior_pos = sorted((hh, m) for hh, m, t, rt in by_user[u] if t < h0 and rt >= 4 and m in m2i)
            prior_items = [m2i[m] for _, m in prior_pos]
            mism["hist"] += int(q["history_length_full"][k]) != len(prior_items)
            for L in (50, 100):
                row = q[f"history_L{L}"][k]
                exp = prior_items[-L:]
                if row[L - len(exp):].tolist() != exp or (row[:L - len(exp)] != 0).any():
                    mism["hist"] += 1
            seen_raw = sorted({m for _, m, t, _ in by_user[u] if t < h0})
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
            low = {m2i[m] for _, m, t, rt in by_user[u] if t < h0 and rt <= 3 and m in m2i}
            if low and (not low <= set(s) or low & set(q["history_L100"][k].tolist())):
                low_bad += 1
            low_rated += bool(low)
            # Any rating (incl. low) at or after the start of the target hour must not leak.
            at_or_after = {m2i[m] for _, m, t, _ in by_user[u] if t >= h0 and m in m2i}
            same_hour_leak += bool(at_or_after & (set(s) | set(q["history_L100"][k].tolist())))
        for key, label in (("hist", "histories (full length, L=50, L=100)"), ("seen", "prior-seen catalog items"),
                           ("seen_raw", "prior-seen raw movie IDs incl. out-of-catalog"),
                           ("cand", "candidate_count = N - |prior-seen|"),
                           ("mask", "no target is excluded by the mask")):
            check(f"{split}: {label} match raw", mism[key] == 0, f"{mism[key]} mismatches")
        check(f"{split}: no rating from the target hour or later enters history or exclusions",
              same_hour_leak == 0, f"{same_hour_leak} violations")
        check(f"{split}: exclusions complete beyond the 50-item window", trunc_complete > 0,
              f"{trunc_complete} queries exclude items outside their 50-item input")
        check(f"{split}: earlier low-rated (1-3) catalog items are excluded and absent from inputs",
              low_rated > 0 and low_bad == 0, f"{low_rated} queries with earlier low ratings; {low_bad} violations")
        head_items = {m2i[m] for m in head}
        query_stats[split] = {"queries": len(q["query_id"]), "targets": int(len(q["target_item_ids"])),
                              "head_targets": int(sum(int(x) in head_items for x in q["target_item_ids"])),
                              "mean_candidates": float(q["candidate_count"].mean()) if len(q["query_id"]) else 0.0}
        if split == "test":
            n_val_hist = sum(1 for k in range(len(q["query_id"]))
                             for _, m, t, rt in by_user[int(q["user_id"][k])]
                             if split_of(t) == "validation" and rt >= 4 and m in m2i
                             and t < int(q["hour_start"][k]))
            check("test: histories include already-observed validation positives", n_val_hist > 0,
                  f"{n_val_hist:,} validation-period positives inside test histories")

    ooc = {m for _, m, _, _ in raw if m not in m2i}
    check("out-of-catalog movies exist and never receive item IDs", len(ooc) > 0,
          f"{len(ooc)} rated movies outside catalog")

    # ---- 6. seen index spot checks -------------------------------------------------------------
    si = load(P / "seen_index.npz")
    bad = 0
    for i in sample[:1000]:
        u, h0 = int(t50["user_id"][i]), int(t50["hour_start"][i])
        k = int(np.searchsorted(si["user_ids"], u))
        lo_, hi_ = si["offsets"][k], si["offsets"][k + 1]
        n_prior = np.searchsorted(si["timestamps"][lo_:hi_], h0, side="left")
        got_items = sorted({int(x) for x in si["item_ids"][lo_:lo_ + n_prior] if x > 0})
        bad += got_items != sorted({m2i[m] for _, m, t, _ in by_user[u] if t < h0 and m in m2i})
    check("seen_index lookups at hour start equal raw prior-rated sets (1,000 training rows)", bad == 0,
          f"{bad} mismatches")
    check("seen_index stores every rating (all 1-5, in and out of catalog)", len(si["movie_ids"]) == n)

    if not args.skip_tests:
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                               str(ROOT / "tests")], capture_output=True, text=True, cwd=ROOT)
        last = (proc.stdout.strip().splitlines() or ["(no output)"])[-1]
        check("synthetic edge-case unit tests (pytest tests/)", proc.returncode == 0, last)

    write_report(args.report, manifest, query_stats)
    n_fail = sum(not r["passed"] for r in results)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed. Report: {args.report}")
    return 1 if n_fail else 0


def write_report(path: Path, manifest: dict, qs: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c, cut = manifest["counts"], manifest["cutoffs"]
    n_fail = sum(not r["passed"] for r in results)
    computed = {"train_records": c["records"]["train"], "catalog_size": c["catalog_size"],
                "training_examples": c["training_examples"], "validation_queries": c["validation_queries"],
                "validation_targets": c["validation_target_occurrences"], "test_queries": c["test_queries"],
                "test_targets": c["test_target_occurrences"]}
    L = ["# Validation report: Member 1 data pipeline (hourly target groups)",
         "",
         f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by `scripts/verify_outputs.py` "
         f"against `{manifest['source']['path']}` (MD5 `{manifest['source'].get('md5', 'n/a')}`).",
         "",
         f"**Result: {len(results) - n_fail}/{len(results)} checks passed.** The verifier re-parses the raw "
         "archive without importing `src/` and recomputes expectations with naive per-user loops over fixed "
         "UTC hours.",
         "",
         "> **Protocol change:** targets are fixed one-hour groups predicted at the start of the hour. "
         "Results from the earlier exact-second outputs are not directly comparable. See "
         "`hourly_vs_second_level.md` for the before/after comparison.",
         "",
         "## Split boundaries",
         "",
         f"- Raw nearest-rank cutoffs (all ratings): 80th = {cut['raw_train_cut_utc']}, "
         f"90th = {cut['raw_validation_cut_utc']}.",
         f"- Hour-aligned exclusive ends: train < {cut['train_end_exclusive_utc']}, "
         f"validation < {cut['validation_end_exclusive_utc']}.",
         f"- Records: train {c['records']['train']:,} / validation {c['records']['validation']:,} / "
         f"test {c['records']['test']:,} (shares {c['record_shares']['train']:.4f} / "
         f"{c['record_shares']['validation']:.4f} / {c['record_shares']['test']:.4f}).",
         "",
         "## Counts (hourly) vs historical second-level reference",
         "",
         "| Quantity | Hourly (computed) | Second-level reference |",
         "|---|---:|---:|"]
    for k, ref in SECOND_LEVEL_REFERENCE.items():
        L.append(f"| {k} | {computed[k]:,} | {ref:,} |")
    tg = c["training_target_group_size"]
    L += ["",
          "## Additional computed statistics",
          "",
          f"- Catalog {c['catalog_size']:,}; head {c['head_movies']} movies with >= "
          f"{c['head_min_train_positive_count']} positive training ratings.",
          f"- Users with positive training ratings: {c['users_with_positive_training_ratings']:,}; with exactly "
          f"one positive training hour (no training example): {c['users_with_exactly_one_positive_training_group']:,}.",
          f"- Training target group size: mean {tg['mean']}, median {tg['median']}, p95 {tg['p95']}, "
          f"max {tg['max']}; {tg['share_gt_1']:.1%} of examples have > 1 target.",
          f"- Training truncation: L=50 {c['training_truncation_rate']['50']:.1%}, "
          f"L=100 {c['training_truncation_rate']['100']:.1%}.",
          ]
    for s in ("validation", "test"):
        f, g = c[f"{s}_funnel"], c[f"{s}_target_group_size"]
        L.append(f"- {s.capitalize()}: {qs[s]['queries']} queries, {qs[s]['targets']:,} targets "
                 f"({qs[s]['head_targets']:,} head / {qs[s]['targets'] - qs[s]['head_targets']:,} less popular); "
                 f"group size median {g['median']}, p95 {g['p95']}, max {g['max']}; mean candidates "
                 f"{qs[s]['mean_candidates']:.1f}. Funnel: {f['users_with_positive_in_window']} users with a "
                 f"positive; {f['excluded_fewer_than_min_train_positives']} with < 5 positive training ratings; "
                 f"{f['excluded_no_eligible_in_catalog_target']} without an eligible in-catalog target.")
    L += ["", "## Checks", "", "| # | Check | Result | Detail |", "|---:|---|:---:|---|"]
    for i, r in enumerate(results, 1):
        L.append(f"| {i} | {r['check']} | {'PASS' if r['passed'] else '**FAIL**'} | {r['detail']} |")
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")
    (path.parent / "validation_results.json").write_text(
        json.dumps({"checks": results, "hourly_vs_second_level_reference": {
            k: {"hourly": computed[k], "second_level_reference": v} for k, v in SECOND_LEVEL_REFERENCE.items()}},
            indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
