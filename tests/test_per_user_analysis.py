"""Tests for the per-user evaluation, paired bootstrap statistics and case selection.

Synthetic, deterministic and CPU-only: a small MovieLens-like ratings table goes through the
real preprocessing pipeline and writers; tiny real SASRec checkpoints are saved with the
team's naming rule; the team's own src/evaluation/run_eval.py produces the reference reports.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import at, frame
from src.evaluation import case_studies as cs
from src.evaluation import per_user_analysis as pua
from src.evaluation import statistical_analysis as sa
from src.evaluation.metrics import compute_ranking_metrics, get_topk_predictions
from src.evaluation.reports import selected_checkpoints
from src.data.dataset import save_queries, save_training
from src.data.preprocessing import Config, run_pipeline
from src.training.model import SASRec
from src.training.train import load_model, save_model
from src.training.validation_metric import ValidationSet, evaluate, popularity_score_fn

N_MOVIES = 30
CONFIG = {"teacher_model": "teacher", "best_alpha": 0.7, "best_temp": 2.0}


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------
def _rows():
    rng = np.random.default_rng(0)
    rows = [(100, m, 5, at(1)) for m in range(1, N_MOVIES + 1)]          # catalog 1..30
    rows += [(101, m, 5, at(2)) for m in range(1, 8)]                     # make 1..7 popular
    rows += [(102, m, 4, at(3)) for m in range(1, 5)]
    for u in range(1, 13):                                                # 12 query users
        movies = rng.choice(np.arange(1, N_MOVIES + 1), size=14, replace=False)
        history, low, targets = movies[:6 + u % 3], movies[9], movies[10:10 + 1 + u % 4]
        rows += [(u, int(m), 5, at(10 + h)) for h, m in enumerate(history)]
        rows += [(u, int(low), 2, at(30))]                                # low rating, excluded
        rows += [(u, int(m), 5, at(150, s)) for s, m in enumerate(targets)]
    return rows


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    cfg = Config()
    res = run_pipeline(frame(_rows()), cfg=cfg, cutoffs=(at(99), at(199)))
    n = len(res["catalog"])
    assert n == N_MOVIES
    for L in cfg.sequence_lengths:
        save_training(res["train"], L, out, n)
    save_queries(res["validation"], "validation", out, n, cfg.sequence_lengths)
    res["catalog"].to_csv(out / "catalog.csv", index=False)
    res["seen_index"].save(out / "seen_index.npz")
    return out


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """Tiny real SASRec checkpoints for seeds 0 and 1, named like the team's files."""
    d = tmp_path_factory.mktemp("ckpt")
    for seed in (0, 1):
        for name, size in zip(selected_checkpoints(CONFIG, seed), (16, 8, 8)):
            torch.manual_seed(1000 * seed + size + len(name))
            kwargs = {"num_items": N_MOVIES, "max_len": 50, "hidden_size": size}
            save_model(SASRec(**kwargs), d / name, kwargs, {"seed": seed})
    (d / "selected_config.json").write_text(json.dumps(CONFIG))
    return d


@pytest.fixture(scope="module")
def reference_reports(processed, checkpoints, tmp_path_factory):
    """eval_val_L50_seed{s}.json written by the team's src/evaluation/run_eval.py."""
    from src.evaluation import run_eval
    d = tmp_path_factory.mktemp("reports")
    mp = pytest.MonkeyPatch()
    mp.setattr(run_eval, "measure_efficiency", lambda *a, **k: {
        "num_parameters": 1, "latency_median_ms": 1.0, "latency_p95_ms": 1.0})
    for seed in (0, 1):
        names = [str(checkpoints / n) for n in selected_checkpoints(CONFIG, seed)]
        mp.setattr(sys, "argv", ["run_eval", "--split", "val", "--seed", str(seed),
                                 "--data-dir", str(processed), "--teacher", names[0],
                                 "--checkpoints", *names, "--device", "cpu",
                                 "--output", str(d / f"eval_val_L50_seed{seed}.json")])
        run_eval.main()
    mp.undo()
    return d


@pytest.fixture(scope="module")
def extracted(processed, checkpoints, reference_reports, tmp_path_factory):
    out = tmp_path_factory.mktemp("analysis")
    result = pua.run_extraction(checkpoints, CONFIG, [0, 1], processed, out,
                                reference_dir=reference_reports)
    return out, result


# ---------------------------------------------------------------------------------------------
# Per-user metrics
# ---------------------------------------------------------------------------------------------
def _qs(targets, n_items=30):
    max_t = max(len(t) for t in targets)
    dense = np.array([t + [0] * (max_t - len(t)) for t in targets])
    meta = pd.DataFrame({"user_id": np.arange(len(targets)) + 1})
    excl = np.zeros((len(targets), n_items + 1), bool)
    excl[:, 0] = True
    return pua.QuerySet(meta, np.zeros((len(targets), 50), int), dense, dense > 0, excl, 50)


def test_per_user_metrics_match_hand_computation():
    qs = _qs([[1, 2], list(range(3, 15)), [15]])
    topk = np.array([[1, 20, 2, 21, 22, 23, 24, 25, 26, 27],
                     [20, 3, 21, 22, 23, 24, 25, 26, 27, 4],
                     [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]])
    head = np.zeros(31, bool)
    head[[1, 3]] = True
    m = pua.per_user_ranking_metrics(topk, qs, head)
    log2 = math.log2
    assert m["ndcg@10"].tolist() == pytest.approx(
        [(1 + 1 / log2(4)) / (1 + 1 / log2(3)),
         (1 / log2(3) + 1 / log2(11)) / sum(1 / log2(r + 1) for r in range(1, 11)), 0.0])
    assert m["recall@10"].tolist() == pytest.approx([1.0, 2 / 12, 0.0])
    assert m["hits@10"].tolist() == [2, 2, 0]
    assert m["first_hit_rank"].tolist()[:2] == [1, 2] and np.isnan(m["first_hit_rank"][2])
    assert m["head_hits"].tolist() == [1, 1, 0]
    assert m["less_popular_hits"].tolist() == [1, 1, 0]
    official = compute_ranking_metrics(topk, qs.targets, qs.target_mask, head)
    assert m["ndcg@10"].mean() == pytest.approx(official["ndcg@10"], abs=1e-12)
    assert m["recall@10"].mean() == pytest.approx(official["recall@10"], abs=1e-12)


def test_target_ranks_ignore_excluded_items():
    qs = _qs([[3, 5]], n_items=6)
    qs.exclusion_mask[0, [1]] = True
    scores = np.array([[-np.inf, 100.0, 9.0, 8.0, 7.0, 6.0, 5.0]])
    scores[qs.exclusion_mask] = -np.inf
    assert pua.target_ranks(scores, qs) == [[2, 4]]      # item 1 (excluded) never outranks


def test_overlap_matches_existing_definition():
    from src.evaluation.metrics import compute_topk_overlap
    rng = np.random.default_rng(0)
    a = np.array([rng.permutation(30)[:10] + 1 for _ in range(7)])
    b = np.array([rng.permutation(30)[:10] + 1 for _ in range(7)])
    assert pua.overlap_at_k(a, b).mean() == pytest.approx(compute_topk_overlap(a, b))


def test_masked_topk_equals_production_paths(processed):
    qs = pua.load_query_set(processed, "val", 50)
    torch.manual_seed(3)
    model = SASRec(N_MOVIES, max_len=50, hidden_size=8).eval()
    ours = pua.topk_from_scores(pua.masked_scores(pua.model_scorer(model), qs.history, qs.exclusion_mask))
    assert np.array_equal(ours, get_topk_predictions(model, qs.history, qs.exclusion_mask))
    # popularity exactly as src/evaluation/run_eval.py builds it
    s = popularity_score_fn(processed)(torch.as_tensor(qs.history)).clone()
    s.masked_fill_(torch.as_tensor(qs.exclusion_mask), float("-inf"))
    expected = torch.topk(s, k=10, dim=1).indices.numpy()
    ours = pua.topk_from_scores(pua.masked_scores(pua.popularity_scorer(processed), qs.history,
                                                  qs.exclusion_mask))
    assert np.array_equal(ours, expected)


# ---------------------------------------------------------------------------------------------
# Agreement with existing aggregates; user matching
# ---------------------------------------------------------------------------------------------
def test_extraction_reproduces_existing_aggregate_metrics(extracted, processed, checkpoints):
    out, result = extracted
    checks = result["meta"]["verification"]
    assert len(checks) == 2 * 4 and all(c["match"] for c in checks)
    assert result["meta"]["reference_reports_checked"] == [0, 1]
    val = ValidationSet(processed, L=50)
    for c in checks:
        if c["model"] == "popularity":
            continue
        model = load_model(checkpoints / c["checkpoint"])
        exp = evaluate(lambda h: model(h), val)              # training-time selection metric
        assert c["per_user_mean_ndcg@10"] == pytest.approx(exp["ndcg@10"], abs=1e-9)
        assert c["per_user_mean_recall@10"] == pytest.approx(exp["recall@10"], abs=1e-9)
    for name in ["per_user_queries.csv", "per_user_long.csv", "per_user_wide.csv", "extraction.json"]:
        assert (out / name).exists()


def test_per_user_rows_carry_required_fields(extracted):
    _, result = extracted
    long, q = result["long"], result["queries"]
    assert set(long["model"]) == set(pua.MODELS)
    assert long.groupby(["seed", "model"]).size().nunique() == 1
    for col in ["user_id", "seed", "top10_ids", "top10_titles", "ndcg@10", "recall@10", "hits@10",
                "target_ranks", "rec_head_share", "rec_median_popularity_rank",
                "teacher_overlap@10", "popularity_overlap@10"]:
        assert col in long
    for col in ["history_length_full", "input_length", "n_prior_rated", "target_ids",
                "target_titles", "target_genres", "n_less_popular_targets"]:
        assert col in q
    # Exclusions: no recommended movie was rated before (n_prior_rated includes the 2-star one).
    assert (q["n_prior_rated"] > q["history_length_full"]).all()
    assert (long.loc[long.model == "teacher", "teacher_overlap@10"] == 1.0).all()


def test_wide_table_pairs_by_seed_and_user(extracted):
    _, result = extracted
    long, q = result["long"], result["queries"]
    shuffled = long.sample(frac=1.0, random_state=0)
    w1, w2 = pua.wide_table(long, q), pua.wide_table(shuffled, q)
    pd.testing.assert_frame_equal(w1.sort_values(["seed", "user_id"]).reset_index(drop=True),
                                  w2.sort_values(["seed", "user_id"]).reset_index(drop=True))
    row = w1.iloc[3]
    lu = long[(long.seed == row.seed) & (long.user_id == row.user_id)].set_index("model")
    assert row["ndcg@10_diff_distilled_minus_ordinary"] == pytest.approx(
        lu.at["distilled", "ndcg@10"] - lu.at["ordinary", "ndcg@10"])


def test_mismatched_or_missing_model_results_are_rejected(extracted):
    _, result = extracted
    long, q = result["long"], result["queries"]
    with pytest.raises(ValueError, match="duplicate"):
        pua.check_matched(pd.concat([long, long.iloc[:1]]))
    drop_user = long[~((long.model == "distilled") & (long.seed == 1) & (long.user_id == long.user_id.min()))]
    with pytest.raises(ValueError, match="different users"):
        pua.check_matched(drop_user)
    with pytest.raises(ValueError, match="no rows for distilled"):
        pua.check_matched(long[~((long.model == "distilled") & (long.seed == 0))])
    other_users = long.copy()
    other_users.loc[other_users.seed == 1, "user_id"] += 1000
    with pytest.raises(ValueError, match="seed 1 covers different users"):
        pua.check_matched(other_users)
    wide = pua.wide_table(long, q)
    with pytest.raises(ValueError, match="missing for some seeds"):
        sa.metric_matrix(wide.iloc[1:], "ndcg@10_teacher")


def test_reference_mismatch_and_missing_checkpoints_fail(extracted, processed, checkpoints, tmp_path):
    _, result = extracted
    qs = pua.load_query_set(processed, "val", 50)
    _, head = pua.load_catalog(processed)
    bad = {0: [{"checkpoint": n, "ndcg@10": 0.5, "recall@10": 0.5}
               for n in set(result["long"]["checkpoint"])]}
    with pytest.raises(ValueError, match="does not reproduce"):
        pua.verify_aggregates(result["long"], qs, head, bad)
    with pytest.raises(FileNotFoundError, match="missing checkpoint"):
        pua.checkpoint_paths(checkpoints, CONFIG, seed=7, L=50)
    path = checkpoints / selected_checkpoints(CONFIG, 0)[1]
    with pytest.raises(ValueError, match="seed"):
        pua.load_checked_model(path, seed=1, L=50, num_items=N_MOVIES)
    with pytest.raises(ValueError, match="mismatch"):
        pua.load_checked_model(path, seed=0, L=50, num_items=N_MOVIES + 1)
    with pytest.raises(ValueError, match="unknown model"):
        pua.evaluate_seed(qs, {"teacher": 0, "ordinary": 0, "distilled": 0, "kd2": 0},
                          None, head, 0)


def test_output_dir_guards(checkpoints, tmp_path):
    with pytest.raises(ValueError, match="refusing"):
        pua.prepare_output_dir(checkpoints, [checkpoints], overwrite=True)
    (tmp_path / "x.txt").write_text("keep me")
    with pytest.raises(FileExistsError):
        pua.prepare_output_dir(tmp_path, [], overwrite=False)
    assert (tmp_path / "x.txt").read_text() == "keep me"
    with pytest.raises(SystemExit, match="allow-test"):
        pua.main(["--checkpoint-dir", str(checkpoints), "--config", "x", "--output-dir",
                  str(tmp_path / "new"), "--split", "test"])


# ---------------------------------------------------------------------------------------------
# Bootstrap, wins/losses/ties, multiple seeds
# ---------------------------------------------------------------------------------------------
def test_paired_bootstrap_basic_properties():
    const = sa.paired_bootstrap_ci(np.full(50, 0.02))
    assert const["ci_low"] == pytest.approx(0.02) and const["ci_high"] == pytest.approx(0.02)
    assert const["n_resamples"] == 10_000
    rng = np.random.default_rng(1)
    d = rng.normal(0.05, 0.2, size=400)
    ci = sa.paired_bootstrap_ci(d)
    assert ci["ci_low"] < d.mean() < ci["ci_high"]
    se = d.std(ddof=1) / math.sqrt(len(d))                       # normal-theory check
    assert ci["ci_low"] == pytest.approx(d.mean() - 1.96 * se, abs=0.004)
    assert ci["ci_high"] == pytest.approx(d.mean() + 1.96 * se, abs=0.004)
    with pytest.raises(ValueError):
        sa.paired_bootstrap_ci([])
    with pytest.raises(ValueError):
        sa.paired_bootstrap_ci([0.1, np.nan])


def test_bootstrap_is_reproducible_and_seeded():
    d = np.random.default_rng(2).normal(size=300)
    assert sa.paired_bootstrap_ci(d, seed=5) == sa.paired_bootstrap_ci(d, seed=5)
    assert sa.paired_bootstrap_ci(d, seed=5)["ci_low"] != sa.paired_bootstrap_ci(d, seed=6)["ci_low"]
    D = np.random.default_rng(3).normal(size=(3, 200))
    assert sa.two_stage_bootstrap_ci(D, seed=5) == sa.two_stage_bootstrap_ci(D, seed=5)


def _wide_from(a_by_seed, b_by_seed):
    """Minimal wide table for models distilled (a) and ordinary (b)."""
    rows = []
    for s, (a, b) in enumerate(zip(a_by_seed, b_by_seed)):
        for u, (x, y) in enumerate(zip(a, b)):
            rows.append({"seed": s, "user_id": u, "ndcg@10_distilled": x, "ndcg@10_ordinary": y,
                         "ndcg@10_diff_distilled_minus_ordinary": x - y})
    return pd.DataFrame(rows)


def test_pairing_resamples_matched_users():
    """Large between-user spread, small consistent gain: a paired CI sees the gain; resampling
    the two models independently would not."""
    rng = np.random.default_rng(4)
    base = rng.uniform(0, 1, 300)
    wide = _wide_from([base + 0.01], [base])
    pooled = [r for r in sa.compare(wide, "distilled", "ordinary", "ndcg@10")
              if r["seed"] == "pooled"][0]
    assert pooled["ci_low"] == pytest.approx(0.01) and pooled["ci_high"] == pytest.approx(0.01)
    assert pooled["ci_excludes_zero"]
    unpaired_se = math.sqrt(2 * base.var(ddof=1) / len(base))
    assert 1.96 * unpaired_se > 0.01                          # independent CI would include 0


def test_multiple_seeds_are_not_treated_as_independent():
    rng = np.random.default_rng(5)
    a = rng.uniform(size=(3, 100))
    user_effect = rng.normal(0.0, 0.1, size=100)              # persists across seeds
    b = a - (user_effect[None, :] + rng.normal(0.0, 0.01, size=(3, 100)))
    rows = sa.compare(_wide_from(a, b), "distilled", "ordinary", "ndcg@10")
    per_seed = [r for r in rows if r["seed"] not in ("pooled",)]
    pooled = [r for r in rows if r["method"].startswith("user-clustered")][0]
    two = [r for r in rows if r["method"].startswith("two-stage")][0]
    assert [r["seed"] for r in per_seed] == ["0", "1", "2"]
    assert pooled["n_users"] == 100 and two["n_users"] == 100 and pooled["n_seeds"] == 3
    user_mean = (a - b).mean(axis=0)
    assert pooled["mean"] == pytest.approx(user_mean.mean())
    assert pooled["median"] == pytest.approx(np.median(user_mean))
    # Treating the 300 user-seed rows as independent understates the uncertainty when a
    # user's difference repeats across seeds (here by about sqrt(3)).
    naive = sa.paired_bootstrap_ci((a - b).ravel())
    ratio = (pooled["ci_high"] - pooled["ci_low"]) / (naive["ci_high"] - naive["ci_low"])
    assert 1.4 < ratio < 2.1
    assert json.loads(pooled["seed_means"]) == pytest.approx((a - b).mean(axis=1), abs=1e-6)


def test_win_loss_tie_counts():
    w = sa.win_loss_tie([0.2, 0.0, -0.1, 1e-15, 0.3, -0.4, 0.0])
    assert (w["n_better"], w["n_worse"], w["n_tie"]) == (2, 2, 3)
    assert w["pct_better"] + w["pct_worse"] + w["pct_tie"] == pytest.approx(100)
    rows = sa.compare(_wide_from([[1, 0, 0.5], [1, 0, 0.2]], [[0, 0, 0.6], [0, 0, 0.1]]),
                      "distilled", "ordinary", "ndcg@10")
    pooled = [r for r in rows if r["method"].startswith("user-clustered")][0]
    assert (pooled["n_better"], pooled["n_worse"], pooled["n_tie"]) == (1, 0, 2)
    assert pooled["pct_better_all_seeds"] == pytest.approx(100 / 3)


# ---------------------------------------------------------------------------------------------
# Cohorts
# ---------------------------------------------------------------------------------------------
def test_cohort_boundaries():
    q = pd.DataFrame({"user_id": range(8),
                      "history_length_full": [5, 20, 21, 50, 51, 100, 101, 400],
                      "target_size": [1, 3, 4, 10, 11, 2, 2, 2],
                      "n_less_popular_targets": [0, 1, 0, 0, 2, 0, 0, 1],
                      "history_genre_entropy": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]})
    c = sa.assign_cohorts(q, L=50)
    assert c["history_length"].tolist() == ["Short (≤20)"] * 2 + ["Medium (21–100)"] * 4 + ["Long (>100)"] * 2
    assert c["truncation"].tolist() == ["Not truncated (≤50)"] * 4 + ["Truncated (>50)"] * 4
    assert c["target_size"].tolist()[:5] == ["Small (1–3)", "Small (1–3)", "Medium (4–10)",
                                             "Medium (4–10)", "Large (>10)"]
    assert c["target_popularity"].tolist()[:2] == ["Popular targets only", "Has less-popular target"]
    assert (c["genre_diversity"] == "Diverse genres (> median)").sum() == 4


def test_target_popularity_hit_rate_is_pooled_over_targets():
    long = pd.DataFrame({"user_id": [1, 1, 2, 2], "seed": [0, 1, 0, 1], "model": ["ordinary"] * 4,
                         "head_hits": [2, 0, 1, 1], "less_popular_hits": [0, 0, 1, 0]})
    q = pd.DataFrame({"user_id": [1, 2], "n_head_targets": [4, 1], "n_less_popular_targets": [0, 5]})
    r = sa.target_popularity_recall(long.assign(model="ordinary"), q, n_resamples=200)
    r = r[r.model == "ordinary"].set_index("target_group")
    assert r.at["Popular (top 20%)", "hit_rate"] == pytest.approx((1 + 1) / 5)
    assert r.at["Less popular (bottom 80%)", "hit_rate"] == pytest.approx(0.5 / 5)


# ---------------------------------------------------------------------------------------------
# Case selection
# ---------------------------------------------------------------------------------------------
def _case_wide():
    """Users with designed seed-level NDCG for teacher (t), ordinary (o), distilled (d)."""
    users = {  # user: [(t, o, d) per seed]
        1: [(0.2, 0.1, 0.4)] * 3,                                  # A, strong
        2: [(0.2, 0.2, 0.35)] * 3,                                 # A, weaker
        3: [(0.2, 0.0, 0.6), (0.2, 0.3, 0.2), (0.2, 0.3, 0.2)],    # mean +0.13 but 1/3 seeds: not A
        4: [(0.3, 0.5, 0.2)] * 3,                                  # B; also D2
        5: [(0.0, 0.0, 0.0)] * 3,                                  # C
        6: [(0.0, 0.0, 0.0)] * 3,                                  # C
        7: [(0.9, 0.2, 0.25)] * 3,                                 # D1
        8: [(0.1, 0.12, 0.13)] * 3,                                # near-median
        9: [(0.1, 0.1, 0.11)] * 3,
    }
    rows = []
    for u, seeds in users.items():
        for s, (t, o, d) in enumerate(seeds):
            rows.append({"seed": s, "user_id": u, "ndcg@10_teacher": t, "ndcg@10_ordinary": o,
                         "ndcg@10_distilled": d})
    q = pd.DataFrame({"user_id": list(users), "target_size": [2, 3, 1, 5, 2, 40, 1, 2, 3],
                      "history_length_full": [60, 80, 30, 100, 90, 20, 200, 70, 50]})
    return pd.DataFrame(rows), q


def test_case_selection_rules():
    wide, q = _case_wide()
    summary, qual, chosen = cs.select_cases(wide, q)
    assert qual["A"]["user_id"].tolist() == [2, 1]               # sorted, most extreme last
    assert 3 not in set(qual["A"]["user_id"])                    # majority-of-seeds rule
    assert qual["B"]["user_id"].tolist() == [4]
    assert set(qual["C"]["user_id"]) == {5, 6}
    assert qual["D1"]["user_id"].tolist() == [7]
    assert 4 in set(qual["D2"]["user_id"])
    assert chosen["A"] == [2, 1]                                 # median position, then extreme
    assert chosen["B"] == [4]
    d = summary.set_index("user_id")["d_distilled_ordinary"]
    assert abs(d[chosen["E"][0]] - d.median()) == (d - d.median()).abs().min()
    again = cs.select_cases(wide.sample(frac=1, random_state=1), q.sample(frac=1, random_state=2))
    assert again[2] == chosen                                    # order-independent


def test_case_selection_respects_threshold_and_positions():
    wide, q = _case_wide()
    _, qual, chosen = cs.select_cases(wide, q, {**cs.CRITERIA, "tau_ndcg": 0.5})
    assert qual["A"].empty and chosen["A"] == []
    ids = pd.DataFrame({"user_id": [10, 11, 12, 13, 14]})
    assert cs.pick_positions(ids, 2) == [12, 14]
    assert cs.pick_positions(ids.iloc[:1], 2) == [10]
    assert cs.pick_positions(ids.iloc[:0], 2) == []


# ---------------------------------------------------------------------------------------------
# End to end (statistics, cases, figures) on the synthetic checkpoints
# ---------------------------------------------------------------------------------------------
def test_full_pipeline_runs_end_to_end(processed, checkpoints, reference_reports, tmp_path):
    from src.evaluation import per_user_analysis
    out = tmp_path / "run"
    per_user_analysis.main(["--checkpoint-dir", str(checkpoints),
                                "--config", str(checkpoints / "selected_config.json"),
                                "--seeds", "0", "1", "--data-dir", str(processed),
                                "--reference-dir", str(reference_reports),
                                "--output-dir", str(out), "--n-resamples", "500"])
    comp = pd.read_csv(out / "stats_comparisons.csv", dtype={"seed": str})
    assert set(comp["comparison"]) == {"Distilled Student − Ordinary Student",
                                       "Ordinary Student − Teacher", "Distilled Student − Teacher"}
    assert set(comp["metric"]) == {"ndcg@10", "recall@10"}
    assert {"0", "1", "pooled"} == set(comp["seed"])
    assert (out / "stats_seed_consistency.csv").exists()
    sec = pd.read_csv(out / "stats_secondary.csv")
    assert len(sec) == len(sa.SECONDARY)
    for name in ["stats_model_means.csv", "stats_cohorts.csv", "stats_target_popularity.csv",
                 "case_studies.md", "case_criteria.json", "case_scenario_evidence.csv"]:
        assert (out / name).exists(), name
    figs = sorted(p.name for p in (out / "figures").iterdir())
    assert len([f for f in figs if f.endswith(".png")]) >= 7
    assert len([f for f in figs if f.endswith(".pdf")]) == len([f for f in figs if f.endswith(".png")])
    # the read-only inputs were not touched
    assert sorted(p.name for p in reference_reports.iterdir()) == ["eval_val_L50_seed0.json",
                                                                   "eval_val_L50_seed1.json"]


def test_secondary_comparisons_are_paired_differences():
    wide = pd.DataFrame({"seed": [0, 0, 1, 1], "user_id": [1, 2, 1, 2],
                         "rec_head_share_distilled": [1.0, 0.8, 1.0, 1.0],
                         "rec_head_share_ordinary": [0.9, 0.8, 0.9, 0.8]})
    r = sa.secondary_comparisons(wide, n_resamples=500)
    assert r["quantity"].tolist() == ["rec_head_share"]       # only available columns
    assert r.iloc[0]["mean"] == pytest.approx(((0.1 + 0.1) / 2 + (0.0 + 0.2) / 2) / 2)
    assert r.iloc[0]["n_users"] == 2


def test_seed_consistency_separates_stable_from_noisy_users():
    rng = np.random.default_rng(6)
    stable = rng.normal(0, 0.1, 200)
    a = rng.uniform(size=(3, 200))
    wide = _wide_from(a + stable[None, :], a)                 # same per-user effect every seed
    r = sa.seed_consistency(wide).iloc[0]
    assert r["mean_between_seed_correlation"] == pytest.approx(1.0)
    noisy = _wide_from(a + rng.normal(0, 0.1, (3, 200)), a)   # fresh noise every seed
    r = sa.seed_consistency(noisy).iloc[0]
    assert abs(r["mean_between_seed_correlation"]) < 0.15
    assert r["n_users_same_sign_all_seeds"] < 0.4 * 200        # ~25% expected by chance


def test_extract_only_does_not_run_downstream_analysis(processed, checkpoints, tmp_path, monkeypatch):
    monkeypatch.setattr(sa, 'run', lambda *args: pytest.fail('Extraction should not run bootstrap analysis'))
    out = tmp_path / 'extraction_only'
    pua.main(['--checkpoint-dir', str(checkpoints),
              '--config', str(checkpoints / 'selected_config.json'),
              '--seeds', '0', '--data-dir', str(processed),
              '--output-dir', str(out), '--extract-only'])
    assert (out / 'per_user_long.csv').exists()
    assert (out / 'extraction.json').exists()
    assert not (out / 'stats_comparisons.csv').exists()
    assert not (out / 'figures').exists()
