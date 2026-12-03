"""Tests for the Ordinary Student hyperparameter optimisation workflow.

The Optuna logic (baseline, duplicates, resume, selection, lock) is tested with a fast,
deterministic fake trainer. Everything that touches the team's code (training loop,
model, validation metric, checkpoint loading) runs the real production code on a small
synthetic MovieLens-like dataset produced by the real preprocessing pipeline.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import at, frame
from experiments import ordinary_student_hpo as hpo
from src.dataset import save_queries, save_training
from src.preprocessing import Config, run_pipeline
from training.model import SASRec, STUDENT_CONFIG, count_parameters

N_MOVIES = 30


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------
def _rows():
    rng = np.random.default_rng(1)
    rows = [(100, m, 5, at(1)) for m in range(1, N_MOVIES + 1)]
    rows += [(101, m, 5, at(2)) for m in range(1, 8)]
    for u in range(1, 16):
        movies = rng.choice(np.arange(1, N_MOVIES + 1), size=16, replace=False)
        rows += [(u, int(m), 5, at(10 + h)) for h, m in enumerate(movies[:8])]      # train
        rows += [(u, int(m), 5, at(120, s)) for s, m in enumerate(movies[8:11])]    # validation
        rows += [(u, int(m), 5, at(220, s)) for s, m in enumerate(movies[11:14])]   # test
    return rows


@pytest.fixture(scope="module")
def source_data(tmp_path_factory):
    """Processed folder like outputs/processed: all splits, catalog and a manifest."""
    out = tmp_path_factory.mktemp("processed")
    cfg = Config()
    res = run_pipeline(frame(_rows()), cfg=cfg, cutoffs=(at(99), at(199)))
    n = len(res["catalog"])
    for L in cfg.sequence_lengths:
        save_training(res["train"], L, out, n)
    save_queries(res["validation"], "validation", out, n, cfg.sequence_lengths)
    save_queries(res["test"], "test", out, n, cfg.sequence_lengths)
    catalog = res["catalog"].copy()
    catalog["title"] = [f"movie {i}" for i in catalog["item_id"]]   # needed by self_check()
    catalog.to_csv(out / "catalog.csv", index=False)
    res["seen_index"].save(out / "seen_index.npz")
    outputs = {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
               for p in sorted(out.iterdir())}
    (out / "manifest.json").write_text(json.dumps({"outputs": outputs}))
    assert (out / "test_queries.npz").exists()
    return out


def fake_score(cfg: dict, seed: int) -> float:
    """Smooth, deterministic objective with a known optimum (lr 1e-3, dropout 0.3, wd 1e-4)."""
    lr, do, wd = hpo.canonical(cfg)
    return (0.12 - 0.01 * abs(np.log10(lr) + 3) - 0.05 * abs(do - 0.3)
            - 0.002 * abs(np.log10(wd + 1e-6) + 4) + 0.001 * ((seed * 7) % 3))


class FakeTrainer:
    def __init__(self, fail_on=None, interrupt_after=None):
        self.calls = []
        self.fail_on = fail_on
        self.interrupt_after = interrupt_after

    def __call__(self, exp, cfg, seed, run_dir):
        if self.interrupt_after is not None and len(self.calls) >= self.interrupt_after:
            (run_dir / "partial.txt").write_text("half-finished")
            raise KeyboardInterrupt
        self.calls.append((hpo.config_id(cfg), seed))
        if self.fail_on and hpo.config_id(cfg) == self.fail_on:
            raise FloatingPointError("loss became NaN")
        score = fake_score(cfg, seed)
        epochs = [{"epoch": e, "train_loss": 5.0 - e, "val_recall@10": score / 2,
                   "val_ndcg@10": score - 0.01 * (e != 2), "train_seconds": 0.1}
                  for e in (1, 2, 3)]
        (run_dir / f"student_L50_seed{seed}.json").write_text(json.dumps({"epochs": epochs}))
        return {"best_epoch": 2, "ndcg@10": score, "recall@10": score / 2, "epochs_run": 3,
                "train_seconds": 0.3, "wall_seconds": 0.3, "num_parameters": 1,
                "checkpoint": f"student_L50_seed{seed}.pt",
                "epoch_log": f"student_L50_seed{seed}.json",
                "final_train_loss": 2.0, "best_epoch_train_loss": 3.0}


@pytest.fixture
def protocol():
    return hpo.load_protocol()


def make_exp(tmp_path, source_data, protocol, trainer=None, name="exp"):
    return hpo.open_experiment(tmp_path / name, protocol, "cpu", source_data, trainer=trainer)


def small_protocol(protocol, n_unique=6):
    """2 x 2 x 2 search space, so TPE proposes duplicates often."""
    p = copy.deepcopy(protocol)
    p["search_space"] = {"lr": [0.0003, 0.001], "dropout": [0.2, 0.3], "weight_decay": [0.0, 0.0001]}
    p["stage1"].update(n_unique_configs=n_unique, n_startup_trials=3)
    p["stage2"]["top_k"] = 2
    hpo.validate_protocol(p)
    return p


# ---------------------------------------------------------------------------------------------
# Protocol, search space, seeds
# ---------------------------------------------------------------------------------------------
def test_search_space_values_are_exact(protocol):
    assert hpo.search_space(protocol) == {
        "lr": [0.0001, 0.0003, 0.0005, 0.001],
        "dropout": [0.1, 0.2, 0.3, 0.4, 0.5],
        "weight_decay": [0.0, 0.00001, 0.0001, 0.0005, 0.001]}
    dists = hpo.distributions(protocol)
    assert [type(d).__name__ for d in dists.values()] == ["CategoricalDistribution"] * 3
    assert list(dists["lr"].choices) == [0.0001, 0.0003, 0.0005, 0.001]


def test_exactly_100_unique_configurations_including_baseline(protocol):
    configs = hpo.all_configs(protocol)
    assert len(configs) == 100
    assert len({hpo.canonical(c) for c in configs}) == 100
    assert len({hpo.config_id(c) for c in configs}) == 100
    assert protocol["baseline"] == {"lr": 0.0003, "dropout": 0.2, "weight_decay": 0.0}
    assert sum(hpo.is_baseline(c, protocol) for c in configs) == 1


def test_fixed_settings_match_the_brief(protocol):
    f = protocol["fixed"]
    assert (f["num_blocks"], f["hidden_size"], f["num_heads"], f["ffn_hidden_size"]) == (1, 32, 1, 32)
    assert (f["L"], f["batch_size"], f["max_epochs"], f["patience"]) == (50, 128, 200, 20)
    assert f["activation"] == "relu" and f["lr_scheduler"] is None
    assert f["logit_adjust_tau"] == 0.0 and f["selection_metric"] == "ndcg@10"
    s1 = protocol["stage1"]
    assert (s1["n_unique_configs"], s1["n_startup_trials"]) == (20, 10)
    assert isinstance(s1["sampler_seed"], int)


def test_seed_allocation_and_separation(protocol):
    assert protocol["stage1"]["seeds"] == [0, 4]
    assert protocol["stage2"]["seeds"] == [5, 6]
    assert protocol["stage4"]["seeds"] == [7, 8, 9]
    assert [hpo.stage_of_seed(s, protocol) for s in (0, 4, 5, 6, 7, 8, 9)] == \
        ["stage1"] * 2 + ["stage2"] * 2 + ["stage4"] * 3
    with pytest.raises(hpo.ProtocolError):
        hpo.stage_of_seed(1, protocol)                   # team seeds are not reused
    bad = copy.deepcopy(protocol)
    bad["stage4"]["seeds"] = [5, 8, 9]
    with pytest.raises(hpo.ProtocolError, match="overlap"):
        hpo.validate_protocol(bad)


def test_protocol_rejects_baseline_outside_space_and_popularity_correction(protocol):
    bad = copy.deepcopy(protocol)
    bad["baseline"]["lr"] = 0.002
    with pytest.raises(hpo.ProtocolError, match="baseline"):
        hpo.validate_protocol(bad)
    bad = copy.deepcopy(protocol)
    bad["fixed"]["logit_adjust_tau"] = 0.5
    with pytest.raises(hpo.ProtocolError, match="popularity"):
        hpo.validate_protocol(bad)


# ---------------------------------------------------------------------------------------------
# Stage 1
# ---------------------------------------------------------------------------------------------
def test_stage1_baseline_first_20_unique_and_two_seed_objective(tmp_path, source_data, protocol):
    trainer = FakeTrainer()
    exp = make_exp(tmp_path, source_data, protocol, trainer)
    study = hpo.run_stage1(exp, log=lambda *a: None)
    trials = pd.read_csv(exp.dir / "trials.csv")
    first = trials.iloc[0]
    assert first["config_id"] == "lr0.0003_do0.2_wd0" and first["sampler_phase"] == "enqueued"
    unique = trials[(trials["state"] == "COMPLETE") & ~trials["is_duplicate"]]
    assert len(unique) == 20 and unique["config_id"].is_unique
    assert len(trainer.calls) == 40                      # 20 configs x seeds 0 and 4
    assert sorted({s for _, s in trainer.calls}) == [0, 4]
    for _, row in unique.iterrows():
        cfg = {k: row[k] for k in hpo.HP_NAMES}
        expected = (fake_score(cfg, 0) + fake_score(cfg, 4)) / 2
        assert row["objective_mean_ndcg@10"] == pytest.approx(expected, abs=1e-15)
        assert row["ndcg@10_seed0"] == pytest.approx(fake_score(cfg, 0), abs=1e-15)
    phases = [p for p, d in zip(trials["sampler_phase"], trials["is_duplicate"]) if not d]
    assert phases[:10] == ["enqueued"] + ["random_startup"] * 9
    assert set(phases[10:]) <= {"tpe"}
    assert len(study.trials) == len(trials)


def test_duplicates_reuse_objective_without_training(tmp_path, source_data, protocol):
    p = small_protocol(protocol, n_unique=6)
    trainer = FakeTrainer()
    exp = make_exp(tmp_path, source_data, p, trainer)
    hpo.run_stage1(exp, log=lambda *a: None)
    trials = pd.read_csv(exp.dir / "trials.csv")
    dups = trials[trials["is_duplicate"]]
    assert len(dups) > 0, "the 8-configuration space should provoke duplicate suggestions"
    assert len(trainer.calls) == 12                      # 6 unique x 2 seeds, nothing more
    unique = trials[(trials["state"] == "COMPLETE") & ~trials["is_duplicate"]]
    assert len(unique) == 6
    by_trial = trials.set_index("trial")
    for _, d in dups.iterrows():
        original = by_trial.loc[int(d["duplicate_of_trial"])]
        assert original["config_id"] == d["config_id"] and not original["is_duplicate"]
        assert d["objective_mean_ndcg@10"] == original["objective_mean_ndcg@10"]
    recorded = pd.read_csv(exp.dir / "duplicate_suggestions.csv")
    assert list(recorded["trial"]) == list(dups["trial"])


def test_failed_trial_is_recorded_not_scored(tmp_path, source_data, protocol):
    p = small_protocol(protocol, n_unique=5)
    trainer = FakeTrainer(fail_on="lr0.0003_do0.2_wd0")   # the enqueued baseline fails
    exp = make_exp(tmp_path, source_data, p, trainer)
    hpo.run_stage1(exp, log=lambda *a: None)
    trials = pd.read_csv(exp.dir / "trials.csv")
    failed = trials[trials["state"] == "FAIL"]
    assert "lr0.0003_do0.2_wd0" in set(failed["config_id"])
    assert failed["objective_mean_ndcg@10"].isna().all()
    assert failed["failure_reason"].str.contains("NaN").all()
    unique = trials[(trials["state"] == "COMPLETE") & ~trials["is_duplicate"]]
    assert len(unique) == 5 and "lr0.0003_do0.2_wd0" not in set(unique["config_id"])
    assert sum(c == "lr0.0003_do0.2_wd0" for c, _ in trainer.calls) == 1   # never retried
    failure = json.loads((exp.run_dir(p["baseline"], 0) / "failure.json").read_text())
    assert "NaN" in failure["reason"] and "Traceback" in failure["traceback"]
    hpo.run_report(exp, log=lambda *a: None)
    assert len(pd.read_csv(exp.dir / "failures.csv")) == 1


def test_resume_after_interruption_matches_uninterrupted_run(tmp_path, source_data, protocol):
    ref_trainer = FakeTrainer()
    ref = make_exp(tmp_path, source_data, protocol, ref_trainer, name="ref")
    hpo.run_stage1(ref, log=lambda *a: None)
    ref_unique = hpo.stage1_unique(ref)

    crashing = FakeTrainer(interrupt_after=15)             # dies inside the 8th config
    exp = make_exp(tmp_path, source_data, protocol, crashing, name="resumed")
    with pytest.raises(KeyboardInterrupt):
        hpo.run_stage1(exp, log=lambda *a: None)
    completed = set(crashing.calls)
    assert len(completed) == 15

    resumed_trainer = FakeTrainer()
    exp2 = hpo.open_experiment(exp.dir, protocol, "cpu", trainer=resumed_trainer)
    hpo.run_stage1(exp2, log=lambda *a: None)
    assert not completed & set(resumed_trainer.calls), "completed runs must not be retrained"
    assert len(completed) + len(resumed_trainer.calls) == 40
    trials = pd.read_csv(exp.dir / "trials.csv")
    assert trials["interrupted"].sum() == 1
    assert list(trials.loc[trials["interrupted"], "state"]) == ["FAIL"]
    assert list(hpo.stage1_unique(exp2)["config_id"]) == list(ref_unique["config_id"])
    assert any(p.name.startswith("seed") and ".incomplete-" in p.name
               for p in exp.runs_dir.glob("*/*")), "the partial run folder is kept aside"


# ---------------------------------------------------------------------------------------------
# Stages 2 and 3
# ---------------------------------------------------------------------------------------------
def _ranked(base_rank):
    rows = []
    for i in range(6):
        rows.append({"stage1_rank": i + 1, "config_id": f"c{i}", "lr": 0.001, "dropout": 0.1 * (i + 1),
                     "weight_decay": 0.0, "stage1_mean_ndcg@10": 0.2 - 0.01 * i,
                     "stage1_mean_recall@10": 0.1, "trial": i, "is_baseline": i + 1 == base_rank})
    return pd.DataFrame(rows)


def test_shortlist_is_top_three_plus_baseline(tmp_path, source_data, protocol):
    exp = make_exp(tmp_path, source_data, protocol, FakeTrainer())
    s = hpo.shortlist(exp, _ranked(base_rank=5))
    assert list(s["config_id"]) == ["c0", "c1", "c2", "c4"]
    assert list(s["shortlist_reason"])[-1] == "baseline (added)"
    s = hpo.shortlist(exp, _ranked(base_rank=2))          # baseline already in the top 3
    assert list(s["config_id"]) == ["c0", "c1", "c2"]


def test_final_selection_uses_stage2_only_with_recall_tiebreak():
    robust = pd.DataFrame({
        "config_id": ["a", "b", "c", "base"], "is_baseline": [False, False, False, True],
        "stage1_mean_ndcg@10": [0.30, 0.20, 0.10, 0.05],          # stage 1 order a > b > c
        "stage2_mean_ndcg@10": [0.10, 0.15, 0.15, 0.12],
        "stage2_mean_recall@10": [0.5, 0.06, 0.07, 0.9]})
    assert hpo.select_final(robust)["config_id"] == "c"            # tie on NDCG -> recall
    robust.loc[robust["config_id"] == "base", ["stage2_mean_ndcg@10", "stage2_mean_recall@10"]] = [0.15, 0.07]
    assert hpo.select_final(robust)["config_id"] == "base"         # full tie -> keep baseline


def _run_through_lock(tmp_path, source_data, protocol, trainer=None):
    trainer = trainer or FakeTrainer()
    exp = make_exp(tmp_path, source_data, protocol, trainer)
    hpo.run_stage1(exp, log=lambda *a: None)
    robust = hpo.run_stage2(exp, log=lambda *a: None)
    lock = hpo.run_lock(exp, log=lambda *a: None)
    return exp, robust, lock, trainer


def test_stage2_lock_and_serialisation(tmp_path, source_data, protocol):
    exp, robust, lock, trainer = _run_through_lock(tmp_path, source_data, protocol)
    ranked = hpo.stage1_unique(exp)
    top3 = list(ranked["config_id"][:3])
    assert list(robust["config_id"][:3]) == top3
    assert robust["is_baseline"].any()
    assert len(robust) == (3 if "lr0.0003_do0.2_wd0" in top3 else 4)
    stage2_calls = [c for c in trainer.calls if c[1] in (5, 6)]
    assert len(stage2_calls) == 2 * len(robust)
    winner = robust.loc[robust["stage2_mean_ndcg@10"].idxmax()]
    assert lock["config_id"] == winner["config_id"] and robust["selected"].sum() == 1
    for s in (0, 4, 5, 6):
        base = robust.loc[robust["is_baseline"], f"diff_vs_baseline_ndcg@10_seed{s}"]
        assert float(base.iloc[0]) == 0.0

    on_disk = json.loads((exp.dir / "best_config.json").read_text())
    assert on_disk["hyperparameters"] == {k: float(winner[k]) for k in hpo.HP_NAMES}
    assert set(on_disk["hyperparameters"]["lr"] for _ in [0]) <= set(hpo.search_space(protocol)["lr"])
    assert on_disk["seeds"] == {"stage1": [0, 4], "stage2": [5, 6], "final": [7, 8, 9]}
    assert on_disk["architecture"] == {"num_blocks": 1, "hidden_size": 32, "num_heads": 1,
                                       "ffn_hidden_size": 32, "activation": "relu", "L": 50}
    assert on_disk["training"]["batch_size"] == 128 and on_disk["training"]["lr_scheduler"] is None
    assert len(on_disk["git"]["commit"]) == 40
    assert set(on_disk["data"]["files"]) == set(hpo.DATA_FILES)
    assert len(on_disk["data"]["manifest_sha256"]) == 64
    assert "--patience 20" in on_disk["train_command"] and "--batch-size 128" in on_disk["train_command"]
    assert hpo.read_lock(exp) == on_disk
    assert hpo.run_lock(exp, log=lambda *a: None)["locked_utc"] == on_disk["locked_utc"]  # no-op


def test_lock_cannot_be_edited_or_replaced(tmp_path, source_data, protocol):
    exp, robust, lock, _ = _run_through_lock(tmp_path, source_data, protocol)
    path = exp.dir / "best_config.json"
    original = path.read_text()
    path.write_text(original.replace('"lr": ', '"lr": 1', 1))
    with pytest.raises(hpo.ProtocolError, match="edited"):
        hpo.read_lock(exp)
    with pytest.raises(hpo.ProtocolError, match="edited"):
        hpo.run_stage4(exp, log=lambda *a: None, breakdown=False)
    path.write_text(original)
    robust = pd.read_csv(exp.dir / "robustness_results.csv")
    loser = robust.index[~robust["selected"]][0]
    robust.loc[loser, "stage2_mean_ndcg@10"] = 1.0           # pretend a different winner
    robust.to_csv(exp.dir / "robustness_results.csv", index=False)
    with pytest.raises(hpo.ProtocolError, match="never changed"):
        hpo.run_lock(exp, log=lambda *a: None)


def test_stage4_uses_locked_config_and_final_seeds_only(tmp_path, source_data, protocol):
    exp, _, lock, trainer = _run_through_lock(tmp_path, source_data, protocol)
    n_before = len(trainer.calls)
    final = hpo.run_stage4(exp, log=lambda *a: None, breakdown=False)
    new = trainer.calls[n_before:]
    assert new == [(lock["config_id"], s) for s in (7, 8, 9)]
    per_seed = final[final["seed"].isin([7, 8, 9])]
    assert list(per_seed["ndcg@10"]) == [fake_score(lock["hyperparameters"], s) for s in (7, 8, 9)]
    mean_row = final[final["seed"] == "mean"].iloc[0]
    sd_row = final[final["seed"] == "sd (ddof=1)"].iloc[0]
    assert mean_row["ndcg@10"] == pytest.approx(per_seed["ndcg@10"].mean())
    assert sd_row["ndcg@10"] == pytest.approx(per_seed["ndcg@10"].std(ddof=1))
    summary = hpo.run_report(exp, log=lambda *a: None)
    assert summary["runs_by_stage"]["stage4"] == 3
    assert summary["n_training_runs"] == len(trainer.calls)


# ---------------------------------------------------------------------------------------------
# Isolation and overwrite protection
# ---------------------------------------------------------------------------------------------
def test_experiment_dir_must_not_overlap_team_folders(tmp_path, source_data, protocol):
    team = tmp_path / "team_checkpoints"
    team.mkdir()
    for bad in (team, team / "hpo"):
        with pytest.raises(hpo.ProtocolError, match="protected"):
            hpo.open_experiment(bad, protocol, "cpu", source_data, protected=[team])
    with pytest.raises(hpo.ProtocolError, match="protected"):
        hpo.open_experiment(tmp_path, protocol, "cpu", source_data, protected=[team])
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "selected_config.json").write_text("{}")
    with pytest.raises(hpo.ProtocolError, match="team files"):
        hpo.open_experiment(shared, protocol, "cpu", source_data)
    assert (shared / "selected_config.json").read_text() == "{}"


def test_completed_runs_are_never_retrained_or_overwritten(tmp_path, source_data, protocol):
    trainer = FakeTrainer()
    exp = make_exp(tmp_path, source_data, protocol, trainer)
    cfg = protocol["baseline"]
    first = hpo.run_training(exp, cfg, 0)
    path = exp.run_dir(cfg, 0) / "run_result.json"
    stamp = path.stat().st_mtime_ns
    again = hpo.run_training(exp, cfg, 0)
    assert again == first and len(trainer.calls) == 1 and path.stat().st_mtime_ns == stamp
    tampered = json.loads(path.read_text())
    tampered["fingerprint"] = "something-else"
    path.write_text(json.dumps(tampered))
    with pytest.raises(hpo.ProtocolError, match="different configuration or protocol"):
        hpo.run_training(exp, cfg, 0)
    with pytest.raises(hpo.ProtocolError, match="outside the search space"):
        hpo.run_training(exp, {"lr": 0.002, "dropout": 0.2, "weight_decay": 0.0}, 0)


def test_reopening_with_other_protocol_or_device_is_refused(tmp_path, source_data, protocol):
    make_exp(tmp_path, source_data, protocol, FakeTrainer())
    with pytest.raises(hpo.ProtocolError, match="different protocol"):
        hpo.open_experiment(tmp_path / "exp", protocol, "cuda")
    smoke = hpo.load_protocol(smoke=True)
    with pytest.raises(hpo.ProtocolError, match="different protocol"):
        hpo.open_experiment(tmp_path / "exp", smoke, "cpu")
    assert hpo.fingerprint_of(smoke, {"files": {}}, "cpu") != \
        hpo.fingerprint_of(protocol, {"files": {}}, "cpu")


def test_data_checksums_are_verified(tmp_path, source_data, protocol):
    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    for f in source_data.iterdir():
        (corrupt / f.name).write_bytes(f.read_bytes())
    (corrupt / "catalog.csv").write_text((source_data / "catalog.csv").read_text() + "\n")
    with pytest.raises(hpo.ProtocolError, match="does not match manifest"):
        hpo.open_experiment(tmp_path / "exp", protocol, "cpu", corrupt)


# ---------------------------------------------------------------------------------------------
# Test split never reachable
# ---------------------------------------------------------------------------------------------
def test_test_split_is_not_copied_or_loaded(tmp_path, source_data, protocol, monkeypatch):
    exp = make_exp(tmp_path, source_data, protocol)
    copied = sorted(p.name for p in exp.data_dir.iterdir())
    assert "test_queries.npz" not in copied
    assert copied == sorted([*hpo.DATA_FILES, "manifest.json"])

    import src.dataset as dataset
    seen = []
    real = dataset.load_queries
    def spy(processed_dir, split):
        seen.append(split)
        return real(processed_dir, split)
    monkeypatch.setattr(dataset, "load_queries", spy)
    monkeypatch.setattr("training.validation_metric.load_queries", spy)
    smoke = copy.deepcopy(protocol)
    smoke["fixed"].update(max_epochs=1, patience=1)
    exp = hpo.open_experiment(tmp_path / "exp_real", smoke, "cpu", source_data)
    hpo.run_training(exp, protocol["baseline"], 0)
    assert seen and set(seen) == {"validation"}

    (exp.data_dir / "test_queries.npz").write_bytes(b"")
    with pytest.raises(hpo.ProtocolError, match="validation data only"):
        hpo.open_experiment(exp.dir, smoke, "cpu")


def test_cli_has_no_test_split_option():
    args = hpo.parse_args(["stage1", "--experiment-dir", "x"])
    assert not any("split" in k or "test" in k for k in vars(args))


# ---------------------------------------------------------------------------------------------
# Production code preserved
# ---------------------------------------------------------------------------------------------
def test_real_student_has_the_audited_architecture():
    model = SASRec(num_items=3469, max_len=50, dropout=0.2, **STUDENT_CONFIG)
    assert count_parameters(model) == 119_168
    hpo.check_architecture(model, hpo.load_protocol()["fixed"])
    wide = SASRec(num_items=3469, max_len=50, dropout=0.2, num_blocks=2, hidden_size=32)
    with pytest.raises(hpo.ProtocolError, match="differs"):
        hpo.check_architecture(wide, hpo.load_protocol()["fixed"])


def test_training_matches_production_cli_exactly(tmp_path, source_data, protocol, monkeypatch):
    """train_one must reproduce `python -m training.train` with the same settings."""
    p = copy.deepcopy(protocol)
    p["fixed"].update(max_epochs=3, patience=20)
    cfg = {"lr": 0.001, "dropout": 0.3, "weight_decay": 0.0001}
    exp = hpo.open_experiment(tmp_path / "exp", p, "cpu", source_data)
    result = hpo.run_training(exp, cfg, 4)
    ours = json.loads((exp.run_dir(cfg, 4) / "student_L50_seed4.json").read_text())

    from training import train as train_mod
    from training import data as data_mod, validation_metric as vm
    cli_dir = tmp_path / "cli"
    monkeypatch.setattr(data_mod, "DEFAULT_PROCESSED_DIR", exp.data_dir)
    monkeypatch.setattr(train_mod.TrainingData.__init__, "__defaults__", (exp.data_dir, 50))
    monkeypatch.setattr(train_mod.ValidationSet.__init__, "__defaults__", (exp.data_dir, 50))
    monkeypatch.setattr(sys, "argv", [
        "train", "--model", "student", "--seed", "4", "--lr", "0.001", "--dropout", "0.3",
        "--weight-decay", "0.0001", "--epochs", "3", "--patience", "20", "--batch-size", "128",
        "--device", "cpu", "--checkpoint-dir", str(cli_dir), "--skip-check"])
    train_mod.main()
    theirs = json.loads((cli_dir / "student_L50_seed4.json").read_text())
    strip = lambda log: [{k: v for k, v in e.items() if k != "train_seconds"} for e in log["epochs"]]  # noqa: E731
    assert strip(ours) == strip(theirs)
    assert ours["best"] == theirs["best"]
    a = torch.load(exp.run_dir(cfg, 4) / "student_L50_seed4.pt", weights_only=True)
    b = torch.load(cli_dir / "student_L50_seed4.pt", weights_only=True)
    assert a["model_kwargs"] == b["model_kwargs"]
    assert all(torch.equal(a["state_dict"][k], b["state_dict"][k]) for k in a["state_dict"])
    assert result["ndcg@10"] == theirs["best"]["ndcg@10"]
    assert result["batch_size"] == 128 and result["config"] == cfg   # M-2: optimiser settings kept


def test_validation_metric_and_checkpoint_work_with_per_user_pipeline(tmp_path, source_data, protocol):
    """Stage-4 style breakdown: the checkpoint loads through evaluation/per_user_analysis and
    evaluation/metrics reproduces the training-time validation NDCG@10."""
    p = copy.deepcopy(protocol)
    p["fixed"].update(max_epochs=2, patience=20)
    exp = hpo.open_experiment(tmp_path / "exp", p, "cpu", source_data)
    r = hpo.run_training(exp, protocol["baseline"], 7)
    m = hpo.popularity_breakdown(exp, exp.run_dir(protocol["baseline"], 7), r["checkpoint"], 7)
    assert m["ndcg@10"] == pytest.approx(r["ndcg@10"], abs=1e-9)
    assert m["recall@10"] == pytest.approx(r["recall@10"], abs=1e-9)
    assert m["head_target_count"] + m["less_popular_target_count"] > 0
    from evaluation.per_user_analysis import load_checked_model
    with pytest.raises(ValueError, match="seed"):
        load_checked_model(exp.run_dir(protocol["baseline"], 7) / r["checkpoint"], 8, 50, N_MOVIES)


def test_smoke_cli_end_to_end_with_real_training(tmp_path, source_data):
    exp_dir = tmp_path / "smoke_test"
    with pytest.raises(SystemExit, match="smoke"):
        hpo.main(["all", "--smoke", "--experiment-dir", str(tmp_path / "x"),
                  "--data-dir", str(source_data)])
    hpo.main(["all", "--smoke", "--experiment-dir", str(exp_dir), "--data-dir", str(source_data)])
    for name in ("experiment.json", "search_space.json", "optuna_study.sqlite3", "trials.csv",
                 "training_runs.csv", "robustness_results.csv", "best_config.json",
                 "final_seed_results.csv", "epoch_logs.csv", "summary.json", "invocations.jsonl"):
        assert (exp_dir / name).exists(), name
    runs = pd.read_csv(exp_dir / "training_runs.csv")
    assert (runs["epochs_run"] <= 3).all()
    summary = json.loads((exp_dir / "summary.json").read_text())
    assert summary["stage1"]["n_unique_evaluated"] == 4
    assert summary["runs_by_stage"]["stage1"] == 8 and summary["runs_by_stage"]["stage4"] == 3
    assert json.loads((exp_dir / "best_config.json").read_text())["smoke"] is True
    figs = sorted(p.name for p in (exp_dir / "figures").glob("*.png"))
    assert "fig1_optimization_history.png" in figs and "fig9_final_seeds.png" in figs
    assert len(figs) == len(list((exp_dir / "figures").glob("*.pdf")))
