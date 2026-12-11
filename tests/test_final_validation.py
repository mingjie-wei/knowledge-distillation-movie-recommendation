"""Targeted checks added during the final-model validation (feature/final-model-validation).

Covers gaps found when re-auditing the refactored pipeline: the KD objective and its masking,
historical-feature alignment and leakage guards, seed-group separation, configuration locking,
the test-split safeguards of the per-user analysis, and the added test statistics.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from src.evaluation.final_validation import audit_features, final_statistics, report_v2_tables, verify_artifacts
from src.feature import interaction_context, pipeline
from src.training import tuning
from src.training.loss import HIDDEN_SCORE, bundle_loss, distillation_loss
from src.training.tuning import Tuner
from tests.test_refactored_workflow import config, prepared  # noqa: F401  (pytest fixture)


# --------------------------------------------------------------------------------------------
# Knowledge-distillation objective
# --------------------------------------------------------------------------------------------
def _batch(seed=0, n=7, b=3):
    g = torch.Generator().manual_seed(seed)
    s, t = torch.randn(b, n + 1, generator=g), torch.randn(b, n + 1, generator=g)
    targets = torch.tensor([[1, 2], [3, 0], [5, 6]])
    excl = torch.zeros(b, n + 1, dtype=torch.bool)
    excl[:, 0] = True
    excl[0, 4] = excl[1, 7] = excl[2, 2] = True
    return s, t, targets, targets > 0, excl


@pytest.mark.parametrize("alpha,T", [(0.5, 1.0), (0.3, 2.0), (0.7, 2.0)])
def test_kd_loss_matches_hand_computed_temperature_scaled_kl(alpha, T):
    s, t, y, m, ex = _batch()
    total, parts = distillation_loss(s, t, y, m, ex, alpha=alpha, temperature=T)
    kl = 0.0
    for i in range(len(s)):
        keep = ~ex[i]
        p = torch.softmax(t[i][keep] / T, 0)
        q = torch.softmax(s[i][keep] / T, 0)
        kl += float((p * (p.log() - q.log())).sum())
    kl /= len(s)
    hard = float(bundle_loss(s, y, m, ex))
    assert parts["soft"] == pytest.approx(kl, rel=1e-5)
    assert float(total) == pytest.approx(alpha * hard + (1 - alpha) * T ** 2 * kl, rel=1e-5)


def test_kd_masks_are_shared_and_masked_scores_are_ignored():
    s, t, y, m, ex = _batch()
    base, _ = distillation_loss(s, t, y, m, ex, alpha=0.5, temperature=2.0)
    t2, s2 = t.clone(), s.clone()
    t2[ex] = 1e6          # an excluded item the teacher loves must not leak into the target
    s2[ex] = -1e6
    changed, _ = distillation_loss(s2, t2, y, m, ex, alpha=0.5, temperature=2.0)
    assert float(changed) == pytest.approx(float(base), rel=1e-6)


def test_kd_alpha_meaning_and_zero_kl_for_identical_distributions():
    s, t, y, m, ex = _batch()
    hard_only, _ = distillation_loss(s, t, y, m, ex, alpha=1.0, temperature=2.0)
    assert float(hard_only) == pytest.approx(float(bundle_loss(s, y, m, ex)))
    soft_only, parts = distillation_loss(s, t, y, m, ex, alpha=0.0, temperature=1.0)
    assert float(soft_only) == pytest.approx(parts["soft"], rel=1e-6)
    same, parts = distillation_loss(t.clone(), t, y, m, ex, alpha=0.0, temperature=1.0)
    assert parts["soft"] == pytest.approx(0.0, abs=1e-6)


def test_tuner_kd_teacher_is_frozen(prepared, tmp_path):  # noqa: F811
    data, features, _ = prepared
    root = tmp_path / "runs"
    for role in ("teacher", "student"):
        Tuner(config(role, []), data, features, root / role).final()
    kd = Tuner(config("kd", []), data, features, root / "kd",
               teacher_lock=root / "teacher/selected_config.json",
               student_lock=root / "student/selected_config.json")
    path = kd.teacher_checkpoint(2)
    before = path.read_bytes()
    kd.final()
    assert path.read_bytes() == before                      # teacher weights never rewritten
    teacher = tuning.load_model(path)
    assert not teacher.training


# --------------------------------------------------------------------------------------------
# Seeds and locks
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seeds", [dict(tune=[0], confirm=[0], final=[2]),
                                   dict(tune=[0], confirm=[1], final=[1]),
                                   dict(tune=[0], confirm=[1], final=[0])])
def test_overlapping_seed_groups_are_rejected(prepared, tmp_path, seeds):  # noqa: F811
    data, features, _ = prepared
    c = config("student", [])
    c["seeds"] = seeds
    with pytest.raises(ValueError, match="disjoint"):
        Tuner(c, data, features, tmp_path / "student")


def test_lock_refuses_a_changed_selection(prepared, tmp_path):  # noqa: F811
    data, features, _ = prepared
    tuner = Tuner(config("student", []), data, features, tmp_path / "student")
    locked = tuner.lock()
    path = tmp_path / "student/selected_config.json"
    edited = json.loads(path.read_text())
    edited["recipe"]["optimizer"]["lr"] = 0.5
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="Selection is locked"):
        tuner.lock()
    path.write_text(json.dumps(locked))


# --------------------------------------------------------------------------------------------
# Historical features: independent recomputation and leakage guards
# --------------------------------------------------------------------------------------------
def test_independent_context_recomputation_matches_saved_features(prepared):  # noqa: F811
    data, features, _ = prepared
    ratings, _, users, _ = pipeline.load_movielens(None)
    catalog = pd.read_csv(data / "catalog.csv")
    arrays = np.load(features / "features.npz")
    for split, f, keys in [("train", "train_L50.npz", ("history", "history_timestamps", "history_hour_start")),
                           ("val", "validation_queries.npz",
                            ("history_L50", "history_timestamps_L50", "history_hour_start_L50"))]:
        q = dict(np.load(data / f))
        expected, counters = audit_features.expected_context(q, *keys, ratings, catalog)
        saved = arrays[split][:, 50:250].reshape(-1, 50, 4)
        assert np.array_equal(expected, saved)
        assert counters["not_before_target"] == 0 and counters["hour_not_complete_before_target"] == 0
        prof, _ = audit_features.expected_profiles(users, set(np.load(data / "train_L50.npz")["user_id"]),
                                                   q["user_id"])
        assert np.array_equal(prof, arrays[split][:, 250:254])


def test_context_transform_rejects_target_hour_history(prepared):  # noqa: F811
    data, _, _ = prepared
    ratings, _, _, _ = pipeline.load_movielens(None)
    catalog = pd.read_csv(data / "catalog.csv").sort_values("item_id")
    q = dict(np.load(data / "validation_queries.npz"))
    i = int(np.argmax((q["history_L50"] > 0).sum(1)))
    j = int(np.flatnonzero(q["history_L50"][i] > 0)[-1])
    q["hour_start"] = q["hour_start"].copy()
    q["hour_start"][i] = int(q["history_timestamps_L50"][i, j])     # history inside target hour
    with pytest.raises(ValueError, match="leakage"):
        interaction_context.transform(q, "val", ratings, catalog)


def test_time_bucket_boundaries_and_unreachable_buckets():
    edges = interaction_context.TIME_EDGES
    b = lambda s: int(np.searchsorted(edges, s, side="right") + 1)
    assert [b(3599), b(3600), b(86399), b(86400), b(365 * 86400)] == [1, 2, 2, 3, 6]
    assert np.array_equal(audit_features.bucket(np.array([3599, 3600, 86400, 365 * 86400])),
                          np.array([1, 2, 3, 6]))
    # Recency compares whole UTC hours strictly before the target hour, so it is always >= 1 hour:
    # bucket 1 ("< 1 hour") can never occur (documented in the validation report).
    hours = np.arange(1, 400) * 3600
    assert (np.array([b(h) for h in hours]) >= 2).all()


# --------------------------------------------------------------------------------------------
# Test-split safeguards and statistics
# --------------------------------------------------------------------------------------------
def test_per_user_analysis_requires_explicit_test_enablement(tmp_path):
    from src.evaluation import per_user_analysis
    with pytest.raises(SystemExit, match="allow-test"):
        per_user_analysis.main(["--checkpoint-dir", str(tmp_path), "--config", str(tmp_path / "c.json"),
                                "--output-dir", str(tmp_path / "o"), "--split", "test"])


def _wide(n_users=200, seeds=(7, 8, 9), shift=0.01, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    base = rng.uniform(0, 0.4, n_users)
    for s in seeds:
        for u in range(n_users):
            v = {m: float(np.clip(base[u] + rng.normal(0, 0.05), 0, 1)) for m in ("teacher", "ordinary")}
            v["distilled"] = float(np.clip(v["ordinary"] + shift + rng.normal(0, 0.05), 0, 1))
            v["popularity"] = float(base[u] / 2)
            row = dict(seed=s, user_id=u)
            for metric in ("ndcg@10", "recall@10"):
                for m, x in v.items():
                    row[f"{metric}_{m}"] = x
            rows.append(row)
    return pd.DataFrame(rows)


def test_paired_table_families_relative_ci_and_popularity_rows():
    wide = _wide()
    t = final_statistics.paired_table(wide, n=2000)
    primary = t[t.family == "primary"]
    assert set(primary.metric) == {"ndcg@10"}
    assert set(primary.comparison) == {"Distilled Student − Ordinary Student"}
    uc = primary[primary.method.str.startswith("user-clustered")].iloc[0]
    expected = 100 * (wide["ndcg@10_distilled"].mean() / wide["ndcg@10_ordinary"].mean() - 1)
    assert uc.rel_pct == pytest.approx(expected)
    assert uc.rel_ci_low < uc.rel_pct < uc.rel_ci_high
    assert 0 < uc.sign_flip_p <= 1
    sec = t[t.adj_ci_low.notna()]
    assert len(sec) == 11 and (sec.adj_ci_low <= sec.ci_low + 1e-12).all()
    assert {"Teacher − Popularity", "Distilled Student − Popularity"} <= set(t.comparison)
    per_seed = t[t.method.str.startswith("per-seed")]
    assert sorted(per_seed.seed.unique()) == ["7", "8", "9"]


def test_relative_bootstrap_two_stage_is_wider_with_seed_variation():
    rng = np.random.default_rng(0)
    B = rng.uniform(0.1, 0.3, (3, 300))
    A = B * np.array([[1.0], [1.1], [0.95]])        # seed-dependent effect
    _, lo_u, hi_u = final_statistics.relative_bootstrap(A, B, "users", 3000)
    _, lo_t, hi_t = final_statistics.relative_bootstrap(A, B, "two-stage", 3000)
    assert (hi_t - lo_t) > (hi_u - lo_u)


def test_sign_flip_detects_effect_and_null():
    rng = np.random.default_rng(3)
    assert final_statistics.sign_flip_p(rng.normal(0.5, 1, 400), 2000) < 0.01
    assert final_statistics.sign_flip_p(rng.normal(0.0, 1, 400), 2000) > 0.01


def test_artifact_verifier_hash_helpers_match_tuning(prepared, tmp_path):  # noqa: F811
    recipe = {"model": {"a": 1}, "optimizer": {"lr": 0.1}}
    assert verify_artifacts.key(recipe) == tuning.key(recipe)
    # The verifier's code hash must equal the hash the tuner records in protocol.json.
    data, features, _ = prepared
    Tuner(config("student", []), data, features, tmp_path / "student")
    recorded = json.loads((tmp_path / "student/protocol.json").read_text())["code_sha256"]
    repo = Path(tuning.__file__).resolve().parents[2]
    assert verify_artifacts.code_hash(repo) == recorded


# --------------------------------------------------------------------------- report v2
V1_SHA256 = {
    "latex/figures/learning_curves.png": "866a084cfeb50c2904c5e12fbddfc7ba57d2a1bb7ba05b8e001d08c8b51e89d3",
    "latex/ig_table.tex": "19c506e14347004889633e1937759204b30224ebdc89a8c9c17164b1235229b8",
    "latex/main.tex": "ca08fccc7b905241e4616300be1374b8daf0776eed788116e38be561f9908cf4",
    "latex/neurips_2026.sty": "c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a",
    "latex/README.txt": "01d18ea1d30e79766c0856b773a3a3dce3f864ad1e6cd7c8c83f9b9e95996eb6",
    "latex/references.bib": "4658dc4902e3326f81cbd3cc07297cd622dc34a4a72cb485b85304256b9ad329",
    "latex/supplementary.tex": "ac9f8d480eef97c9912b3989e64e20d00e753589f42e6a0cc489809e8d77ecdb",
    "latex/test_seeds.tex": "413b0404b5a82671dd7defcf6f20dd38e7b2d0fc8b0c2ae40c265346edae3e53",
    "recommender_distillation_report.pdf": "dc3ee318f9fcd91fbc438a4e505b7c025befe6a62f3182cb71a0792337bfd537",
    "recommender_distillation_supplementary.pdf": "cb93b4afb11e2f5762e757bb7bf5722a4071830648405fc727e3d8194356f0af",
}


def test_original_v1_report_is_unchanged():
    import hashlib

    v1 = report_v2_tables.REPO / "reports" / "project_report" / "v1"
    found = {str(p.relative_to(v1)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in v1.rglob("*") if p.is_file() and not p.name.startswith(".")}
    assert found == V1_SHA256


def test_v2_supplement_tables_regenerate_from_validation_outputs(tmp_path):
    report_v2_tables.main(tmp_path)
    for name in report_v2_tables.GENERATED:
        assert (tmp_path / name).read_text() == (report_v2_tables.OUT / name).read_text(), name



@pytest.mark.parametrize("passed", [True, False])
def test_feature_audit_cli_reports_failure(monkeypatch, tmp_path, passed):
    monkeypatch.setattr(audit_features, "audit", lambda *args: {"summary": {"passed": passed}})
    argv = ["--source", "unused.zip", "--processed", "unused", "--features", "unused",
            "--output", str(tmp_path / "audit.json")]
    if passed:
        audit_features.main(argv)
    else:
        with pytest.raises(SystemExit) as error:
            audit_features.main(argv)
        assert error.value.code == 1
    assert json.loads((tmp_path / "audit.json").read_text())["summary"]["passed"] == passed


@pytest.mark.parametrize("passed", [True, False])
def test_artifact_audit_cli_reports_failure(monkeypatch, tmp_path, passed):
    monkeypatch.setattr(verify_artifacts, "verify", lambda *args: {"all_passed": passed, "checks": []})
    argv = ["--run-root", "unused", "--output", str(tmp_path / "audit.json")]
    if passed:
        verify_artifacts.main(argv)
    else:
        with pytest.raises(SystemExit) as error:
            verify_artifacts.main(argv)
        assert error.value.code == 1
    assert json.loads((tmp_path / "audit.json").read_text())["all_passed"] == passed
