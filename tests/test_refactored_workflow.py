"""Guard src/feature/model selection boundaries, compatibility and held-out isolation."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.feature.pipeline import prepare, load_inputs, transform_test
from src.feature import pipeline, location, movie_content
from src.data.preprocessing import run_pipeline, Config
from src.data.dataset import save_training, save_queries
from src.training.factory import build_model
from src.training.train import load_model, save_model
from src.training.tuning import Tuner
from src.evaluation.workflow import selection, run


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    rng = np.random.default_rng(12)
    rows = [(100, m, 5, 3600) for m in range(1, 31)]
    for user in range(1, 7):
        movies = rng.permutation(np.arange(1, 31))
        for j, m in enumerate(movies[:10]):
            rows.append((user, int(m), 4 + j % 2, (10 + j) * 3600))
        rows.extend(
            [
                (user, int(movies[10]), 5, 120 * 3600),
                (user, int(movies[11]), 5, 220 * 3600),
            ]
        )
    ratings = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.DataFrame(
        dict(
            movie_id=range(1, 31),
            title=[f"Film {i} ({1980 + i})" for i in range(30)],
            genres=["Comedy|Drama"] * 30,
        )
    )
    users = pd.DataFrame(
        dict(
            user_id=[1, 2, 3, 4, 5, 6, 100],
            gender=["F"] * 7,
            age=[25] * 7,
            occupation=[1] * 7,
            zip_code=["00001"] * 5 + ["00002", "00003"],
        )
    )
    data = tmp_path / "data"
    data.mkdir()
    cfg = Config()
    result = run_pipeline(ratings, movies, users, cfg, cutoffs=(99 * 3600, 199 * 3600))
    n = len(result["catalog"])
    for length in cfg.sequence_lengths:
        save_training(result["train"], length, data, n)
    for split in ("validation", "test"):
        save_queries(result[split], split, data, n, cfg.sequence_lengths)
    result["catalog"].to_csv(data / "catalog.csv", index=False)
    result["seen_index"].save(data / "seen_index.npz")
    source = tmp_path / "raw.zip"
    source.write_bytes(b"fixture source")
    monkeypatch.setattr(
        pipeline, "load_movielens", lambda _: (ratings, movies, users, {})
    )
    features = tmp_path / "features"
    prepare(data, source, features)
    return data, features, source


def config(role, groups, sampler="grid"):
    return dict(
        role=role,
        threads=1,
        fixed=dict(epochs=1, patience=1, batch_size=64),
        seeds=dict(tune=[0], confirm=[1], final=[2]),
        shortlist=1,
        trials=1,
        sampler=sampler,
        baseline=dict(lr=0.001, dropout=0.0, weight_decay=0.0),
        search_space=(
            {"alpha": [0.5], "temperature": [2.0]}
            if role == "kd"
            else dict(lr=[0.001], dropout=[0.0], weight_decay=[0.0])
        ),
        feature_candidates=[groups],
        architectures=[dict(hidden_size=8, num_blocks=1, num_heads=2)],
    )


def test_frozen_feature_schema_and_test_transform(prepared):
    data, features, source = prepared
    before = (features / "feature_schema.json").read_bytes()
    assert load_inputs(data, features, "train").shape[1] == 254
    assert not (features / "test_features.npz").exists()
    transform_test(data, source, features)
    assert (features / "feature_schema.json").read_bytes() == before
    assert load_inputs(data, features, "test").shape[1] == 254
    with pytest.raises(ValueError, match="schema"):
        load_inputs(data, features, "val", "wrong-schema")
    (data / "catalog.csv").write_text((data / "catalog.csv").read_text() + "\n")
    with pytest.raises(ValueError, match="data changed"):
        load_inputs(data, features, "val")


def test_zip_unknown_is_distinct_from_known_rare():
    users = pd.DataFrame({"zip_code": ["A"] * 5 + ["B"]})
    mapping, rare = location.fit(users)
    assert location.transform(pd.Series(["A", "B", "C"]), mapping, rare).tolist() == [
        2,
        1,
        0,
    ]
    arrays, _ = movie_content.fit(
        pd.DataFrame(dict(item_id=[1], title=["Missing year"], genres=["Drama"]))
    )
    assert np.isfinite(arrays["year"]).all()


@pytest.mark.parametrize("groups", [[], ["content", "context"]])
def test_configurable_checkpoint_round_trip(prepared, tmp_path, groups):
    data, features, _ = prepared
    arrays = dict(np.load(features / "features.npz"))
    schema = json.loads((features / "feature_schema.json").read_text())
    spec = dict(
        num_items=len(arrays["genre"]) - 1,
        max_len=50,
        hidden_size=12,
        num_blocks=2,
        num_heads=3,
        dropout=0.1,
        feature_groups=groups,
        feature_id=schema["feature_id"],
    )
    model = build_model(spec, arrays, schema).eval()
    x = torch.as_tensor(arrays["val"][:2] if groups else arrays["val"][:2, :50])
    path = tmp_path / "round_trip.pt"
    save_model(model, path, spec, {"seed": 0})
    restored = load_model(path)
    with torch.no_grad():
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)
    assert restored.blocks[0].attention.num_heads == 3


def test_teacher_student_kd_lock_resume_and_test_guard(prepared, tmp_path, monkeypatch):
    data, features, _ = prepared
    root = tmp_path / "runs"
    # Training must never load held-out test queries.
    original = np.load

    def guarded(path, *args, **kwargs):
        assert "test_queries" not in str(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", guarded)
    for role, groups in [("teacher", ["content"]), ("student", []), ("kd", [])]:
        c = config(role, groups, sampler="tpe" if role == "student" else "grid")
        kwargs = (
            dict(
                teacher_lock=root / "teacher/selected_config.json",
                student_lock=root / "student/selected_config.json",
            )
            if role == "kd"
            else {}
        )
        tuner = Tuner(c, data, features, root / role, **kwargs)
        first = tuner.final()
        checkpoint = Path(first[0]["checkpoint"])
        before = checkpoint.stat().st_mtime_ns
        assert tuner.final() == first
        assert checkpoint.stat().st_mtime_ns == before
        changed = copy.deepcopy(c)
        changed["baseline"]["lr"] = 0.1
        with pytest.raises(ValueError, match="Changed protocol"):
            Tuner(changed, data, features, root / role, **kwargs)
    selected = selection(root, features)
    assert selected["locks"]["teacher"]["recipe"]["model"]["feature_groups"] == [
        "content"
    ]
    assert selected["locks"]["student"]["recipe"]["model"]["feature_groups"] == []
    assert (
        selected["locks"]["student"]["recipe"]["model"]
        == selected["locks"]["kd"]["recipe"]["model"]
    )
    assert (
        selected["locks"]["student"]["recipe"]["optimizer"]
        == selected["locks"]["kd"]["recipe"]["optimizer"]
    )
    with pytest.raises(ValueError, match="test enablement"):
        run(root, data, features, tmp_path / "evaluation", split="test")

    teacher_path = tuner.teacher_checkpoint(2)
    original_bytes = teacher_path.read_bytes()
    teacher_path.write_bytes(original_bytes + b"changed")
    with pytest.raises(ValueError, match="Teacher checkpoint changed"):
        tuner.teacher_checkpoint(2)
    teacher_path.write_bytes(original_bytes)
    teacher_lock = root / "teacher/selected_config.json"
    changed_lock = json.loads(teacher_lock.read_text())
    changed_lock["recipe"]["model"]["dropout"] = 0.75
    teacher_lock.write_text(json.dumps(changed_lock))
    with pytest.raises(ValueError, match="different teacher selection"):
        selection(root, features)


def test_active_notebooks_have_only_five_ordered_entry_points():
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "notebooks").glob("*.ipynb"))
    assert [p.stem for p in paths] == [
        "01_load_transform_data",
        "02_teacher_model",
        "03_student_model",
        "04_KD_student_model",
        "05_evaluation",
    ]
    for path in paths:
        notebook = json.loads(path.read_text())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")
                assert not any(o.get("output_type") == "error" for o in cell["outputs"])
    first = json.loads(paths[0].read_text())
    assert not any("Tuner(" in "".join(c["source"]) for c in first["cells"])


@pytest.mark.parametrize("seeds", [[], [0, 0], [-1]])
def test_tuning_rejects_invalid_seed_lists_before_loading_data(tmp_path, seeds):
    c = config("student", [])
    c["seeds"]["tune"] = seeds
    with pytest.raises(ValueError, match="seeds must be"):
        Tuner(c, tmp_path, tmp_path, tmp_path / "run")


def test_invalid_split_is_rejected_before_loading_artifacts(tmp_path):
    with pytest.raises(ValueError, match="Unknown feature split"):
        load_inputs(tmp_path, tmp_path, "typo")
    with pytest.raises(ValueError, match="Evaluation split"):
        run(tmp_path, tmp_path, tmp_path, tmp_path / "out", split="typo")


def test_integrity_checks_survive_optimized_python(prepared):
    import subprocess
    import sys

    data, features, _ = prepared
    artifact = features / "features.npz"
    artifact.write_bytes(artifact.read_bytes() + b"changed")
    code = 'from src.feature.pipeline import load_inputs; import sys; load_inputs(sys.argv[1],sys.argv[2],"val")'
    result = subprocess.run(
        [sys.executable, "-O", "-c", code, str(data), str(features)],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "ValueError: Feature artifact integrity" in result.stderr


@pytest.mark.parametrize("alpha,temperature", [(-0.1, 2.0), (1.1, 2.0), (0.5, 0.0)])
def test_invalid_kd_settings_raise_clear_error(alpha, temperature):
    from src.training.loss import distillation_loss

    with pytest.raises(ValueError, match="KD alpha"):
        distillation_loss(
            None, None, None, None, None, alpha=alpha, temperature=temperature
        )


@pytest.mark.parametrize(
    "extra,expect_analysis", [({}, False), ({"analysis": True}, True)]
)
def test_evaluation_keeps_essential_outputs_and_opts_into_details(
    tmp_path, monkeypatch, extra, expect_analysis
):
    from src.evaluation import workflow, reports

    paths = {}
    for role in ("teacher", "student", "kd"):
        checkpoint = tmp_path / f"{role}.pt"
        checkpoint.with_suffix(".json").write_text(
            json.dumps(
                {
                    "epochs": [
                        dict(
                            epoch=1,
                            train_loss=1.0,
                            train_seconds=0.1,
                            **{"val_ndcg@10": 0.2},
                        )
                    ]
                }
            )
        )
        paths[role] = str(checkpoint)
    monkeypatch.setattr(
        workflow, "selection", lambda *_: dict(seeds=[7], checkpoints={"7": paths})
    )
    commands = []
    monkeypatch.setattr(
        workflow.subprocess, "run", lambda command, **kwargs: commands.append(command)
    )
    monkeypatch.setattr(
        reports,
        "load_selected_reports",
        lambda *args, **kwargs: [
            dict(
                model_type="Ordinary Student",
                seed=7,
                L=50,
                **{"ndcg@10": 0.2, "recall@10": 0.1, "less_popular_recall@10": 0.01},
            )
        ],
    )
    out = tmp_path / "evaluation"
    workflow.run(tmp_path, tmp_path, tmp_path, out, **extra)
    assert any("src.evaluation.run_eval" in c for c in commands)
    assert (
        any("src.evaluation.per_user_analysis" in c for c in commands)
        == expect_analysis
    )
    for name in (
        "selection.json",
        "per_seed_metrics.csv",
        "summary_mean.csv",
        "training_cost.csv",
        "learning_curves.png",
    ):
        assert (out / name).exists()
