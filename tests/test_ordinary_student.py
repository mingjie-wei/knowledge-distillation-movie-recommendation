"""Validation tests for the Ordinary Student (1 block, 32 features, hard targets only).

Every test exercises production code (src/training/, src/evaluation/, src/) on tiny synthetic data
built with the real preprocessing pipeline and writers. Nothing here downloads MovieLens,
needs a saved checkpoint, or trains for more than a few CPU steps.

Hand-computed expected values are written out explicitly (math module), not re-derived
with the code under test.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest
import torch

from conftest import at, frame
from src.data.dataset import save_queries, save_training
from src.data.preprocessing import Config, run_pipeline
from src.evaluation.metrics import compute_ranking_metrics, get_topk_predictions
from src.training import train as train_module
from src.training.data import TrainingData, make_train_loader
from src.training.loss import bundle_loss, distillation_loss
from src.training.model import PAD_SCORE, SASRec, STUDENT_CONFIG, count_parameters
from src.training.train import hard_loss, load_model, save_model, set_seed
from src.training.validation_metric import ValidationSet, evaluate

N_ITEMS = 20  # synthetic catalog size (movies 1..20 map to item IDs 1..20)


# ---------------------------------------------------------------------------------------------
# Synthetic processed directory, written with the production writers
# ---------------------------------------------------------------------------------------------
def _synthetic_rows():
    rows = [(3, m, 5, at(1)) for m in range(1, 21)]                 # builds the 20-movie catalog
    rows += [(u, m, 5, at(m + 1)) for u in (1, 2) for m in range(1, 7)]  # one positive per hour
    rows += [(1, 8, 2, at(3, 100))]                                  # low rating before hour 4
    # Hour 9 of user 1: two positives (a multi-movie target group) and a 1-star rating that
    # happens inside the same hour. Raw seconds deliberately not in movie-ID order.
    rows += [(1, 9, 4, at(9, 50)), (1, 10, 5, at(9, 10)), (1, 11, 1, at(9, 5))]
    # Validation period (train < hour 100 <= validation < hour 200)
    rows += [(1, 12, 5, at(150)), (1, 13, 5, at(150, 30))]
    rows += [(2, 15, 2, at(120)), (2, 14, 5, at(150))]               # low rating before query
    return rows


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    cfg = Config()
    res = run_pipeline(frame(_synthetic_rows()), cfg=cfg, cutoffs=(at(99), at(199)))
    n = len(res["catalog"])
    assert n == N_ITEMS
    for L in cfg.sequence_lengths:
        save_training(res["train"], L, out, n)
    save_queries(res["validation"], "validation", out, n, cfg.sequence_lengths)
    res["catalog"].to_csv(out / "catalog.csv", index=False)
    res["seen_index"].save(out / "seen_index.npz")
    return out


def _example_index(data: TrainingData, user_id: int, hour: int) -> int:
    d = data.examples.data
    hits = np.flatnonzero((d["user_id"] == user_id) & (d["hour_start"] == at(hour)))
    assert len(hits) == 1, f"expected one example for user {user_id} hour {hour}"
    return int(hits[0])


def _query_index(val: ValidationSet, processed, user_id: int) -> int:
    from src.data.dataset import load_queries
    q = load_queries(processed, "validation")
    return int(np.flatnonzero(q.data["user_id"] == user_id)[0])


def _student(num_items=N_ITEMS, max_len=50, dropout=0.2, seed=0) -> SASRec:
    torch.manual_seed(seed)
    return SASRec(num_items, max_len=max_len, dropout=dropout, **STUDENT_CONFIG)


def _run_main(argv, processed, monkeypatch):
    """Run src.training.train.main() up to the train() call and capture what it would train."""
    captured = {}
    monkeypatch.setattr(train_module, "TrainingData", lambda L: TrainingData(processed, L=L))
    monkeypatch.setattr(train_module, "ValidationSet", lambda L: ValidationSet(processed, L=L))

    def fake_train(model, data, val, name, model_kwargs, **kwargs):
        captured.update(model=model, name=name, model_kwargs=model_kwargs, **kwargs)
        return {}
    monkeypatch.setattr(train_module, "train", fake_train)
    monkeypatch.setattr(sys, "argv", ["train", *argv, "--skip-check", "--device", "cpu"])
    train_module.main()
    return captured


# ---------------------------------------------------------------------------------------------
# 1. Architecture
# ---------------------------------------------------------------------------------------------
def test_student_config_matches_proposal(processed, monkeypatch):
    """1 attention block, 32 features, L = 50, 1 head, FFN 32 -> 32 -> 32, built the way
    main() builds it for `--model student`."""
    assert STUDENT_CONFIG == {"num_blocks": 1, "hidden_size": 32}
    run = _run_main(["--model", "student", "--seed", "0"], processed, monkeypatch)
    model, kwargs = run["model"], run["model_kwargs"]
    assert kwargs == {"num_items": N_ITEMS, "max_len": 50, "dropout": 0.2,
                      "num_blocks": 1, "hidden_size": 32}
    assert len(model.blocks) == 1
    assert model.item_embedding.weight.shape == (N_ITEMS + 1, 32)
    assert model.item_embedding.padding_idx == 0
    assert model.position_embedding.weight.shape == (50, 32)
    block = model.blocks[0]
    assert block.attention.embed_dim == 32 and block.attention.num_heads == 1
    linears = [m for m in block.feed_forward if isinstance(m, torch.nn.Linear)]
    assert [(l.in_features, l.out_features) for l in linears] == [(32, 32), (32, 32)]
    # Output scoring reuses the input item table (no separate output layer).
    assert not any(isinstance(m, torch.nn.Linear) and m.out_features == N_ITEMS + 1
                   for m in model.modules())


def test_student_parameter_count_on_real_catalog_size():
    """Closed-form count for N = 3,469; equals the 119,168 printed in the Colab logs."""
    N, d, L = 3469, 32, 50
    expected = ((N + 1) * d + L * d                     # item + position embeddings
                + (3 * d * d + 3 * d) + (d * d + d)     # attention in/out projections
                + 2 * (d * d + d)                       # feed-forward
                + 3 * 2 * d)                            # two block LayerNorms + final LayerNorm
    assert expected == 119_168
    assert count_parameters(_student(num_items=N)) == expected


def test_ordinary_and_distilled_students_are_identical_models(processed, monkeypatch, tmp_path):
    """Same architecture, same initial weights and same seed for ordinary vs distilled
    student: the only difference is the loss."""
    ordinary = _run_main(["--model", "student", "--seed", "1"], processed, monkeypatch)
    teacher_kwargs = {"num_items": N_ITEMS, "max_len": 50, "num_blocks": 1, "hidden_size": 8}
    teacher_path = tmp_path / "teacher.pt"
    save_model(SASRec(**teacher_kwargs), teacher_path, teacher_kwargs, {"seed": 1})
    distilled = _run_main(["--model", "student", "--seed", "1", "--teacher", str(teacher_path)],
                          processed, monkeypatch)
    assert ordinary["model_kwargs"] == distilled["model_kwargs"]
    for (name, a), (_, b) in zip(ordinary["model"].state_dict().items(),
                                 distilled["model"].state_dict().items()):
        assert torch.equal(a, b), f"initial weights differ at {name}"
    same = ("seed", "epochs", "patience", "batch_size", "lr", "weight_decay")
    assert {k: ordinary[k] for k in same} == {k: distilled[k] for k in same}
    assert distilled["name"] == "distilled_student_L50_seed1_a0.5_T2"


# ---------------------------------------------------------------------------------------------
# 2-5. Forward pass, padding, causality, padding never recommended
# ---------------------------------------------------------------------------------------------
def test_forward_output_shape_and_values():
    model = _student().eval()
    history = torch.tensor([[0] * 47 + [3, 4, 5], [0] * 45 + [1, 2, 3, 4, 5]])
    scores = model(history)
    assert scores.shape == (2, N_ITEMS + 1)
    assert torch.isfinite(scores[:, 1:]).all()
    assert (scores[:, 0] == PAD_SCORE).all()
    assert model.encode(history).shape == (2, 50, 32)


def test_padding_positions_have_no_influence():
    model = _student().eval()
    history = torch.tensor([[0] * 46 + [7, 3, 9, 4]])
    before = model(history).clone()
    with torch.no_grad():
        model.position_embedding.weight[:46] += 5.0   # positions holding padding only
        model.item_embedding.weight[0] += 5.0         # the padding item's own vector
    after = model(history)
    # Column 0 is constant; compare real items.
    assert torch.allclose(before[:, 1:], after[:, 1:], atol=1e-6)


def test_padding_row_stays_zero_and_batch_rows_are_independent():
    model = _student().eval()
    assert torch.count_nonzero(model.item_embedding.weight[0]) == 0
    short = torch.tensor([[0] * 49 + [5]])
    long = torch.tensor([[0] * 40 + list(range(1, 11))])
    together = model(torch.cat([short, long]))
    assert torch.allclose(together[0], model(short)[0], atol=1e-6)
    assert torch.allclose(together[1], model(long)[0], atol=1e-6)
    # A history with no items at all still gives finite scores (no NaN from masking).
    assert torch.isfinite(model(torch.zeros(1, 50, dtype=torch.long))[:, 1:]).all()


def test_causal_mask_hides_later_positions():
    model = _student().eval()
    a = torch.tensor([[0] * 44 + [1, 2, 3, 4, 5, 6]])
    b = a.clone()
    b[0, 47] = 17                                     # change the 4th real item (position 47)
    ea, eb = model.encode(a), model.encode(b)
    assert torch.allclose(ea[0, :47], eb[0, :47], atol=1e-6), "earlier positions saw the future"
    assert not torch.allclose(ea[0, 47:], eb[0, 47:]), "later positions must see the change"
    assert not torch.allclose(model(a), model(b))


def test_padding_item_is_never_recommended():
    model = _student().eval()
    histories = np.array([[0] * 48 + [1, 2], [0] * 49 + [3]])
    no_exclusion = np.zeros((2, N_ITEMS + 1), dtype=bool)   # even with column 0 NOT masked
    top_all = get_topk_predictions(model, histories, no_exclusion, k=N_ITEMS)
    assert (top_all != 0).all()
    assert sorted(top_all[0].tolist()) == list(range(1, N_ITEMS + 1))


# ---------------------------------------------------------------------------------------------
# 6-7. Bundle (multi-target) cross-entropy
# ---------------------------------------------------------------------------------------------
def _lse(values):
    return math.log(sum(math.exp(v) for v in values))


def test_bundle_loss_matches_hand_computation():
    # Example 0: candidates {1, 2, 4} (item 3 rated earlier, 0 is padding), bundle {1, 2}.
    # Example 1: candidates {1, 2, 3, 4}, bundle {4} (right-padded with 0).
    scores = torch.tensor([[0.0, 2.0, 1.0, 0.5, -1.0],
                           [0.0, 0.0, 3.0, 1.0, 2.0]])
    exclusion = torch.tensor([[True, False, False, True, False],
                              [True, False, False, False, False]])
    targets = torch.tensor([[1, 2], [4, 0]])
    loss = bundle_loss(scores, targets, targets > 0, exclusion)

    lse0 = _lse([2.0, 1.0, -1.0])
    lse1 = _lse([0.0, 3.0, 1.0, 2.0])
    example0 = ((lse0 - 2.0) + (lse0 - 1.0)) / 2
    example1 = lse1 - 2.0
    expected = (example0 + example1) / 2                       # every example weighs the same
    assert loss.item() == pytest.approx(expected, abs=1e-6)
    per_target = ((lse0 - 2.0) + (lse0 - 1.0) + example1) / 3  # NOT a per-movie average
    assert abs(loss.item() - per_target) > 1e-3


def test_bundle_loss_handles_target_groups():
    torch.manual_seed(0)
    scores = torch.randn(1, N_ITEMS + 1)
    exclusion = torch.zeros(1, N_ITEMS + 1, dtype=torch.bool)
    exclusion[0, [0, 5, 6]] = True

    def loss(t):
        t = torch.tensor([t])
        return bundle_loss(scores, t, t > 0, exclusion).item()

    group = loss([3, 9, 12])
    assert group == pytest.approx(loss([12, 3, 9]), abs=1e-6)            # unordered
    assert group == pytest.approx(loss([3, 9, 12, 0, 0, 0]), abs=1e-6)   # padding ignored
    assert group == pytest.approx((loss([3]) + loss([9]) + loss([12])) / 3, abs=1e-6)


def test_training_batch_keeps_hourly_group_together(processed):
    """User 1's hour-9 positives (movies 9 and 10) are ONE example with two targets; the
    history holds only earlier positives; the 1-star rating inside hour 9 is not excluded."""
    data = TrainingData(processed, L=50)
    i = _example_index(data, user_id=1, hour=9)
    batch = data.collate([i])
    n = int(batch["target_size"][0])
    assert n == 2
    assert sorted(batch["targets"][0, :n].tolist()) == [9, 10]
    assert batch["target_mask"][0].sum() == 2
    history = batch["history"][0]
    assert history[-6:].tolist() == [1, 2, 3, 4, 5, 6] and (history[:-6] == 0).all()
    excluded = set(torch.nonzero(batch["exclusion_mask"][0]).flatten().tolist())
    assert excluded == {0, 1, 2, 3, 4, 5, 6, 8}     # incl. the 2-star movie 8; NOT 9, 10, 11
    ts = data.examples.data["history_timestamps"][i]
    assert (ts[ts > 0] < at(9)).all()


# ---------------------------------------------------------------------------------------------
# 8-9. Teacher independence, gradients
# ---------------------------------------------------------------------------------------------
def test_ordinary_student_never_loads_a_teacher(processed, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("ordinary student must not load any checkpoint")
    monkeypatch.setattr(train_module, "load_model", forbidden)
    monkeypatch.setattr(train_module, "make_distillation_loss", forbidden)
    run = _run_main(["--model", "student", "--seed", "0"], processed, monkeypatch)
    assert run["loss_fn"] is hard_loss
    assert run["name"] == "student_L50_seed0"


def test_hard_loss_is_bundle_loss_and_kd_with_alpha_one(processed):
    """hard_loss uses only the student's scores and the true targets. It also equals the
    distillation loss at alpha = 1, so the two students optimise the same hard objective."""
    data = TrainingData(processed, L=50)
    batch = data.collate(list(range(len(data))))
    model = _student().eval()
    with torch.no_grad():
        scores = model(batch["history"])
        direct = bundle_loss(scores, batch["targets"], batch["target_mask"], batch["exclusion_mask"])
        via_train = hard_loss(model, batch, torch.device("cpu"))
        random_teacher = torch.randn_like(scores)
        kd_alpha1, _ = distillation_loss(scores, random_teacher, batch["targets"],
                                         batch["target_mask"], batch["exclusion_mask"], alpha=1.0)
    assert via_train.item() == pytest.approx(direct.item(), abs=1e-6)
    assert kd_alpha1.item() == pytest.approx(direct.item(), abs=1e-6)


def test_backward_pass_gives_finite_gradients_and_updates(processed):
    data = TrainingData(processed, L=50)
    batch = next(iter(make_train_loader(data, batch_size=len(data), seed=0)))
    model = _student()
    model.train()
    loss = hard_loss(model, batch, torch.device("cpu"))
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} got no gradient"
        assert torch.isfinite(p.grad).all(), f"{name} has non-finite gradient"
    assert torch.count_nonzero(model.item_embedding.weight.grad[0]) == 0   # padding row
    for name in ("blocks.0.attention.in_proj_weight", "blocks.0.feed_forward.0.weight",
                 "item_embedding.weight"):
        assert torch.count_nonzero(dict(model.named_parameters())[name].grad) > 0, name

    before = {k: v.clone() for k, v in model.state_dict().items()}
    torch.optim.Adam(model.parameters(), lr=1e-3).step()
    assert not torch.equal(before["blocks.0.attention.in_proj_weight"],
                           model.blocks[0].attention.in_proj_weight)
    assert torch.count_nonzero(model.item_embedding.weight[0]) == 0


# ---------------------------------------------------------------------------------------------
# 10-11. Evaluation: exclusions and metrics
# ---------------------------------------------------------------------------------------------
def test_validation_excludes_all_previously_rated_movies(processed):
    val = ValidationSet(processed, L=50)
    u1, u2 = _query_index(val, processed, 1), _query_index(val, processed, 2)
    excluded = lambda q: set(torch.nonzero(val.exclusion_mask[q]).flatten().tolist())
    # User 1: every earlier rating, any stars (2-star 8, 1-star 11), beyond the history window.
    assert excluded(u1) == {0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11}
    # User 2: the 2-star movie 15 from the validation period is excluded and not in history.
    assert excluded(u2) == {0, 1, 2, 3, 4, 5, 6, 15}
    assert 15 not in val.histories[u2].tolist()

    # A scorer that puts every excluded movie first must not get them recommended.
    order = [15, 8, 11, 1, 2, 3, 4, 5, 6, 9, 10, 0]
    def adversarial(histories):
        s = torch.zeros(histories.shape[0], N_ITEMS + 1)
        for rank, item in enumerate(order):
            s[:, item] = 100.0 - rank
        return s
    top = torch.topk(adversarial(val.histories).masked_fill(val.exclusion_mask, float("-inf")),
                     10, dim=1).indices
    for q in (u1, u2):
        assert not set(top[q].tolist()) & excluded(q)
    model = _student().eval()
    preds = get_topk_predictions(model, val.histories.numpy(), val.exclusion_mask.numpy())
    for q in (u1, u2):
        assert not set(preds[q].tolist()) & excluded(q)


def _ranked_scores(rankings, n_items):
    """Scores that rank items in the given order (first = rank 1); others score lower."""
    s = torch.full((len(rankings), n_items + 1), -10.0)
    for row, items in enumerate(rankings):
        for rank, item in enumerate(items):
            s[row, item] = 100.0 - rank
    return s


def test_recall_and_ndcg_match_hand_computation():
    n = 30
    # Query A: bundle {1, 2}; hits at ranks 1 and 3.
    # Query B: bundle {3..14} (12 movies); hits at ranks 2 and 10.
    # Query C: bundle {15}; no hit.
    bundles = [[1, 2], list(range(3, 15)), [15]]
    rank_a = [1, 20, 2, 21, 22, 23, 24, 25, 26, 27]
    rank_b = [20, 3, 21, 22, 23, 24, 25, 26, 27, 4]
    rank_c = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
    scores = _ranked_scores([rank_a, rank_b, rank_c], n)

    log2 = math.log2
    ndcg_a = (1 + 1 / log2(4)) / (1 + 1 / log2(3))
    ndcg_b = (1 / log2(3) + 1 / log2(11)) / sum(1 / log2(r + 1) for r in range(1, 11))
    expected_recall = (2 / 2 + 2 / 12 + 0) / 3        # users weigh equally, |T| denominator
    expected_ndcg = (ndcg_a + ndcg_b + 0) / 3
    assert ndcg_a == pytest.approx(0.919721, abs=1e-6)
    assert ndcg_b == pytest.approx(0.202483, abs=1e-6)

    # Production model-selection metric (src/training/validation_metric.py).
    val = ValidationSet.__new__(ValidationSet)
    val.num_queries, val.catalog_size, val.L = 3, n, 1
    val.histories = torch.arange(3).reshape(3, 1)       # carries the query index to score_fn
    val.exclusion_mask = torch.zeros(3, n + 1, dtype=torch.bool)
    val.exclusion_mask[:, 0] = True
    max_t = max(len(b) for b in bundles)
    val.targets = torch.tensor([b + [-1] * (max_t - len(b)) for b in bundles])
    val.target_size = torch.tensor([len(b) for b in bundles])
    selection = evaluate(lambda h: scores[h[:, 0]], val, batch_size=2)  # crosses a batch boundary
    assert selection["recall@10"] == pytest.approx(expected_recall, abs=1e-9)
    assert selection["ndcg@10"] == pytest.approx(expected_ndcg, abs=1e-9)

    # Production final-report metric (src/evaluation/metrics.py).
    targets = np.array([b + [0] * (max_t - len(b)) for b in bundles])
    topk = np.array([rank_a, rank_b, rank_c])
    final = compute_ranking_metrics(topk, targets, targets > 0, k=10)
    assert final["recall@10"] == pytest.approx(expected_recall, abs=1e-9)
    assert final["ndcg@10"] == pytest.approx(expected_ndcg, abs=1e-9)
    assert final["num_users"] == 3


# ---------------------------------------------------------------------------------------------
# 12. Checkpoint selection, reproducibility, saved metadata
# ---------------------------------------------------------------------------------------------
def test_checkpoint_is_best_validation_ndcg_epoch(processed, monkeypatch, tmp_path):
    """Scripted validation NDCG: 0.10, 0.15, 0.12, 0.15 (tie), 0.11, 0.30 ...
    With patience 3, epoch 2 is best (a tie is not an improvement) and training stops after
    epoch 5, so the later 0.30 is never reached."""
    script = iter([0.10, 0.15, 0.12, 0.15, 0.11, 0.30, 0.40])
    snapshots = {}

    def scripted_evaluate(score_fn, val, device="cpu"):
        epoch = len(snapshots) + 1
        snapshots[epoch] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        return {"recall@10": 0.0, "ndcg@10": next(script)}

    monkeypatch.setattr(train_module, "evaluate", scripted_evaluate)
    data, val = TrainingData(processed, L=50), ValidationSet(processed, L=50)
    kwargs = {"num_items": N_ITEMS, "max_len": 50, "dropout": 0.2, **STUDENT_CONFIG}
    set_seed(0)
    model = SASRec(**kwargs)
    best = train_module.train(model, data, val, "student_L50_seed0", kwargs, seed=0, epochs=50,
                              patience=3, batch_size=4, checkpoint_dir=tmp_path)

    assert best["epoch"] == 2 and best["ndcg@10"] == 0.15
    assert sorted(snapshots) == [1, 2, 3, 4, 5]
    saved = torch.load(tmp_path / "student_L50_seed0.pt", map_location="cpu")
    assert saved["epoch"] == 2 and saved["val_metrics"]["ndcg@10"] == 0.15
    for k, v in saved["state_dict"].items():
        assert torch.equal(v, snapshots[2][k]), f"saved weights are not epoch 2's ({k})"
    assert not torch.equal(saved["state_dict"]["blocks.0.attention.in_proj_weight"],
                           snapshots[5]["blocks.0.attention.in_proj_weight"])
    log = json.loads((tmp_path / "student_L50_seed0.json").read_text())
    assert log["best"]["epoch"] == 2 and len(log["epochs"]) == 5
    reloaded = load_model(tmp_path / "student_L50_seed0.pt")
    assert not reloaded.training and len(reloaded.blocks) == 1 and reloaded.hidden_size == 32


def _train_tiny(processed, out_dir, seed):
    data, val = TrainingData(processed, L=50), ValidationSet(processed, L=50)
    kwargs = {"num_items": N_ITEMS, "max_len": 50, "dropout": 0.2, **STUDENT_CONFIG}
    set_seed(seed)
    model = SASRec(**kwargs)
    train_module.train(model, data, val, f"student_L50_seed{seed}", kwargs, seed=seed,
                       epochs=2, patience=5, batch_size=4, checkpoint_dir=out_dir)
    ckpt = torch.load(out_dir / f"student_L50_seed{seed}.pt", map_location="cpu")
    log = json.loads((out_dir / f"student_L50_seed{seed}.json").read_text())
    return ckpt, [{k: v for k, v in row.items() if k != "train_seconds"} for row in log["epochs"]]


def test_same_seed_reproduces_cpu_training(processed, tmp_path):
    a, log_a = _train_tiny(processed, tmp_path / "a", seed=0)
    b, log_b = _train_tiny(processed, tmp_path / "b", seed=0)
    c, _ = _train_tiny(processed, tmp_path / "c", seed=1)
    assert log_a == log_b
    for k in a["state_dict"]:
        assert torch.equal(a["state_dict"][k], b["state_dict"][k]), k
    assert not torch.equal(a["state_dict"]["item_embedding.weight"],
                           c["state_dict"]["item_embedding.weight"])


@pytest.mark.xfail(strict=True, reason=(
    "Known checkpoint-metadata gap: train.py saves dropout "
    "inside model_kwargs but not lr / weight_decay / batch_size / patience, so a copied "
    "checkpoint cannot show which optimiser settings produced it."))
def test_checkpoint_records_optimizer_settings(processed, tmp_path):
    data, val = TrainingData(processed, L=50), ValidationSet(processed, L=50)
    kwargs = {"num_items": N_ITEMS, "max_len": 50, "dropout": 0.2, **STUDENT_CONFIG}
    set_seed(0)
    train_module.train(SASRec(**kwargs), data, val, "student_L50_seed0", kwargs, seed=0,
                       epochs=1, batch_size=4, lr=3e-4, weight_decay=0.01,
                       checkpoint_dir=tmp_path)
    ckpt = torch.load(tmp_path / "student_L50_seed0.pt", map_location="cpu")
    log = json.loads((tmp_path / "student_L50_seed0.json").read_text())
    recorded = json.dumps({k: v for k, v in ckpt.items() if k != "state_dict"}, default=str)
    recorded += json.dumps({k: v for k, v in log.items() if k != "epochs"})
    for key in ("lr", "weight_decay", "batch_size"):
        assert f'"{key}"' in recorded, f"{key} is not recorded with the checkpoint"
