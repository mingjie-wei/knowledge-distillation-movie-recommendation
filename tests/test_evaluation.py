"""Regression checks for packed queries, final metrics, and selected seed reports."""
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from conftest import frame, at
from src.data.preprocessing import Config, run_pipeline
from src.data.dataset import save_queries
from src.evaluation.metrics import load_queries, compute_ranking_metrics, get_topk_predictions
from src.evaluation.reports import selected_checkpoints, load_selected_reports
from src.training.model import SASRec
from src.training.train import save_model
from src.training.validation_metric import ValidationSet, evaluate


@pytest.fixture
def processed(tmp_path):
    rows = [(3, m, 5, at(1)) for m in range(1, 31)]
    rows += [(u, m, 5, at(m + 1)) for u in [1, 2] for m in range(1, 6)]
    rows += [(1, 10, 5, at(150)), (1, 11, 4, at(150, 12)), (2, 12, 5, at(150))]
    result = run_pipeline(frame(rows), cfg=Config(), cutoffs=(at(99), at(199)))
    result['catalog'].to_csv(tmp_path / 'catalog.csv', index=False)
    save_queries(result['validation'], 'validation', tmp_path, 30, (50, 100))
    return tmp_path


@pytest.mark.parametrize('L', [50, 100])
def test_offline_matches_training_validation(processed, L):
    torch.manual_seed(7)
    model = SASRec(30, max_len=L, hidden_size=8).eval()
    q = load_queries(processed / 'validation_queries.npz', L=L)
    assert q['history'].shape == (2, L)
    preds = get_topk_predictions(model, q['history'], q['exclusion_mask'])
    actual = compute_ranking_metrics(preds, q['targets'], q['target_mask'])
    expected = evaluate(model, ValidationSet(processed, L=L))
    assert actual['recall@10'] == pytest.approx(expected['recall@10'])
    assert actual['ndcg@10'] == pytest.approx(expected['ndcg@10'])


def test_padding_and_micro_macro_recall():
    targets = np.array([[1, 0, -1], [1, 2, 3]])
    predictions = np.array([[1], [4]])
    head = np.array([False, True, True, True, False])
    for mask in [None, targets > 0, np.ones_like(targets, dtype=bool)]:
        m = compute_ranking_metrics(predictions, targets, mask, head, k=1)
        assert m['recall@1'] == .5
        assert m['head_recall@1'] == .5
        assert m['head_micro_recall@1'] == .25
        assert m['head_target_count'] == 4
        assert m['less_popular_target_count'] == 0


def test_eval_entrypoint_packed_queries_and_popularity(processed, monkeypatch):
    from src.evaluation import run_eval
    kwargs = dict(num_items=30, max_len=50, hidden_size=8)
    ckpt = processed / 'student_L50_seed0.pt'
    save_model(SASRec(**kwargs), ckpt, kwargs, {'seed': 0})
    monkeypatch.setattr(run_eval, 'measure_efficiency', lambda *a, **kw: {
        'num_parameters': 1, 'latency_median_ms': 1., 'latency_p95_ms': 2.})
    output = processed / 'report.json'
    args = ['run_eval', '--split', 'val', '--seed', '0', '--data-dir', str(processed),
            '--teacher', str(ckpt), '--checkpoints', str(ckpt), '--output', str(output), '--device', 'cpu']
    monkeypatch.setattr(sys, 'argv', args)
    run_eval.main()
    rows = json.loads(output.read_text())
    assert rows[0]['checkpoint'] == 'popularity'
    assert rows[1]['teacher_top10_overlap'] == 1.
    assert rows[1]['seed'] == 0
    args[args.index('--seed') + 1] = '1'
    with pytest.raises(ValueError, match='seed'):
        run_eval.main()


def test_selected_reports_reject_incomplete_or_wrong_teacher(tmp_path):
    cfg = dict(teacher_model='teacher_large', best_alpha=.3, best_temp=4)
    for seed in range(3):
        names = selected_checkpoints(cfg, seed)
        rows = [dict(checkpoint=n, seed=seed, split='val', L=50,
                     teacher_checkpoint=names[0]) for n in names]
        rows += [dict(checkpoint='popularity', seed=seed, split='val', L=50, **{'ndcg@10': .1}),
                 dict(checkpoint='unselected_trial.pt')]
        (tmp_path / f'eval_val_L50_seed{seed}.json').write_text(json.dumps(rows))
    assert len(load_selected_reports(tmp_path, cfg, 'val')) == 10
    path = tmp_path / 'eval_val_L50_seed2.json'
    rows = json.loads(path.read_text())
    rows[1]['teacher_checkpoint'] = 'teacher_large_L50_seed0.pt'
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='wrong overlap teacher'):
        load_selected_reports(tmp_path, cfg, 'val')
    rows[1]['teacher_checkpoint'] = rows[0]['checkpoint']
    rows.append(rows[1])
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='exactly one'):
        load_selected_reports(tmp_path, cfg, 'val')
    path.unlink()
    with pytest.raises(FileNotFoundError):
        load_selected_reports(tmp_path, cfg, 'val')


def test_mps_synchronization(monkeypatch):
    from src.evaluation.efficiency import benchmark_inference_latency
    original = torch.as_tensor
    monkeypatch.setattr(torch, 'as_tensor', lambda value, **kw: original(value, **{**kw, 'device': 'cpu'}))
    sync = Mock()
    monkeypatch.setattr(torch.mps, 'synchronize', sync)
    model = SASRec(30, max_len=2, hidden_size=8)
    result = benchmark_inference_latency(model, np.array([[1, 2]]), np.zeros((1, 31), bool),
                                         warmup_runs=1, timed_runs=2, device='mps')
    assert sync.call_count == 5
    assert result['latency_p95_ms'] >= result['latency_median_ms'] > 0
