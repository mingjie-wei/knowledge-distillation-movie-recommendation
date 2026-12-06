import torch
from src.evaluation.explain import integrated_gradients


def test_ig_matches_analytic_linear_attribution_and_completeness():
    x = torch.tensor([[2.0, 3.0], [-1.0, 4.0]])
    y = torch.tensor([[1.0], [2.0]])

    def function(a, b):
        return 2 * a[:, 0] - 3 * a[:, 1] + b[:, 0]

    attrs, diff, error = integrated_gradients(
        function, [x, y], [torch.zeros_like(x), torch.zeros_like(y)], 16
    )
    torch.testing.assert_close(attrs[0], x * torch.tensor([2.0, -3.0]))
    torch.testing.assert_close(attrs[1], y)
    torch.testing.assert_close(error, torch.zeros_like(error), atol=1e-5, rtol=0)


def test_ig_feature_model_matches_score_change():
    import numpy as np
    from src.training.feature_model import FeatureSASRec

    tables = dict(
        genre=np.array([[0, 0], [1, 0], [0, 1]], np.float32),
        year=np.zeros((3, 2), np.float32),
        text=np.array([[0], [1], [2]]),
    )
    torch.manual_seed(1)
    model = FeatureSASRec(tables, dict(vocab_size=3, profile_sizes=[3] * 4)).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    packed = torch.zeros(1, 254, dtype=torch.long)
    packed[0, 48:50] = torch.tensor([1, 2])
    packed[0, 250:] = 1
    candidates = torch.tensor([[1, 2]])
    parts = model.components(packed, candidates)
    keys = list(parts)

    def function(*values):
        scores = model.score_components(packed, dict(zip(keys, values)), candidates)
        return scores[:, 0] - scores[:, 1]

    xs = [parts[k].detach() for k in keys]
    attrs, delta, error = integrated_gradients(
        function, xs, [torch.zeros_like(x) for x in xs], 128
    )
    assert error.abs().max() < 1e-4
    assert all(torch.isfinite(a).all() for a in attrs)
