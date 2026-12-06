"""Model size, operation estimates, and single-prediction latency benchmarks."""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from src.training.model import count_parameters


def estimate_sasrec_macs(model: torch.nn.Module, seq_len: int, num_items: int) -> int:
    """Rough analytical MACs for one single-user SASRec forward pass + catalog scoring."""
    d_model = model.hidden_size
    num_blocks = len(model.blocks)

    # Per AttentionBlock: QKV + out proj (4 * L * d^2) + attention (2 * L^2 * d) + 2-layer FFN (2 * L * d^2)
    per_block = (6 * seq_len * d_model * d_model) + (2 * seq_len * seq_len * d_model)
    # Full-catalog dot product for the final sequence position: d_model * num_items
    catalog_scoring = d_model * num_items
    feature_macs = 0
    if getattr(model,'uses_features',False):
        for name in ('genre_projection','year_projection','text_projection'):
            layer=getattr(model,name,None)
            if layer is not None:feature_macs += (num_items+1)*layer.in_features*layer.out_features
        for name in ('profile_projection','location_projection','context_projection'):
            layer=getattr(model,name,None)
            if layer is not None:feature_macs += (seq_len if name=='context_projection' else 1)*layer.in_features*layer.out_features
    return int(num_blocks * per_block + catalog_scoring + feature_macs)


@torch.no_grad()
def benchmark_inference_latency(
    model: torch.nn.Module,
    sample_history: np.ndarray,
    sample_exclusion: np.ndarray,
    k: int = 10,
    warmup_runs: int = 50,
    timed_runs: int = 300,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Measure median and p95 single-prediction latency (ms).

    Covers: history processing -> full-catalog scoring -> exclusion masking -> top-k selection.
    """
    model.eval()
    hist_tensor = torch.as_tensor(sample_history[:1], dtype=torch.long, device=device)
    excl_tensor = torch.as_tensor(sample_exclusion[:1], dtype=torch.bool, device=device)
    def synchronize():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        elif torch.device(device).type == "mps":
            torch.mps.synchronize()

    # Warm-up
    for _ in range(warmup_runs):
        scores = model(hist_tensor)
        scores = scores.masked_fill(excl_tensor, float("-inf"))
        _ = torch.topk(scores, k=k, dim=1)
    synchronize()

    # Timed single-prediction runs
    latencies_ms = []
    for _ in range(timed_runs):
        synchronize()
        t0 = time.perf_counter()
        scores = model(hist_tensor)
        scores = scores.masked_fill(excl_tensor, float("-inf"))
        _ = torch.topk(scores, k=k, dim=1)
        synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    return {
        "latency_median_ms": float(np.median(arr)),
        "latency_p95_ms": float(np.percentile(arr, 95)),
    }


def measure_efficiency(
    model: torch.nn.Module,
    checkpoint_path: Path | str,
    sample_history: np.ndarray,
    sample_exclusion: np.ndarray,
    seq_len: int,
    num_items: int,
    device: str | torch.device = "cpu",
) -> dict[str, float | int | str]:
    """Collect all efficiency metrics required by the proposal."""
    file_size_mb = os.path.getsize(checkpoint_path) / (1024 * 1024)
    latency = benchmark_inference_latency(
        model, sample_history, sample_exclusion, device=device
    )
    return {
        "device": str(device),
        "device_name": (torch.cuda.get_device_name(device) if torch.device(device).type == "cuda"
                        else platform.machine()),
        "precision": str(next(model.parameters()).dtype),
        "torch_version": str(torch.__version__),
        "num_parameters": int(count_parameters(model)),
        "checkpoint_size_mb": round(file_size_mb, 4),
        "estimated_macs": estimate_sasrec_macs(model, seq_len=seq_len, num_items=num_items),
        **latency,
    }
