"""Small shared helpers for selecting exactly the intended experiment reports."""
import json
from pathlib import Path


def selected_checkpoints(config, seed, L=50):
    if 'checkpoints' in config:
        return [config['checkpoints'][str(seed)][key] for key in ('teacher','student','kd')]
    return [
        f"{config['teacher_model']}_L{L}_seed{seed}.pt",
        f"student_L{L}_seed{seed}.pt",
        f"distilled_student_L{L}_seed{seed}_a{config['best_alpha']:g}_T{config['best_temp']:g}.pt",
    ]


def load_selected_reports(directory, config, split, L=50, seeds=(0, 1, 2), include_kd=True):
    """Reject missing/duplicate selected rows; ignore unselected configurations.

    Popularity is deterministic, so return it once rather than as three seed runs.
    """
    rows = []
    baseline = None
    for seed in seeds:
        path = Path(directory) / f"eval_{split}_L{L}_seed{seed}.json"
        report = json.loads(path.read_text())
        names = [Path(p).name for p in selected_checkpoints(config, seed, L)]
        if not include_kd:
            names = names[:2]
        for name in [*names, "popularity"]:
            matches = [r for r in report if r['checkpoint'] == name]
            if len(matches) != 1:
                raise ValueError(f"{path}: expected exactly one {name}, got {len(matches)}")
            row = matches[0]
            if (row.get('seed'), row.get('split'), row.get('L')) != (seed, split, L):
                raise ValueError(f"{path}: seed/split/L mismatch for {name}")
            if name == 'popularity':
                comparable = {k: v for k, v in row.items() if k != 'seed'}
                if baseline is not None and comparable != baseline:
                    raise ValueError(f"{path}: inconsistent popularity baseline")
                baseline = comparable
                continue
            if row.get('teacher_checkpoint') != names[0]:
                raise ValueError(f"{path}: wrong overlap teacher for {name}")
            label = ('Teacher' if name == names[0] else
                     'Ordinary Student' if name == names[1] else 'Distilled Student')
            rows.append({**row, 'model_type': label})
    if baseline is not None:
        rows.append({**baseline, 'seed': None, 'model_type': 'Popularity'})
    return rows
