"""Ordinary Student hyperparameter optimisation with Optuna TPE (validation split only).

The protocol lives in experiments/ordinary_student_hpo_config.json. Training reuses
training.train.train() unchanged, so the model, loss, data, masking, early stopping and
validation metric are the team's production code.

Stages (each command resumes: completed runs are reused, never retrained or overwritten):

    stage1  Optuna TPE over learning rate x dropout x weight decay (100 configurations).
            20 unique configurations, the baseline first. Each one is trained on seeds 0
            and 4; objective = mean of the two best validation NDCG@10 values.
    stage2  The 3 best Stage-1 configurations, plus the baseline, on seeds 5 and 6.
            Winner = highest mean NDCG@10 over seeds 5 and 6; tie -> mean Recall@10.
    lock    (Stage 3) Write best_config.json once. Later stages refuse a changed lock.
    stage4  The locked configuration on seeds 7, 8 and 9 (independent training replicates
            on the same validation users; not an independent data evaluation).
    report  Rebuild every CSV table (and the figures with --figures).
    all     stage1 -> stage2 -> lock -> stage4 -> report --figures.

Run from the repo root, for example:

    python -m experiments.ordinary_student_hpo all \
        --experiment-dir ~/ece661-kd-recsys/experiments/ordinary_student_hpo/hpo_v1 \
        --data-dir outputs/processed --device cpu

The first command copies only the files training needs (train_L50.npz,
validation_queries.npz, seen_index.npz, catalog.csv, manifest.json) into
<experiment-dir>/data after checking their SHA-256 against manifest.json. The test split
is never copied, so nothing in this workflow can read it.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = Path(__file__).with_name("ordinary_student_hpo_config.json")
HP_NAMES = ("lr", "dropout", "weight_decay")
DATA_FILES = ("train_L50.npz", "validation_queries.npz", "seen_index.npz", "catalog.csv")
FORBIDDEN_DATA_FILES = ("test_queries.npz",)
STUDY_NAME = "ordinary_student_hpo_stage1"
TIE_TOL = 0.0                      # exact ties only; floating-point NDCG almost never ties


class ProtocolError(RuntimeError):
    """The experiment directory, lock or cache does not match this protocol."""


class RunFailed(RuntimeError):
    """A training run raised or produced an unusable result; details in failure.json."""


# ---------------------------------------------------------------------------------------------
# Protocol and search space
# ---------------------------------------------------------------------------------------------
def load_protocol(path: Path | str = PROTOCOL_PATH, smoke: bool = False) -> dict:
    protocol = json.loads(Path(path).read_text())
    if smoke:
        # Tiny settings so the whole workflow runs in about a minute. The fixed settings
        # differ, so the fingerprint differs and smoke runs can never mix with real ones.
        protocol["fixed"].update(max_epochs=3, patience=2)
        protocol["stage1"].update(n_unique_configs=4, n_startup_trials=2)
        protocol["stage2"].update(top_k=2)
        protocol["smoke"] = True
    validate_protocol(protocol)
    return protocol


def validate_protocol(p: dict) -> None:
    space = p["search_space"]
    if tuple(space) != HP_NAMES:
        raise ProtocolError(f"search space must be exactly {HP_NAMES}, got {tuple(space)}")
    for name, values in space.items():
        if len(set(values)) != len(values) or list(values) != sorted(values):
            raise ProtocolError(f"{name}: values must be unique and increasing")
    if canonical(p["baseline"]) not in {canonical(c) for c in all_configs(p)}:
        raise ProtocolError("the baseline is not in the search space")
    seeds = [set(p["stage1"]["seeds"]), set(p["stage2"]["seeds"]), set(p["stage4"]["seeds"])]
    if any(a & b for a, b in itertools.combinations(seeds, 2)):
        raise ProtocolError(f"stage seeds must not overlap: {seeds}")
    if not 1 <= p["stage1"]["n_unique_configs"] <= len(all_configs(p)):
        raise ProtocolError("n_unique_configs must be between 1 and the number of configurations")
    if p["fixed"]["logit_adjust_tau"] != 0:
        raise ProtocolError("popularity correction must stay disabled")


def search_space(p: dict) -> dict[str, list[float]]:
    return {name: [float(v) for v in p["search_space"][name]] for name in HP_NAMES}


def all_configs(p: dict) -> list[dict]:
    space = search_space(p)
    return [dict(zip(HP_NAMES, values)) for values in itertools.product(*space.values())]


def canonical(cfg: dict) -> tuple[float, float, float]:
    return tuple(float(cfg[name]) for name in HP_NAMES)


def config_id(cfg: dict) -> str:
    lr, dropout, wd = canonical(cfg)
    return f"lr{lr:g}_do{dropout:g}_wd{wd:g}"


def is_baseline(cfg: dict, p: dict) -> bool:
    return canonical(cfg) == canonical(p["baseline"])


def stage_of_seed(seed: int, p: dict) -> str:
    for stage in ("stage1", "stage2", "stage4"):
        if seed in p[stage]["seeds"]:
            return stage
    raise ProtocolError(f"seed {seed} is not allocated to any stage")


# ---------------------------------------------------------------------------------------------
# Files, hashing, metadata
# ---------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, obj) -> None:
    """Write via a temporary file and rename, so an interrupted write never leaves half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False, default=str) + "\n")
    os.replace(tmp, path)


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_info(repo: Path = REPO_ROOT) -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if status is None else bool(status)}


def environment_info(device: str) -> dict:
    import optuna
    import torch
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "torch": torch.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "optuna": optuna.__version__,
            "torch_num_threads": torch.get_num_threads(), "device": device}
    if device.startswith("cuda") and torch.cuda.is_available():
        info.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                    cudnn=torch.backends.cudnn.version())
    return info


def stage_data(source_dir: Path, data_dir: Path) -> dict:
    """Copy the training/validation files (never the test split) and verify their checksums.

    Returns {file: sha256} plus the manifest's own SHA-256.
    """
    source_dir, data_dir = Path(source_dir), Path(data_dir)
    manifest_path = source_dir / "manifest.json"
    if not manifest_path.exists():
        raise ProtocolError(f"{manifest_path} not found: run scripts/prepare_data.py first")
    manifest = json.loads(manifest_path.read_text())
    data_dir.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name in DATA_FILES:
        expected = manifest["outputs"][name]["sha256"]
        src = source_dir / name
        if not src.exists():
            raise ProtocolError(f"missing data file {src}")
        actual = sha256_file(src)
        if actual != expected:
            raise ProtocolError(f"{src}: SHA-256 {actual} does not match manifest {expected}")
        dst = data_dir / name
        if not dst.exists():
            shutil.copy2(src, dst)
        elif sha256_file(dst) != expected:
            raise ProtocolError(f"{dst} already exists with different contents")
        checksums[name] = expected
    shutil.copy2(manifest_path, data_dir / "manifest.json")
    return {"files": checksums, "manifest_sha256": sha256_file(manifest_path),
            "manifest_outputs_sha256": sha256_json(manifest["outputs"])}


def check_validation_only(data_dir: Path) -> None:
    for name in FORBIDDEN_DATA_FILES:
        if (Path(data_dir) / name).exists():
            raise ProtocolError(f"{data_dir / name} must not be present: the HPO workflow uses "
                                f"validation data only")


def guard_experiment_dir(experiment_dir: Path, protected: list[Path]) -> Path:
    """Refuse a folder that is, contains or sits inside a protected (team) folder."""
    exp = Path(experiment_dir).expanduser().resolve()
    for p in protected:
        if p is None:
            continue
        p = Path(p).expanduser().resolve()
        if exp == p or p in exp.parents or exp in p.parents:
            raise ProtocolError(f"refusing to use {exp}: it overlaps the protected folder {p}")
    if exp.exists():
        team_files = [f.name for f in exp.iterdir()
                      if f.name == "selected_config.json" or f.name.startswith("eval_")
                      or (f.suffix == ".pt")]
        if team_files:
            raise ProtocolError(f"refusing to use {exp}: it holds team files {team_files}")
    return exp


# ---------------------------------------------------------------------------------------------
# Experiment: one directory, one fingerprint, cached training runs
# ---------------------------------------------------------------------------------------------
TrainFn = Callable[["Experiment", dict, int, Path], dict]


@dataclass
class Experiment:
    dir: Path
    protocol: dict
    device: str
    fingerprint: str
    data_dir: Path
    trainer: TrainFn | None = None
    _data: object = field(default=None, repr=False)
    _val: object = field(default=None, repr=False)

    @property
    def runs_dir(self) -> Path:
        return self.dir / "runs"

    def run_dir(self, cfg: dict, seed: int) -> Path:
        return self.runs_dir / config_id(cfg) / f"seed{seed}"

    def model_kwargs(self, cfg: dict) -> dict:
        """Built exactly like training.train.main(), so checkpoints are interchangeable;
        check_architecture() then confirms the protocol's fixed architecture."""
        from training.train import MODEL_CONFIGS
        return {"num_items": self.data.catalog_size, "max_len": self.protocol["fixed"]["L"],
                "dropout": float(cfg["dropout"]), **MODEL_CONFIGS[self.protocol["model"]]}

    @property
    def data(self):
        if self._data is None:
            from training.data import TrainingData
            check_validation_only(self.data_dir)
            self._data = TrainingData(self.data_dir, L=self.protocol["fixed"]["L"])
        return self._data

    @property
    def val(self):
        if self._val is None:
            from training.validation_metric import ValidationSet
            check_validation_only(self.data_dir)
            self._val = ValidationSet(self.data_dir, L=self.protocol["fixed"]["L"])
        return self._val


def fingerprint_of(protocol: dict, data_checksums: dict, device: str) -> str:
    """What makes two training runs interchangeable: fixed settings, data and device type."""
    return sha256_json({"protocol_version": protocol["protocol_version"],
                        "model": protocol["model"], "fixed": protocol["fixed"],
                        "smoke": protocol.get("smoke", False),
                        "data": data_checksums["files"], "device_type": device.split(":")[0]})


def open_experiment(experiment_dir: Path | str, protocol: dict, device: str = "cpu",
                    source_data_dir: Path | str | None = None, protected: list | None = None,
                    trainer: TrainFn | None = None) -> Experiment:
    """Create the experiment folder on first use; afterwards check it matches the protocol."""
    protected = list(protected or []) + [REPO_ROOT / "training" / "checkpoints"]
    exp_dir = guard_experiment_dir(Path(experiment_dir), protected)
    meta_path = exp_dir / "experiment.json"
    data_dir = exp_dir / "data"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        fp = fingerprint_of(protocol, meta["data"], device)
        if meta["fingerprint"] != fp or meta["protocol"] != protocol:
            raise ProtocolError(
                f"{exp_dir} was created with a different protocol, data or device "
                f"(stored {meta['device']}, now {device}); use a new --experiment-dir")
        for name, digest in meta["data"]["files"].items():
            if sha256_file(data_dir / name) != digest:
                raise ProtocolError(f"{data_dir / name} changed since the experiment started")
    else:
        if source_data_dir is None:
            raise ProtocolError("first use of an experiment folder needs --data-dir")
        exp_dir.mkdir(parents=True, exist_ok=True)
        checksums = stage_data(Path(source_data_dir).expanduser(), data_dir)
        fp = fingerprint_of(protocol, checksums, device)
        meta = {"experiment_id": exp_dir.name, "created_utc": now_utc(), "fingerprint": fp,
                "device": device, "protocol": protocol, "data": checksums,
                "source_data_dir": str(Path(source_data_dir).expanduser().resolve()),
                "git": git_info(), "environment": environment_info(device)}
        write_json(meta_path, meta)
        write_json(exp_dir / "search_space.json", {
            "search_space": search_space(protocol), "n_configurations": len(all_configs(protocol)),
            "baseline": protocol["baseline"], "distribution": "optuna CategoricalDistribution "
            "over the exact listed values", "fixed": protocol["fixed"]})
    check_validation_only(data_dir)
    with open(exp_dir / "invocations.jsonl", "a") as f:
        f.write(json.dumps({"time_utc": now_utc(), "argv": sys.argv, "git": git_info(),
                            "environment": environment_info(device)}) + "\n")
    return Experiment(exp_dir, protocol, device, fp, data_dir, trainer)


def check_architecture(model, fixed: dict) -> None:
    """The production SASRec must still be the Ordinary Student described in the protocol."""
    from torch import nn
    blocks = model.blocks
    ffn = blocks[0].feed_forward
    found = {"num_blocks": len(blocks), "hidden_size": model.hidden_size,
             "num_heads": blocks[0].attention.num_heads,
             "ffn_hidden_size": ffn[0].out_features,
             "activation": "relu" if isinstance(ffn[1], nn.ReLU) else type(ffn[1]).__name__,
             "L": model.max_len, "logit_adjust_tau": model.logit_adjust_tau}
    expected = {k: fixed[k] for k in found}
    if found != expected:
        raise ProtocolError(f"production model differs from the protocol: {found} vs {expected}")


def train_one(exp: Experiment, cfg: dict, seed: int, run_dir: Path) -> dict:
    """Train one Ordinary Student with the production loop. Returns the run summary."""
    import torch
    from training.model import SASRec, count_parameters
    from training.train import set_seed, train

    fixed = exp.protocol["fixed"]
    name = f"{exp.protocol['model']}_L{fixed['L']}_seed{seed}"   # team naming rule
    data, val = exp.data, exp.val
    kwargs = exp.model_kwargs(cfg)
    set_seed(seed)                                  # same order as training.train.main()
    model = SASRec(**kwargs)
    check_architecture(model, fixed)
    start = time.time()
    with open(run_dir / "train_stdout.log", "w") as log, contextlib.redirect_stdout(log):
        best = train(model, data, val, name, kwargs, seed=seed, epochs=fixed["max_epochs"],
                     patience=fixed["patience"], batch_size=fixed["batch_size"],
                     lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]),
                     device=torch.device(exp.device), checkpoint_dir=run_dir)
    wall = time.time() - start
    epochs = json.loads((run_dir / f"{name}.json").read_text())["epochs"]
    return {"best_epoch": best["epoch"], "ndcg@10": best["ndcg@10"],
            "recall@10": best["recall@10"], "epochs_run": len(epochs),
            "train_seconds": float(sum(e["train_seconds"] for e in epochs)),
            "wall_seconds": wall, "num_parameters": count_parameters(model),
            "checkpoint": f"{name}.pt", "epoch_log": f"{name}.json",
            "final_train_loss": epochs[-1]["train_loss"],
            "best_epoch_train_loss": epochs[best["epoch"] - 1]["train_loss"]}


def run_training(exp: Experiment, cfg: dict, seed: int) -> dict:
    """Cached training run for (configuration, seed). Never retrains a completed run."""
    cfg = dict(zip(HP_NAMES, canonical(cfg)))
    if canonical(cfg) not in {canonical(c) for c in all_configs(exp.protocol)}:
        raise ProtocolError(f"{cfg} is outside the search space")
    stage = stage_of_seed(seed, exp.protocol)
    run_dir = exp.run_dir(cfg, seed)
    result_path = run_dir / "run_result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if (result["fingerprint"] != exp.fingerprint or result["seed"] != seed
                or canonical(result["config"]) != canonical(cfg)):
            raise ProtocolError(f"{result_path} belongs to a different configuration or protocol")
        return result
    failure_path = run_dir / "failure.json"
    if failure_path.exists():
        raise RunFailed(json.loads(failure_path.read_text())["reason"])
    if run_dir.exists() and any(run_dir.iterdir()):
        # An earlier attempt was interrupted before it finished. Keep it, start afresh.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir.rename(run_dir.with_name(f"{run_dir.name}.incomplete-{stamp}"))
    run_dir.mkdir(parents=True, exist_ok=True)

    started = now_utc()
    try:
        summary = (exp.trainer or train_one)(exp, cfg, seed, run_dir)
        for key in ("ndcg@10", "recall@10"):
            if not math.isfinite(summary[key]) or summary["best_epoch"] < 1:
                raise RunFailed(f"unusable result: {key}={summary[key]}, "
                                f"best_epoch={summary['best_epoch']}")
    except Exception as err:   # record every failure; never invent a score
        reason = f"{type(err).__name__}: {err}"
        write_json(failure_path, {"config": cfg, "seed": seed, "stage": stage,
                                  "reason": reason, "traceback": traceback.format_exc(),
                                  "started_utc": started, "failed_utc": now_utc()})
        raise RunFailed(reason) from err

    fixed = exp.protocol["fixed"]
    result = {"config_id": config_id(cfg), "config": cfg, "seed": seed, "stage": stage,
              "is_baseline": is_baseline(cfg, exp.protocol), **summary,
              "batch_size": fixed["batch_size"], "max_epochs": fixed["max_epochs"],
              "patience": fixed["patience"], "device": exp.device,
              "fingerprint": exp.fingerprint, "git": git_info(),
              "started_utc": started, "finished_utc": now_utc()}
    write_json(result_path, result)
    return result


def seed_results(exp: Experiment, cfg: dict, seeds) -> list[dict]:
    return [run_training(exp, cfg, s) for s in seeds]


def mean_metric(results: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in results]))


# ---------------------------------------------------------------------------------------------
# Stage 1: Optuna TPE
# ---------------------------------------------------------------------------------------------
def distributions(p: dict):
    from optuna.distributions import CategoricalDistribution
    return {name: CategoricalDistribution(values) for name, values in search_space(p).items()}


def make_sampler(p: dict, trial_number: int):
    """A fresh TPE sampler seeded by (sampler_seed, trial number).

    Every suggestion then depends only on the study history and the trial number, so an
    interrupted and resumed study proposes exactly what an uninterrupted one would.
    """
    from optuna.samplers import TPESampler
    s1 = p["stage1"]
    return TPESampler(seed=s1["sampler_seed"] + trial_number,
                      n_startup_trials=s1["n_startup_trials"])


def load_study(exp: Experiment, create: bool = True):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = f"sqlite:///{exp.dir / 'optuna_study.sqlite3'}"
    if create:
        study = optuna.create_study(study_name=STUDY_NAME, storage=storage,
                                    direction="maximize", load_if_exists=True,
                                    sampler=make_sampler(exp.protocol, 0))
    else:
        study = optuna.load_study(study_name=STUDY_NAME, storage=storage)
    if study.user_attrs.get("fingerprint", exp.fingerprint) != exp.fingerprint:
        raise ProtocolError("the Optuna study was created under a different protocol")
    return study


def stage1_state(study) -> dict:
    """Evaluated (unique), failed and duplicate trials, keyed by configuration."""
    from optuna.trial import TrialState
    evaluated, failed = {}, {}
    for t in study.trials:
        key = canonical(t.params) if len(t.params) == len(HP_NAMES) else None
        if key is None:
            continue
        if t.state == TrialState.COMPLETE and not t.user_attrs.get("is_duplicate"):
            evaluated.setdefault(key, t)
        elif t.state == TrialState.FAIL and t.user_attrs.get("failure_reason") \
                and not t.user_attrs.get("interrupted"):
            failed.setdefault(key, t)
    return {"evaluated": evaluated, "failed": failed}


def recover_interrupted(study, p: dict) -> list[int]:
    """Trials left RUNNING by a stopped process: mark them failed, re-enqueue their config."""
    from optuna.trial import TrialState
    recovered = []
    for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING, TrialState.WAITING)):
        if t.state == TrialState.WAITING:
            continue                                # already queued, will be asked next
        study._storage.set_trial_user_attr(t._trial_id, "interrupted", True)
        study._storage.set_trial_user_attr(t._trial_id, "failure_reason",
                                           "interrupted: process stopped during this trial")
        study.tell(t.number, state=TrialState.FAIL)
        if len(t.params) == len(HP_NAMES):
            study.enqueue_trial(dict(t.params), user_attrs={
                "requeued_from": t.number, "sampler_phase": t.user_attrs.get("sampler_phase")})
        recovered.append(t.number)
    return recovered


def run_stage1(exp: Experiment, log=print) -> object:
    from optuna.trial import TrialState
    p = exp.protocol
    s1 = p["stage1"]
    study = load_study(exp)
    if not study.trials:
        study.set_user_attr("fingerprint", exp.fingerprint)
        study.set_user_attr("protocol", p)
        study.enqueue_trial(dict(p["baseline"]), user_attrs={"enqueued": "baseline"})
    recovered = recover_interrupted(study, p)
    if recovered:
        log(f"stage1: recovered interrupted trial(s) {recovered}; their configs were re-queued")
    dists = distributions(p)

    while True:
        state = stage1_state(study)
        n_unique = len(state["evaluated"])
        if n_unique >= s1["n_unique_configs"]:
            break
        if len(study.trials) >= s1["max_suggestions"]:
            raise ProtocolError(f"stage1 stopped after {len(study.trials)} suggestions with only "
                                f"{n_unique} unique configurations")
        # Interrupted trials are skipped when numbering, so a resumed study draws exactly
        # the same suggestions as an uninterrupted one (TPE ignores failed trials).
        number = sum(not t.user_attrs.get("interrupted") for t in study.trials)
        study.sampler = make_sampler(p, number)
        n_complete = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,
                                                                   TrialState.PRUNED)))
        enqueued = bool(study.get_trials(deepcopy=False, states=(TrialState.WAITING,)))
        trial = study.ask(fixed_distributions=dists)
        cfg = dict(zip(HP_NAMES, canonical(trial.params)))
        key = canonical(cfg)
        phase = trial.user_attrs.get("sampler_phase") or ("enqueued" if enqueued else (
            "random_startup" if n_complete < s1["n_startup_trials"] else "tpe"))
        trial.set_user_attr("config_id", config_id(cfg))
        trial.set_user_attr("sampler_phase", phase)
        trial.set_user_attr("is_baseline", is_baseline(cfg, p))

        if key in state["evaluated"]:
            first = state["evaluated"][key]
            trial.set_user_attr("is_duplicate", True)
            trial.set_user_attr("duplicate_of_trial", first.number)
            study.tell(trial, first.value)
            log(f"stage1 trial {trial.number}: duplicate of trial {first.number} "
                f"({config_id(cfg)}), reused objective {first.value:.4f} without training")
            continue
        if key in state["failed"]:
            first = state["failed"][key]
            trial.set_user_attr("is_duplicate", True)
            trial.set_user_attr("duplicate_of_trial", first.number)
            trial.set_user_attr("failure_reason", "duplicate of failed trial "
                                f"{first.number}: {first.user_attrs['failure_reason']}")
            study.tell(trial, state=TrialState.FAIL)
            continue

        log(f"stage1 trial {trial.number} [{phase}] {config_id(cfg)} "
            f"({n_unique + 1}/{s1['n_unique_configs']} unique)")
        try:
            results = seed_results(exp, cfg, s1["seeds"])
        except RunFailed as err:
            trial.set_user_attr("failure_reason", str(err))
            study.tell(trial, state=TrialState.FAIL)
            log(f"  FAILED: {err}")
            continue
        for r in results:
            trial.set_user_attr(f"ndcg_seed{r['seed']}", r["ndcg@10"])
            trial.set_user_attr(f"recall_seed{r['seed']}", r["recall@10"])
            trial.set_user_attr(f"best_epoch_seed{r['seed']}", r["best_epoch"])
        objective = mean_metric(results, "ndcg@10")
        trial.set_user_attr("mean_recall", mean_metric(results, "recall@10"))
        study.tell(trial, objective)
        log(f"  objective (mean NDCG@10 over seeds {s1['seeds']}) = {objective:.4f}")
    write_trials_csv(exp, study)
    return study


def trials_table(exp: Experiment, study) -> pd.DataFrame:
    s1 = exp.protocol["stage1"]
    rows = []
    for t in study.trials:
        ua = t.user_attrs
        row = {"trial": t.number, "state": t.state.name, **{k: t.params.get(k) for k in HP_NAMES},
               "config_id": ua.get("config_id"), "sampler_phase": ua.get("sampler_phase"),
               "is_baseline": ua.get("is_baseline", False),
               "is_duplicate": ua.get("is_duplicate", False),
               "duplicate_of_trial": ua.get("duplicate_of_trial"),
               "interrupted": ua.get("interrupted", False),
               "objective_mean_ndcg@10": t.value if t.state.name == "COMPLETE" else None,
               "mean_recall@10": ua.get("mean_recall")}
        for s in s1["seeds"]:
            row[f"ndcg@10_seed{s}"] = ua.get(f"ndcg_seed{s}")
            row[f"recall@10_seed{s}"] = ua.get(f"recall_seed{s}")
            row[f"best_epoch_seed{s}"] = ua.get(f"best_epoch_seed{s}")
        row["failure_reason"] = ua.get("failure_reason")
        row["datetime_start"] = t.datetime_start
        row["datetime_complete"] = t.datetime_complete
        rows.append(row)
    return pd.DataFrame(rows)


def write_trials_csv(exp: Experiment, study) -> pd.DataFrame:
    table = trials_table(exp, study)
    table.to_csv(exp.dir / "trials.csv", index=False)
    table[table["is_duplicate"].astype(bool)].to_csv(exp.dir / "duplicate_suggestions.csv",
                                                     index=False)
    return table


def stage1_unique(exp: Experiment, study=None) -> pd.DataFrame:
    """One row per uniquely evaluated configuration, ranked by the Stage-1 objective.

    Ties: higher mean Recall@10, then the earlier trial.
    """
    study = study or load_study(exp, create=False)
    state = stage1_state(study)
    if len(state["evaluated"]) < exp.protocol["stage1"]["n_unique_configs"]:
        raise ProtocolError(f"stage1 is incomplete: {len(state['evaluated'])} of "
                            f"{exp.protocol['stage1']['n_unique_configs']} configurations")
    rows = [{"config_id": config_id(t.params), **dict(zip(HP_NAMES, canonical(t.params))),
             "trial": t.number, "stage1_mean_ndcg@10": t.value,
             "stage1_mean_recall@10": t.user_attrs["mean_recall"],
             "is_baseline": is_baseline(t.params, exp.protocol)}
            for t in state["evaluated"].values()]
    table = pd.DataFrame(rows).sort_values(
        ["stage1_mean_ndcg@10", "stage1_mean_recall@10", "trial"],
        ascending=[False, False, True]).reset_index(drop=True)
    table.insert(0, "stage1_rank", np.arange(1, len(table) + 1))
    return table


# ---------------------------------------------------------------------------------------------
# Stage 2: robustness check on new seeds
# ---------------------------------------------------------------------------------------------
def shortlist(exp: Experiment, ranked: pd.DataFrame) -> pd.DataFrame:
    s2 = exp.protocol["stage2"]
    chosen = ranked.head(s2["top_k"]).copy()
    chosen["shortlist_reason"] = f"top {s2['top_k']} in stage 1"
    if s2["include_baseline"] and not chosen["is_baseline"].any():
        base = ranked[ranked["is_baseline"]].copy()
        if base.empty:
            raise ProtocolError("the baseline was not evaluated in stage 1")
        base["shortlist_reason"] = "baseline (added)"
        chosen = pd.concat([chosen, base])
    return chosen.reset_index(drop=True)


def select_final(robust: pd.DataFrame) -> pd.Series:
    """Highest mean Stage-2 NDCG@10; tie -> mean Recall@10; still tied -> the baseline,
    otherwise the earlier shortlist position. Stage-1 scores play no part."""
    order = robust.assign(_not_baseline=~robust["is_baseline"].astype(bool),
                          _pos=np.arange(len(robust)))
    order = order.sort_values(["stage2_mean_ndcg@10", "stage2_mean_recall@10",
                               "_not_baseline", "_pos"], ascending=[False, False, True, True])
    return order.iloc[0].drop(["_not_baseline", "_pos"])


def run_stage2(exp: Experiment, log=print) -> pd.DataFrame:
    p = exp.protocol
    seeds = p["stage2"]["seeds"]
    ranked = stage1_unique(exp)
    short = shortlist(exp, ranked)
    rows = []
    for _, row in short.iterrows():
        cfg = {k: row[k] for k in HP_NAMES}
        log(f"stage2 {row['config_id']} ({row['shortlist_reason']}) seeds {seeds}")
        results = seed_results(exp, cfg, seeds)     # a failure here stops the stage loudly
        out = row.to_dict()
        for r in results:
            out[f"ndcg@10_seed{r['seed']}"] = r["ndcg@10"]
            out[f"recall@10_seed{r['seed']}"] = r["recall@10"]
            out[f"best_epoch_seed{r['seed']}"] = r["best_epoch"]
        out["stage2_mean_ndcg@10"] = mean_metric(results, "ndcg@10")
        out["stage2_mean_recall@10"] = mean_metric(results, "recall@10")
        rows.append(out)
    robust = pd.DataFrame(rows)
    winner = select_final(robust)
    robust["selected"] = robust["config_id"] == winner["config_id"]
    robust["stage2_rank"] = robust["stage2_mean_ndcg@10"].rank(ascending=False, method="min")
    robust = add_matched_baseline_diffs(exp, robust)
    robust.to_csv(exp.dir / "robustness_results.csv", index=False)
    log(f"stage2 selected {winner['config_id']} "
        f"(mean NDCG@10 {winner['stage2_mean_ndcg@10']:.4f} on seeds {seeds})")
    return robust


def add_matched_baseline_diffs(exp: Experiment, robust: pd.DataFrame) -> pd.DataFrame:
    """Per-seed NDCG@10 difference from the baseline on the same seeds (stages 1 and 2)."""
    p = exp.protocol
    base = robust[robust["is_baseline"].astype(bool)]
    if base.empty:
        return robust
    seeds = p["stage1"]["seeds"] + p["stage2"]["seeds"]
    base_cfg = {k: base.iloc[0][k] for k in HP_NAMES}
    base_scores = {s: run_training(exp, base_cfg, s)["ndcg@10"] for s in seeds}
    robust = robust.copy()
    for s in seeds:
        robust[f"diff_vs_baseline_ndcg@10_seed{s}"] = [
            run_training(exp, {k: r[k] for k in HP_NAMES}, s)["ndcg@10"] - base_scores[s]
            for _, r in robust.iterrows()]
    diff_cols = [f"diff_vs_baseline_ndcg@10_seed{s}" for s in seeds]
    robust["seeds_better_than_baseline"] = (robust[diff_cols] > 0).sum(axis=1)
    robust["mean_diff_vs_baseline_ndcg@10"] = robust[diff_cols].mean(axis=1)
    return robust


# ---------------------------------------------------------------------------------------------
# Stage 3: lock
# ---------------------------------------------------------------------------------------------
def build_lock(exp: Experiment, robust: pd.DataFrame) -> dict:
    p = exp.protocol
    winner = select_final(robust)
    cfg = {k: float(winner[k]) for k in HP_NAMES}
    fixed = p["fixed"]
    meta = json.loads((exp.dir / "experiment.json").read_text())
    shortlisted = robust[["config_id", *HP_NAMES, "stage1_rank", "stage1_mean_ndcg@10",
                          "stage2_mean_ndcg@10", "stage2_mean_recall@10",
                          "shortlist_reason"]].to_dict("records")
    cli = (f"python -m training.train --model student --L {fixed['L']} --lr {cfg['lr']:g} "
           f"--dropout {cfg['dropout']:g} --weight-decay {cfg['weight_decay']:g} "
           f"--batch-size {fixed['batch_size']} --epochs {fixed['max_epochs']} "
           f"--patience {fixed['patience']} --seed <seed>")
    return {
        "schema": "ordinary_student_hpo/best_config/v1",
        "experiment_id": exp.dir.name, "protocol_version": p["protocol_version"],
        "fingerprint": exp.fingerprint, "smoke": p.get("smoke", False),
        "model": p["model"],
        "architecture": {k: fixed[k] for k in ("num_blocks", "hidden_size", "num_heads",
                                               "ffn_hidden_size", "activation", "L")},
        "hyperparameters": cfg, "config_id": config_id(cfg),
        "is_baseline": is_baseline(cfg, p),
        "training": {"optimizer": "torch.optim.Adam (training/train.py)",
                     "batch_size": fixed["batch_size"], "max_epochs": fixed["max_epochs"],
                     "early_stopping": f"validation NDCG@10, patience {fixed['patience']}",
                     "lr_scheduler": None, "loss": fixed["loss"],
                     "logit_adjust_tau": fixed["logit_adjust_tau"], "device": exp.device},
        "train_command": cli,
        "selection": {
            "rule": (f"Stage 1: Optuna TPE, {p['stage1']['n_unique_configs']} unique configs, "
                     f"objective mean best validation NDCG@10 over seeds {p['stage1']['seeds']}. "
                     f"Stage 2: top {p['stage2']['top_k']} + baseline on seeds "
                     f"{p['stage2']['seeds']}; highest mean NDCG@10, tie -> mean Recall@10."),
            "stage2_mean_ndcg@10": float(winner["stage2_mean_ndcg@10"]),
            "stage2_mean_recall@10": float(winner["stage2_mean_recall@10"]),
            "stage1_mean_ndcg@10": float(winner["stage1_mean_ndcg@10"]),
            "stage1_rank": int(winner["stage1_rank"]),
            "shortlist": shortlisted,
        },
        "seeds": {"stage1": p["stage1"]["seeds"], "stage2": p["stage2"]["seeds"],
                  "final": p["stage4"]["seeds"]},
        "data": meta["data"], "git": git_info(), "experiment_created_git": meta["git"],
        "locked_utc": now_utc(),
        "note_for_distilled_student": (
            "Reuse lr, dropout, weight_decay, batch_size, max_epochs and patience unchanged; "
            "tune only the distillation alpha and temperature."),
    }


LOCK_IDENTITY = ("fingerprint", "hyperparameters", "config_id", "seeds", "data")


def run_lock(exp: Experiment, log=print) -> dict:
    path = exp.dir / "best_config.json"
    robust_path = exp.dir / "robustness_results.csv"
    if not robust_path.exists():
        raise ProtocolError("run stage2 before locking")
    lock = build_lock(exp, pd.read_csv(robust_path))
    if path.exists():
        existing = json.loads(path.read_text())
        if any(existing[k] != json.loads(json.dumps(lock[k])) for k in LOCK_IDENTITY):
            raise ProtocolError(f"{path} exists and differs from the Stage-2 selection; "
                                f"the lock is never changed")
        log(f"lock: {path} already holds {existing['config_id']}")
        return existing
    write_json(path, lock)
    (exp.dir / "best_config.sha256").write_text(sha256_file(path) + "\n")
    log(f"lock: wrote {path} ({lock['config_id']})")
    return lock


def read_lock(exp: Experiment) -> dict:
    path = exp.dir / "best_config.json"
    if not path.exists():
        raise ProtocolError("run the lock stage first")
    digest = (exp.dir / "best_config.sha256").read_text().strip()
    if sha256_file(path) != digest:
        raise ProtocolError(f"{path} was edited after locking")
    lock = json.loads(path.read_text())
    if lock["fingerprint"] != exp.fingerprint:
        raise ProtocolError("best_config.json belongs to a different experiment")
    return lock


# ---------------------------------------------------------------------------------------------
# Stage 4: final independent training seeds
# ---------------------------------------------------------------------------------------------
def popularity_breakdown(exp: Experiment, run_dir: Path, checkpoint: str, seed: int) -> dict:
    """Validation metrics split by popular (top 20%) vs less-popular targets."""
    from evaluation.metrics import (compute_ranking_metrics, get_topk_predictions,
                                    load_catalog_cohorts, load_queries)
    from evaluation.per_user_analysis import load_checked_model
    fixed = exp.protocol["fixed"]
    head_mask, _ = load_catalog_cohorts(exp.data_dir / "catalog.csv")
    q = load_queries(exp.data_dir / "validation_queries.npz", L=fixed["L"])
    model = load_checked_model(run_dir / checkpoint, seed, fixed["L"], len(head_mask) - 1)
    topk = get_topk_predictions(model, q["history"], q["exclusion_mask"], k=10)
    return compute_ranking_metrics(topk, q["targets"], q["target_mask"], head_mask, k=10)


def run_stage4(exp: Experiment, log=print, breakdown: bool = True) -> pd.DataFrame:
    lock = read_lock(exp)
    cfg = lock["hyperparameters"]
    rows = []
    for seed in exp.protocol["stage4"]["seeds"]:
        log(f"stage4 {lock['config_id']} seed {seed}")
        r = run_training(exp, cfg, seed)
        row = {"config_id": r["config_id"], **r["config"], "seed": seed,
               "ndcg@10": r["ndcg@10"], "recall@10": r["recall@10"],
               "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
               "train_seconds": r["train_seconds"], "wall_seconds": r["wall_seconds"],
               "num_parameters": r["num_parameters"]}
        if breakdown:
            m = popularity_breakdown(exp, exp.run_dir(cfg, seed), r["checkpoint"], seed)
            if abs(m["ndcg@10"] - r["ndcg@10"]) > 1e-6:
                raise ProtocolError(f"seed {seed}: evaluation/metrics NDCG {m['ndcg@10']} != "
                                    f"training log {r['ndcg@10']}")
            row.update({k: m[k] for k in (
                "head_ndcg@10", "head_recall@10", "head_micro_recall@10", "head_user_count",
                "head_target_count", "less_popular_ndcg@10", "less_popular_recall@10",
                "less_popular_micro_recall@10", "less_popular_user_count",
                "less_popular_target_count")})
        rows.append(row)
    table = pd.DataFrame(rows)
    numeric = table.select_dtypes("number").drop(columns=["seed", *HP_NAMES], errors="ignore")
    summary = pd.DataFrame([{"config_id": lock["config_id"], **cfg, "seed": "mean",
                             **numeric.mean()},
                            {"config_id": lock["config_id"], **cfg, "seed": "sd (ddof=1)",
                             **numeric.std(ddof=1)}])
    out = pd.concat([table.astype({"seed": object}), summary], ignore_index=True)
    out.to_csv(exp.dir / "final_seed_results.csv", index=False)
    return out


# ---------------------------------------------------------------------------------------------
# Reporting tables
# ---------------------------------------------------------------------------------------------
def collect_runs(exp: Experiment) -> pd.DataFrame:
    rows = []
    for path in sorted(exp.runs_dir.glob("*/seed*/run_result.json")):
        r = json.loads(path.read_text())
        rows.append({"config_id": r["config_id"], **r["config"], "seed": r["seed"],
                     "stage": r["stage"], "is_baseline": r["is_baseline"],
                     **{k: r[k] for k in ("ndcg@10", "recall@10", "best_epoch", "epochs_run",
                                          "train_seconds", "wall_seconds", "num_parameters",
                                          "final_train_loss", "best_epoch_train_loss",
                                          "device", "started_utc", "finished_utc")},
                     "git_commit": r["git"]["commit"], "run_dir": str(path.parent.relative_to(exp.dir))})
    return pd.DataFrame(rows)


def collect_failures(exp: Experiment) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted(exp.runs_dir.glob("*/seed*/failure.json"))]
    return pd.DataFrame([{k: r[k] for k in ("config", "seed", "stage", "reason", "failed_utc")}
                         for r in rows], columns=["config", "seed", "stage", "reason", "failed_utc"])


def epoch_logs(exp: Experiment) -> pd.DataFrame:
    """Every epoch of every completed run (train loss, validation Recall/NDCG, time)."""
    frames = []
    for path in sorted(exp.runs_dir.glob("*/seed*/run_result.json")):
        r = json.loads(path.read_text())
        log = json.loads((path.parent / r["epoch_log"]).read_text())["epochs"]
        df = pd.DataFrame(log)
        df.insert(0, "seed", r["seed"])
        df.insert(0, "config_id", r["config_id"])
        df.insert(2, "stage", r["stage"])
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_report(exp: Experiment, figures: bool = False, log=print) -> dict:
    runs = collect_runs(exp)
    runs.to_csv(exp.dir / "training_runs.csv", index=False)
    collect_failures(exp).to_csv(exp.dir / "failures.csv", index=False)
    epoch_logs(exp).to_csv(exp.dir / "epoch_logs.csv", index=False)
    summary = {"generated_utc": now_utc(), "experiment_id": exp.dir.name,
               "n_training_runs": int(len(runs)),
               "runs_by_stage": runs["stage"].value_counts().sort_index().to_dict() if len(runs) else {},
               "total_train_seconds": float(runs["train_seconds"].sum()) if len(runs) else 0.0,
               "total_wall_seconds": float(runs["wall_seconds"].sum()) if len(runs) else 0.0,
               "total_epochs": int(runs["epochs_run"].sum()) if len(runs) else 0}
    if (exp.dir / "optuna_study.sqlite3").exists():
        study = load_study(exp, create=False)
        trials = write_trials_csv(exp, study)
        summary["stage1"] = {
            "n_suggestions": int(len(trials)),
            "n_unique_evaluated": int(((trials["state"] == "COMPLETE") & ~trials["is_duplicate"]).sum()),
            "n_duplicates": int(trials["is_duplicate"].sum()),
            "n_failed": int(((trials["state"] == "FAIL") & ~trials["interrupted"]).sum()),
            "n_interrupted": int(trials["interrupted"].sum())}
        if figures:
            summary["importance"] = param_importance(exp, study)
    if (exp.dir / "best_config.json").exists():
        summary["best_config"] = read_lock(exp)["hyperparameters"]
    write_json(exp.dir / "summary.json", summary)
    if figures:
        from experiments import ordinary_student_hpo_figures as figs
        figs.make_all(exp.dir)
    log(f"report: {summary['n_training_runs']} training runs, "
        f"{summary['total_train_seconds'] / 60:.1f} training minutes")
    return summary


def param_importance(exp: Experiment, study) -> dict:
    """fANOVA importance on the unique Stage-1 configurations only (exploratory)."""
    import optuna
    from optuna.importance import FanovaImportanceEvaluator
    unique = optuna.create_study(direction="maximize")
    for t in stage1_state(study)["evaluated"].values():
        unique.add_trial(optuna.trial.create_trial(params=t.params, distributions=t.distributions,
                                                   value=t.value))
    if len(unique.trials) < 5:
        return {}
    imp = optuna.importance.get_param_importances(
        unique, evaluator=FanovaImportanceEvaluator(seed=exp.protocol["stage1"]["sampler_seed"]),
        normalize=True)
    result = {k: float(v) for k, v in imp.items()}
    write_json(exp.dir / "param_importance.json", {
        "method": "fANOVA (optuna FanovaImportanceEvaluator), unique stage-1 configurations",
        "n_configurations": len(unique.trials), "importance": result,
        "caveat": "exploratory: estimated from few configurations on one validation set"})
    return result


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["stage1", "stage2", "lock", "stage4", "report", "all"])
    ap.add_argument("--experiment-dir", required=True)
    ap.add_argument("--data-dir", default=None,
                    help="processed data with manifest.json (needed the first time only)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda; fixed per experiment")
    ap.add_argument("--protocol", default=str(PROTOCOL_PATH))
    ap.add_argument("--protect", action="append", default=[],
                    help="team folder the experiment must not overlap (repeatable)")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny settings for a quick end-to-end check; use a separate folder")
    ap.add_argument("--figures", action="store_true", help="also draw figures (report)")
    ap.add_argument("--skip-check", action="store_true",
                    help="skip the validation self-check before training")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    protocol = load_protocol(args.protocol, smoke=args.smoke)
    if args.smoke and not Path(args.experiment_dir).name.startswith("smoke"):
        raise SystemExit("--smoke needs an experiment folder whose name starts with 'smoke'")
    exp = open_experiment(args.experiment_dir, protocol, args.device, args.data_dir,
                          args.protect)
    if args.command in ("stage1", "stage2", "stage4", "all") and not args.skip_check:
        from training.validation_metric import self_check
        if not self_check(exp.data_dir):
            raise SystemExit("validation self-check FAILED: not training")
    steps = {"stage1": [run_stage1], "stage2": [run_stage2], "lock": [run_lock],
             "stage4": [run_stage4], "report": [lambda e: run_report(e, args.figures)],
             "all": [run_stage1, run_stage2, run_lock, run_stage4,
                     lambda e: run_report(e, True)]}[args.command]
    for step in steps:
        step(exp)


if __name__ == "__main__":
    main()
