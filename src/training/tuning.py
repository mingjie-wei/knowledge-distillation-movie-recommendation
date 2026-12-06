"""Shared resumable src/feature/architecture screening, tuning, confirmation and locking.

No model is trained by importing this module. Run through notebooks 02–04 or CLI.
"""

import argparse
import contextlib
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from src.feature.pipeline import load_inputs
from src.feature.schema import GROUPS, digest
from src.training.data import TrainingData, FeatureTrainingData
from src.training.factory import build_model
from src.training.loss import bundle_loss, distillation_loss
from src.training.train import train, load_model, set_seed, pick_device
from src.training.validation_metric import ValidationSet, evaluate, self_check


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def feature_options():
    return [list(GROUPS), *[[x for x in GROUPS if x != g] for g in GROUPS], []]


class Tuner:
    def __init__(
        self,
        config,
        data_dir,
        feature_dir,
        output_dir,
        device="cpu",
        teacher_lock=None,
        student_lock=None,
    ):
        for stage in ("tune", "confirm", "final"):
            seeds = config["seeds"][stage]
            if (
                not seeds
                or len(set(seeds)) != len(seeds)
                or any(type(s) is not int or s < 0 for s in seeds)
            ):
                raise ValueError(
                    f"{stage} seeds must be a nonempty list of unique nonnegative integers"
                )
        for name in ("epochs", "patience", "batch_size"):
            if config["fixed"][name] < 1:
                raise ValueError(f"{name} must be positive")
        if (
            config["trials"] < 1
            or config["shortlist"] < 1
            or any(not v for v in config["search_space"].values())
        ):
            raise ValueError("Search budget and candidate lists must be nonempty")
        self.config = config
        self.data_dir = Path(data_dir).resolve()
        self.feature_dir = Path(feature_dir).resolve()
        self.out = Path(output_dir).resolve()
        self.device = pick_device(device)
        torch.set_num_threads(config.get("threads", 4))
        torch.use_deterministic_algorithms(True, warn_only=self.device.type != "cpu")
        self.schema = json.loads((self.feature_dir / "feature_schema.json").read_text())
        self.arrays = dict(
            np.load(self.feature_dir / "features.npz", allow_pickle=False)
        )
        self.train_inputs = load_inputs(self.data_dir, self.feature_dir, "train")
        self.val_inputs = load_inputs(self.data_dir, self.feature_dir, "val")
        self.data = TrainingData(self.data_dir, L=50)
        self.feature_data = FeatureTrainingData(self.data_dir, self.train_inputs)
        self.teacher_lock = Path(teacher_lock).resolve() if teacher_lock else None
        self.student_lock = Path(student_lock).resolve() if student_lock else None
        role = config["role"]
        if role not in ("teacher", "student", "kd"):
            raise ValueError("Unknown role")
        stages = config["seeds"]
        if set(stages["tune"]) & set(stages["confirm"]) or set(stages["final"]) & (
            set(stages["tune"]) | set(stages["confirm"])
        ):
            raise ValueError("Tune, confirm and final seed groups must be disjoint")
        if role == "kd" and not (self.teacher_lock and self.student_lock):
            raise ValueError("KD requires both locks")
        for expected_role, lock in (
            ("teacher", self.teacher_lock),
            ("student", self.student_lock),
        ):
            if lock:
                selected = json.loads(lock.read_text())
                if selected["role"] != expected_role:
                    raise ValueError(f"Expected a {expected_role} lock")
                if selected["final_seeds"] != stages["final"]:
                    raise ValueError("Final seeds must match teacher and student locks")
                if selected["feature_id"] != self.schema["feature_id"]:
                    raise ValueError("Teacher/student feature schema mismatch")
        sources = [
            Path(__file__),
            Path(__file__).with_name("factory.py"),
            Path(__file__).with_name("feature_model.py"),
            Path(__file__).with_name("train.py"),
            Path(__file__).with_name("loss.py"),
            Path(__file__).with_name("model.py"),
            Path(__file__).with_name("data.py"),
            Path(__file__).with_name("validation_metric.py"),
            Path(__file__).parents[1] / "data/dataset.py",
            Path(__file__).parents[1] / "data/candidate_mask.py",
        ]
        protocol = dict(
            config=config,
            feature_id=self.schema["feature_id"],
            data_dir=str(self.data_dir),
            feature_dir=str(self.feature_dir),
            device=str(self.device),
            torch=str(torch.__version__),
            code_sha256=key(
                {
                    str(p.relative_to(Path(__file__).parents[1])): digest(p)
                    for p in sources
                }
            ),
            teacher_lock=str(self.teacher_lock) if self.teacher_lock else None,
            student_lock=str(self.student_lock) if self.student_lock else None,
            lock_hashes={
                str(p): digest(p) for p in (self.teacher_lock, self.student_lock) if p
            },
        )
        path = self.out / "protocol.json"
        if path.exists():
            if json.loads(path.read_text()) != protocol:
                raise ValueError(
                    "Changed protocol/code/data/device: choose a new run folder"
                )
        else:
            if self.out.exists() and any(self.out.iterdir()):
                raise FileExistsError("Nonempty run folder has no protocol")
            write_json(path, protocol)
        if not self_check(self.data_dir):
            raise ValueError("Validation metric self-check failed")

    def base_spec(self, architecture, groups, optimizer=None):
        hp = optimizer or self.config["baseline"]
        return dict(
            num_items=self.data.catalog_size,
            max_len=50,
            **architecture,
            dropout=hp["dropout"],
            feature_groups=groups,
            feature_id=self.schema["feature_id"],
        )

    def teacher_checkpoint(self, seed):
        lock = json.loads(self.teacher_lock.read_text())
        p = (
            self.teacher_lock.parent
            / "runs"
            / key(lock["recipe"])
            / f"seed{seed}"
            / "teacher.pt"
        )
        if not p.exists():
            raise FileNotFoundError(
                f"Train the locked teacher on seed {seed} first: {p}"
            )
        result = json.loads(p.with_name("result.json").read_text())
        if result["recipe"] != lock["recipe"] or result["seed"] != seed:
            raise ValueError("Teacher run differs from its locked recipe or seed")
        if digest(p) != result["checkpoint_sha256"]:
            raise ValueError("Teacher checkpoint changed")
        return p

    def fit(self, recipe, seed):
        directory = self.out / "runs" / key(recipe) / f"seed{seed}"
        result = directory / "result.json"
        if result.exists():
            row = json.loads(result.read_text())
            if (
                digest(directory / f"{self.config['role']}.pt")
                != row["checkpoint_sha256"]
            ):
                raise ValueError("Cached checkpoint changed")
            return row
        if directory.exists():
            raise RuntimeError(
                f"Incomplete run: preserve {directory} before restarting"
            )
        teacher = None
        if self.config["role"] == "kd":
            teacher = load_model(self.teacher_checkpoint(seed), self.device)
            for p in teacher.parameters():
                p.requires_grad_(False)
        directory.mkdir(parents=True)
        set_seed(seed)
        model = build_model(recipe["model"], self.arrays, self.schema)
        use_packed = bool(recipe["model"]["feature_groups"]) or bool(
            teacher is not None and getattr(teacher, "uses_features", False)
        )
        data = self.feature_data if use_packed else self.data
        val = ValidationSet(self.data_dir)
        if recipe["model"]["feature_groups"]:
            val.histories = torch.as_tensor(self.val_inputs, dtype=torch.long)

        def loss_fn(student, batch, device):
            history = batch["history"].to(device)
            student_input = (
                history if getattr(student, "uses_features", False) else history[:, :50]
            )
            scores = student(student_input)
            targets = batch["targets"].to(device)
            mask = batch["target_mask"].to(device)
            excluded = batch["exclusion_mask"].to(device)
            if teacher is None:
                return bundle_loss(scores, targets, mask, excluded)
            teacher_input = (
                history if getattr(teacher, "uses_features", False) else history[:, :50]
            )
            with torch.no_grad():
                teacher_scores = teacher(teacher_input)
            return distillation_loss(
                scores, teacher_scores, targets, mask, excluded, **recipe["kd"]
            )

        fixed = self.config["fixed"]
        hp = recipe["optimizer"]
        print(f"{self.config['role']}: {key(recipe)} seed {seed}", flush=True)
        with (
            (directory / "stdout.log").open("w") as log,
            contextlib.redirect_stdout(log),
        ):
            best = train(
                model,
                data,
                val,
                self.config["role"],
                recipe["model"],
                loss_fn=loss_fn,
                seed=seed,
                epochs=fixed["epochs"],
                patience=fixed["patience"],
                batch_size=fixed["batch_size"],
                lr=hp["lr"],
                weight_decay=hp["weight_decay"],
                device=self.device,
                checkpoint_dir=directory,
            )
        saved = load_model(directory / f"{self.config['role']}.pt", self.device)
        measured = evaluate(saved, val, device=self.device)
        for metric, value in measured.items():
            if abs(value - best[metric]) > 1e-8:
                raise ValueError("Saved checkpoint metrics mismatch")
        row = dict(
            recipe=recipe,
            seed=seed,
            **best,
            checkpoint=str(directory / f"{self.config['role']}.pt"),
            checkpoint_sha256=digest(directory / f"{self.config['role']}.pt"),
        )
        write_json(result, row)
        return row

    def score(self, recipe, seeds):
        rows = [self.fit(recipe, s) for s in seeds]
        return dict(
            recipe=recipe,
            ndcg=float(np.mean([r["ndcg@10"] for r in rows])),
            recall=float(np.mean([r["recall@10"] for r in rows])),
        )

    @staticmethod
    def rank(rows):
        return sorted(rows, key=lambda r: (-r["ndcg"], -r["recall"], key(r["recipe"])))

    def screen(self):
        path = self.out / "screen.json"
        if path.exists():
            return json.loads(path.read_text())
        if self.config["role"] == "kd":
            locked = json.loads(self.student_lock.read_text())["recipe"]
            recipe = {"model": locked["model"], "optimizer": locked["optimizer"]}
            rows = [dict(recipe=recipe, ndcg=0, recall=0)]
        else:
            rows = []
            for architecture, groups in itertools.product(
                self.config["architectures"],
                self.config.get("feature_candidates", feature_options()),
            ):
                recipe = dict(
                    model=self.base_spec(architecture, groups),
                    optimizer=self.config["baseline"],
                )
                rows.append(self.score(recipe, self.config["seeds"]["tune"]))
        rows = self.rank(rows)
        write_json(path, rows)
        return rows

    def tune(self):
        path = self.out / "tuning.json"
        if path.exists():
            return json.loads(path.read_text())
        shortlist = self.screen()[: self.config["shortlist"]]
        candidates = []
        parameters = {}
        space = self.config["search_space"]
        for index, entry in enumerate(shortlist):
            for values in itertools.product(*space.values()):
                hp = dict(zip(space, values))
                recipe = json.loads(json.dumps(entry["recipe"]))
                if self.config["role"] == "kd":
                    recipe["kd"] = hp
                else:
                    recipe["optimizer"] = hp
                    recipe["model"]["dropout"] = hp["dropout"]
                candidates.append(recipe)
                parameters[key(recipe)] = {"candidate": index, **hp}
        unique = {key(c): c for c in candidates}
        budget = min(self.config["trials"], len(unique))
        mode = self.config.get("sampler", "tpe")
        rows = []
        if mode == "tpe":
            import optuna

            choices = {"candidate": list(range(len(shortlist))), **space}
            distributions = {
                name: optuna.distributions.CategoricalDistribution(values)
                for name, values in choices.items()
            }
            by_parameters = {
                key(params): identifier for identifier, params in parameters.items()
            }
            study = optuna.create_study(
                study_name="tuning",
                storage=f"sqlite:///{self.out / 'study.sqlite3'}",
                load_if_exists=True,
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=661, n_startup_trials=2),
            )
            # A stopped process may leave a RUNNING trial, but completed fits remain cached.
            for trial in study.trials:
                if trial.state == optuna.trial.TrialState.RUNNING:
                    study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
            done = {
                by_parameters[key(t.params)]
                for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
            }
            if not study.trials:
                baseline = key(shortlist[0]["recipe"])
                first = baseline if baseline in unique else sorted(unique)[0]
                study.enqueue_trial(parameters[first])
            # Suggest actual hyperparameters, so TPE can learn across configurations.
            for _ in range(max(20, 10 * budget)):
                if len(done) >= budget:
                    break
                trial = study.ask()
                params = {
                    name: trial.suggest_categorical(name, values)
                    for name, values in choices.items()
                }
                identifier = by_parameters[key(params)]
                if identifier in done:
                    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                    continue
                try:
                    result = self.score(
                        unique[identifier], self.config["seeds"]["tune"]
                    )
                except BaseException:
                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                    raise
                study.tell(trial, result["ndcg"])
                done.add(identifier)
            # A finite fallback prevents duplicate proposals from exhausting the budget.
            for identifier in sorted(unique):
                if len(done) >= budget:
                    break
                if identifier not in done:
                    result = self.score(
                        unique[identifier], self.config["seeds"]["tune"]
                    )
                    study.add_trial(
                        optuna.trial.create_trial(
                            params=parameters[identifier],
                            distributions=distributions,
                            value=result["ndcg"],
                        )
                    )
                    done.add(identifier)
            rows = [
                self.score(unique[i], self.config["seeds"]["tune"])
                for i in sorted(done)
            ]
        elif mode == "grid":
            rng = np.random.default_rng(661)
            ids = list(sorted(unique))
            rng.shuffle(ids)
            rows = [
                self.score(unique[i], self.config["seeds"]["tune"])
                for i in ids[:budget]
            ]
        else:
            raise ValueError("Unknown sampler")
        rows = self.rank(rows)
        write_json(path, rows)
        return rows

    def confirm(self):
        path = self.out / "confirmation.json"
        if path.exists():
            return json.loads(path.read_text())
        recipes = [r["recipe"] for r in self.tune()[: self.config["shortlist"]]]
        # Include screened baseline recipe for non-KD comparison even if tuning omitted it.
        if self.config["role"] != "kd":
            recipes.append(self.screen()[0]["recipe"])
        recipes = list({key(r): r for r in recipes}.values())
        rows = self.rank(
            [self.score(r, self.config["seeds"]["confirm"]) for r in recipes]
        )
        write_json(path, rows)
        return rows

    def lock(self):
        path = self.out / "selected_config.json"
        selected = dict(
            role=self.config["role"],
            recipe=self.confirm()[0]["recipe"],
            feature_id=self.schema["feature_id"],
            final_seeds=self.config["seeds"]["final"],
            teacher_lock=str(self.teacher_lock) if self.teacher_lock else None,
        )
        if path.exists() and json.loads(path.read_text()) != selected:
            raise ValueError("Selection is locked")
        if not path.exists():
            write_json(path, selected)
        return selected

    def final(self):
        locked = self.lock()
        recipe = locked["recipe"]
        rows = [self.fit(recipe, s) for s in self.config["seeds"]["final"]]
        write_json(self.out / "final_runs.json", rows)
        return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["screen", "tune", "confirm", "lock", "final", "all"]
    )
    for field in ("config", "data-dir", "feature-dir", "output-dir"):
        p.add_argument("--" + field, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--teacher-lock")
    p.add_argument("--student-lock")
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text())
    tuner = Tuner(
        config,
        args.data_dir,
        args.feature_dir,
        args.output_dir,
        args.device,
        args.teacher_lock,
        args.student_lock,
    )
    if args.stage == "all":
        tuner.final()
    else:
        getattr(tuner, args.stage)()


if __name__ == "__main__":
    main()
