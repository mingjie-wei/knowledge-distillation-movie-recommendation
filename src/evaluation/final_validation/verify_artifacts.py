"""Read-only verification of the final locked runs (teacher, ordinary student, KD student).

Checks, for the run folder copied from the team's Drive (``refactored_v1``):
  * each role's selected_config.json, final_runs.json and checkpoint SHA-256 values agree;
  * every final checkpoint stores the locked model spec, its seed and its best epoch, and
    its stored validation metrics equal final_runs.json;
  * the KD lock reuses the ordinary student's model and optimizer settings exactly;
  * KD was trained against the current teacher/student locks (hashes in kd/protocol.json);
  * every KD run (tuning, confirmation, final) has a teacher run with the same seed;
  * tune / confirm / final seeds are disjoint for every role;
  * all three roles ran with the same code hash, and that hash equals the hash of the
    code on this checkout (so the analysed code is the code that produced the models);
  * the test outputs were written after every lock and final run (Drive timestamps);
  * parameter counts and the 78% reduction.

No model is trained and no test metric is computed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

ROLES = ("teacher", "student", "kd")
CHECKPOINT = {"teacher": "teacher.pt", "student": "student.pt", "kd": "kd.pt"}
CODE_FILES = ["training/tuning.py", "training/factory.py", "training/feature_model.py",
              "training/train.py", "training/loss.py", "training/model.py", "training/data.py",
              "training/validation_metric.py", "data/dataset.py", "data/candidate_mask.py"]


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def code_hash(repo: Path) -> str:
    return key({name: sha(repo / "src" / name) for name in CODE_FILES})


def verify(run_root: Path, repo: Path, drive_index: Path | None = None) -> dict:
    checks: list[dict] = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    locks = {r: json.loads((run_root / r / "selected_config.json").read_text()) for r in ROLES}
    finals = {r: json.loads((run_root / r / "final_runs.json").read_text()) for r in ROLES}
    protocols = {r: json.loads((run_root / r / "protocol.json").read_text()) for r in ROLES}
    params, rows = {}, []
    for role in ROLES:
        lock, cfg = locks[role], protocols[role]["config"]
        seeds = cfg["seeds"]
        check(f"{role}: seed groups disjoint",
              not (set(seeds["tune"]) & set(seeds["confirm"]))
              and not (set(seeds["final"]) & (set(seeds["tune"]) | set(seeds["confirm"]))),
              json.dumps(seeds))
        check(f"{role}: final seeds 7, 8, 9", lock["final_seeds"] == [7, 8, 9]
              and sorted(r["seed"] for r in finals[role]) == [7, 8, 9])
        check(f"{role}: config file in repo equals config used",
              json.loads((repo / "configs" / f"{role}.json").read_text()) == cfg)
        run_dir = run_root / role / "runs" / key(lock["recipe"])
        for row in finals[role]:
            seed = row["seed"]
            path = run_dir / f"seed{seed}" / CHECKPOINT[role]
            ok_hash = sha(path) == row["checkpoint_sha256"]
            result = json.loads((path.parent / "result.json").read_text())
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            n = sum(v.numel() for k, v in ckpt["state_dict"].items()
                    if k not in ("genres", "years", "title_tokens"))
            params.setdefault(role, set()).add(n)
            log = json.loads(path.with_suffix(".json").read_text())
            check(f"{role} seed {seed}: checkpoint hash", ok_hash and result == row)
            check(f"{role} seed {seed}: recipe equals lock", row["recipe"] == lock["recipe"])
            check(f"{role} seed {seed}: stored model spec equals lock",
                  ckpt.get("model_spec") == lock["recipe"]["model"])
            check(f"{role} seed {seed}: stored seed / epoch",
                  ckpt.get("seed") == seed and ckpt.get("epoch") == row["epoch"]
                  == log["best"]["epoch"])
            check(f"{role} seed {seed}: stored validation metrics",
                  abs(ckpt["val_metrics"]["ndcg@10"] - row["ndcg@10"]) < 1e-12
                  and abs(ckpt["val_metrics"]["recall@10"] - row["recall@10"]) < 1e-12)
            rows.append(dict(role=role, seed=seed, best_epoch=row["epoch"],
                             epochs_run=len(log["epochs"]), val_ndcg=row["ndcg@10"],
                             val_recall=row["recall@10"], parameters=n,
                             checkpoint_sha256=row["checkpoint_sha256"]))
    check("KD model spec equals ordinary student",
          locks["kd"]["recipe"]["model"] == locks["student"]["recipe"]["model"])
    check("KD optimizer equals ordinary student",
          locks["kd"]["recipe"]["optimizer"] == locks["student"]["recipe"]["optimizer"])
    check("KD fixed training settings equal ordinary student",
          protocols["kd"]["config"]["fixed"] == protocols["student"]["config"]["fixed"])
    hashes = {Path(k).parent.name: v for k, v in protocols["kd"]["lock_hashes"].items()}
    check("KD trained against current teacher lock",
          hashes.get("teacher") == sha(run_root / "teacher/selected_config.json"))
    check("KD trained against current student lock",
          hashes.get("student") == sha(run_root / "student/selected_config.json"))
    teacher_dir = run_root / "teacher/runs" / key(locks["teacher"]["recipe"])
    kd_seeds = sorted(int(p.name[4:]) for p in (run_root / "kd/runs").glob("*/seed*"))
    check("every KD run has a locked-teacher run with the same seed",
          all((teacher_dir / f"seed{s}/teacher.pt").exists() for s in kd_seeds),
          f"KD seeds {kd_seeds}")
    code = {r: protocols[r]["code_sha256"] for r in ROLES}
    check("same code hash for all roles", len(set(code.values())) == 1, json.dumps(code))
    check("code hash equals this checkout", code["kd"] == code_hash(repo),
          f"run {code['kd']} vs checkout {code_hash(repo)}")
    p = {r: sorted(v) for r, v in params.items()}
    check("parameter counts", p == {"teacher": [688056], "student": [154040], "kd": [154040]},
          json.dumps(p))
    reduction = 1 - 154040 / 688056
    if drive_index and Path(drive_index).exists():
        idx = {e["path"]: e["modified"] for e in json.loads(Path(drive_index).read_text())}
        locked = max(idx[f"runs/{r}/{f}"] for r in ROLES
                     for f in ("selected_config.json", "final_runs.json"))
        first_test = min(v for k, v in idx.items()
                         if k.startswith("evaluation/test_final/") or k == "features/test_features.npz")
        check("test outputs written after every lock and final run", first_test > locked,
              f"last lock/final {locked}; first test artifact {first_test}")
    return dict(checks=checks, all_passed=all(c["passed"] for c in checks), runs=rows,
                parameter_reduction=reduction, mac_reduction=1 - 3713440 / 15212160)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", type=Path, required=True, help="refactored_v1/runs")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--drive-index", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    report = verify(a.run_root, a.repo, a.drive_index)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    for c in report["checks"]:
        print(("PASS " if c["passed"] else "FAIL ") + c["check"], c["detail"][:120])
    print("all passed:", report["all_passed"])
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
