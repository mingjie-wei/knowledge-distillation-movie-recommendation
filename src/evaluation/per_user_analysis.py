"""Per-user evaluation of the teacher, both students and the popularity baseline.

One row per (seed, validation user, model): the top-10 list, NDCG@10, Recall@10, hits,
the rank of every target movie, popularity of the targets and recommendations, and the
overlap with the teacher and with the popularity list.

Nothing here redefines the protocol. It reuses:
  * src.evaluation.metrics.load_queries           dense histories / targets / exclusion masks
  * src.evaluation.metrics._dcg_at_k / _idcg_at_k the official NDCG@k pieces
  * src.evaluation.metrics.load_catalog_cohorts   head = top 20% of the training catalog
  * src.evaluation.reports.selected_checkpoints   which checkpoint is which model
  * src.training.train.load_model                 rebuild a saved SASRec
  * src.training.validation_metric.popularity_score_fn   the popularity baseline
and checks itself: the mean of the per-user rows must equal compute_ranking_metrics()
(and the team's eval_{split}_L{L}_seed{s}.json when given) for the same checkpoints.

The CLI also runs statistics, case studies and figures. Use --extract-only for tables alone.
Run from the repo root (validation only unless --allow-test is given):
    python -m src.evaluation.per_user_analysis \
        --checkpoint-dir /content/drive/MyDrive/ECE_661_Project/checkpoints \
        --config /content/drive/MyDrive/ECE_661_Project/selected_config.json \
        --reference-dir /content/drive/MyDrive/ECE_661_Project \
        --seeds 0 1 2 --output-dir /content/drive/MyDrive/ECE_661_Project/analysis/per_user_val
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import (_dcg_at_k, _idcg_at_k, compute_ranking_metrics,
                                load_catalog_cohorts, load_queries)
from src.evaluation.reports import selected_checkpoints

K = 10
MODELS = ("teacher", "ordinary", "distilled", "popularity")      # fixed order everywhere
NEURAL_MODELS = ("teacher", "ordinary", "distilled")
MODEL_LABELS = {"teacher": "Teacher", "ordinary": "Ordinary Student",
                "distilled": "Distilled Student", "popularity": "Popularity"}
# (a, b): differences are always a - b
COMPARISONS = (("distilled", "ordinary"), ("ordinary", "teacher"), ("distilled", "teacher"))
METRICS = ("ndcg@10", "recall@10")
SPLIT_FILES = {"val": "validation", "test": "test"}


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------
@dataclass
class QuerySet:
    """Validation (or test) queries with everything the per-user tables need."""
    meta: pd.DataFrame              # one row per query, in file order
    history: np.ndarray             # (Q, L) item IDs, left-padded with 0
    targets: np.ndarray             # (Q, maxT) item IDs, right-padded with 0
    target_mask: np.ndarray         # (Q, maxT) bool
    exclusion_mask: np.ndarray      # (Q, N + 1) bool, True = never recommend
    L: int

    @property
    def catalog_size(self) -> int:
        return self.exclusion_mask.shape[1] - 1

    def target_list(self, i: int) -> list[int]:
        return [int(t) for t, m in zip(self.targets[i], self.target_mask[i]) if m]


def queries_path(data_dir: Path | str, split: str, L: int) -> Path:
    """Same file choice as src/evaluation/run_eval.py."""
    name = SPLIT_FILES[split]
    path = Path(data_dir) / f"{name}_queries_L{L}.npz"
    return path if path.exists() else Path(data_dir) / f"{name}_queries.npz"


def load_query_set(data_dir: Path | str, split: str = "val", L: int = 50) -> QuerySet:
    from src.data.dataset import EvalQueries
    path = queries_path(data_dir, split, L)
    dense = load_queries(path, L=L)                               # the evaluation's own adapter
    raw = EvalQueries(path)
    d = raw.data
    seen_counts = np.diff(d["seen_offsets"]).astype(int)
    meta = pd.DataFrame({
        "query_id": d["query_id"].astype(int),
        "user_id": d["user_id"].astype(int),
        "hour_start": d["hour_start"].astype(int),
        "history_length_full": d["history_length_full"].astype(int),   # positives before truncation
        "input_length": d[f"input_length_L{L}"].astype(int),           # positives the model sees
        "n_prior_rated": seen_counts,                                  # any stars, in catalog
        "candidate_count": d["candidate_count"].astype(int),
    })
    meta["truncated"] = meta["history_length_full"] > L
    if meta["user_id"].duplicated().any():
        raise ValueError(f"{path}: a user appears in more than one query")
    return QuerySet(meta, dense["history"], dense["targets"], dense["target_mask"],
                    dense["exclusion_mask"], L)


def load_catalog(data_dir: Path | str) -> tuple[pd.DataFrame, np.ndarray]:
    """catalog.csv indexed by item_id, plus the official head mask (index 0 = padding)."""
    path = Path(data_dir) / "catalog.csv"
    head_mask, _ = load_catalog_cohorts(path)
    catalog = pd.read_csv(path).set_index("item_id").sort_index()
    if len(catalog) != len(head_mask) - 1:
        raise ValueError("catalog.csv and head mask disagree on the catalog size")
    catalog["is_head"] = head_mask[catalog.index.to_numpy()]
    # Titles and genres are optional (absent when preprocessing ran without movies.dat).
    if "title" not in catalog:
        catalog["title"] = "movie " + catalog["movie_id"].astype(str)
    if "genres" not in catalog:
        catalog["genres"] = ""
    catalog["genres"] = catalog["genres"].fillna("")
    return catalog, head_mask


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def masked_scores(score_fn: Callable[[torch.Tensor], torch.Tensor], histories: np.ndarray,
                  exclusion_mask: np.ndarray, batch_size: int = 256,
                  device: str | torch.device = "cpu") -> np.ndarray:
    """(Q, N + 1) float32 scores with excluded items (and padding) at -inf.

    Same masking as src.evaluation.metrics.get_topk_predictions and run_eval's popularity
    path; tests check that the top-k taken from these scores is identical.
    """
    out = np.empty(exclusion_mask.shape, dtype=np.float32)
    for start in range(0, len(histories), batch_size):
        end = min(start + batch_size, len(histories))
        h = torch.as_tensor(histories[start:end], dtype=torch.long, device=device)
        s = score_fn(h).float()
        excl = torch.as_tensor(exclusion_mask[start:end], dtype=torch.bool, device=s.device)
        out[start:end] = s.masked_fill(excl, float("-inf")).cpu().numpy()
    return out


def topk_from_scores(scores: np.ndarray, k: int = K) -> np.ndarray:
    return torch.topk(torch.as_tensor(scores), k, dim=1).indices.numpy()


def target_ranks(scores: np.ndarray, qs: QuerySet) -> list[list[int]]:
    """1-based rank of each target among the user's candidates (1 + #candidates scored
    strictly higher). Excluded items are -inf and never outrank a target."""
    ranks = []
    for i in range(len(scores)):
        row = scores[i]
        ranks.append([int((row > row[t]).sum()) + 1 for t in qs.target_list(i)])
    return ranks


def model_scorer(model: torch.nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    model.eval()
    return lambda h: model(h)


def popularity_scorer(data_dir: Path | str) -> Callable[[torch.Tensor], torch.Tensor]:
    from src.training.validation_metric import popularity_score_fn
    fn = popularity_score_fn(data_dir)
    return lambda h: fn(h.cpu()).clone()


# ---------------------------------------------------------------------------------------------
# Per-user metrics
# ---------------------------------------------------------------------------------------------
def per_user_ranking_metrics(topk: np.ndarray, qs: QuerySet, head_mask: np.ndarray,
                             k: int = K) -> pd.DataFrame:
    """Recall@k, NDCG@k and hit counts for every query, with the official definitions:
    Recall = hits / |T|, NDCG = DCG / IDCG over min(k, |T|) slots, binary relevance."""
    rows = []
    for i in range(len(topk)):
        targets = set(qs.target_list(i))
        if not targets:
            raise ValueError(f"query {i} has no targets")
        preds = topk[i, :k]
        hits = np.array([1.0 if p in targets else 0.0 for p in preds])
        rows.append({
            "hits@10": int(hits.sum()),
            "recall@10": float(hits.sum()) / len(targets),
            "ndcg@10": _dcg_at_k(hits) / _idcg_at_k(len(targets), k),
            "first_hit_rank": int(np.argmax(hits) + 1) if hits.any() else np.nan,
            "head_hits": int(sum(1 for p in preds if p in targets and head_mask[p])),
            "less_popular_hits": int(sum(1 for p in preds if p in targets and not head_mask[p])),
        })
    return pd.DataFrame(rows)


def overlap_at_k(a: np.ndarray, b: np.ndarray, k: int = K) -> np.ndarray:
    """Per-user |top-k(a) ∩ top-k(b)| / k (same definition as compute_topk_overlap)."""
    return np.array([len(set(x[:k].tolist()) & set(y[:k].tolist())) / k for x, y in zip(a, b)])


# ---------------------------------------------------------------------------------------------
# Query (user) features: history, targets, genres
# ---------------------------------------------------------------------------------------------
GENRES = ("Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary",
          "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
          "Thriller", "War", "Western")


def genre_vector(item_ids, catalog: pd.DataFrame) -> np.ndarray:
    """Genre distribution of a set of movies; a movie with g genres adds 1/g to each."""
    v = np.zeros(len(GENRES))
    index = {g: j for j, g in enumerate(GENRES)}
    for item in item_ids:
        gs = [g for g in str(catalog.at[int(item), "genres"]).split("|") if g in index]
        for g in gs:
            v[index[g]] += 1.0 / len(gs)
    return v


def normalized_entropy(v: np.ndarray) -> float:
    total = v.sum()
    if total <= 0:
        return np.nan
    p = v[v > 0] / total
    return float(-(p * np.log(p)).sum() / math.log(len(GENRES)))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def _titles(items, catalog) -> str:
    return " | ".join(str(catalog.at[int(i), "title"]) for i in items)


def build_query_table(qs: QuerySet, catalog: pd.DataFrame, recent: int = 10) -> pd.DataFrame:
    """One row per user: history and target descriptors (no model output)."""
    rows = []
    for i in range(len(qs.meta)):
        targets = qs.target_list(i)
        history = [int(x) for x in qs.history[i] if x > 0]
        t_head = [bool(catalog.at[t, "is_head"]) for t in targets]
        hist_vec, targ_vec = genre_vector(history, catalog), genre_vector(targets, catalog)
        rows.append({
            "target_ids": json.dumps(targets),
            "target_titles": _titles(targets, catalog),
            "target_genres": " | ".join(str(catalog.at[t, "genres"]) for t in targets),
            "target_size": len(targets),
            "n_head_targets": int(sum(t_head)),
            "n_less_popular_targets": int(len(t_head) - sum(t_head)),
            "target_less_popular_share": float(1 - np.mean(t_head)),
            "target_median_popularity_rank": float(np.median(catalog.loc[targets, "popularity_rank"])),
            "history_recent_ids": json.dumps(history[-recent:]),
            "history_recent_titles": _titles(history[-recent:], catalog),
            "history_genre_entropy": normalized_entropy(hist_vec),
            "history_target_genre_cosine": cosine(hist_vec, targ_vec),
            "history_median_popularity_rank": float(np.median(catalog.loc[history, "popularity_rank"]))
            if history else np.nan,
        })
    out = pd.concat([qs.meta.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["hour_start_utc"] = pd.to_datetime(out["hour_start"], unit="s", utc=True).astype(str)
    return out


# ---------------------------------------------------------------------------------------------
# One seed: all models -> long table
# ---------------------------------------------------------------------------------------------
def evaluate_seed(qs: QuerySet, scorers: dict[str, Callable], catalog: pd.DataFrame,
                  head_mask: np.ndarray, seed: int, device: str | torch.device = "cpu",
                  checkpoint_names: dict[str, str] | None = None, model_inputs=None) -> pd.DataFrame:
    """Long table: one row per (user, model) for this seed.

    scorers maps model key (MODELS) -> callable(histories) -> (B, N + 1) scores.
    """
    missing = [m for m in NEURAL_MODELS if m not in scorers]
    if missing:
        raise ValueError(f"seed {seed}: missing model(s) {missing}")
    unknown = set(scorers) - set(MODELS)
    if unknown:
        raise ValueError(f"unknown model key(s) {sorted(unknown)}")
    topks, ranks = {}, {}
    for key in [m for m in MODELS if m in scorers]:
        histories = (model_inputs or {}).get(key, qs.history)
        scores = masked_scores(scorers[key], histories, qs.exclusion_mask, device=device)
        if scores.shape != qs.exclusion_mask.shape:
            raise ValueError(f"{key}: scores shape {scores.shape} != {qs.exclusion_mask.shape}")
        topks[key] = topk_from_scores(scores)
        ranks[key] = target_ranks(scores, qs)

    pop_rank = catalog["popularity_rank"]
    frames = []
    for key, topk in topks.items():
        m = per_user_ranking_metrics(topk, qs, head_mask)
        m.insert(0, "model", key)
        m.insert(0, "user_id", qs.meta["user_id"].to_numpy())
        m.insert(0, "seed", seed)
        m["checkpoint"] = (checkpoint_names or {}).get(key, key)
        m["top10_ids"] = [json.dumps(row.tolist()) for row in topk]
        m["top10_titles"] = [_titles(row, catalog) for row in topk]
        m["target_ranks"] = [json.dumps(r) for r in ranks[key]]
        m["best_target_rank"] = [min(r) for r in ranks[key]]
        m["median_target_rank"] = [float(np.median(r)) for r in ranks[key]]
        m["rec_head_share"] = [float(head_mask[row].mean()) for row in topk]
        m["rec_median_popularity_rank"] = [float(np.median(pop_rank.loc[row])) for row in topk]
        m["teacher_overlap@10"] = overlap_at_k(topk, topks["teacher"])
        m["popularity_overlap@10"] = (overlap_at_k(topk, topks["popularity"])
                                      if "popularity" in topks else np.nan)
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def wide_table(long: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    """One row per (seed, user): every model's metrics side by side, plus differences.

    Raises if any (seed, user) is missing a model or appears twice.
    """
    check_matched(long)
    values = ["ndcg@10", "recall@10", "hits@10", "best_target_rank", "rec_head_share",
              "teacher_overlap@10", "popularity_overlap@10"]
    w = long.pivot(index=["seed", "user_id"], columns="model", values=values)
    w.columns = [f"{metric}_{model}" for metric, model in w.columns]
    w = w.reset_index()
    for a, b in COMPARISONS:
        for metric in METRICS:
            w[f"{metric}_diff_{a}_minus_{b}"] = w[f"{metric}_{a}"] - w[f"{metric}_{b}"]
    return w.merge(queries, on="user_id", how="left", validate="many_to_one")


def check_matched(long: pd.DataFrame) -> None:
    """Every (seed, user) must have exactly one row per model present for that seed, and
    every neural model must cover the same users in every seed."""
    dup = long.duplicated(["seed", "user_id", "model"])
    if dup.any():
        raise ValueError(f"duplicate (seed, user, model) rows: {int(dup.sum())}")
    for seed, g in long.groupby("seed"):
        users = {m: set(x["user_id"]) for m, x in g.groupby("model")}
        for m in NEURAL_MODELS:
            if m not in users:
                raise ValueError(f"seed {seed}: no rows for {m}")
        ref = users["teacher"]
        for m, u in users.items():
            if u != ref:
                raise ValueError(f"seed {seed}: {m} covers different users than teacher "
                                 f"({len(u ^ ref)} mismatched)")
    seeds_users = {s: set(g["user_id"]) for s, g in long.groupby("seed")}
    first = next(iter(seeds_users.values()))
    for s, u in seeds_users.items():
        if u != first:
            raise ValueError(f"seed {s} covers different users than the other seeds")


# ---------------------------------------------------------------------------------------------
# Verification against the existing aggregate metrics
# ---------------------------------------------------------------------------------------------
def verify_aggregates(long: pd.DataFrame, qs: QuerySet, head_mask: np.ndarray,
                      reference_reports: dict[int, list[dict]] | None = None,
                      tol: float = 1e-9) -> list[dict]:
    """Compare the mean of per-user rows with compute_ranking_metrics on the same top-10
    lists and, if given, with the team's saved eval JSON rows. Raises on any mismatch."""
    checks = []
    for (seed, model), g in long.groupby(["seed", "model"], sort=True):
        g = g.set_index("user_id").loc[qs.meta["user_id"]]
        topk = np.array([json.loads(x) for x in g["top10_ids"]])
        official = compute_ranking_metrics(topk, qs.targets, qs.target_mask, head_mask, k=K)
        row = {"seed": int(seed), "model": model, "checkpoint": g["checkpoint"].iloc[0],
               "per_user_mean_ndcg@10": float(g["ndcg@10"].mean()),
               "per_user_mean_recall@10": float(g["recall@10"].mean()),
               "official_ndcg@10": official["ndcg@10"], "official_recall@10": official["recall@10"],
               "head_hits": int(g["head_hits"].sum()), "official_head_hits": official["head_hit_count"],
               "less_popular_hits": int(g["less_popular_hits"].sum()),
               "official_less_popular_hits": official["less_popular_hit_count"]}
        ok = (abs(row["per_user_mean_ndcg@10"] - row["official_ndcg@10"]) <= tol
              and abs(row["per_user_mean_recall@10"] - row["official_recall@10"]) <= tol
              and row["head_hits"] == row["official_head_hits"]
              and row["less_popular_hits"] == row["official_less_popular_hits"])
        if reference_reports is not None and int(seed) in reference_reports:
            ref = [r for r in reference_reports[int(seed)] if r["checkpoint"] == row["checkpoint"]]
            if len(ref) != 1:
                raise ValueError(f"seed {seed}: reference report has {len(ref)} rows for "
                                 f"{row['checkpoint']}")
            row["reference_ndcg@10"] = ref[0]["ndcg@10"]
            row["reference_recall@10"] = ref[0]["recall@10"]
            ok = ok and abs(row["per_user_mean_ndcg@10"] - ref[0]["ndcg@10"]) <= 1e-6 \
                and abs(row["per_user_mean_recall@10"] - ref[0]["recall@10"]) <= 1e-6
        row["match"] = bool(ok)
        checks.append(row)
        if not ok:
            raise ValueError(f"per-user aggregation does not reproduce existing metrics: {row}")
    return checks


# ---------------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_paths(checkpoint_dir: Path | str, config: dict, seed: int, L: int) -> dict[str, Path]:
    """Model key -> checkpoint path, using the team's naming rule (src/evaluation/reports.py)."""
    teacher, student, distilled = selected_checkpoints(config, seed, L)
    d = Path(checkpoint_dir)
    paths = {"teacher": d / teacher, "ordinary": d / student, "distilled": d / distilled}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing checkpoint(s): {missing}")
    return paths


def load_checked_model(path: Path, seed: int, L: int, num_items: int,
                       device: str | torch.device = "cpu") -> torch.nn.Module:
    """Load like run_eval does, with the same seed / L / catalog checks."""
    from src.training.train import load_model
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("seed") != seed:
        raise ValueError(f"{path}: checkpoint seed {checkpoint.get('seed')} != {seed}")
    model = load_model(path, device=device)
    if model.max_len != L or model.num_items != num_items:
        raise ValueError(f"{path}: context length or catalog size mismatch")
    return model


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------
def prepare_output_dir(output_dir: Path, protected: list[Path], overwrite: bool) -> Path:
    output_dir = Path(output_dir).resolve()
    for p in protected:
        if p is not None and output_dir == Path(p).resolve():
            raise ValueError(f"refusing to write analysis outputs into {p}")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{output_dir} is not empty; choose a new --output-dir "
                              f"or pass --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_extraction(checkpoint_dir, config: dict, seeds, data_dir, output_dir, L: int = 50,
                   split: str = "val", reference_dir=None, device="cpu") -> dict:
    """Score every selected checkpoint, write per-user tables, verify aggregates."""
    qs = load_query_set(data_dir, split, L)
    catalog, head_mask = load_catalog(data_dir)
    queries = build_query_table(qs, catalog)
    pop = popularity_scorer(data_dir)

    longs, checkpoints, references = [], {}, {}
    for seed in seeds:
        paths = checkpoint_paths(checkpoint_dir, config, seed, L)
        models = {k: load_checked_model(p, seed, L, qs.catalog_size, device) for k,p in paths.items()}
        scorers = {k: model_scorer(model) for k,model in models.items()}
        model_inputs = {}
        for k,model in models.items():
            if getattr(model,'uses_features',False):
                from src.feature.pipeline import load_inputs
                if not config.get('feature_dir'):raise ValueError('Feature models require feature_dir in selection')
                model_inputs[k]=load_inputs(data_dir,config['feature_dir'],split,getattr(model,'model_spec',{}).get('feature_id'))
        scorers["popularity"] = pop
        names = {k: p.name for k, p in paths.items()} | {"popularity": "popularity"}
        longs.append(evaluate_seed(qs, scorers, catalog, head_mask, seed, device, names, model_inputs))
        checkpoints[seed] = {k: {"file": p.name, "sha256": sha256(p)} for k, p in paths.items()}
        if reference_dir is not None:
            ref = Path(reference_dir) / f"eval_{split}_L{L}_seed{seed}.json"
            if ref.exists():
                references[seed] = json.loads(ref.read_text())
    long = pd.concat(longs, ignore_index=True)
    checks = verify_aggregates(long, qs, head_mask, references or None)
    wide = wide_table(long, queries)

    out = Path(output_dir)
    queries.to_csv(out / "per_user_queries.csv", index=False)
    long.to_csv(out / "per_user_long.csv", index=False)
    wide.to_csv(out / "per_user_wide.csv", index=False)
    meta = {"split": split, "L": L, "seeds": list(seeds), "k": K, "config": config,
            "num_users": int(len(qs.meta)), "catalog_size": qs.catalog_size,
            "checkpoints": checkpoints,
            "reference_reports_checked": sorted(references),
            "verification": checks}
    (out / "extraction.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"long": long, "wide": wide, "queries": queries, "meta": meta}


def main(argv=None) -> None:
    from src.evaluation import case_studies, per_user_figures, statistical_analysis
    from src.evaluation.statistical_analysis import N_RESAMPLES, RNG_SEED

    p = argparse.ArgumentParser(description="Full per-user analysis (validation by default).")
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--L", type=int, default=50, choices=[50, 100])
    p.add_argument("--data-dir", default="outputs/processed")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--reference-dir", default=None)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--n-resamples", type=int, default=N_RESAMPLES)
    p.add_argument("--rng-seed", type=int, default=RNG_SEED)
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--extract-only", action="store_true", help="write verified prediction tables without statistics/cases/figures")
    a = p.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("--split test needs --allow-test (final evaluation only)")
    if a.n_resamples < 10_000:
        print(f"warning: {a.n_resamples} bootstrap resamples (< 10,000): quick check only")

    protected = [Path(a.checkpoint_dir)] + ([Path(a.reference_dir)] if a.reference_dir else [])
    out = prepare_output_dir(Path(a.output_dir), protected, a.overwrite)
    config = json.loads(Path(a.config).read_text())

    print("1/4 per-user extraction")
    result = run_extraction(a.checkpoint_dir, config, a.seeds, a.data_dir, out, a.L, a.split,
                            a.reference_dir, a.device)
    checked = result["meta"]["reference_reports_checked"]
    print(f"    aggregates reproduced for {len(result['meta']['verification'])} (seed, model) "
          f"pairs; team reports cross-checked for seeds {checked or 'none'}")
    if a.extract_only:
        print(f"wrote per-user tables to {out}")
        return
    print("2/4 paired bootstrap statistics")
    stats = statistical_analysis.run(out, a.n_resamples, a.rng_seed)
    c = stats["comparisons"]
    print(c[c.method.str.startswith("user")][["comparison", "metric", "mean", "ci_low", "ci_high"]]
          .to_string(index=False))
    print("3/4 case studies")
    cases = case_studies.run(out, a.data_dir)
    for k, v in cases["qualifying"].items():
        print(f"    {k:3s} qualifying {len(v):4d}  shown {cases['chosen'][k]}")
    if not a.skip_figures:
        print("4/4 figures")
        per_user_figures.run(out)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
