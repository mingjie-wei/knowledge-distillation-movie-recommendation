"""Fit once on training data; transform later splits using frozen mappings."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.data.preprocessing import load_movielens
from src.feature import movie_content, movie_text, user_profile, interaction_context
from src.feature.schema import digest, identity, require


def pack(d, split, ratings, catalog, users, schema):
    history, context = interaction_context.transform(d, split, ratings, catalog)
    profiles = user_profile.transform(users, schema)
    return np.concatenate(
        [history, context.reshape(len(history), -1), profiles[d["user_id"]]], axis=1
    )


def prepare(data_dir, source, out):
    data_dir, source, out = Path(data_dir), Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    train = dict(np.load(data_dir / "train_L50.npz", allow_pickle=False))
    val = dict(np.load(data_dir / "validation_queries.npz", allow_pickle=False))
    catalog = pd.read_csv(data_dir / "catalog.csv").sort_values("item_id")
    ratings, _, users, _ = load_movielens(source)
    content, content_schema = movie_content.fit(catalog)
    text, text_schema = movie_text.fit(catalog)
    schema = dict(
        version=1,
        L=50,
        **content_schema,
        **text_schema,
        **user_profile.fit(users, set(train["user_id"].tolist())),
        time_edges_seconds=interaction_context.TIME_EDGES.tolist(),
        data_sha256={
            name: digest(data_dir / name)
            for name in [
                "train_L50.npz",
                "validation_queries.npz",
                "catalog.csv",
                "seen_index.npz",
            ]
        },
        source_sha256=digest(source),
    )
    schema["feature_id"] = identity(schema)
    arrays = {**content, **text}
    for split, d in [("train", train), ("val", val)]:
        arrays[split] = pack(d, split, ratings, catalog, users, schema)
        arrays[split + "_user_ids"] = d["user_id"]
        arrays[split + "_hours"] = d["hour_start"]
    np.savez_compressed(out / "features.npz", **arrays)
    schema["feature_arrays_sha256"] = digest(out / "features.npz")
    (out / "feature_schema.json").write_text(json.dumps(schema, indent=2))
    return schema


def transform_test(data_dir, source, out):
    data_dir, source, out = Path(data_dir), Path(source), Path(out)
    schema = json.loads((out / "feature_schema.json").read_text())
    require(
        digest(data_dir / "catalog.csv") == schema["data_sha256"]["catalog.csv"],
        "Feature artifact integrity or query alignment mismatch",
    )
    require(
        digest(source) == schema["source_sha256"],
        "Feature artifact integrity or query alignment mismatch",
    )
    require(
        identity(schema) == schema["feature_id"],
        "Feature artifact integrity or query alignment mismatch",
    )
    if (out / "test_features.npz").exists():
        raise FileExistsError("Test features already exist; no overwrite")
    ratings, _, users, _ = load_movielens(source)
    catalog = pd.read_csv(data_dir / "catalog.csv").sort_values("item_id")
    d = dict(np.load(data_dir / "test_queries.npz", allow_pickle=False))
    features = pack(d, "test", ratings, catalog, users, schema)
    np.savez_compressed(
        out / "test_features.npz",
        test=features,
        test_user_ids=d["user_id"],
        test_hours=d["hour_start"],
    )
    (out / "test_features.json").write_text(
        json.dumps(
            {
                "feature_id": schema["feature_id"],
                "query_sha256": digest(data_dir / "test_queries.npz"),
                "array_sha256": digest(out / "test_features.npz"),
            },
            indent=2,
        )
    )


def load_inputs(data_dir, feature_dir, split, expected_id=None):
    if split not in ("train", "val", "validation", "test"):
        raise ValueError(f"Unknown feature split: {split}")
    data_dir, feature_dir = Path(data_dir), Path(feature_dir)
    schema = json.loads((feature_dir / "feature_schema.json").read_text())
    if identity(schema) != schema.get("feature_id"):
        raise ValueError("Feature schema has changed")
    for filename in ("catalog.csv", "seen_index.npz"):
        if digest(data_dir / filename) != schema["data_sha256"][filename]:
            raise ValueError(f"Prepared data changed: {filename}")
    if expected_id and schema.get("feature_id") != expected_id:
        raise ValueError("Checkpoint and feature schema do not match")
    key = "val" if split in ("val", "validation") else split
    query_file = (
        "train_L50.npz"
        if key == "train"
        else ("validation_queries.npz" if key == "val" else "test_queries.npz")
    )
    if key == "test":
        meta = json.loads((feature_dir / "test_features.json").read_text())
        require(
            meta["feature_id"] == schema["feature_id"],
            "Feature artifact integrity or query alignment mismatch",
        )
        require(
            meta["query_sha256"] == digest(data_dir / query_file),
            "Feature artifact integrity or query alignment mismatch",
        )
        array_path = feature_dir / "test_features.npz"
        require(
            digest(array_path) == meta["array_sha256"],
            "Feature artifact integrity or query alignment mismatch",
        )
    else:
        require(
            digest(data_dir / query_file) == schema["data_sha256"][query_file],
            "Feature artifact integrity or query alignment mismatch",
        )
        array_path = feature_dir / "features.npz"
        require(
            digest(array_path) == schema["feature_arrays_sha256"],
            "Feature artifact integrity or query alignment mismatch",
        )
    with (
        np.load(array_path, allow_pickle=False) as arrays,
        np.load(data_dir / query_file, allow_pickle=False) as queries,
    ):
        require(
            np.array_equal(arrays[key + "_user_ids"], queries["user_id"]),
            "Feature artifact integrity or query alignment mismatch",
        )
        require(
            np.array_equal(arrays[key + "_hours"], queries["hour_start"]),
            "Feature artifact integrity or query alignment mismatch",
        )
        history = queries["history" if key == "train" else "history_L50"]
        require(
            np.array_equal(arrays[key][:, :50], history),
            "Feature artifact integrity or query alignment mismatch",
        )
        return arrays[key].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--transform-test", action="store_true")
    args = parser.parse_args()
    (transform_test if args.transform_test else prepare)(
        args.data_dir, args.source, args.output_dir
    )


if __name__ == "__main__":
    main()
