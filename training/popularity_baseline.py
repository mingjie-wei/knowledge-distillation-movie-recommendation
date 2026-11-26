"""Popularity baseline on the hourly validation set, computed step by step.

validation_metric.py uses this as its self-check.

Popularity model: every user gets the same ranking, by how many positive (4-5 star)
training ratings each movie has. Ties go to the smaller movie ID.

Run from the repo root to see a worked example and the final numbers:
    python -m training.popularity_baseline
"""
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.src.dataset import load_queries

PROCESSED_DIR = str(Path(__file__).resolve().parents[1] / "data_pipeline" / "outputs" / "processed")
K = 10


def compute_popularity_baseline(processed_dir=PROCESSED_DIR, show_example=False):
    """Return (Recall@10, NDCG@10) of the popularity baseline on the validation set."""
    catalog = pd.read_csv(f"{processed_dir}/catalog.csv")
    queries = load_queries(processed_dir, "validation")

    # Movies from most to least popular (popularity_rank 1 = most popular).
    movies_by_popularity = catalog.sort_values("popularity_rank")["item_id"].to_numpy()
    titles = dict(zip(catalog["item_id"], catalog["title"]))

    recalls = []
    ndcgs = []
    printed_example = False

    for i in range(len(queries)):
        targets = set(queries.targets(i).tolist())        # the bundle: correct answers
        already_rated = set(queries.seen_item_ids(i).tolist())

        # Step 1-3: walk down the popularity list, skip movies the user already rated,
        # and keep the first 10.
        top10 = []
        for movie in movies_by_popularity:
            if movie not in already_rated:
                top10.append(movie)
            if len(top10) == K:
                break

        # Step 4: hit = 1 if that movie is in the bundle.
        hits = [1 if movie in targets else 0 for movie in top10]

        # Step 5: Recall@10 = hits / bundle size.
        recall = sum(hits) / len(targets)

        # Step 6: NDCG@10 = DCG / IDCG.
        #   DCG:  each hit at rank r adds 1 / log2(r + 1)
        #   IDCG: the best possible DCG = hits in all of the first min(10, bundle size) ranks
        dcg = sum(hit / np.log2(rank + 1) for rank, hit in enumerate(hits, start=1))
        idcg = sum(1 / np.log2(rank + 1) for rank in range(1, min(K, len(targets)) + 1))
        ndcg = dcg / idcg

        recalls.append(recall)
        ndcgs.append(ndcg)

        # Print the full working for the first query that has at least one hit.
        if show_example and sum(hits) > 0 and not printed_example:
            printed_example = True
            print(f"Example: query {i} (user {queries.user_id[i]})")
            print(f"  bundle size = {len(targets)}, already rated = {len(already_rated)}")
            for rank, (movie, hit) in enumerate(zip(top10, hits), start=1):
                print(f"  rank {rank:2d}  {'HIT ' if hit else '    '} {titles[movie]}")
            print(f"  Recall@10 = {sum(hits)} / {len(targets)} = {recall:.4f}")
            print(f"  NDCG@10   = {dcg:.4f} / {idcg:.4f} = {ndcg:.4f}\n")

    # Step 7: average over all queries.
    return float(np.mean(recalls)), float(np.mean(ndcgs))


if __name__ == "__main__":
    recall, ndcg = compute_popularity_baseline(show_example=True)
    print("All validation queries:")
    print(f"  Recall@10 = {recall:.4f}")
    print(f"  NDCG@10   = {ndcg:.4f}")
