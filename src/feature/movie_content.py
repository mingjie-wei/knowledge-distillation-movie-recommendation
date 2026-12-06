"""Genres and release-year features fitted on the frozen training catalog."""

import numpy as np
import pandas as pd


def fit(catalog):
    n = len(catalog)
    genres = sorted({g for s in catalog.genres for g in s.split("|")})
    genre = np.zeros((n + 1, len(genres)), np.float32)
    for row in catalog.itertuples():
        for g in row.genres.split("|"):
            genre[row.item_id, genres.index(g)] = 1
    years = pd.to_numeric(
        catalog.title.str.extract(r"\((\d{4})\)\s*$")[0], errors="coerce"
    )
    mean, std = float(years.mean()), float(years.std())
    if not np.isfinite(mean):
        mean = 0.0
    if not np.isfinite(std) or std == 0:
        std = 1.0
    year = np.zeros((n + 1, 2), np.float32)
    year[1:, 0] = ((years.fillna(mean) - mean) / std).to_numpy()
    year[1:, 1] = years.isna().to_numpy()
    return {"genre": genre, "year": year}, dict(
        genres=genres, year_mean=mean, year_std=std
    )
