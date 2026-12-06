"""Exact ZIP categories; no numerical distances or inferred geography."""

MIN_USERS = 5


def fit(users):
    counts = users.zip_code.astype(str).value_counts()
    known = sorted(counts[counts >= MIN_USERS].index)
    return {v: i + 2 for i, v in enumerate(known)}, sorted(
        set(counts.index) - set(known)
    )


def transform(values, mapping, rare):
    values = values.astype(str)
    encoded = values.map(mapping).fillna(0).astype(int)
    return encoded.where(~values.isin(rare), 1)
