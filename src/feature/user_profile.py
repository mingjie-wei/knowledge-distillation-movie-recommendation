"""Training-user category vocabularies with explicit unknown values."""

import numpy as np
from src.feature import location

FIELDS = ["age", "occupation", "gender", "zip_code"]


def fit(users, training_ids):
    fitted = users[users.user_id.isin(training_ids)]
    mappings = {}
    for field in FIELDS[:3]:
        mappings[field] = {
            v: i + 1 for i, v in enumerate(sorted(fitted[field].astype(str).unique()))
        }
    mappings["zip_code"], rare = location.fit(fitted)
    sizes = [
        max(mappings[f].values(), default=(1 if f == "zip_code" else 0)) + 1
        for f in FIELDS
    ]
    return dict(
        profile_mappings=mappings,
        profile_sizes=sizes,
        rare_training_zips=rare,
        zip_min_training_users=location.MIN_USERS,
    )


def transform(users, schema):
    table = np.zeros((int(users.user_id.max()) + 1, 4), np.int64)
    for j, field in enumerate(FIELDS):
        if field == "zip_code":
            values = location.transform(
                users[field],
                schema["profile_mappings"][field],
                schema["rare_training_zips"],
            )
        else:
            values = (
                users[field]
                .astype(str)
                .map(schema["profile_mappings"][field])
                .fillna(0)
                .astype(int)
            )
        table[users.user_id.to_numpy(), j] = values
    return table
