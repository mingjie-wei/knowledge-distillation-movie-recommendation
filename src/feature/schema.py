"""Stable feature layout and artifact identity."""

import hashlib
import json

GROUPS = ("content", "profile", "text", "location", "context")
L = 50
PACKED_WIDTH = 5 * L + 4


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(schema):
    fields = {
        k: v
        for k, v in schema.items()
        if k not in ("feature_id", "feature_arrays_sha256", "test_sha256")
    }
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def require(condition, message):
    """Check artifact invariants even when Python assertions are disabled."""
    if not condition:
        raise ValueError(message)
