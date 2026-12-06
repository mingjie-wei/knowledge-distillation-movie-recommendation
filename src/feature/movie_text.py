"""Title tokens; the terminal release year is excluded."""

import re
import numpy as np


def tokens(title):
    return re.findall(r"[a-z0-9]+", re.sub(r"\s*\(\d{4}\)\s*$", "", title).lower())


def fit(catalog):
    n = len(catalog)
    word_lists = [tokens(t) for t in catalog.title]
    vocab = {
        t: i + 1 for i, t in enumerate(sorted({t for ts in word_lists for t in ts}))
    }
    text = np.zeros((n + 1, max(map(len, word_lists))), np.int64)
    for i, ts in enumerate(word_lists, 1):
        text[i, : len(ts)] = [vocab[t] for t in ts]
    return {"text": text}, dict(title_vocabulary=vocab, vocab_size=len(vocab) + 1)
