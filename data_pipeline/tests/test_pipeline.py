"""Synthetic edge-case tests. Expected values are worked out by hand in the comments.

Base dataset (train_cut=1000, val_cut=2000; windows L=2 and L=3):

user 1  t=100  m10 r5, m20 r4, m30 r2(low)
        t=200  m40 r5, m50 r4            <- simultaneous target group
        t=300  m60 r5
        t=400  m70 r1(low only)
        t=1500 m80 r5 (out of catalog), m90 r3 (out of catalog)   <- validation, no eligible target
        t=1600 m100 r4, m110 r5, m140 r2  <- first eligible validation group
        t=1700 m120 r5
        t=2500 m130 r5                    <- test target
user 2  t=50   m30 m70 m100 m110 m120 m130 m140 (all positive; single group = context only)
user 3  t=100 m10 r5, t=200 m20 r5, t=300 m40 r4, t=1500 m60 r5   (3 train positives)

Catalog (raw id -> item id): 10->1 20->2 30->3 40->4 50->5 60->6 70->7 100->8 110->9
120->10 130->11 140->12; N = 12. m80, m90 are out of catalog.
"""
import math

import numpy as np
import pandas as pd
import pytest

from conftest import frame
from src import dataset as ds
from src.candidate_mask import SeenIndex, exclusion_mask
from src.preprocessing import (Config, assign_split, build_catalog, chronological_cutoffs,
                               nearest_rank)

ROWS = [
    (1, 10, 5, 100), (1, 20, 4, 100), (1, 30, 2, 100),
    (1, 40, 5, 200), (1, 50, 4, 200),
    (1, 60, 5, 300),
    (1, 70, 1, 400),
    (1, 80, 5, 1500), (1, 90, 3, 1500),
    (1, 100, 4, 1600), (1, 110, 5, 1600), (1, 140, 2, 1600),
    (1, 120, 5, 1700),
    (1, 130, 5, 2500),
    *[(2, m, 5, 50) for m in (30, 70, 100, 110, 120, 130, 140)],
    (3, 10, 5, 100), (3, 20, 5, 200), (3, 40, 4, 300), (3, 60, 5, 1500),
]
ITEM = {10: 1, 20: 2, 30: 3, 40: 4, 50: 5, 60: 6, 70: 7, 100: 8, 110: 9, 120: 10, 130: 11, 140: 12}


@pytest.fixture
def res(build):
    return build(ROWS, train_cut=1000, val_cut=2000)


def train_rows(res):
    tr = res["train"]
    return {(int(u), int(t)): i for i, (u, t) in enumerate(zip(tr["user_id"], tr["target_timestamp"]))}


def targets(d, i):
    return d["target_item_ids"][d["target_offsets"][i]:d["target_offsets"][i + 1]].tolist()


# ---- split -------------------------------------------------------------------------------------
def test_nearest_rank_is_exact():
    assert nearest_rank("0.70", 10) == 7          # float 0.7 * 10 = 7.000000000000001 would give 8
    assert nearest_rank("0.80", 1_000_209) == math.ceil(800_167.2)


def test_global_split_keeps_cutoff_ties_in_earlier_partition():
    ts = [1, 2, 3, 4, 5, 6, 7, 7, 7, 9]           # 80th pct rank 8 -> ts 7; 90th rank 9 -> ts 7
    train_cut, val_cut = chronological_cutoffs(ts)
    assert (train_cut, val_cut) == (7, 7)
    split = assign_split(ts, train_cut, val_cut)
    assert split.tolist() == ["train"] * 9 + ["test"]  # all three ts=7 records stay in train
    assert (split == "validation").sum() == 0


def test_cutoffs_use_all_ratings_not_only_positives():
    # Low ratings late in time shift the cutoff even though they are not positives.
    rows = [(1, m, 5, t) for m, t in zip(range(1, 6), range(1, 6))] + \
           [(2, m, 1, t) for m, t in zip(range(6, 11), range(6, 11))]
    train_cut, val_cut = chronological_cutoffs(frame(rows)["timestamp"])
    assert (train_cut, val_cut) == (8, 9)


# ---- catalog ---------------------------------------------------------------------------------------
def test_catalog_mapping_padding_and_out_of_catalog(res):
    cat = res["catalog"]
    assert dict(zip(cat["movie_id"], cat["item_id"])) == ITEM
    assert cat["item_id"].tolist() == list(range(1, 13))       # contiguous, 0 reserved
    lut = res["lookup"]
    assert lut[80] == 0 and lut[90] == 0                         # held-out-only / low-only movies
    assert 0 not in set(cat["item_id"])


def test_head_cohort_tie_break_by_raw_movie_id():
    # 6 movies -> head = ceil(1.2) = 2. Counts: 50:3, 7:2, 9:2, 3:1, 4:1, 8:1. Tie 7 vs 9 -> 7.
    rows = [(u, 50, 5, 1) for u in (1, 2, 3)] + [(u, 9, 5, 1) for u in (1, 2)] + \
           [(u, 7, 4, 1) for u in (1, 2)] + [(1, 3, 5, 1), (1, 4, 5, 1), (1, 8, 5, 1), (4, 99, 5, 9)]
    cat = build_catalog(frame(rows), train_cut=5, cfg=Config())
    assert set(cat.loc[cat["cohort"] == "head", "movie_id"]) == {50, 7}
    assert 99 not in set(cat["movie_id"])                        # positive only after train_cut
    assert cat.set_index("movie_id")["popularity_rank"].to_dict() == {50: 1, 7: 2, 9: 3, 3: 4, 4: 5, 8: 6}


# ---- training examples ---------------------------------------------------------------------------
def test_simultaneous_targets_strict_history_and_ties(res):
    tr, idx = res["train"], train_rows(res)
    assert set(idx) == {(1, 200), (1, 300), (3, 200), (3, 300)}  # first group = context only
    i = idx[(1, 200)]
    assert sorted(targets(tr, i)) == [ITEM[40], ITEM[50]]        # one example, both targets
    assert tr["history_L3"][i].tolist() == [0, ITEM[10], ITEM[20]]
    assert tr["history_timestamps_L3"][i].tolist() == [0, 100, 100]   # tie visible
    j = idx[(1, 300)]
    assert targets(tr, j) == [ITEM[60]]
    assert tr["history_L3"][j].tolist() == [ITEM[20], ITEM[40], ITEM[50]]
    # A simultaneous target never appears in another target's input history.
    for k in range(len(tr["sample_id"])):
        hist_ts = tr["history_timestamps_L3"][k]
        assert np.all((hist_ts < tr["target_timestamp"][k]) | (tr["history_L3"][k] == 0))
        assert not set(targets(tr, k)) & set(tr["history_L3"][k].tolist())


def test_low_rated_items_never_enter_inputs_or_targets(res):
    tr = res["train"]
    used = set(tr["history_L3"].ravel().tolist()) | set(tr["target_item_ids"].tolist())
    assert ITEM[30] not in used and ITEM[70] not in used  # user 1 rated them 2 and 1 stars
    # user 1 t=400 (low ratings only) creates no example
    assert (1, 400) not in train_rows(res)


def test_training_examples_contain_no_heldout_interactions(res):
    tr = res["train"]
    assert tr["target_timestamp"].max() <= 1000
    assert tr["history_timestamps_L3"].max() <= 1000
    assert ITEM[100] not in tr["history_L3"][train_rows(res)[(1, 300)]]


def test_minimum_five_rule_not_applied_to_training(res):
    assert (3, 200) in train_rows(res) and (3, 300) in train_rows(res)   # user 3 has 3 positives


def test_variants_aligned_and_truncation(res):
    tr = res["train"]
    assert np.array_equal(tr["history_L2"], tr["history_L3"][:, -2:])
    i = train_rows(res)[(1, 300)]
    assert tr["history_length_full"][i] == 4                         # uncapped
    assert tr["input_length_L2"][i] == 2 and tr["input_length_L3"][i] == 3


# ---- candidate exclusion -------------------------------------------------------------------------
def test_mask_helper_convention_and_application():
    mask = exclusion_mask([2, 5], catalog_size=5)
    assert mask.tolist() == [True, False, True, False, False, True]   # True = exclude, 0 = padding
    scores = np.arange(6, dtype=float)
    scores[mask] = -np.inf
    assert np.argmax(scores) == 4
    with pytest.raises(ValueError):
        exclusion_mask([6], catalog_size=5)


def test_seen_before_is_strict_and_ignores_future(res):
    si = res["seen_index"]
    assert si.seen_before(1, 100).tolist() == []                      # nothing strictly before
    assert si.seen_before(1, 101).tolist() == [1, 2, 3]               # includes low-rated m30
    before_1600 = si.seen_before(1, 1600).tolist()
    assert before_1600 == [1, 2, 3, 4, 5, 6, 7]
    assert ITEM[140] not in before_1600 and ITEM[120] not in before_1600   # at t / after t
    assert si.seen_movies_before(1, 1600).tolist() == [10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert si.seen_before(999, 10**9).tolist() == []                  # unknown user
    m = si.exclusion_mask(1, 1600)
    assert m.shape == (13,) and m[0] and m[1:8].all() and not m[8:].any()
    batch = si.exclusion_mask_batch([1, 3], [1600, 300])
    assert np.array_equal(batch[0], m) and batch[1].nonzero()[0].tolist() == [0, 1, 2]


def test_seen_index_update_rebuilds_without_mutating(res):
    si = res["seen_index"]
    new = pd.DataFrame({"user_id": [1, 7], "movie_id": [50_000, 10],   # unseen movie, new user
                        "rating": [5, 4], "timestamp": [3000, 3000]})
    si2 = si.with_ratings(new)
    assert si2.seen_movies_before(1, 3001)[-1] == 50_000             # out-of-catalog raw history kept
    assert 50_000 not in si2.seen_before(1, 3001)                     # but no mask position
    assert si2.seen_before(7, 3001).tolist() == [ITEM[10]]            # new user
    assert si.seen_before(7, 3001).tolist() == []                     # original unchanged
    assert si2.seen_before(1, 3000).tolist() == si.seen_before(1, 3000).tolist()


# ---- evaluation queries --------------------------------------------------------------------------
def _query(res, split, user):
    q = res[split]
    k = q["user_id"].tolist().index(user)
    o, so, mo = q["target_offsets"], q["seen_offsets"], q["seen_movie_offsets"]
    return {"t": int(q["target_timestamp"][k]), "targets": q["target_item_ids"][o[k]:o[k + 1]].tolist(),
            "seen": q["seen_item_ids"][so[k]:so[k + 1]].tolist(),
            "seen_raw": q["seen_movie_ids_raw"][mo[k]:mo[k + 1]].tolist(),
            "h2": q["history_L2"][k].tolist(), "h3": q["history_L3"][k].tolist(),
            "full": int(q["history_length_full"][k]), "cand": int(q["candidate_count"][k])}


def test_validation_query_skips_out_of_catalog_group_and_masks_completely(res):
    q = res["validation"]
    assert q["user_id"].tolist() == [1]                     # user 3 has < 5 training positives
    v = _query(res, "validation", 1)
    assert v["t"] == 1600                                   # t=1500 only had out-of-catalog positives
    assert v["targets"] == [ITEM[100], ITEM[110]]           # low-rated m140 at t is not a target
    assert v["h3"] == [ITEM[40], ITEM[50], ITEM[60]] and v["full"] == 5
    # Exclusion is complete (7 items) though the L=2 input holds 2; low-rated and
    # out-of-catalog earlier ratings are excluded / recorded; m140 rated AT t is not excluded.
    assert v["seen"] == [1, 2, 3, 4, 5, 6, 7]
    assert v["seen_raw"] == [10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert v["cand"] == 12 - 7
    assert not set(v["seen"]) & set(v["targets"])
    assert res["funnels"]["validation"]["excluded_fewer_than_min_train_positives"] == 1


def test_test_history_includes_validation_positives(res):
    t = _query(res, "test", 1)
    assert t["t"] == 2500 and t["targets"] == [ITEM[130]]
    assert t["full"] == 8                                   # 5 train + 100, 110, 120 (m80 out of catalog)
    assert t["h3"] == [ITEM[100], ITEM[110], ITEM[120]]
    assert t["seen"] == [i for i in range(1, 13) if i != ITEM[130]] and t["cand"] == 1


def test_eligibility_uses_training_positives_only(build):
    # User 1 has 4 training positives and many validation positives -> not eligible.
    rows = [(1, m, 5, 10 + m) for m in (1, 2, 3, 4)] + [(1, m, 5, 2000 + m) for m in (5, 6, 7)] + \
           [(2, m, 5, 1) for m in (5, 6, 7)]
    r = build(rows, train_cut=100, val_cut=10_000)
    assert len(r["validation"]["query_id"]) == 0
    r2 = build(rows, train_cut=100, val_cut=10_000, min_train_positives=4)
    assert r2["validation"]["user_id"].tolist() == [1]
    assert _query(r2, "validation", 1)["t"] == 2005         # first eligible group only


# ---- persistence ---------------------------------------------------------------------------------
def test_save_and_load_round_trip(res, tmp_path):
    N = len(res["catalog"])
    for L in (2, 3):
        ds.save_training(res["train"], L, tmp_path, N)
    for s in ("validation", "test"):
        ds.save_queries(res[s], s, tmp_path, N, (2, 3))
    res["seen_index"].save(tmp_path / ds.SEEN_INDEX_FILE)
    tr = ds.load_training(tmp_path, L=3)
    i = train_rows(res)[(1, 200)]
    ex = tr.example(i)
    assert ex["targets"].tolist() == [ITEM[40], ITEM[50]] and ex["history_length_full"] == 2
    b = tr.batch([i, train_rows(res)[(1, 300)]])
    assert b["targets"].tolist() == [[4, 5], [6, 0]] and b["target_size"].tolist() == [2, 1]
    vq = ds.load_queries(tmp_path, "validation")
    assert vq.query(0, L=2)["history"].tolist() == [ITEM[50], ITEM[60]]
    assert vq.exclusion_mask(0).sum() == 1 + 7
    si = SeenIndex.load(tmp_path / ds.SEEN_INDEX_FILE)
    assert si.seen_before(1, 1600).tolist() == res["seen_index"].seen_before(1, 1600).tolist()
