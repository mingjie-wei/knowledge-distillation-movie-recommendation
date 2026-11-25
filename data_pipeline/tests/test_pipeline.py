"""Synthetic edge-case tests for the hourly protocol. Expected values are worked out by hand.

Times are written as at(hour, seconds). Raw cutoffs: train 99:30:00, validation 199:00:10, so
train_end_exclusive = 100:00:00 and validation_end_exclusive = 200:00:00.

user 1  h10  m10 r5 @:00:05, m30 r2 @:30:00, m20 r4 @:59:59      <- one hour, context only
        h11  m40 r5 @:00:00 (exact boundary), m70 r1 @:30:00, m50 r4 @:45:00   <- one target set
        h12  m60 r5 @:10:00
        h13  m150 r1 (low only, out of catalog)          <- no example
        h150 m80 r5, m90 r3 (both out of catalog)        <- validation, no eligible target
        h160 m140 r2 @:00:05, m100 r4 @:00:10, m110 r5 @:50:00   <- first eligible validation hour
        h170 m120 r5
        h250 m130 r5                                     <- test
user 2  h1   m30 m70 m100 m110 m120 m130 m140 (all r5; single hour = context only)
user 3  h10 m10 r5, h11 m20 r5, h12 m40 r4, h150 m60 r5   (3 positive training ratings)
user 4  h5 m10 r5, h10 m20 r5 @:00:30                      (same hour as user 1, separate group)
user 5  h99 m50 r5 @:59:59 (after raw cut, same hour -> train), h100 m60 r5 @:00:00 (validation)

Catalog (raw -> item): 10->1 20->2 30->3 40->4 50->5 60->6 70->7 100->8 110->9 120->10
130->11 140->12; N = 12. m80, m90, m150 are out of catalog.
"""
import math

import numpy as np
import pandas as pd
import pytest

from conftest import H, at, frame
from src import dataset as ds
from src.candidate_mask import SeenIndex, exclusion_mask
from src.preprocessing import (Config, assign_split, bucket_end_exclusive, build_catalog,
                               chronological_cutoffs, group_start, nearest_rank, split_boundaries)

ROWS = [
    (1, 10, 5, at(10, 5)), (1, 30, 2, at(10, 1800)), (1, 20, 4, at(10, 3599)),
    (1, 40, 5, at(11, 0)), (1, 70, 1, at(11, 1800)), (1, 50, 4, at(11, 2700)),
    (1, 60, 5, at(12, 600)),
    (1, 150, 1, at(13, 0)),
    (1, 80, 5, at(150, 0)), (1, 90, 3, at(150, 60)),
    (1, 140, 2, at(160, 5)), (1, 100, 4, at(160, 10)), (1, 110, 5, at(160, 3000)),
    (1, 120, 5, at(170, 0)),
    (1, 130, 5, at(250, 0)),
    *[(2, m, 5, at(1, 0)) for m in (30, 70, 100, 110, 120, 130, 140)],
    (3, 10, 5, at(10, 0)), (3, 20, 5, at(11, 0)), (3, 40, 4, at(12, 0)), (3, 60, 5, at(150, 0)),
    (4, 10, 5, at(5, 0)), (4, 20, 5, at(10, 30)),
    (5, 50, 5, at(99, 3599)), (5, 60, 5, at(100, 0)),
]
RAW_CUTS = (at(99, 1800), at(199, 10))
ITEM = {10: 1, 20: 2, 30: 3, 40: 4, 50: 5, 60: 6, 70: 7, 100: 8, 110: 9, 120: 10, 130: 11, 140: 12}


@pytest.fixture
def res(build):
    return build(ROWS, *RAW_CUTS)


def train_rows(res):
    tr = res["train"]
    return {(int(u), int(h)): i for i, (u, h) in enumerate(zip(tr["user_id"], tr["hour_start"]))}


def targets(d, i):
    return d["target_item_ids"][d["target_offsets"][i]:d["target_offsets"][i + 1]].tolist()


# ---- grouping and split ------------------------------------------------------------------------
def test_group_start_is_fixed_utc_hour():
    assert group_start([at(10, 0), at(10, 3599), at(11, 0)]).tolist() == [at(10), at(10), at(11)]
    assert bucket_end_exclusive(at(10, 0)) == at(11)           # cut exactly on an hour start
    assert bucket_end_exclusive(at(10, 3599)) == at(11)
    assert bucket_end_exclusive(at(10, 59), group_seconds=1) == at(10, 60)   # legacy: t <= cut


def test_nearest_rank_is_exact():
    assert nearest_rank("0.70", 10) == 7          # float 0.7 * 10 = 7.000000000000001 would give 8
    assert nearest_rank("0.80", 1_000_209) == math.ceil(800_167.2)


def test_split_boundaries_keep_complete_hours(res):
    b = res["bounds"]
    assert (b["raw_train_cut"], b["raw_validation_cut"]) == RAW_CUTS
    assert (b["train_end_exclusive"], b["validation_end_exclusive"]) == (at(100), at(200))
    r = res["ratings"]
    split = dict(zip(zip(r["user_id"], r["movie_id"]), r["split"]))
    assert split[(5, 50)] == "train"           # 99:59:59 is after the raw cut but in the same hour
    assert split[(5, 60)] == "validation"      # 100:00:00 starts the next partition
    assert split[(1, 130)] == "test"
    # Every hour belongs to exactly one partition.
    assert r.groupby("hour_start")["split"].nunique().max() == 1


def test_raw_cutoffs_use_all_ratings_and_ties_stay_together():
    ts = [1, 2, 3, 4, 5, 6, 7, 7, 7, 9]           # 80th pct rank 8 -> ts 7; 90th rank 9 -> ts 7
    assert chronological_cutoffs(ts) == (7, 7)
    # Low ratings late in time shift the cutoff even though they are not positives.
    rows = [(1, m, 5, t) for m, t in zip(range(1, 6), range(1, 6))] + \
           [(2, m, 1, t) for m, t in zip(range(6, 11), range(6, 11))]
    assert chronological_cutoffs(frame(rows)["timestamp"]) == (8, 9)
    b = split_boundaries([at(3, 10)] * 8 + [at(3, 3000), at(4, 0)], Config())
    assert (b["train_end_exclusive"], b["validation_end_exclusive"]) == (at(4), at(4))
    assert assign_split([at(3, 3000), at(4, 0)], at(4), at(4)).tolist() == ["train", "test"]


# ---- catalog ---------------------------------------------------------------------------------------
def test_catalog_mapping_padding_and_out_of_catalog(res):
    cat = res["catalog"]
    assert dict(zip(cat["movie_id"], cat["item_id"])) == ITEM
    assert cat["item_id"].tolist() == list(range(1, 13))       # contiguous, 0 reserved
    lut = res["lookup"]
    assert lut[80] == 0 and lut[90] == 0 and lut[150] == 0


def test_head_cohort_tie_break_by_raw_movie_id():
    # 6 movies -> head = ceil(1.2) = 2. Counts: 50:3, 7:2, 9:2, 3:1, 4:1, 8:1. Tie 7 vs 9 -> 7.
    rows = [(u, 50, 5, 1) for u in (1, 2, 3)] + [(u, 9, 5, 1) for u in (1, 2)] + \
           [(u, 7, 4, 1) for u in (1, 2)] + [(1, 3, 5, 1), (1, 4, 5, 1), (1, 8, 5, 1), (4, 99, 5, 9)]
    cat = build_catalog(frame(rows), train_end_exclusive=5, cfg=Config())
    assert set(cat.loc[cat["cohort"] == "head", "movie_id"]) == {50, 7}
    assert 99 not in set(cat["movie_id"])
    assert cat.set_index("movie_id")["popularity_rank"].to_dict() == {50: 1, 7: 2, 9: 3, 3: 4, 4: 5, 8: 6}


# ---- training examples ---------------------------------------------------------------------------
def test_same_hour_different_seconds_is_one_target_group(res):
    tr, idx = res["train"], train_rows(res)
    assert set(idx) == {(1, at(11)), (1, at(12)), (3, at(11)), (3, at(12)), (4, at(10))}
    i = idx[(1, at(11))]
    assert targets(tr, i) == [ITEM[40], ITEM[50]]                 # 11:00:00 and 11:45:00 together
    ev_ts = tr["target_event_timestamps"][tr["target_offsets"][i]:tr["target_offsets"][i + 1]]
    assert sorted(ev_ts.tolist()) == [at(11, 0), at(11, 2700)]    # raw times kept for audit
    assert tr["target_timestamp"][i] == tr["hour_start"][i] == at(11)   # predicted at hour start
    # Hour 10 (00:05, 30:00, 59:59) was one context group, never split into examples.
    assert (1, at(10)) not in idx


def test_exact_hour_boundary_starts_new_group(res):
    tr, i = res["train"], train_rows(res)[(1, at(11))]
    # m20 at 10:59:59 is history; m40 at 11:00:00 is a target of the next hour.
    assert tr["history_L3"][i].tolist() == [0, ITEM[10], ITEM[20]]
    assert tr["history_timestamps_L3"][i].tolist() == [0, at(10, 5), at(10, 3599)]   # raw times
    assert tr["history_hour_start_L3"][i].tolist() == [0, at(10), at(10)]           # hour groups


def test_within_hour_order_is_by_movie_id_not_raw_time(build):
    rows = [(1, 9, 5, at(0, 10)), (1, 2, 5, at(0, 50)), (1, 5, 5, at(1, 0))]
    r = build(rows, at(5), at(6), lengths=(2,), min_train_positives=1)
    tr = r["train"]
    assert tr["history_L2"][0].tolist() == [1, 3]                  # movie 2 before movie 9
    assert tr["history_timestamps_L2"][0].tolist() == [at(0, 50), at(0, 10)]   # not monotone


def test_different_users_same_hour_stay_separate(res):
    tr, idx = res["train"], train_rows(res)
    i = idx[(4, at(10))]
    assert targets(tr, i) == [ITEM[20]] and tr["history_L3"][i].tolist() == [0, 0, ITEM[10]]
    assert tr["user_id"][i] == 4


def test_no_same_hour_target_or_low_rating_in_own_history_or_exclusions(res):
    tr, si = res["train"], res["seen_index"]
    for k in range(len(tr["sample_id"])):
        h = tr["hour_start"][k]
        nonpad = tr["history_L3"][k] > 0
        assert np.all(tr["history_timestamps_L3"][k][nonpad] < h)
        assert not set(targets(tr, k)) & set(tr["history_L3"][k].tolist())
    # m70 (1 star) is rated at 11:30 in the target hour: not excluded at 11:00, excluded at 12:00.
    assert si.seen_before(1, at(11)).tolist() == [1, 2, 3]
    assert ITEM[70] in si.seen_before(1, at(12))


def test_low_rated_items_never_enter_inputs_or_targets(res):
    tr = res["train"]
    used = set(tr["history_L3"].ravel().tolist()) | set(tr["target_item_ids"].tolist())
    assert ITEM[30] not in used and ITEM[70] not in used
    assert (1, at(13)) not in train_rows(res)                    # low-only hour creates no example


def test_training_examples_contain_no_heldout_interactions(res):
    tr = res["train"]
    assert tr["target_event_timestamps"].max() < at(100)
    assert tr["history_timestamps_L3"].max() < at(100)
    assert (5, at(99)) not in train_rows(res)                    # user 5 has one training hour


def test_minimum_five_rule_not_applied_to_training(res):
    assert (3, at(11)) in train_rows(res) and (3, at(12)) in train_rows(res)


def test_variants_aligned_and_truncation(res):
    tr = res["train"]
    for k in ("history", "history_timestamps", "history_hour_start"):
        assert np.array_equal(tr[f"{k}_L2"], tr[f"{k}_L3"][:, -2:])
    i = train_rows(res)[(1, at(12))]
    assert tr["history_length_full"][i] == 4                      # items, not hours
    assert tr["input_length_L2"][i] == 2 and tr["input_length_L3"][i] == 3


def test_legacy_second_level_mode_splits_the_hour(build):
    r = build(ROWS, *RAW_CUTS, group_seconds=1)
    keys = {(int(u), int(t)) for u, t in zip(r["train"]["user_id"], r["train"]["target_timestamp"])}
    assert (1, at(11, 0)) in keys and (1, at(11, 2700)) in keys  # separate exact-second targets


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
    assert si.seen_before(1, at(10)).tolist() == []
    before_160 = si.seen_before(1, at(160)).tolist()
    assert before_160 == [1, 2, 3, 4, 5, 6, 7]
    assert ITEM[140] not in before_160 and ITEM[120] not in before_160
    assert si.seen_movies_before(1, at(160)).tolist() == [10, 20, 30, 40, 50, 60, 70, 80, 90, 150]
    assert si.seen_before(999, 10**9).tolist() == []
    m = si.exclusion_mask(1, at(160))
    assert m.shape == (13,) and m[0] and m[1:8].all() and not m[8:].any()
    batch = si.exclusion_mask_batch([1, 3], [at(160), at(12)])
    assert np.array_equal(batch[0], m) and batch[1].nonzero()[0].tolist() == [0, 1, 2]


def test_seen_index_update_rebuilds_without_mutating(res):
    si = res["seen_index"]
    new = pd.DataFrame({"user_id": [1, 7], "movie_id": [50_000, 10], "rating": [5, 4],
                        "timestamp": [at(300), at(300)]})
    si2 = si.with_ratings(new)
    assert si2.seen_movies_before(1, at(301))[-1] == 50_000
    assert 50_000 not in si2.seen_before(1, at(301))
    assert si2.seen_before(7, at(301)).tolist() == [ITEM[10]]
    assert si.seen_before(7, at(301)).tolist() == []
    assert si2.seen_before(1, at(300)).tolist() == si.seen_before(1, at(300)).tolist()


# ---- evaluation queries --------------------------------------------------------------------------
def _query(res, split, user):
    q = res[split]
    k = q["user_id"].tolist().index(user)
    o, so, mo = q["target_offsets"], q["seen_offsets"], q["seen_movie_offsets"]
    return {"h": int(q["hour_start"][k]), "t": int(q["target_timestamp"][k]),
            "targets": q["target_item_ids"][o[k]:o[k + 1]].tolist(),
            "seen": q["seen_item_ids"][so[k]:so[k + 1]].tolist(),
            "seen_raw": q["seen_movie_ids_raw"][mo[k]:mo[k + 1]].tolist(),
            "h3": q["history_L3"][k].tolist(), "full": int(q["history_length_full"][k]),
            "cand": int(q["candidate_count"][k])}


def test_validation_query_hourly_target_and_same_hour_low_rating(res):
    assert res["validation"]["user_id"].tolist() == [1]          # users 3 and 5: < 5 train positives
    v = _query(res, "validation", 1)
    assert v["h"] == v["t"] == at(160)                           # hour 150 had only out-of-catalog
    assert v["targets"] == [ITEM[100], ITEM[110]]                # 00:10 and 50:00 in one set
    # m140 (2 stars at 160:00:05, BEFORE the targets' raw times) is in the target hour:
    # it is neither a target nor excluded.
    assert ITEM[140] not in v["seen"] and ITEM[140] not in v["targets"]
    assert v["h3"] == [ITEM[40], ITEM[50], ITEM[60]] and v["full"] == 5
    assert v["seen"] == [1, 2, 3, 4, 5, 6, 7]                    # complete despite L=2/3 windows
    assert v["seen_raw"] == [10, 20, 30, 40, 50, 60, 70, 80, 90, 150]
    assert v["cand"] == 12 - 7
    assert res["funnels"]["validation"]["excluded_fewer_than_min_train_positives"] == 2


def test_test_history_includes_validation_positives(res):
    t = _query(res, "test", 1)
    assert t["h"] == at(250) and t["targets"] == [ITEM[130]]
    assert t["full"] == 8 and t["h3"] == [ITEM[100], ITEM[110], ITEM[120]]
    assert t["seen"] == [i for i in range(1, 13) if i != ITEM[130]] and t["cand"] == 1


def test_eligibility_counts_training_ratings_not_hours(build):
    # User 1 has 5 positive training ratings in ONE hour -> eligible (5 ratings, 1 hour).
    rows = [(1, m, 5, at(1, m)) for m in (1, 2, 3, 4, 5)] + [(1, 6, 5, at(500))] + \
           [(2, 6, 5, at(2)), (2, 7, 5, at(3))]
    r = build(rows, at(100), at(1000))
    assert r["validation"]["user_id"].tolist() == [1]
    assert len(r["train"]["sample_id"]) == 1                     # user 2 only; user 1 has one hour
    r4 = build(rows[1:], at(100), at(1000))                       # 4 training positives -> ineligible
    assert len(r4["validation"]["query_id"]) == 0


# ---- persistence ---------------------------------------------------------------------------------
def test_save_and_load_round_trip(res, tmp_path):
    N = len(res["catalog"])
    for L in (2, 3):
        ds.save_training(res["train"], L, tmp_path, N)
    for s in ("validation", "test"):
        ds.save_queries(res[s], s, tmp_path, N, (2, 3))
    res["seen_index"].save(tmp_path / ds.SEEN_INDEX_FILE)
    tr = ds.load_training(tmp_path, L=3)
    i = train_rows(res)[(1, at(11))]
    ex = tr.example(i)
    assert ex["targets"].tolist() == [ITEM[40], ITEM[50]] and ex["hour_start"] == at(11)
    assert ex["history_hour_start"].tolist() == [0, at(10), at(10)]
    b = tr.batch([i, train_rows(res)[(1, at(12))]])
    assert b["targets"].tolist() == [[4, 5], [6, 0]] and b["target_size"].tolist() == [2, 1]
    vq = ds.load_queries(tmp_path, "validation")
    q = vq.query(0, L=2)
    assert q["history"].tolist() == [ITEM[50], ITEM[60]] and q["hour_start"] == at(160)
    assert vq.exclusion_mask(0).sum() == 1 + 7
    si = SeenIndex.load(tmp_path / ds.SEEN_INDEX_FILE)
    assert np.array_equal(si.exclusion_mask(1, q["target_timestamp"]), vq.exclusion_mask(0))
