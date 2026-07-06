"""Stage 1 gate — the split must be time-based and leakage-free.

The single most common recsys bug is a random train/test split, which leaks
future information into training. These tests assert the split is a proper
per-user *leave-last-interaction-out by timestamp* split.

Run: pytest tests/test_split_leakage.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config
import data


# ---------------------------------------------------------------------------
# unit-level: split logic on a synthetic, fully-controlled table
# ---------------------------------------------------------------------------
def _toy_interactions():
    # user u1: 4 interactions strictly increasing in time
    # user u2: 3 interactions strictly increasing
    # user u3: 2 interactions (cold-start -> excluded from eval)
    rows = [
        ("u1", "a", 10, 5.0),
        ("u1", "b", 20, 4.0),
        ("u1", "c", 30, 3.0),
        ("u1", "d", 40, 5.0),
        ("u2", "a", 15, 2.0),
        ("u2", "e", 25, 4.0),
        ("u2", "f", 35, 5.0),
        ("u3", "a", 5, 1.0),
        ("u3", "b", 8, 2.0),
    ]
    return pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp", "rating"])


def test_split_is_leave_last_out_by_time():
    train, val, test = data.split_leave_last_out(_toy_interactions())

    # test = last interaction per eligible user
    test_map = dict(zip(test.user_id, test.item_id))
    assert test_map == {"u1": "d", "u2": "f"}
    # val = second-to-last
    val_map = dict(zip(val.user_id, val.item_id))
    assert val_map == {"u1": "c", "u2": "e"}
    # u3 (2 interactions) is never an eval target
    assert "u3" not in set(test.user_id)
    assert "u3" not in set(val.user_id)


def test_no_test_timestamp_leaks_into_train():
    """Core leakage assertion: every test timestamp is strictly greater than
    that user's max training timestamp."""
    train, val, test = data.split_leave_last_out(_toy_interactions())
    max_train_ts = train.groupby("user_id").timestamp.max().to_dict()
    for _, row in test.iterrows():
        assert row.timestamp > max_train_ts[row.user_id], (
            f"LEAKAGE: test ts {row.timestamp} <= max train ts "
            f"{max_train_ts[row.user_id]} for {row.user_id}"
        )


def test_val_also_precedes_test_and_follows_train():
    train, val, test = data.split_leave_last_out(_toy_interactions())
    max_train_ts = train.groupby("user_id").timestamp.max().to_dict()
    val_map = dict(zip(val.user_id, val.timestamp))
    test_map = dict(zip(test.user_id, test.timestamp))
    for u in val_map:
        assert val_map[u] > max_train_ts[u]
        assert test_map[u] > val_map[u]


def test_boundary_timestamp_ties_are_dropped_from_eval():
    """If the last interaction ties in time with an earlier one, the ordering
    is ambiguous — that user must not appear in the eval sets."""
    rows = [
        ("u1", "a", 10, 5.0),
        ("u1", "b", 40, 4.0),  # tie with the last
        ("u1", "c", 30, 3.0),
        ("u1", "d", 40, 5.0),  # last == same ts as 'b'
    ]
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp", "rating"])
    train, val, test = data.split_leave_last_out(df)
    assert "u1" not in set(test.user_id)


# ---------------------------------------------------------------------------
# integration-level: run against the real cached split if it exists
# ---------------------------------------------------------------------------
_have_real_split = all(
    p.exists() for p in (config.TRAIN_PARQUET, config.VAL_PARQUET, config.TEST_PARQUET)
)
real_split = pytest.mark.skipif(
    not _have_real_split, reason="cached split not built yet (run `python data.py`)"
)


@real_split
def test_real_split_no_leakage():
    train, val, test = data.load_splits()
    max_train_ts = train.groupby("user_id").timestamp.max()
    merged = test.merge(
        max_train_ts.rename("max_train_ts"), left_on="user_id", right_index=True, how="left"
    )
    # every eval user must have training history and a strictly-later test ts
    assert merged.max_train_ts.notna().all(), "test user with no training history"
    violations = merged[merged.timestamp <= merged.max_train_ts]
    assert len(violations) == 0, f"{len(violations)} leaking test rows"


@real_split
def test_real_split_no_coldstart_users_in_test():
    """No test user may have fewer than MIN_USER_INTERACTIONS total interactions."""
    interactions = pd.read_parquet(config.INTERACTIONS_PARQUET)
    counts = interactions.groupby("user_id").size()
    _, _, test = data.load_splits()
    test_user_counts = counts.reindex(test.user_id.unique())
    assert test_user_counts.notna().all()
    assert (test_user_counts >= config.MIN_USER_INTERACTIONS).all(), (
        "cold-start user (< %d interactions) leaked into test set"
        % config.MIN_USER_INTERACTIONS
    )


@real_split
def test_real_split_one_test_row_per_user():
    _, val, test = data.load_splits()
    assert test.groupby("user_id").size().max() == 1
    assert val.groupby("user_id").size().max() == 1
