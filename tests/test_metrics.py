"""Stage 2 tests — hand-computed toy cases for every metric."""
from __future__ import annotations

import math

import pytest

import metrics


# ---------------------------------------------------------------------------
# NDCG
# ---------------------------------------------------------------------------
def test_ndcg_perfect_ranking_is_one():
    ranked = ["a", "b", "c", "d"]
    relevant = {"a", "b"}
    assert metrics.ndcg_at_k(ranked, relevant, 10) == pytest.approx(1.0)


def test_ndcg_single_relevant_at_top_is_one():
    assert metrics.ndcg_at_k(["x", "y", "z"], {"x"}, 10) == pytest.approx(1.0)


def test_ndcg_single_relevant_at_rank_two():
    # DCG = 1/log2(3); IDCG = 1/log2(2) = 1  ->  NDCG = 1/log2(3)
    got = metrics.ndcg_at_k(["y", "x", "z"], {"x"}, 10)
    assert got == pytest.approx(1.0 / math.log2(3))


def test_ndcg_relevant_below_k_is_zero():
    # only relevant item sits at rank 3, but k=2 -> not counted
    assert metrics.ndcg_at_k(["a", "b", "x"], {"x"}, 2) == pytest.approx(0.0)


def test_ndcg_no_relevant_items_is_zero():
    assert metrics.ndcg_at_k(["a", "b"], set(), 10) == 0.0


def test_ndcg_worst_placement_is_lowest_but_nonzero_if_present():
    # single relevant item at the very last visible rank within k
    ranked = ["a", "b", "c", "d", "x"]
    best = metrics.ndcg_at_k(["x", "a", "b", "c", "d"], {"x"}, 5)
    worst = metrics.ndcg_at_k(ranked, {"x"}, 5)
    assert best == pytest.approx(1.0)
    assert 0.0 < worst < best


# ---------------------------------------------------------------------------
# Recall
# ---------------------------------------------------------------------------
def test_recall_all_relevant_found():
    assert metrics.recall_at_k(["a", "b", "c"], {"a", "c"}, 3) == pytest.approx(1.0)


def test_recall_partial():
    # 1 of 2 relevant in top-2
    assert metrics.recall_at_k(["a", "x", "b"], {"a", "b"}, 2) == pytest.approx(0.5)


def test_recall_none_found_within_k():
    assert metrics.recall_at_k(["a", "b", "c"], {"z"}, 3) == 0.0


def test_recall_single_relevant_is_zero_or_one():
    assert metrics.recall_at_k(["z", "a"], {"z"}, 1) == pytest.approx(1.0)
    assert metrics.recall_at_k(["a", "z"], {"z"}, 1) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# MAP / Average Precision
# ---------------------------------------------------------------------------
def test_ap_perfect_is_one():
    assert metrics.average_precision_at_k(["a", "b", "c"], {"a", "b"}, 10) == pytest.approx(1.0)


def test_ap_single_relevant_at_rank_two():
    # precision at the hit (rank 2) = 1/2, denom = 1 -> AP = 0.5
    assert metrics.average_precision_at_k(["y", "x"], {"x"}, 10) == pytest.approx(0.5)


def test_ap_two_relevant_with_gap():
    # hits at ranks 1 and 3: (1/1 + 2/3) / 2
    got = metrics.average_precision_at_k(["a", "y", "b"], {"a", "b"}, 10)
    assert got == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)


def test_ap_no_relevant_is_zero():
    assert metrics.average_precision_at_k(["a"], set(), 10) == 0.0


# ---------------------------------------------------------------------------
# aggregate evaluate()
# ---------------------------------------------------------------------------
def test_evaluate_averages_over_users():
    preds = [["x", "a"], ["a", "y"]]      # user0 perfect, user1 relevant at rank 2
    truth = [{"x"}, {"y"}]
    out = metrics.evaluate(preds, truth, k=10)
    assert out["n_users"] == 2
    assert out["ndcg@10"] == pytest.approx((1.0 + 1.0 / math.log2(3)) / 2)
    assert out["recall@10"] == pytest.approx((1.0 + 1.0) / 2)  # both found within k
    assert out["map@10"] == pytest.approx((1.0 + 0.5) / 2)


def test_evaluate_length_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.evaluate([["a"]], [{"a"}, {"b"}], k=10)


def test_evaluate_empty_is_zeroed():
    out = metrics.evaluate([], [], k=10)
    assert out["n_users"] == 0
    assert out["ndcg@10"] == 0.0
