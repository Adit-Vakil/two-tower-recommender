"""Stage 2 — ranking metrics, implemented from scratch.

NDCG@k, Recall@k, MAP@k. Deliberately not pulling a recsys library black box:
these are small enough to read, test against hand-computed cases, and explain
line by line.

Conventions
-----------
Each user's prediction is an ordered list of item ids (most relevant first).
`relevant` is the set of held-out ground-truth item ids for that user. In this
project's leave-last-out setup there is exactly one relevant item per user, but
the implementations are written for the general multi-relevant case so they are
reusable and testable on richer toy inputs.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def dcg_at_k(ranked: Sequence, relevant: set, k: int) -> float:
    """Discounted Cumulative Gain with binary relevance.

    gain_i = 1 if item at rank i is relevant else 0, discounted by log2(i+1)
    with i starting at 1 (so rank-1 discount is log2(2)=1).
    """
    dcg = 0.0
    for i, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(i + 1)
    return dcg


def ndcg_at_k(ranked: Sequence, relevant: set, k: int) -> float:
    """Normalized DCG: DCG divided by the ideal DCG (all relevant items on top).

    Returns 0.0 when there are no relevant items (IDCG would be 0).
    """
    if not relevant:
        return 0.0
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(ranked, relevant, k) / idcg


def recall_at_k(ranked: Sequence, relevant: set, k: int) -> float:
    """Fraction of relevant items retrieved within the top k."""
    if not relevant:
        return 0.0
    hits = sum(1 for item in ranked[:k] if item in relevant)
    return hits / len(relevant)


def average_precision_at_k(ranked: Sequence, relevant: set, k: int) -> float:
    """Average Precision @ k.

    Mean of precision@i taken at each rank i (<= k) where a relevant item is
    hit, normalized by min(#relevant, k). AP=1.0 iff all relevant items fill
    the top ranks with no gaps.
    """
    if not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for i, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            hits += 1
            score += hits / i  # precision at this rank
    denom = min(len(relevant), k)
    return score / denom if denom else 0.0


# ---------------------------------------------------------------------------
# aggregate over many users
# ---------------------------------------------------------------------------
def evaluate(
    predictions: Iterable[Sequence],
    ground_truth: Iterable[set],
    k: int,
) -> dict:
    """Mean NDCG@k / Recall@k / MAP@k over all users.

    predictions[i] is the ranked id list for user i; ground_truth[i] is that
    user's set of relevant ids. Lists must be aligned and equal length.
    """
    predictions = list(predictions)
    ground_truth = list(ground_truth)
    if len(predictions) != len(ground_truth):
        raise ValueError("predictions and ground_truth must be the same length")
    n = len(predictions)
    if n == 0:
        return {f"ndcg@{k}": 0.0, f"recall@{k}": 0.0, f"map@{k}": 0.0, "n_users": 0}

    ndcg = recall = mapv = 0.0
    for ranked, rel in zip(predictions, ground_truth):
        rel = rel if isinstance(rel, set) else set(rel)
        ndcg += ndcg_at_k(ranked, rel, k)
        recall += recall_at_k(ranked, rel, k)
        mapv += average_precision_at_k(ranked, rel, k)
    return {
        f"ndcg@{k}": ndcg / n,
        f"recall@{k}": recall / n,
        f"map@{k}": mapv / n,
        "n_users": n,
    }
