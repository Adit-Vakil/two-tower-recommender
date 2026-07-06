"""Shared retrieval-evaluation harness used by every stage.

Every model exposes the same contract: a `score_fn(user_id_batch) -> ndarray
[batch, n_items]` giving a relevance score for every candidate item, aligned to
a fixed `item_ids` ordering. This module handles the parts that must be
identical across baselines and models so comparisons are apples-to-apples:

  * excluding items the user already interacted with in train (standard
    retrieval eval — you don't get credit for re-recommending a seen item),
  * top-k selection,
  * metric aggregation via the shared `metrics` module,
  * optional return of the top-N candidate ids per user (feeds the re-ranker).

Ranking uses the same K and the same test targets for all stages.
"""
from __future__ import annotations

import numpy as np

import metrics


def build_item_universe(items_df):
    """Fixed item id ordering + lookup, shared by all scorers."""
    item_ids = items_df.item_id.tolist()
    return item_ids, {item: i for i, item in enumerate(item_ids)}


def evaluate_ranker(
    score_fn,
    eval_users,
    seen_items,
    test_item,
    item_ids,
    item_index,
    k,
    top_n=None,
    batch_size=1024,
    exclude_seen=True,
):
    """Rank all items per user, exclude seen, compute mean metrics.

    Parameters
    ----------
    score_fn : callable(list[user_id]) -> ndarray [batch, n_items]
    eval_users : list[user_id] to evaluate (test users)
    seen_items : dict[user_id -> set(item_id)] train history to mask out
    test_item : dict[user_id -> item_id] held-out ground truth
    item_ids, item_index : output of build_item_universe
    k : metric cutoff
    top_n : if set, also return the top-N ranked item ids per user
            (used to hand candidates to the re-ranker)

    Returns
    -------
    (metrics_dict, candidates_dict_or_None)
    """
    n_items = len(item_ids)
    predictions = []
    ground_truth = []
    candidates = {} if top_n is not None else None
    depth = max(k, top_n or 0)

    for start in range(0, len(eval_users), batch_size):
        batch = eval_users[start : start + batch_size]
        scores = score_fn(batch)  # [b, n_items]
        if scores.shape != (len(batch), n_items):
            raise ValueError(
                f"score_fn returned {scores.shape}, expected {(len(batch), n_items)}"
            )
        scores = scores.copy()

        if exclude_seen:
            for i, u in enumerate(batch):
                seen = seen_items.get(u)
                if seen:
                    idx = [item_index[it] for it in seen if it in item_index]
                    if idx:
                        scores[i, idx] = -np.inf

        # argpartition for the top-`depth`, then sort just those.
        top_unsorted = np.argpartition(-scores, min(depth, n_items - 1), axis=1)[:, :depth]
        for i, u in enumerate(batch):
            row = top_unsorted[i]
            row = row[np.argsort(-scores[i, row])]
            ranked = [item_ids[j] for j in row]
            predictions.append(ranked[:k])
            ground_truth.append({test_item[u]})
            if candidates is not None:
                candidates[u] = ranked[:top_n]

    return metrics.evaluate(predictions, ground_truth, k), candidates


def load_eval_inputs():
    """Load the common eval inputs (test users, seen sets, targets, item universe)."""
    import data

    train, val, test = data.load_splits()
    items = data.load_items()
    item_ids, item_index = build_item_universe(items)

    hist = data.load_user_history()
    seen_items = {u: set(h) for u, h in zip(hist.user_id, hist.history)}
    # test users that actually have training history and a target in-universe
    test = test[test.user_id.isin(seen_items) & test.item_id.isin(item_index)]
    eval_users = test.user_id.tolist()
    test_item = dict(zip(test.user_id, test.item_id))
    return {
        "train": train,
        "val": val,
        "test": test,
        "items": items,
        "item_ids": item_ids,
        "item_index": item_index,
        "seen_items": seen_items,
        "eval_users": eval_users,
        "test_item": test_item,
    }
