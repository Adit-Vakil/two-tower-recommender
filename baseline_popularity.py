"""Stage 3a — popularity baseline.

Rank items by global training interaction count; recommend the same top-K to
every user (minus their already-seen items). This is the trivial floor every
personalized model must clear.
"""
from __future__ import annotations

import json
import time

import numpy as np

import config
import eval_utils


def run():
    t0 = time.time()
    d = eval_utils.load_eval_inputs()
    item_ids, item_index = d["item_ids"], d["item_index"]

    # global popularity from the TRAIN split only (no leakage from val/test).
    counts = d["train"].item_id.value_counts()
    pop = np.zeros(len(item_ids), dtype=np.float32)
    for item, c in counts.items():
        if item in item_index:
            pop[item_index[item]] = c

    # same score vector for every user -> broadcast across the batch.
    def score_fn(batch):
        return np.broadcast_to(pop, (len(batch), len(item_ids)))

    result, _ = eval_utils.evaluate_ranker(
        score_fn,
        d["eval_users"],
        d["seen_items"],
        d["test_item"],
        item_ids,
        item_index,
        k=config.K,
    )
    result["model"] = "popularity"
    result["seconds"] = round(time.time() - t0, 1)
    out = config.RESULTS_DIR / "baseline_popularity.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"[popularity] {result}")
    print(f"[popularity] wrote {out}")
    return result


if __name__ == "__main__":
    run()
