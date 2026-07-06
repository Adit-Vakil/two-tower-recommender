"""Stage 3b — item-item collaborative filtering baseline.

Cosine similarity between items on the sparse binary user-item co-occurrence
matrix. This is the real baseline: everything downstream must beat it or the
gap must be explained.

Scoring: for a user with training history H, the score of a candidate item j is
    score(j) = sum_{i in H} cos_sim(i, j)
computed as a single sparse matmul H_batch @ S, where S is the symmetric,
cosine-normalized item-item similarity matrix. Sparse throughout (scipy.sparse)
— a dense 58k x 58k similarity matrix would be ~13 GB and blow memory.
"""
from __future__ import annotations

import json
import time

import numpy as np
import scipy.sparse as sp

import config
import eval_utils


def build_similarity(train, item_ids, item_index):
    """Symmetric cosine item-item similarity as a sparse CSR matrix."""
    # map train users/items to contiguous indices
    train = train[train.item_id.isin(item_index)]
    user_cat = train.user_id.astype("category")
    rows = user_cat.cat.codes.to_numpy()
    cols = train.item_id.map(item_index).to_numpy()
    n_users = user_cat.cat.categories.size
    n_items = len(item_ids)

    R = sp.csr_matrix(
        (np.ones(len(train), dtype=np.float32), (rows, cols)),
        shape=(n_users, n_items),
    )
    R.data[:] = 1.0  # binary interactions
    R.sum_duplicates()
    R.data[:] = 1.0

    # co-occurrence: co[i,j] = #users who interacted with both i and j
    co = (R.T @ R).tocsr().astype(np.float32)
    # cosine normalize: S = D^-1/2 @ co @ D^-1/2, with D = diag(item counts)
    counts = np.asarray(co.diagonal()).ravel()
    inv_norm = np.zeros_like(counts)
    nz = counts > 0
    inv_norm[nz] = 1.0 / np.sqrt(counts[nz])
    Dinv = sp.diags(inv_norm)
    S = (Dinv @ co @ Dinv).tocsr()
    S.setdiag(0.0)  # a seen item shouldn't recommend itself; masked anyway
    S.eliminate_zeros()
    return S


def run():
    t0 = time.time()
    d = eval_utils.load_eval_inputs()
    item_ids, item_index = d["item_ids"], d["item_index"]

    S = build_similarity(d["train"], item_ids, item_index)
    print(f"[cf] similarity matrix: {S.shape}, nnz={S.nnz:,}", flush=True)
    seen_items = d["seen_items"]
    n_items = len(item_ids)

    def score_fn(batch):
        # sparse history matrix for the batch, then one matmul into item space
        rows, cols = [], []
        for i, u in enumerate(batch):
            for it in seen_items.get(u, ()):  # train history
                j = item_index.get(it)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        H = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(batch), n_items),
        )
        return (H @ S).toarray()

    result, _ = eval_utils.evaluate_ranker(
        score_fn,
        d["eval_users"],
        seen_items,
        d["test_item"],
        item_ids,
        item_index,
        k=config.K,
        batch_size=256,  # dense [256, n_items] per batch keeps memory modest
    )
    result["model"] = "item_item_cf"
    result["similarity_nnz"] = int(S.nnz)
    result["seconds"] = round(time.time() - t0, 1)
    out = config.RESULTS_DIR / "baseline_cf.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"[cf] {result}")
    print(f"[cf] wrote {out}")
    return result


if __name__ == "__main__":
    run()
