"""Stage 4 — two-tower embedding retrieval model.

Architecture (kept deliberately simple first — complexity is only added when
earned):

  User tower : mean-pool the learnable ID embeddings of the user's history
               items -> MLP -> user vector.
  Item tower : learnable ID embedding *concatenated with the cached, frozen
               sentence-transformer text embedding* -> MLP -> item vector.
               The text (content) signal is what lets this beat pure ID-based
               matrix factorization on sparse / cold items.

Training: in-batch negative sampling with cross-entropy over the in-batch
cosine-similarity matrix (the standard two-tower / sampled-softmax recipe).
Each training example is (history-prefix -> next item), so the target is never
inside the pooled history — no leakage.

Eval: score every candidate item for each test user (user_vec @ item_vec^T),
mask seen items, take top-K, score with the shared metrics module. Also dumps
the top-`CANDIDATES_K` candidates per user for the Stage-5 re-ranker.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
import data
import eval_utils


# --- hyperparameters (env-overridable) ---------------------------------------
ID_DIM = int(os.environ.get("TT_ID_DIM", "64"))
OUT_DIM = int(os.environ.get("TT_OUT_DIM", "64"))
HIDDEN = int(os.environ.get("TT_HIDDEN", "128"))
MAXLEN = int(os.environ.get("TT_MAXLEN", "50"))
EPOCHS = int(os.environ.get("TT_EPOCHS", "25"))
# large batch = many in-batch negatives, which the sampled-softmax loss needs
# to approximate ranking against the full 58k-item catalog.
BATCH = int(os.environ.get("TT_BATCH", "2048"))
LR = float(os.environ.get("TT_LR", "3e-3"))
TEMP = float(os.environ.get("TT_TEMP", "0.1"))
TARGETS_PER_USER = int(os.environ.get("TT_TARGETS_PER_USER", "5"))
# early stopping on the validation split (the 2nd-to-last interaction). Without
# it the model overfits: in-batch loss keeps dropping while held-out ranking
# degrades. We validate on a subset each epoch for speed and restore the best.
PATIENCE = int(os.environ.get("TT_PATIENCE", "3"))
VAL_SUBSET = int(os.environ.get("TT_VAL_SUBSET", "8000"))
CAND_PATH = config.DATA_DIR / "tt_candidates.json"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class TwoTower(nn.Module):
    """Both towers combine a learnable ID embedding with the frozen text
    (content) embedding. Feeding text into the *user* tower — a content-based
    profile of what the user has interacted with — gives an immediately
    generalizable signal (semantic item similarity) instead of forcing the
    model to learn all collaborative structure from random ID vectors. This is
    what makes the model beat ID-only CF, and it also trains far faster.
    """

    def __init__(self, n_items, text_emb):
        super().__init__()
        self.item_id_emb = nn.Embedding(n_items + 1, ID_DIM, padding_idx=0)
        # small ID init so the unit-norm text signal isn't drowned by random IDs
        nn.init.normal_(self.item_id_emb.weight, std=0.1)
        with torch.no_grad():
            self.item_id_emb.weight[0].zero_()
        # frozen text embeddings; row 0 is a zero pad row aligned to padding_idx
        self.register_buffer("text_emb", text_emb)
        text_dim = text_emb.shape[1]
        in_dim = ID_DIM + text_dim
        self.user_norm = nn.LayerNorm(in_dim)
        self.item_norm = nn.LayerNorm(in_dim)
        self.user_mlp = nn.Sequential(
            nn.Linear(in_dim, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, OUT_DIM)
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(in_dim, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, OUT_DIM)
        )

    def encode_user(self, hist_idx, hist_len):
        """hist_idx: [B, L] (1-based item ids, 0=pad); hist_len: [B]."""
        mask = (hist_idx != 0).unsqueeze(-1).float()          # [B, L, 1]
        denom = hist_len.clamp(min=1).unsqueeze(-1)
        id_pool = (self.item_id_emb(hist_idx) * mask).sum(1) / denom
        txt_pool = (self.text_emb[hist_idx] * mask).sum(1) / denom
        x = self.user_norm(torch.cat([id_pool, txt_pool], dim=-1))
        return F.normalize(self.user_mlp(x), dim=-1)

    def encode_item(self, item_idx):
        """item_idx: [N] (1-based item ids)."""
        idv = self.item_id_emb(item_idx)                      # [N, ID_DIM]
        txt = self.text_emb[item_idx]                         # [N, text_dim]
        x = self.item_norm(torch.cat([idv, txt], dim=-1))
        return F.normalize(self.item_mlp(x), dim=-1)


# ---------------------------------------------------------------------------
# training data: (history prefix -> next item), no target leakage
# ---------------------------------------------------------------------------
def build_examples(user_history, item_index):
    """Yield padded (prefix, prefix_len, target) examples per user.

    For each user we take the last TARGETS_PER_USER positions as targets; the
    prefix is the (recency-capped) history strictly before that position.
    """
    prefixes, lens, targets = [], [], []
    for hist in user_history.history:
        idx = [item_index[i] + 1 for i in hist if i in item_index]  # 1-based
        n = len(idx)
        if n < 2:
            continue
        first_target = max(1, n - TARGETS_PER_USER)
        for pos in range(first_target, n):
            prefix = idx[max(0, pos - MAXLEN) : pos]
            padded = prefix[-MAXLEN:] + [0] * (MAXLEN - len(prefix))
            prefixes.append(padded)
            lens.append(len(prefix))
            targets.append(idx[pos])
    return (
        torch.tensor(prefixes, dtype=torch.long),
        torch.tensor(lens, dtype=torch.float32),
        torch.tensor(targets, dtype=torch.long),
    )


def user_eval_tensor(eval_users, seen_items, hist_order, item_index):
    """Padded recency-capped full training history per eval user."""
    prefixes, lens = [], []
    for u in eval_users:
        hist = hist_order.get(u, [])
        idx = [item_index[i] + 1 for i in hist if i in item_index][-MAXLEN:]
        padded = idx + [0] * (MAXLEN - len(idx))
        prefixes.append(padded)
        lens.append(max(1, len(idx)))
    return (
        torch.tensor(prefixes, dtype=torch.long),
        torch.tensor(lens, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def run():
    t0 = time.time()
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    device = get_device()
    print(f"[two_tower] device={device}", flush=True)

    d = eval_utils.load_eval_inputs()
    item_ids, item_index = d["item_ids"], d["item_index"]
    n_items = len(item_ids)

    # text embedding matrix aligned to item_ids, with a zero pad row at index 0
    text_np, text_idx = data.load_text_embeddings()
    text_dim = text_np.shape[1]
    text_aligned = np.zeros((n_items + 1, text_dim), dtype=np.float32)
    for it, j in item_index.items():
        r = text_idx.get(it)
        if r is not None:
            text_aligned[j + 1] = text_np[r]
    text_emb = torch.from_numpy(text_aligned)

    model = TwoTower(n_items, text_emb).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    # logQ correction (Yi et al. 2019): in-batch negatives are sampled in
    # proportion to item popularity, which biases the model into *suppressing*
    # popular items. Subtracting each candidate's log sampling-probability from
    # its training logit removes that bias. Applied at train time only; eval
    # uses raw scores.
    counts = d["train"].item_id.map(item_index).value_counts()
    freq = np.zeros(n_items + 1, dtype=np.float32)
    for j, c in counts.items():
        freq[int(j) + 1] = c
    q = freq / max(freq.sum(), 1.0)
    log_q = np.where(q > 0, np.log(q + 1e-12), 0.0).astype(np.float32)
    log_q_t = torch.from_numpy(log_q).to(device)

    hist_df = data.load_user_history()
    hist_order = {u: list(h) for u, h in zip(hist_df.user_id, hist_df.history)}
    prefixes, lens, targets = build_examples(hist_df, item_index)
    n_ex = len(targets)
    print(f"[two_tower] training examples: {n_ex:,}", flush=True)

    # ---- eval helpers ----
    def compute_item_vecs():
        all_idx = torch.arange(1, n_items + 1, device=device)
        vecs = [model.encode_item(all_idx[s : s + 4096]) for s in range(0, n_items, 4096)]
        return torch.cat(vecs, dim=0)

    def make_score_fn(u_prefix, u_len, user_pos, item_vecs):
        def score_fn(batch):
            rows = [user_pos[u] for u in batch]
            uv = model.encode_user(u_prefix[rows].to(device), u_len[rows].to(device))
            return (uv @ item_vecs.t()).cpu().numpy()
        return score_fn

    # ---- validation subset for early stopping ----
    val = d["val"]
    val = val[val.user_id.isin(d["seen_items"]) & val.item_id.isin(item_index)]
    val_users = val.user_id.tolist()
    if len(val_users) > VAL_SUBSET:
        rng = np.random.default_rng(config.SEED)
        val_users = [val_users[i] for i in rng.choice(len(val_users), VAL_SUBSET, replace=False)]
    val_target = dict(zip(val.user_id, val.item_id))
    v_prefix, v_len = user_eval_tensor(val_users, d["seen_items"], hist_order, item_index)
    v_pos = {u: i for i, u in enumerate(val_users)}

    def val_ndcg():
        model.eval()
        with torch.no_grad():
            iv = compute_item_vecs()
            m, _ = eval_utils.evaluate_ranker(
                make_score_fn(v_prefix, v_len, v_pos, iv),
                val_users, d["seen_items"], val_target, item_ids, item_index,
                k=config.K, batch_size=2048,
            )
        return m[f"ndcg@{config.K}"]

    # ---- train with early stopping on val ----
    best_ndcg, best_state, best_epoch, since = -1.0, None, 0, 0
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_ex)
        total, nb = 0.0, 0
        for s in range(0, n_ex, BATCH):
            b = perm[s : s + BATCH]
            hp = prefixes[b].to(device)
            hl = lens[b].to(device)
            tg = targets[b].to(device)
            uvec = model.encode_user(hp, hl)      # [B, d]
            ivec = model.encode_item(tg)          # [B, d]
            logits = (uvec @ ivec.t()) / TEMP     # [B, B] in-batch negatives
            logits = logits - log_q_t[tg].unsqueeze(0)  # popularity debias
            loss = F.cross_entropy(logits, torch.arange(len(b), device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            nb += 1
        v = val_ndcg()
        print(
            f"[two_tower] epoch {epoch + 1}/{EPOCHS} loss={total / nb:.4f} "
            f"val_ndcg@{config.K}={v:.5f}",
            flush=True,
        )
        if v > best_ndcg:
            best_ndcg, best_epoch, since = v, epoch + 1, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            since += 1
            if since >= PATIENCE:
                print(f"[two_tower] early stop (best epoch {best_epoch})", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- final test eval (best model) ----
    model.eval()
    with torch.no_grad():
        item_vecs = compute_item_vecs()
        eval_users = d["eval_users"]
        u_prefix, u_len = user_eval_tensor(eval_users, d["seen_items"], hist_order, item_index)
        user_pos = {u: i for i, u in enumerate(eval_users)}
        result, candidates = eval_utils.evaluate_ranker(
            make_score_fn(u_prefix, u_len, user_pos, item_vecs),
            eval_users,
            d["seen_items"],
            d["test_item"],
            item_ids,
            item_index,
            k=config.K,
            top_n=config.CANDIDATES_K,
            batch_size=1024,
        )

    # dump top-N candidates for the re-ranker (Stage 5)
    CAND_PATH.write_text(json.dumps(candidates))

    result["model"] = "two_tower"
    result["n_items"] = n_items
    result["best_epoch"] = best_epoch
    result["val_ndcg@%d" % config.K] = round(best_ndcg, 6)
    result["seconds"] = round(time.time() - t0, 1)
    out = config.RESULTS_DIR / "two_tower.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"[two_tower] {result}")
    print(f"[two_tower] wrote {out} and {CAND_PATH.name}")
    return result


if __name__ == "__main__":
    run()
