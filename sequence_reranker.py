"""Stage 5 — sequential re-ranker (SASRec-style).

Takes the top-`CANDIDATES_K` candidates produced by the two-tower retrieval
stage and re-ranks them with a causal (left-to-right) self-attention model over
each user's interaction sequence — the SASRec architecture (Kang & McAuley,
ICDM 2018): item + positional embeddings, stacked Transformer encoder blocks
with a causal attention mask, trained to predict the next item at every
position via binary cross-entropy against one sampled negative per position.

At inference the last position's hidden state is the user state; each candidate
is scored by its dot product with that state and the top-10 is re-ranked.

Headline result: the lift of the re-ranked top-10 over the two-tower-only
top-10, on the identical set of users, reported explicitly.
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
import metrics
from two_tower import CAND_PATH, get_device


# --- hyperparameters (env-overridable) ---------------------------------------
D_MODEL = int(os.environ.get("SR_D_MODEL", "64"))
N_HEADS = int(os.environ.get("SR_N_HEADS", "2"))
N_LAYERS = int(os.environ.get("SR_N_LAYERS", "2"))
FFN = int(os.environ.get("SR_FFN", "128"))
DROPOUT = float(os.environ.get("SR_DROPOUT", "0.2"))
MAXLEN = int(os.environ.get("SR_MAXLEN", "50"))
EPOCHS = int(os.environ.get("SR_EPOCHS", "6"))
VAL_SUBSET = int(os.environ.get("SR_VAL_SUBSET", "8000"))  # users for beta/epoch tuning
BATCH = int(os.environ.get("SR_BATCH", "256"))
LR = float(os.environ.get("SR_LR", "1e-3"))


class SASRec(nn.Module):
    def __init__(self, n_items):
        super().__init__()
        self.n_items = n_items
        self.item_emb = nn.Embedding(n_items + 1, D_MODEL, padding_idx=0)
        self.pos_emb = nn.Embedding(MAXLEN, D_MODEL)
        self.drop = nn.Dropout(DROPOUT)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=FFN,
            dropout=DROPOUT,
            batch_first=True,
            activation="gelu",
        )
        # enable_nested_tensor=False: the nested-tensor fast path used with a
        # padding mask isn't implemented on MPS, and it gives no benefit at this
        # size anyway.
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=N_LAYERS, enable_nested_tensor=False
        )

    def seq_repr(self, seq):
        """seq: [B, L] (1-based ids, 0=pad, left-padded) -> hidden [B, L, d]."""
        B, L = seq.shape
        positions = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.drop(self.item_emb(seq) + self.pos_emb(positions))
        causal = torch.triu(
            torch.ones(L, L, device=seq.device, dtype=torch.bool), diagonal=1
        )
        pad_mask = seq == 0  # [B, L] True where padded
        return self.encoder(x, mask=causal, src_key_padding_mask=pad_mask)


# ---------------------------------------------------------------------------
# sequence builders
# ---------------------------------------------------------------------------
def build_train_sequences(hist_df, item_index):
    """(input, pos_target) left-padded sequences per user; targets shift by 1."""
    inputs, targets = [], []
    for hist in hist_df.history:
        idx = [item_index[i] + 1 for i in hist if i in item_index]
        if len(idx) < 2:
            continue
        seq = idx[-(MAXLEN + 1):]
        inp, pos = seq[:-1], seq[1:]
        pad = MAXLEN - len(inp)
        inputs.append([0] * pad + inp)
        targets.append([0] * pad + pos)
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )


def build_infer_sequences(eval_users, hist_order, item_index):
    seqs = []
    for u in eval_users:
        idx = [item_index[i] + 1 for i in hist_order.get(u, []) if i in item_index][-MAXLEN:]
        pad = MAXLEN - len(idx)
        seqs.append([0] * pad + idx)
    return torch.tensor(seqs, dtype=torch.long)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def run():
    t0 = time.time()
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    device = get_device()
    print(f"[reranker] device={device}", flush=True)

    if not CAND_PATH.exists():
        raise SystemExit(
            "[reranker] two-tower candidates not found — run two_tower.py first."
        )
    candidates = json.loads(CAND_PATH.read_text())

    d = eval_utils.load_eval_inputs()
    item_ids, item_index = d["item_ids"], d["item_index"]
    n_items = len(item_ids)
    test_item = d["test_item"]

    hist_df = data.load_user_history()
    hist_order = {u: list(h) for u, h in zip(hist_df.user_id, hist_df.history)}

    model = SASRec(n_items).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    inp, pos = build_train_sequences(hist_df, item_index)
    n_ex = len(inp)
    print(f"[reranker] training sequences: {n_ex:,}", flush=True)

    # A from-scratch re-ranker that *replaces* the (well-calibrated, popularity-
    # debiased, early-stopped) two-tower order tends to degrade it. Real systems
    # combine the retrieval prior with the re-ranker score. We keep a two-tower
    # rank prior and add the SASRec score with a weight beta; BOTH the training
    # epoch and beta are selected on the validation split. beta=0 recovers the
    # two-tower order, so the reported lift is honest — positive only if the
    # sequence model genuinely adds signal on top of retrieval.
    eval_users = [u for u in d["eval_users"] if u in candidates]
    infer_seq = build_infer_sequences(eval_users, hist_order, item_index)
    upos = {u: i for i, u in enumerate(eval_users)}
    val_target = dict(zip(d["val"].user_id, d["val"].item_id))
    betas = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    ndcg_key = f"ndcg@{config.K}"

    def score_users(users):
        """(tt_prior, z_sas) dicts for `users` under the current model."""
        tt_prior, z_sas = {}, {}
        model.eval()
        with torch.no_grad():
            for s in range(0, len(users), BATCH):
                bu = users[s : s + BATCH]
                seq = infer_seq[[upos[u] for u in bu]].to(device)
                h = model.seq_repr(seq)[:, -1, :]        # [b, d] user state
                for i, u in enumerate(bu):
                    cand_idx = torch.tensor(
                        [item_index[c] + 1 for c in candidates[u]], device=device
                    )
                    sc = (model.item_emb(cand_idx) @ h[i]).cpu().numpy()
                    z_sas[u] = (sc - sc.mean()) / (sc.std() + 1e-8)
                    tt_prior[u] = np.linspace(1.0, 0.0, num=len(sc), dtype=np.float32)
        return tt_prior, z_sas

    def rerank_metrics(users, target, tp, zs, beta):
        preds, truth = [], []
        for u in users:
            order = np.argsort(-(tp[u] + beta * zs[u]))
            preds.append([candidates[u][j] for j in order[: config.K]])
            truth.append({target[u]})
        return metrics.evaluate(preds, truth, config.K)

    # validation subset for tuning
    val_users_all = [u for u in eval_users if u in val_target]
    rng = np.random.default_rng(config.SEED)
    val_users = (
        val_users_all
        if len(val_users_all) <= VAL_SUBSET
        else [val_users_all[i] for i in rng.choice(len(val_users_all), VAL_SUBSET, replace=False)]
    )

    # ---- train with joint (epoch, beta) early stopping ----
    bce = nn.BCEWithLogitsLoss()
    best = {"ndcg": -1.0, "epoch": 0, "beta": 0.0, "state": None, "by_beta": {}}
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_ex)
        total, nb = 0.0, 0
        for s in range(0, n_ex, BATCH):
            b = perm[s : s + BATCH]
            seq = inp[b].to(device)
            ptar = pos[b].to(device)
            mask = ptar != 0
            neg = torch.randint(1, n_items + 1, ptar.shape, device=device)
            out = model.seq_repr(seq)
            pos_logits = (out * model.item_emb(ptar)).sum(-1)[mask]
            neg_logits = (out * model.item_emb(neg)).sum(-1)[mask]
            loss = bce(pos_logits, torch.ones_like(pos_logits)) + bce(
                neg_logits, torch.zeros_like(neg_logits)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            nb += 1
        vtp, vz = score_users(val_users)
        by_beta = {b: rerank_metrics(val_users, val_target, vtp, vz, b)[ndcg_key] for b in betas}
        eb = max(by_beta, key=by_beta.get)
        print(
            f"[reranker] epoch {epoch + 1}/{EPOCHS} loss={total / nb:.4f} "
            f"val_ndcg={by_beta[eb]:.5f} @beta={eb}",
            flush=True,
        )
        if by_beta[eb] > best["ndcg"]:
            best = {
                "ndcg": by_beta[eb], "epoch": epoch + 1, "beta": eb,
                "state": {k: t.detach().cpu().clone() for k, t in model.state_dict().items()},
                "by_beta": by_beta,
            }
    model.load_state_dict(best["state"])
    best_beta, best_epoch = best["beta"], best["epoch"]
    val_scores = best["by_beta"]
    print(f"[reranker] best epoch={best_epoch} beta={best_beta} val_ndcg={best['ndcg']:.5f}")

    # final candidate scoring for all eval users with the best model
    tt_prior, z_sas = score_users(eval_users)

    def rerank(users, target, beta):
        return rerank_metrics(users, target, tt_prior, z_sas, beta)

    # ---- final test eval ----
    tt_metrics = rerank(eval_users, test_item, 0.0)          # two-tower only
    rr_metrics = rerank(eval_users, test_item, best_beta)    # blended re-rank
    lift = {
        m: round(rr_metrics[m] - tt_metrics[m], 6)
        for m in (f"ndcg@{config.K}", f"recall@{config.K}", f"map@{config.K}")
    }
    lift_pct = {
        m: (round(100 * (rr_metrics[m] - tt_metrics[m]) / tt_metrics[m], 2)
            if tt_metrics[m] else None)
        for m in lift
    }

    result = {
        "model": "sequence_reranker",
        "two_tower_only_top_k": tt_metrics,
        "reranked_top_k": rr_metrics,
        "lift_absolute": lift,
        "lift_pct": lift_pct,
        "best_beta": best_beta,
        "best_epoch": best_epoch,
        "val_ndcg_by_beta": {str(b): round(v, 6) for b, v in val_scores.items()},
        "candidates_k": config.CANDIDATES_K,
        "epochs": EPOCHS,
        "n_users": len(eval_users),
        "seconds": round(time.time() - t0, 1),
    }
    out = config.RESULTS_DIR / "sequence_reranker.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"[reranker] two-tower top-{config.K}: {tt_metrics}")
    print(f"[reranker] reranked  top-{config.K}: {rr_metrics}")
    print(f"[reranker] lift: {lift}  ({lift_pct} %)")
    print(f"[reranker] wrote {out}")
    return result


if __name__ == "__main__":
    run()
