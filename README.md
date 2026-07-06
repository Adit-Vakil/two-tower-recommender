# Two-Tower Retrieval + Sequential Re-Ranking Recommender

A production-*shaped* (not production-*deployed*) recommender on the **Amazon
Reviews 2023** dataset (McAuley Lab, Electronics category): two-tower embedding
retrieval, a SASRec-style sequential Transformer re-ranker on top, evaluated
with **NDCG@10 / Recall@10 / MAP@10** against popularity and item-item CF
baselines — all on a **time-based** leave-last-interaction-out split.

> **This is an offline research / portfolio project on public data.** It is not
> production-ready and makes no such claim. The A/B test plan is a *design*
> artifact — no live experiment was run. See `AB_TEST_PLAN.md`.

---

## Results (headline)

Validation run (Electronics, 2M raw reviews streamed → **1,169,850** interactions
after k-core, 148,332 users, 58,558 items). Single leave-last-out test
interaction per user; K = 10; seen (train) items masked from every ranker
identically; evaluated over all 148,332 test users.

| Stage | Model | NDCG@10 | Recall@10 | MAP@10 |
|---|---|---|---|---|
| 3a | Popularity | 0.01021 | 0.02101 | 0.00696 |
| 3b | Item-item CF | 0.00216 | 0.00392 | 0.00162 |
| 4  | **Two-tower** | **0.01456** | **0.02821** | **0.01044** |
| 5  | Two-tower + SASRec re-rank | 0.01456 | 0.02821 | 0.01044 |

- **Two-tower beats the CF baseline by ~6.7×** on NDCG@10 (0.01456 vs 0.00216)
  and also beats popularity (0.01021) — **Stage-4 gate cleared.**
- **Sequential re-ranker lift over two-tower-only: 0.0** (see the honest
  diagnosis below). The validation-tuned blend weight on the SASRec score was
  β = 0 — i.e. the sequence model added no signal on top of retrieval on this
  data, so the best re-ranker reduces to the two-tower order.

Machine-readable source of truth: `results/*.json`.

---

## Why these design choices

- **Time-based split, never random.** Random splitting leaks the future into
  training and is the single most common recsys benchmarking bug. We split
  per user by timestamp: **test = last interaction, val = second-to-last,
  train = everything before.** Enforced by `tests/test_split_leakage.py`
  (Stage-1 gate).
- **Item-item CF is the real baseline.** Popularity is the trivial floor; the
  content-aware two-tower has to beat CF to justify itself.
- **Content signal in the item tower.** The item tower concatenates a cached
  `all-MiniLM-L6-v2` text embedding onto the learnable ID embedding. This is
  what lets it beat pure ID-based collaborative filtering on sparse/cold items.
- **In-batch negatives.** Standard two-tower sampled-softmax training — the
  other positives in the batch serve as negatives.
- **SASRec re-ranker.** Causal self-attention over the user's interaction
  sequence, re-scoring the top-100 retrieved candidates. Reference architecture
  (Kang & McAuley, ICDM 2018), not designed from scratch.

---

## Data pipeline

`data.py` streams the gzipped JSONL review + metadata files directly over HTTP
and stops early after a configurable number of records — so a validation run
never downloads the full multi-GB category. Artifacts are cached to
`data/*.parquet` and `data/*.npy`; re-runs reuse them and never re-download or
re-embed.

- **Item id** = `parent_asin` (collapses product variants; matches the metadata
  key).
- **Filtering:** iterative k-core, users ≥ 3 and items ≥ 5 interactions. Users
  with < 3 interactions are **cold-start and excluded from eval** (they cannot
  have train + val + test) — see the leakage test.
- **Repeat (user, item)** interactions collapse to the earliest, so every
  held-out target is genuinely novel to that user's history.
- **Boundary timestamp ties** (ambiguous ordering at the val/test boundary) drop
  that user from eval but keep their history in train; the count is reported.

### Validation run vs. full run

The committed results come from a **subset-validation run** (default knobs in
`config.py`): stream 2,000,000 raw reviews, which after k-core still yields
**> 1M interactions** (~148k users, ~59k items). To run the full category:

```bash
TT_SAMPLE_ROWS=0 TT_MAX_META_ROWS=0 ./run_all.sh
```

All knobs (sample size, embedding model, K, epochs, dims, …) are environment
variables read in `config.py`.

---

## Reproduce

```bash
pip install -r requirements.txt
./run_all.sh          # data -> tests(gate) -> baselines -> two-tower(gate) -> re-ranker -> bandit
```

`run_all.sh` rebuilds every `results/*.json` from a clean clone. Stages are
gated: the leakage test must pass before modeling, and the two-tower-vs-CF gate
is checked before the re-ranker.

Run the tests alone:

```bash
pytest -q
```

---

## Layout

```
data.py                 Stage 1  streaming download, split, text embeddings (cached)
metrics.py              Stage 2  NDCG@k / Recall@k / MAP@k from scratch
eval_utils.py           shared retrieval-eval harness (same masking/top-k/metrics for all)
baseline_popularity.py  Stage 3a global-popularity floor
baseline_cf.py          Stage 3b sparse item-item cosine CF (the real baseline)
two_tower.py            Stage 4  two-tower retrieval, in-batch negatives
sequence_reranker.py    Stage 5  SASRec-style re-ranker over top-100 candidates
bandit_sim.py           Stage 6  cold-start explore/exploit SIMULATION (stretch)
AB_TEST_PLAN.md         Stage 7  experiment design w/ real power calculation
tests/                  leakage / metrics / two-tower shape tests
results/                machine-readable metrics per stage
run_all.sh              end-to-end reproduction
config.py               all tunable knobs (env-overridable)
```

---

## Diagnoses (documented, including the negative result)

### Two-tower vs. baselines — gate cleared, but it took three fixes

The first two-tower runs were **16× worse than popularity**. Getting it to beat
the baselines required three diagnosed fixes, each kept in the code:

1. **Content signal in *both* towers.** Pooling only random ID embeddings on the
   user side gave a near-noise user vector that couldn't generalize (in-batch
   loss stuck at ~ln(batch)). Feeding the frozen text embedding into the user
   tower (a content profile of the user's history) gave an immediately
   generalizable signal and training started converging.
2. **logQ / popularity debiasing** (Yi et al., 2019). In-batch negatives are
   sampled ∝ popularity, which trains the model to *suppress* popular items —
   catastrophic here because the test targets are popularity-skewed. Subtracting
   each candidate's log sampling-probability from its training logit fixed it
   (NDCG@10 jumped from 0.0006 → 0.0084).
3. **Early stopping on the validation split.** More epochs kept lowering the
   in-batch loss while held-out ranking *degraded* (overfitting): 10 epochs
   (0.0084) beat 25 epochs (0.0061). Validating each epoch and restoring the
   best (epoch 3) gave the final **0.01456**.

### Sequential re-ranker — an honest null result

The SASRec re-ranker did **not** improve over two-tower-only retrieval
(lift = 0). This is reported, not hidden.

- Replacing the two-tower order with pure SASRec scores *hurt* by ~31%.
- Blending (two-tower rank prior + β·SASRec score) with **β and the training
  epoch both selected on validation** chose **β = 0 at every epoch** — the
  sequence score never helped the held-out metric.

Why this is plausible on this data:
- The two-tower candidate order is already strong, popularity-debiased, and
  early-stopped; its top-100 is well-calibrated.
- SASRec's exploitable signal (item co-occurrence + sequence order) largely
  overlaps what the two-tower already captures via pooled history + content.
- Sequence/recency signal is weak here: ~5.9 train interactions/user on average,
  and Electronics purchases are diverse and sparse.
- SASRec uses ID-only embeddings, so on the ~45% of items without rich metadata
  text it is weaker than the content-aware two-tower.

A re-ranker adds value when it contributes signal *orthogonal* to the retriever;
here it did not. The machinery to detect and use a real lift (validation-tuned
blend) is in place — it simply, and correctly, found none.

### Text coverage caveat

The validation run caps metadata streaming at 600k rows (`TT_MAX_META_ROWS`),
so **32,424 / 58,558 items (~55%) carry text**; the rest fall back to
title-only/empty. Full coverage: `TT_MAX_META_ROWS=0`.

---

## Stretch: cold-start bandit simulation

`bandit_sim.py` is a **simulation** (not a live bandit, not a deployment). Stage 6
is spec-gated on a *positive* re-ranker lift; since that lift was 0, the bandit
is included only as an **independent** illustration of cold-start explore/exploit,
not as a validated continuation of Stage 5.

It shows the expected ordering on a spread reward landscape (500 arms, 20k pulls):
pure **greedy gets stuck** (cumulative regret ≈ 7,900; final avg regret ≈ 0.40),
while **epsilon-greedy** (≈ 1,180) and **Thompson sampling** (best final regret
≈ 0.036) win by exploring. See `results/bandit_sim.json`.

## Explicit non-goals

- No random train/test split.
- No hyperparameter search before CF is beaten cleanly.
- No claim of production readiness.
- No live A/B test — `AB_TEST_PLAN.md` is a design artifact only.
