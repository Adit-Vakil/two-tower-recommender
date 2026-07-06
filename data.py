"""Stage 1 — data pipeline.

Downloads (streams) one category of the Amazon Reviews 2023 dataset
(McAuley Lab), builds the interaction / item-feature / user-history tables,
performs a *time-based* leave-last-interaction-per-user split, and caches a
sentence-transformer embedding matrix over item text.

Key correctness point for recsys: the split is **leave-last-out by
timestamp**, never random. Per user, sorted by time:
    test = last interaction, val = second-to-last, train = everything before.

Run directly to (re)build all cached artifacts:
    python data.py

Everything is cached to data/*.parquet + data/*.npy so downstream stages and
repeated runs never re-download or re-embed.
"""
from __future__ import annotations

import gzip
import io
import json
import ssl
import sys
import urllib.request

import numpy as np
import pandas as pd

import config

try:
    import certifi

    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:  # fall back to system defaults
    _SSL_CTX = ssl.create_default_context()


# ---------------------------------------------------------------------------
# streaming download
# ---------------------------------------------------------------------------
def _stream_jsonl_gz(url: str, max_rows: int = 0):
    """Yield decoded JSON objects from a remote gzipped JSONL file.

    Streams over HTTP and decompresses on the fly so we can stop early after
    `max_rows` records without downloading the full multi-GB file. max_rows=0
    means read the entire file.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "two-tower-recommender/1.0"})
    with urllib.request.urlopen(req, context=_SSL_CTX) as resp:
        with gzip.GzipFile(fileobj=resp) as gz:
            reader = io.TextIOWrapper(gz, encoding="utf-8")
            for i, line in enumerate(reader):
                if max_rows and i >= max_rows:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


# ---------------------------------------------------------------------------
# interaction table
# ---------------------------------------------------------------------------
def build_interactions() -> pd.DataFrame:
    """Stream reviews -> (user_id, item_id, timestamp, rating) interaction table.

    Uses `parent_asin` as the item id so review variants collapse to one item
    (this also matches how the metadata file is keyed). Applies iterative
    k-core filtering: users with < MIN_USER_INTERACTIONS and items with
    < MIN_ITEM_INTERACTIONS are removed until stable.
    """
    print(f"[data] streaming reviews from {config.REVIEW_URL}", flush=True)
    rows = []
    for i, rec in enumerate(_stream_jsonl_gz(config.REVIEW_URL, config.SAMPLE_ROWS)):
        user = rec.get("user_id")
        item = rec.get("parent_asin") or rec.get("asin")
        ts = rec.get("timestamp")
        rating = rec.get("rating")
        if user is None or item is None or ts is None:
            continue
        rows.append((user, item, int(ts), float(rating) if rating is not None else np.nan))
        if (i + 1) % 500_000 == 0:
            print(f"[data]   streamed {i + 1:,} raw reviews, kept {len(rows):,}", flush=True)

    df = pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp", "rating"])
    print(f"[data] raw interactions: {len(df):,}", flush=True)

    # Collapse repeat (user, item) interactions to the earliest one, so each
    # held-out test target is an item genuinely novel to that user's history.
    df = df.sort_values("timestamp").drop_duplicates(["user_id", "item_id"], keep="first")

    df = _kcore_filter(df)
    print(
        f"[data] after k-core (user>={config.MIN_USER_INTERACTIONS}, "
        f"item>={config.MIN_ITEM_INTERACTIONS}): {len(df):,} interactions, "
        f"{df.user_id.nunique():,} users, {df.item_id.nunique():,} items",
        flush=True,
    )
    return df.reset_index(drop=True)


def _kcore_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Iteratively drop low-degree users/items until the graph is stable."""
    while True:
        n0 = len(df)
        uc = df.user_id.value_counts()
        df = df[df.user_id.isin(uc[uc >= config.MIN_USER_INTERACTIONS].index)]
        ic = df.item_id.value_counts()
        df = df[df.item_id.isin(ic[ic >= config.MIN_ITEM_INTERACTIONS].index)]
        if len(df) == n0:
            return df


# ---------------------------------------------------------------------------
# item feature table
# ---------------------------------------------------------------------------
def build_items(item_ids: set[str]) -> pd.DataFrame:
    """Stream metadata for the items we kept -> item feature table.

    Extracts category, price, and a text blob (title + features + description)
    used for the content embedding. Streams until every needed item is found
    or the file ends; items with no metadata get a title-only fallback.
    """
    print(
        f"[data] streaming metadata from {config.META_URL} "
        f"(cap {config.MAX_META_ROWS:,} rows)",
        flush=True,
    )
    need = set(item_ids)
    found = {}
    for n, rec in enumerate(_stream_jsonl_gz(config.META_URL, config.MAX_META_ROWS)):
        if (n + 1) % 200_000 == 0:
            print(
                f"[data]   scanned {n + 1:,} meta rows, matched "
                f"{len(found):,}/{len(item_ids):,}",
                flush=True,
            )
        item = rec.get("parent_asin")
        if item is None or item not in need:
            continue
        title = (rec.get("title") or "").strip()
        features = rec.get("features") or []
        description = rec.get("description") or []
        cats = rec.get("categories") or []
        category = cats[-1] if cats else (rec.get("main_category") or "")
        price = _parse_price(rec.get("price"))
        text = " ".join(
            [title]
            + [str(f) for f in features]
            + [str(d) for d in description]
        ).strip()
        found[item] = {
            "item_id": item,
            "category": category,
            "price": price,
            "text": text if text else title,
        }
        need.discard(item)
        if not need:
            break

    # Title-only fallback for items with no metadata record.
    for item in need:
        found[item] = {"item_id": item, "category": "", "price": np.nan, "text": ""}

    items = pd.DataFrame(list(found.values()))
    n_text = int((items.text.str.len() > 0).sum())
    print(
        f"[data] item features: {len(items):,} items, {n_text:,} with text "
        f"({len(need):,} missing metadata)",
        flush=True,
    )
    return items.reset_index(drop=True)


def _parse_price(raw) -> float:
    if raw is None:
        return np.nan
    try:
        return float(str(raw).replace("$", "").replace(",", "").strip())
    except (ValueError, AttributeError):
        return np.nan


# ---------------------------------------------------------------------------
# time-based leave-last-out split
# ---------------------------------------------------------------------------
def split_leave_last_out(interactions: pd.DataFrame):
    """Per-user time-ordered split: train / val (2nd-last) / test (last).

    Guarantees the test timestamp is strictly greater than every training
    timestamp for that user (rare boundary ties are dropped from eval, and the
    count is reported) so the leakage gate holds by construction.
    """
    df = interactions.sort_values(["user_id", "timestamp"], kind="mergesort")
    train_rows, val_rows, test_rows = [], [], []
    dropped_ties = 0

    for _, g in df.groupby("user_id", sort=False):
        recs = g.to_dict("records")
        if len(recs) < config.MIN_USER_INTERACTIONS:
            continue  # cold-start; excluded from eval (kept out of all splits)
        train, val, test = recs[:-2], recs[-2], recs[-1]
        max_train_ts = max(r["timestamp"] for r in train)
        # Require a strict total order at the boundary: train < val < test.
        if (
            val["timestamp"] <= max_train_ts
            or test["timestamp"] <= max_train_ts
            or test["timestamp"] <= val["timestamp"]
        ):
            # Boundary timestamp tie -> ambiguous ordering. Keep the user's
            # history in train but drop them from eval to keep the split honest.
            train_rows.extend(recs)
            dropped_ties += 1
            continue
        train_rows.extend(train)
        val_rows.append(val)
        test_rows.append(test)

    cols = ["user_id", "item_id", "timestamp", "rating"]
    train = pd.DataFrame(train_rows, columns=cols).reset_index(drop=True)
    val = pd.DataFrame(val_rows, columns=cols).reset_index(drop=True)
    test = pd.DataFrame(test_rows, columns=cols).reset_index(drop=True)
    print(
        f"[data] split -> train {len(train):,} / val {len(val):,} / test {len(test):,} "
        f"({dropped_ties:,} users dropped from eval on timestamp ties)",
        flush=True,
    )
    return train, val, test


def build_user_history(train: pd.DataFrame) -> pd.DataFrame:
    """Ordered training-interaction item sequence per user (for towers/reranker)."""
    hist = (
        train.sort_values(["user_id", "timestamp"], kind="mergesort")
        .groupby("user_id")["item_id"]
        .apply(list)
        .reset_index()
        .rename(columns={"item_id": "history"})
    )
    return hist


# ---------------------------------------------------------------------------
# text embeddings (cached)
# ---------------------------------------------------------------------------
def build_text_embeddings(items: pd.DataFrame):
    """Embed item text with a sentence-transformer and cache to disk.

    The embedding matrix is aligned to the id order in ITEM_EMB_IDS. This is
    the content signal the item tower concatenates onto its ID embedding.
    """
    from sentence_transformers import SentenceTransformer

    print(f"[data] embedding {len(items):,} items with {config.TEXT_MODEL}", flush=True)
    model = SentenceTransformer(config.TEXT_MODEL)
    texts = items.text.fillna("").tolist()
    emb = model.encode(
        texts,
        batch_size=256,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    np.save(config.ITEM_EMB_NPY, emb)
    with open(config.ITEM_EMB_IDS, "w") as f:
        json.dump(items.item_id.tolist(), f)
    print(f"[data] cached embeddings {emb.shape} -> {config.ITEM_EMB_NPY.name}", flush=True)
    return emb


# ---------------------------------------------------------------------------
# loaders for downstream stages
# ---------------------------------------------------------------------------
def load_splits():
    return (
        pd.read_parquet(config.TRAIN_PARQUET),
        pd.read_parquet(config.VAL_PARQUET),
        pd.read_parquet(config.TEST_PARQUET),
    )


def load_items():
    return pd.read_parquet(config.ITEMS_PARQUET)


def load_user_history():
    return pd.read_parquet(config.USER_HISTORY_PARQUET)


def load_text_embeddings():
    """Return (embedding_matrix, {item_id: row_index})."""
    emb = np.load(config.ITEM_EMB_NPY)
    with open(config.ITEM_EMB_IDS) as f:
        ids = json.load(f)
    return emb, {item: i for i, item in enumerate(ids)}


# ---------------------------------------------------------------------------
# main build
# ---------------------------------------------------------------------------
def main():
    # Resumable: reuse cached artifacts so a re-run never re-streams reviews.
    if config.INTERACTIONS_PARQUET.exists():
        print("[data] reusing cached interactions.parquet", flush=True)
        interactions = pd.read_parquet(config.INTERACTIONS_PARQUET)
    else:
        interactions = build_interactions()
        if interactions.empty:
            print("[data] ERROR: no interactions after filtering — check network/knobs", file=sys.stderr)
            sys.exit(1)
        interactions.to_parquet(config.INTERACTIONS_PARQUET)

    if config.ITEMS_PARQUET.exists():
        print("[data] reusing cached items.parquet", flush=True)
        items = pd.read_parquet(config.ITEMS_PARQUET)
    else:
        items = build_items(set(interactions.item_id.unique()))
        items.to_parquet(config.ITEMS_PARQUET)

    train, val, test = split_leave_last_out(interactions)
    train.to_parquet(config.TRAIN_PARQUET)
    val.to_parquet(config.VAL_PARQUET)
    test.to_parquet(config.TEST_PARQUET)

    build_user_history(train).to_parquet(config.USER_HISTORY_PARQUET)

    if config.ITEM_EMB_NPY.exists() and config.ITEM_EMB_IDS.exists():
        print("[data] reusing cached text embeddings", flush=True)
    else:
        build_text_embeddings(items)

    print("[data] done.", flush=True)


if __name__ == "__main__":
    main()
