"""Shared configuration: paths and tunable knobs.

Everything that varies between a fast subset-validation run and a full
1M+ run is controlled here via environment variables so run_all.sh can
scale the pipeline up without code changes.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# --- dataset selection -------------------------------------------------------
CATEGORY = os.environ.get("TT_CATEGORY", "Electronics")

# McAuley Lab Amazon Reviews 2023 direct-download URLs (gzipped JSONL).
# We stream these rather than downloading in full — see data.py.
REVIEW_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
    f"raw/review_categories/{CATEGORY}.jsonl.gz"
)
META_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
    f"raw/meta_categories/meta_{CATEGORY}.jsonl.gz"
)

# --- sampling knobs (subset validation vs full run) --------------------------
# Number of raw review records to stream before stopping. The default keeps a
# clean-clone validation run to a few minutes on CPU. Set TT_SAMPLE_ROWS=0 to
# stream the entire category (the full 1M+ run).
SAMPLE_ROWS = int(os.environ.get("TT_SAMPLE_ROWS", "2000000"))

# Minimum interactions per user to be kept. Users below this are cold-start and
# are excluded from evaluation (see README). The spec requires >= 3 so that a
# user has at least train + val + test.
MIN_USER_INTERACTIONS = int(os.environ.get("TT_MIN_USER_INTERACTIONS", "3"))
# Drop ultra-rare items (appear fewer than this many times); they cannot support
# co-occurrence CF and add noise. Kept low to preserve cold-ish items for the
# content-signal experiment.
MIN_ITEM_INTERACTIONS = int(os.environ.get("TT_MIN_ITEM_INTERACTIONS", "5"))

# Cap on metadata records to stream. The full category meta file is multi-GB;
# we stop after this many records (or once every needed item is found). Items
# not matched by then fall back to title-only / empty text. Set to 0 to stream
# the entire meta file (the full run).
MAX_META_ROWS = int(os.environ.get("TT_MAX_META_ROWS", "600000"))

# --- text embedding ----------------------------------------------------------
TEXT_MODEL = os.environ.get("TT_TEXT_MODEL", "all-MiniLM-L6-v2")
TEXT_EMB_DIM = 384  # all-MiniLM-L6-v2 output dim

# --- evaluation --------------------------------------------------------------
K = int(os.environ.get("TT_K", "10"))
CANDIDATES_K = int(os.environ.get("TT_CANDIDATES_K", "100"))  # retrieval -> rerank

# --- reproducibility ---------------------------------------------------------
SEED = int(os.environ.get("TT_SEED", "42"))

# --- cached artifact paths ---------------------------------------------------
INTERACTIONS_PARQUET = DATA_DIR / "interactions.parquet"
ITEMS_PARQUET = DATA_DIR / "items.parquet"
TRAIN_PARQUET = DATA_DIR / "train.parquet"
VAL_PARQUET = DATA_DIR / "val.parquet"
TEST_PARQUET = DATA_DIR / "test.parquet"
USER_HISTORY_PARQUET = DATA_DIR / "user_history.parquet"
ITEM_EMB_NPY = DATA_DIR / "item_text_embeddings.npy"
ITEM_EMB_IDS = DATA_DIR / "item_text_embedding_ids.json"
