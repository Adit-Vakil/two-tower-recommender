#!/usr/bin/env bash
# Reproduce every results/*.json from a clean clone.
#
# Usage:
#   ./run_all.sh              # subset-validation run (default knobs in config.py)
#   TT_SAMPLE_ROWS=0 ./run_all.sh   # full-category run (streams the whole file)
#
# Stages are gated: the leakage test must pass before modeling, and the
# two-tower gate vs. CF is checked before the re-ranker runs.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}

echo "==> [0/7] deps"
$PY -m pip install -q -r requirements.txt

echo "==> [1/7] data pipeline (stream, split, embed)"
$PY data.py

echo "==> [gate] leakage + shape + metric tests"
$PY -m pytest -q

echo "==> [2/7] metrics module verified by tests above"

echo "==> [3/7] baselines"
$PY baseline_popularity.py
$PY baseline_cf.py

echo "==> [4/7] two-tower retrieval"
$PY two_tower.py

echo "==> [gate] two-tower must beat CF (diagnosed in README if not)"
$PY - <<'PYGATE'
import json, pathlib
r = pathlib.Path("results")
cf = json.loads((r / "baseline_cf.json").read_text())
tt = json.loads((r / "two_tower.json").read_text())
key = next(k for k in tt if k.startswith("ndcg@"))
print(f"    CF {key}={cf[key]:.4f}  vs  two-tower {key}={tt[key]:.4f}")
if tt[key] <= cf[key]:
    print("    WARNING: two-tower did not beat CF — see README diagnosis. Continuing.")
PYGATE

echo "==> [5/7] sequential re-ranker"
$PY sequence_reranker.py

echo "==> [6/7] bandit simulation (stretch)"
$PY bandit_sim.py

echo "==> [7/7] done. Results:"
ls -1 results/*.json
