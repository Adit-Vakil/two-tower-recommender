"""Stage 6 (stretch) — cold-start exploration bandit *simulation*.

IMPORTANT: this is a SIMULATION on held-out offline data, not a live bandit and
not a production deployment. It illustrates why an explore/exploit policy beats
a pure-greedy (exploit-only) policy when new "cold" items arrive with unknown
reward — the recurring cold-start problem in recommenders.

Setup
-----
Each item is a Bernoulli arm whose latent reward probability is derived from its
observed mean rating (a stand-in for "if shown, will the user engage?"). A
greedy policy that trusts only early observations gets stuck on whatever looked
good first; epsilon-greedy and Thompson sampling keep probing cold arms and
converge to the genuinely best items, so their cumulative regret is lower.

We compare: greedy, epsilon-greedy, and Thompson sampling (Beta-Bernoulli).
"""
from __future__ import annotations

import json
import time

import numpy as np

import config


def build_arms(rng, n_arms=500):
    """Latent reward prob per arm, derived from observed item quality.

    Amazon ratings cluster at 4-5, so raw mean-rating gives almost no spread and
    exploration wouldn't matter. We instead map each sampled item's *quality
    percentile* onto a wide reward range [0.02, 0.95], so there is a clear best
    arm and a long tail of worse ones — the regime where explore/exploit
    actually matters. Falls back to a synthetic Beta spread if the cache is
    unavailable so the sim runs standalone.
    """
    try:
        import pandas as pd

        df = pd.read_parquet(config.INTERACTIONS_PARQUET)
        item_mean = df.groupby("item_id").rating.mean().dropna()
        vals = item_mean.sample(min(n_arms, len(item_mean)), random_state=config.SEED).to_numpy()
        ranks = vals.argsort().argsort()  # 0..n-1 quality order
        p = 0.02 + 0.93 * (ranks / max(len(ranks) - 1, 1))
    except Exception:
        p = rng.beta(2, 5, size=n_arms)
    return p.astype(np.float64)


def _exploit_arm(successes, counts, rng):
    """Argmax empirical mean with random tie-breaking (unseen arms count as 0)."""
    n = len(counts)
    means = np.divide(successes, counts, out=np.zeros(n), where=counts > 0)
    mx = means.max()
    return int(rng.choice(np.flatnonzero(means >= mx - 1e-12)))


def simulate(true_p, policy, rng, rounds):
    """Run one policy for `rounds` pulls; return per-round instantaneous regret.

    Policies:
      greedy   : pure exploit (epsilon=0). With no optimism it locks onto the
                 first arm that looks good and never discovers better ones —
                 the cold-start failure mode.
      epsilon  : epsilon-greedy, 10% forced random exploration.
      thompson : Thompson sampling (Beta-Bernoulli posterior).
    """
    n = len(true_p)
    best = true_p.max()
    counts = np.zeros(n)
    successes = np.zeros(n)
    regret = np.empty(rounds)

    for t in range(rounds):
        if policy == "greedy":
            arm = _exploit_arm(successes, counts, rng)
        elif policy == "epsilon":
            arm = int(rng.integers(n)) if rng.random() < 0.1 else _exploit_arm(successes, counts, rng)
        elif policy == "thompson":
            arm = int(rng.beta(successes + 1, (counts - successes) + 1).argmax())
        else:
            raise ValueError(policy)

        reward = 1.0 if rng.random() < true_p[arm] else 0.0
        counts[arm] += 1
        successes[arm] += reward
        regret[t] = best - true_p[arm]

    return regret


def run():
    t0 = time.time()
    rng = np.random.default_rng(config.SEED)
    true_p = build_arms(rng)
    rounds = 20_000

    out = {"model": "bandit_sim", "note": "SIMULATION on offline data, not a live bandit",
           "n_arms": int(len(true_p)), "rounds": rounds, "best_arm_p": round(float(true_p.max()), 4)}
    for policy in ("greedy", "epsilon", "thompson"):
        # fresh rng stream per policy for a fair comparison
        regret = simulate(true_p, policy, np.random.default_rng(config.SEED + 1), rounds)
        out[policy] = {
            "cumulative_regret": round(float(regret.sum()), 2),
            "final_avg_regret_last_1k": round(float(regret[-1000:].mean()), 5),
        }
    out["seconds"] = round(time.time() - t0, 1)

    path = config.RESULTS_DIR / "bandit_sim.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"[bandit] {json.dumps(out, indent=2)}")
    print(f"[bandit] wrote {path}")
    return out


if __name__ == "__main__":
    run()
