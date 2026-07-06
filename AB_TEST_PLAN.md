# A/B Test Design — Two-Tower + Sequential Re-Ranker vs. Production Baseline

**Status: design artifact.** This is the experiment we *would* run to validate
the model online. Nothing here has been executed — this project is offline
research on public data. The offline results (see `README.md`) motivate the
hypothesis; this plan is how we would confirm it causally in production.

---

## 1. Hypothesis

The two-tower retrieval + SASRec re-ranker pipeline surfaces more relevant
items than the incumbent ranker, increasing user engagement without regressing
latency or catalog diversity.

- **Null (H₀):** treatment CTR ≤ control CTR.
- **Alternative (H₁):** treatment CTR > control CTR by at least the MDE.

We test one-sided at the ranking layer but power the sample for a two-sided test
(more conservative) so the same readout can detect an unexpected regression.

---

## 2. Unit of randomization

**User-level** randomization (hash `user_id` → bucket), *not* request-level.
Recommendations are personalized and sticky across a session; request-level
splitting would contaminate a user with both experiences and violate SUTVA.
Bucketing is deterministic on a salted hash so a user stays in the same arm for
the whole experiment (avoids within-user contamination and novelty churn).

---

## 3. Metrics

### Primary (decision metric)
- **Click-through rate (CTR)** = clicks on recommended items / recommendation
  impressions, aggregated per user then averaged (user is the unit).

Exactly one primary metric — it is the only thing that can *ship* the change.

### Secondary (supporting, not decision-making)
- Add-to-cart rate, downstream conversion rate.
- Mean reciprocal rank of the first click (ranking quality proxy).

### Guardrail metrics (must **not** regress; ship is blocked if they do)
| Guardrail | Threshold (non-inferiority) | Why |
|---|---|---|
| p95 recommendation latency | ≤ +15 ms vs control | Two-tower ANN + a Transformer re-rank adds compute; must stay within budget. |
| Catalog diversity (intra-list distinct categories @10) | ≥ −2% relative | Guards against the model collapsing onto a few popular items. |
| Cold-/long-tail item exposure (% impressions to bottom-80% items) | ≥ −2% relative | Guards against a rich-get-richer feedback loop. |
| Error / timeout rate | ≤ +0.1% absolute | Serving-health guardrail. |

Guardrails are tested for **non-inferiority**, not superiority, and use a
one-sided test at the same α.

---

## 4. Minimum Detectable Effect (MDE)

Baseline CTR (control) assumed **p₁ = 10%** (replace with the real production
value before launch). We power for a **relative MDE of 2%**, i.e. an absolute
lift of **δ = 0.002** (p₂ = 10.2%). A sub-2% relative CTR change is not worth the
added serving cost and complexity, so it is not worth powering below that.

---

## 5. Sample size / power calculation (formula shown, numbers computed)

Two-proportion comparison, significance **α = 0.05 (two-sided)**, power
**1 − β = 0.80**. Required sample size **per arm**:

```
        ( z_{1-α/2} · √(2·p̄·(1-p̄))  +  z_{1-β} · √(p₁(1-p₁) + p₂(1-p₂)) )²
  n  =  ─────────────────────────────────────────────────────────────────────
                                    (p₂ − p₁)²
```

where `p̄ = (p₁ + p₂)/2`, `z_{1-α/2} = 1.960`, `z_{1-β} = 0.842`.

Plugging in p₁ = 0.100, p₂ = 0.102, p̄ = 0.101:

```
  √(2 · 0.101 · 0.899)          = √0.181598 = 0.42615
  √(0.1·0.9 + 0.102·0.898)      = √0.181596 = 0.42614
  numerator = (1.960·0.42615 + 0.842·0.42614)²
            = (0.83526 + 0.35881)² = (1.19407)² = 1.42580
  denominator = (0.002)² = 0.000004
  n = 1.42580 / 0.000004 ≈ 356,451 users per arm
```

**≈ 356,000 users per arm → ≈ 713,000 users total** for a 50/50 split at full
ramp. (A quick sanity check with the simplified pooled form
`n ≈ (z_{1-α/2}+z_{1-β})² · 2p̄(1-p̄) / δ²` gives ≈ 355,900 — same order,
confirming the arithmetic.)

### Sensitivity to MDE (same α, power, p₁ = 0.10)
| Relative MDE | Absolute δ | n per arm | Total (2 arms) |
|---|---|---|---|
| 1% | 0.001 | ≈ 1,428,000 | ≈ 2.86 M |
| 2% | 0.002 | ≈ 356,000 | ≈ 713,000 |
| 3% | 0.003 | ≈ 158,000 | ≈ 316,000 |
| 5% | 0.005 | ≈ 57,000 | ≈ 114,000 |

(n scales with 1/δ², so halving the detectable effect quadruples the cost.)

### Duration
With an assumed **200,000 eligible users/day** and a 50/50 split at full ramp,
each arm accrues 100,000 users/day, so 356,000/arm needs **≈ 3.6 days** of
full-ramp exposure. We run a **minimum of 2 full weeks** regardless, to absorb
day-of-week seasonality and let the novelty effect decay — never stop at the
moment significance is first reached (see §7).

---

## 6. Ramp plan

Staged rollout, holding at each stage long enough to read guardrails before
increasing exposure:

| Stage | Treatment traffic | Purpose | Gate to advance |
|---|---|---|---|
| 1 | 1% | Serving-health / smoke test | No guardrail breach, no error spike (≥ 24 h) |
| 2 | 10% | Early metric read, latency under load | Guardrails green, no severe CTR regression (≥ 2 days) |
| 3 | 50% | Powered primary read | Full sample size reached, ≥ 2 weeks elapsed |
| 4 | 100% | Ship | Primary significant & positive, guardrails green |

Ramp-down is symmetric: any guardrail breach at any stage auto-reverts to the
previous stage.

---

## 7. Stopping rules

- **No peeking / no optional stopping.** The decision read happens once, at the
  pre-registered end (sample size **and** ≥ 2 weeks both met). Repeatedly
  checking a fixed-horizon test and stopping on first significance inflates the
  false-positive rate far above 5%.
- If interim looks are required, use a **sequential design with alpha-spending**
  (O'Brien–Fleming boundaries) or a Bayesian test with a pre-set decision
  threshold — and budget the sample for it. Do not mix fixed-horizon powering
  with ad-hoc peeking.
- **Hard stop (safety):** auto-halt immediately if any guardrail breaches its
  threshold with p < 0.01, or if error/timeout rate spikes — independent of the
  primary metric.
- **Sample Ratio Mismatch (SRM) check:** if the observed arm split deviates from
  50/50 with χ² p < 0.001, the readout is invalid (assignment/logging bug) —
  halt and debug before trusting any metric.

---

## 8. Analysis

- Primary: two-proportion z-test (or logistic regression with pre-registered
  covariates: platform, tenure, activity decile) for the CTR difference, with a
  95% CI on the absolute lift. Ship only if the CI lower bound > 0.
- Guardrails: one-sided non-inferiority tests at α = 0.05.
- **Multiple comparisons:** only the primary metric gates the ship decision;
  secondary metrics are descriptive. Guardrails use a Bonferroni-adjusted α
  across the guardrail family.
- Report effect sizes with confidence intervals, not just p-values.

---

## 9. Threats to validity & mitigations

- **Novelty effect:** early CTR bump that decays — mitigated by the ≥ 2-week
  minimum and by inspecting the daily trend, not just the pooled average.
- **Primacy / learning effect:** the sequential model improves as it sees more
  user history — segment the readout by new vs. returning users.
- **Network / marketplace effects:** shifting exposure toward some items can
  starve others (interference between arms via shared inventory). User-level
  randomization limits but does not eliminate this; monitor the long-tail
  exposure guardrail and consider a cluster-randomized design if interference
  is material.
- **Seasonality:** run across full weeks; avoid launching over a holiday.
