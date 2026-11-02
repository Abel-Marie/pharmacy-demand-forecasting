# Findings — lab notebook

Every number below comes from the rolling-origin backtest (ADR 0003) on the seeded synthetic
data (`PDF_SEED=42`, 1,115 stores, 8 ATC classes). Metrics are pooled over 4 cutoffs; closed
store-days are excluded. WAPE is the primary metric; MASE/RMSSE are scaled by the in-sample
seasonal-naive error of the same cutoff; pinball is averaged over P10/P50/P90 and divided by
mean demand; coverage is the share of actuals inside P10–P90 (target 80%).

## 2026-11-02 — Statistical baselines

Baseline intervals are empirical: per-series error quantiles of the same baseline at 8 earlier
origins inside the training window.

**Stores — daily sales, 42-day horizon, cutoffs 2015-02-13 … 2015-06-19**

| Model | WAPE | MASE | RMSSE | Bias | Pinball | P10–P90 coverage |
|---|---|---|---|---|---|---|
| Seasonal naive (m=7) | 16.94% | 0.725 | 0.756 | +8.7% | 0.0494 | 82.2% |
| Seasonal exp. smoothing | 15.56% | 0.662 | 0.672 | +8.2% | 0.0441 | 81.7% |
| Moving average (28d) | 17.32% | 0.742 | 0.782 | −2.2% | 0.0556 | 85.8% |

**ATC classes — daily units, 28-day horizon, cutoffs 2019-06-18 … 2019-09-10**

| Model | WAPE | MASE | RMSSE | Bias | Pinball | P10–P90 coverage |
|---|---|---|---|---|---|---|
| Seasonal naive (m=7) | 60.11% | 0.974 | 0.932 | +4.3% | 0.1861 | 86.2% |
| Seasonal exp. smoothing | 45.22% | 0.725 | 0.684 | +2.7% | 0.1461 | 85.0% |
| Moving average (28d) | 45.34% | 0.746 | 0.699 | −1.0% | 0.1460 | 85.6% |

Observations

- Store sales: the seasonal naive baseline is biased upwards (+8.7%) because promotions run on
  alternating weeks — copying last week copies the *other* promotion state. Any model that
  uses the (known-in-advance) promotion calendar should beat it easily.
- ATC classes: daily counts are small (N05C averages ~1 unit/day), so the irreducible
  Poisson-type noise sets a high WAPE floor. Seasonal naive is the worst baseline here because
  copying a single noisy day doubles the variance; smoothing (ETS, MA) roughly halves the gap.
- The baseline to beat for ATC is ETS / MA at ~45% WAPE; for stores it is ETS at ~15.6%.
