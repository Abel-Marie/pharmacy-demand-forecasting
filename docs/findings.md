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

## 2026-11-02 — Global LightGBM, conformal quantiles, MinTrace (v0.1.0)

One global LightGBM per dataset, direct multi-horizon with origin-anchored features (ADR 0004),
trained on 16 weekly origins (stores) / 104 weekly origins (ATC) before each cutoff. The P10/P90
models are widened or narrowed by a split-conformal (CQR) offset learned on the last 4 weekly
origins before the cutoff.

| Dataset | Model | WAPE | MASE | RMSSE | Bias | Pinball | P10–P90 coverage |
|---|---|---|---|---|---|---|---|
| Stores | Best baseline (ETS) | 15.56% | 0.662 | 0.672 | +8.2% | 0.0441 | 81.7% |
| Stores | LightGBM point (L2) | 8.77% | 0.384 | 0.408 | −1.4% | — | — |
| Stores | LightGBM P50 + conformal P10/P90 | **8.67%** | 0.380 | 0.404 | −2.1% | 0.0275 | 85.9% |
| ATC | Best baseline (ETS) | 45.22% | 0.725 | 0.684 | +2.7% | 0.1461 | 85.0% |
| ATC | LightGBM point (L2) | **42.25%** | 0.720 | 0.684 | +1.0% | — | — |
| ATC | LightGBM P50 + conformal P10/P90 | 42.48% | 0.703 | 0.669 | −4.6% | 0.1316 | 80.6% |

WAPE improvement of the LightGBM P50 over seasonal naive: **48.8%** (stores) and **29.3%**
(ATC). Over the strongest baseline (ETS) the gains are 44.3% and 6.1% respectively.

- Stores: promotion flags for the target day and its neighbours carry 50% of the gain
  importance, then `lag_364` (19.5%) and weekday (12.7%). The model's main edge over the
  baselines is knowing the promotion calendar in advance.
- ATC: the gain over smoothing baselines is modest (45.2% → 42.5% WAPE). Daily counts of a
  single pharmacy are close to their Poisson noise floor; the remaining gain comes from
  seasonality (`lag_364`, Fourier terms) and the lagged flu signal for R03/N02BE.
- Calibration: the conformal step brings ATC coverage to 80.6% (target 80%). Stores are
  slightly over-covered at 85.9% — the CQR offsets learned on the 4 calibration origins
  (0.008–0.064 in scaled units) vary a lot between cutoffs; more calibration origins would
  stabilise this.

### Hierarchical reconciliation

Base forecasts for aggregate nodes come from a separate global LightGBM trained on the
aggregate series. Covariances for WLS/MinT use in-sample P50 residuals on the 12 most recent
training origins.

**Stores (weekly buckets: chain total → 4 store types → 1,115 stores)**

| Method | Total | Store type | Store |
|---|---|---|---|
| Base (incoherent) | 4.44% | 2.90% | 5.93% |
| Bottom-up | 3.18% | 3.19% | 5.93% |
| OLS | 4.03% | 4.09% | 6.86% |
| WLS (structural) | 2.71% | 2.73% | **5.76%** |
| MinTrace (shrink) | **2.22%** | **2.27%** | 9.52% |

**ATC (daily: total → Rx/OTC → 8 classes)**

| Method | Total | Segment | Class |
|---|---|---|---|
| Base (incoherent) | 19.56% | 25.09% | **42.48%** |
| Bottom-up | 19.67% | 25.25% | 42.48% |
| OLS | 19.28% | 25.05% | 42.96% |
| WLS (structural) | **19.16%** | **25.02%** | 42.59% |
| MinTrace (shrink) | 19.49% | 25.32% | 43.19% |

- MinTrace(shrink) gives the most accurate chain total and store-type forecasts but degrades
  individual stores from 5.9% to 9.5% WAPE. Hypothesis: the covariance is estimated from
  *in-sample* residuals; the aggregate model (5 series × 16 origins) overfits its training rows,
  so its residual variance is understated and MinT pushes aggregate errors down onto the stores.
  To test in v1.0.0: estimate W from out-of-sample residuals on the calibration window.
- WLS(structural) is the safe default: it improves every level of the store hierarchy.

### Tracking

Both backtests are logged as runs (params, per-model metrics, artifacts) and the P50 models are
registered as `stores-global-lgbm` v1 and `atc-global-lgbm` v1, promoted to `Production`
because they beat seasonal naive. MLflow is used when `PDF_MLFLOW_TRACKING_URI` is set; the
local JSON run log/registry otherwise.

## 2026-11-02 — Fix: MinTrace with out-of-sample residuals

Hypothesis from v0.1.0 confirmed. The calibration models (trained only on origins whose
targets end before the 4-origin calibration window) now also fit a P50; its residuals on the
calibration window estimate W for a `mint_shrink_oos` variant.

| Stores (weekly) | Total | Store type | Store |
|---|---|---|---|
| Base (incoherent) | 4.44% | 2.90% | 5.93% |
| MinT-shrink, in-sample W | 2.22% | 2.27% | 9.52% |
| MinT-shrink, out-of-sample W | 2.60% | 2.62% | **5.88%** |

With out-of-sample W, reconciliation improves every level relative to the base forecasts
(total −41%, store type −10%, store −1%). The in-sample variant buys a slightly better total
at the cost of a 61% worse store-level WAPE. On ATC, all methods are within ±1 pp at every
level (out-of-sample MinT: 19.44% / 25.41% / 42.73%); the 8-class hierarchy is too shallow
for reconciliation to matter.

## 2026-11-02 — Inventory simulation: z·σ vs forecast-quantile policy (v1.0.0)

Setup: (R, S) periodic review, R = 7 days, lead times {2, 5, 7} days, cycle service levels
{90, 95, 98}%, lost sales, 52 weekly reviews from 2018-09-26 to 2019-09-24 across the 8 ATC
classes.
- Policy A: `MA28·(R+L) + z·σ28·√(R+L)`.
- Policy B: Σ P50 over R+L plus `q_α·√(Σ P50)`. `q_α` is the α-quantile of standardised
  protection-interval errors, measured out-of-sample on the preceding 52 weeks with a model
  trained before that year.
- Both safety terms are scaled by `k ∈ [0, 3]` to trace inventory/stockout curves. B is
  interpolated at A's nominal (k = 1) average inventory.

| L | α | A stockout days | B stockout days @ A's inventory | Reduction | A fill rate | B fill rate @ A's inventory |
|---|---|---|---|---|---|---|
| 2 | 90% | 90 | 40.0 | 55.6% | 96.5% | 96.6% |
| 2 | 95% | 59 | 28.5 | 51.7% | 97.3% | 97.1% |
| 2 | 98% | 36 | 18.9 | 47.6% | 98.0% | 97.5% |
| 5 | 90% | 102 | 53.1 | 47.9% | 95.3% | 95.3% |
| 5 | 95% | 76 | 44.8 | 41.1% | 96.2% | 95.8% |
| 5 | 98% | 55 | 32.2 | 41.4% | 96.9% | 96.3% |
| 7 | 90% | 117 | 65.2 | 44.3% | 94.5% | 94.5% |
| 7 | 95% | 80 | 46.5 | 41.9% | 95.4% | 95.1% |
| 7 | 98% | 58 | 37.5 | 35.3% | 96.3% | 95.6% |

- Stockout days fall by 35–56% (mean 45.2%) at matched inventory. The gain shrinks as lead
  time and service level grow, where both policies hold a lot of stock anyway.
- Unit fill rate does **not** improve: it is unchanged at 90% and up to 0.7 pp lower at 98%.
  A per-class diagnostic (L = 2, α = 95%, both policies at k = 1, simulation window shifted by
  5 days because only one lead time was simulated) shows why. Policy B holds less N02BE stock
  (134 vs 160 units on average; stockout days 14 → 17) and more of every low-volume class,
  where stockout days fall sharply (e.g. N02BA 10 → 0, R03 13 → 5, M01AE 4 → 0). Fill rate is
  unit-weighted and N02BE is ~47% of units, so it barely moves. If the service agreement is
  unit fill rate, a per-class fill-rate target should replace cycle service level in Policy B.
- The calibrated error quantiles `q_α` are 2.7–5.8 standard units, far wider than a Poisson
  assumption (z = 1.28–2.05). Forecast error and over-dispersion both add to it, which is why
  the quantile has to be learned and not assumed.
