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
