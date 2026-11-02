# Design: Pharmacy Demand Forecasting → Reorder Points

## Problem

A drugstore chain needs (a) daily store-level sales forecasts for staffing and replenishment
planning six weeks out and (b) unit-level forecasts per drug class so a pharmacy can set reorder
points that hit a target service level without carrying excess stock. Point forecasts are not
enough: a reorder point is a statement about the upper tail of lead-time demand, so the system
must produce calibrated quantiles (P10 / P50 / P90).

## Users

| User | Need |
|---|---|
| Category / replenishment planner | Weekly order-up-to levels per drug class, with expected stockout risk |
| Store operations | Six-week daily sales outlook per store |
| Data science team | A reproducible backtest that every model change is judged against |

## Non-goals

- No real-time serving API; forecasts are batch outputs written to gold tables.
- No price optimisation or promotion planning (promotions are inputs, not decisions).
- No per-SKU forecasting; the unit of analysis is store (Rossmann schema) and ATC drug class.
- No clinical or prescribing logic.

## Data

| Source | Grain | Notes |
|---|---|---|
| Rossmann Store Sales schema | store × day, 1,115 stores, 2013-01-01 → 2015-07-31 | Promotions, state/school holidays, store attributes; 180 stores have a gap in H2 2014 |
| Pharma Sales (ATC) schema | ATC class × day, 8 classes, 2014-01-02 → 2019-10-08 | Units sold; Rx-dominant vs OTC-dominant classes |
| `holidays` package | day | German public holidays for both datasets |
| Influenza signal | ISO week | Seasonal flu curve (WHO FluNet-style), used lagged as an exogenous feature |

When raw Kaggle CSVs are absent from `data/raw/`, a seeded generator
(`io/synthetic_data.py`) produces data with the same schemas so the whole pipeline runs offline
and in CI. **All metrics in this repository are measured on the seeded synthetic data** unless
stated otherwise.

## Architecture

```
raw CSV / generator → bronze (Parquet, as-ingested + lineage columns)
                    → silver (typed, pandera-validated, calendar-complete, closed days flagged)
                    → gold   (origin-anchored feature tables)
                    → models (baselines, global LightGBM point + quantile, MinTrace reconciliation)
                    → rolling-origin backtest (WAPE, MASE, RMSSE, bias, pinball, coverage)
                    → inventory policy simulation ((R, S) review, lead times, service levels)
                    → report + dashboard
```

All logic lives in the `pharmacy_demand_forecasting` package. Databricks notebooks in
`notebooks/` are thin source-format wrappers (ADR 0001). Local execution uses pandas, pyarrow
and DuckDB (ADR 0002).

### Forecasting formulation

Direct multi-horizon forecasting with **origin-anchored features**: for a forecast origin *t*
and target date *t + h*, every target-derived feature is computed from observations at or
before *t*. Calendar, holiday, promotion and store attributes describe the target date and are
known in advance. One global model is trained per dataset across all series and all horizons,
with `h` as a feature.

## Evaluation plan

- Rolling-origin backtest, 4 cutoffs, horizon 42 days (stores) / 28 days (ATC) — ADR 0003.
- Metrics: WAPE (primary), MASE and RMSSE (scaled by in-sample seasonal-naive error), bias,
  pinball loss averaged over P10/P50/P90, and empirical P10–P90 coverage (target 80%).
- Closed store-days are excluded from both training targets and metrics.
- Baselines: seasonal naive (m = 7), seasonal exponential smoothing, moving average (28 days).
- Inventory: (R, S) periodic-review simulation on the 8 ATC series, comparing a classic
  `MA × (R + L) + z·σ·√(R + L)` policy against a quantile-forecast policy **at matched average
  inventory**.

## Risks

| Risk | Mitigation |
|---|---|
| Target leakage through lag/rolling features | Origin-anchored features + poisoning tests (ADR 0004) |
| Synthetic data flatters the model | Generator includes noise, regime shifts, gaps and closures; numbers labelled as synthetic |
| Quantiles mis-calibrated | Conformal adjustment on a calibration window; coverage reported per cutoff |
| Closed days treated as zero demand | Silver flags `is_open`; target set to null; excluded from metrics |
| Notebook logic drifts from package | Notebooks only import and call package functions |
