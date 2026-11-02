# Changelog

All notable changes to this project are documented here. Versions follow SemVer.

## [0.1.0] — 2026-11-02

### Added
- Seeded generators reproducing the Rossmann store-sales and ATC pharmacy-sales Kaggle schemas
  (1,115 stores incl. the H2-2014 gap and closures; 8 ATC classes with flu-driven and spring
  seasonality), plus a Kaggle download script.
- Bronze ingestion with lineage columns; silver cleaning with pandera contracts, calendar
  completion, closed days flagged (null target, never zero) and Rx/OTC segmentation.
- DuckDB EDA module and notebook `03_eda`.
- Rolling-origin backtest engine (4 cutoffs; WAPE, MASE, RMSSE, bias, scaled pinball,
  P10–P90 coverage).
- Baselines: seasonal naive, seasonal exponential smoothing, moving average, with empirical
  prediction intervals.
- Gold origin-anchored features and target-poisoning anti-leakage tests.
- Global LightGBM point + P10/P50/P90 quantile models with split-conformal calibration.
- Hierarchical reconciliation (bottom-up, OLS, WLS, MinTrace-shrink) for ATC and stores.
- Experiment tracking (MLflow or local JSON) and model registry.

### Results (synthetic data, rolling-origin backtest)
- Stores: LightGBM P50 WAPE 8.67% vs 16.94% seasonal naive (−48.8%).
- ATC classes: LightGBM P50 WAPE 42.48% vs 60.11% seasonal naive (−29.3%); P10–P90
  coverage 80.6%.
