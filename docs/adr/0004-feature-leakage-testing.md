# ADR 0004: Anti-leakage verification by target poisoning

- Status: accepted
- Date: 2026-11-02

## Context

Lag and rolling-window features are the most common source of silent leakage in forecasting
pipelines: an off-by-one in a window or a groupby that crosses the forecast origin produces a
model that looks excellent in backtests and fails in production.

## Decision

- A feature row for origin *t* and target *t + h* may use target values only at dates ≤ *t*.
- `tests/test_leakage.py` enforces this by poisoning: build features, then set every target
  value after *t* to `999999`, rebuild, and assert that every feature for origin *t* is
  identical. The test runs for both datasets and for multiple origins and horizons.
- A second test asserts the converse: changing a value at or before *t* *does* change some
  feature, so the test cannot pass vacuously.

## Consequences

- Any new target-derived feature is automatically covered once it is added to the feature
  builder.
- Exogenous variables that are not known in advance (the flu index) must be lagged to the
  origin, and the same poisoning test covers them.
