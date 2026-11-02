# ADR 0003: Rolling-origin backtesting

- Status: accepted
- Date: 2026-11-02

## Context

A single random train/test split leaks future information into training for time series and
gives one noisy estimate of accuracy. A single temporal holdout is better but still depends on
one particular season.

## Decision

- Evaluate every model with a rolling-origin backtest: 4 cutoffs, each followed by a full
  horizon (42 days for stores, 28 days for ATC classes). Cutoffs are spaced by one horizon so
  test windows do not overlap.
- At each cutoff, models are trained only on data up to and including the cutoff.
- Every reported number in the README and findings comes from this backtest, aggregated over
  cutoffs (and shown per cutoff in the artifacts).
- Scaled metrics (MASE, RMSSE) use the in-sample seasonal-naive error computed on the
  training window of the same cutoff.

## Consequences

- Backtests are 4× the training cost of a single split; acceptable at this data size.
- Results are comparable across models because they share cutoffs, horizons and exclusion rules.
