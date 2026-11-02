# ADR 0001: Logic lives in a Python package; notebooks are thin wrappers

- Status: accepted
- Date: 2026-11-02

## Context

Notebook-centric pipelines are hard to test and review: logic is duplicated across cells,
diffs of `.ipynb` JSON are unreadable, and nothing stops a notebook from diverging from the
code that the tests exercise.

## Decision

- All logic lives in `src/pharmacy_demand_forecasting/`.
- Notebooks in `notebooks/` are stored in Databricks source format (`.py` files beginning with
  `# Databricks notebook source`, cells separated by `# COMMAND ----------`). Each notebook only
  reads parameters and calls package entry points.
- The same entry points run locally via `python -m pharmacy_demand_forecasting.pipeline` and as
  tasks of the Databricks Asset Bundle job defined in `databricks.yml`.
- Tests cover the package, not the notebooks.

## Consequences

- Notebook diffs are plain Python and reviewable.
- A notebook cannot contain untested logic without it being obvious in review.
- Interactive exploration still happens in notebooks, but anything kept moves into the package.
