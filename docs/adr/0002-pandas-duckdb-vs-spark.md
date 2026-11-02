# ADR 0002: Right-size the engine — pandas / pyarrow / DuckDB locally, Delta on Databricks

- Status: accepted
- Date: 2026-11-02

## Context

The largest table is ~1.05M store-days (1,115 stores × 942 days); the gold training table at
the 42-day horizon is a few million rows. This fits comfortably in memory on a laptop.

## Decision

- Use pandas for transformations, pyarrow Parquet for storage of the bronze/silver/gold layers,
  and DuckDB for ad-hoc SQL over Parquet (EDA, report queries).
- Layer boundaries are table-shaped (one Parquet file per table) so each maps one-to-one onto a
  Delta table when the bundle runs on Databricks.
- Do not introduce Spark until a single table no longer fits in driver memory.

## Consequences

- Local runs need no JVM or cluster; CI runs the full pipeline on a reduced store count.
- Moving to Spark later means rewriting the transformation functions, but the table contracts
  (pandera schemas) stay the same.
