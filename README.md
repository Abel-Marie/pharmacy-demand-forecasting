# pharmacy-demand-forecasting
[![ci](https://github.com/Abel-Marie/pharmacy-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Abel-Marie/pharmacy-demand-forecasting/actions/workflows/ci.yml)

Daily demand forecasts with calibrated uncertainty (P10 / P50 / P90) for a 1,115-store
drugstore chain and for 8 ATC drug classes, turned into reorder points and stress-tested in an
inventory simulation. Built as a bronze → silver → gold medallion pipeline that runs locally in
one command and deploys as a Databricks Asset Bundle job.

**Headline results** (rolling-origin backtest, 4 cutoffs, seeded synthetic data — see
[Data](#data)):

- Store sales, 42-day horizon: global LightGBM WAPE **8.67%** vs **16.94%** for seasonal naive
  (**−48.8%**) and 15.56% for the best statistical baseline.
- Drug-class units, 28-day horizon: WAPE **42.48%** vs **60.11%** seasonal naive (**−29.3%**),
  with P10–P90 coverage of **80.6%** (target 80%) after conformal calibration.
- Reorder policy: at **matched average inventory**, ordering up to the forecast-quantile level
  cuts stockout days by **35–56%** (mean 45%) across 3 lead times × 3 service levels compared
  with the classic `MA·(R+L) + z·σ·√(R+L)` rule; unit fill rate is unchanged to within 0.7 pp.

## Architecture

```mermaid
flowchart LR
    RAW[Kaggle CSVs or seeded generator<br/>+ holidays + flu signal] --> B[(bronze<br/>raw Parquet + lineage)]
    B --> S[(silver<br/>typed, pandera-validated,<br/>calendar-complete)]
    S --> G[(gold<br/>origin-anchored features)]
    G --> TR[train<br/>baselines, global LightGBM,<br/>P10/P50/P90 + conformal]
    TR --> BT[rolling-origin backtest<br/>WAPE, MASE, RMSSE, bias,<br/>pinball, coverage]
    TR --> H[hierarchy<br/>bottom-up, WLS, MinTrace]
    BT --> INV[inventory policy<br/>R=7, L∈{2,5,7}, α∈{90,95,98}%]
    INV --> DASH[report + Streamlit dashboard]
    TR -.-> ML[(MLflow / local<br/>tracking + registry)]
    BT -.-> ML
```

All logic lives in `src/pharmacy_demand_forecasting/`. The nine notebooks in `notebooks/` are
Databricks source-format `.py` files that only call package functions, and `databricks.yml`
wires them into a single multi-task job.

## Quickstart

```bash
make setup      # uv sync (Python 3.12) incl. dev tools and optional extras
make data       # generate seeded raw data (if no Kaggle CSVs) → bronze → silver
make test       # 59 tests incl. target-poisoning leakage tests
make pipeline   # EDA, gold features, backtest, hierarchy, inventory simulation, report
make dashboard  # Streamlit app over data/artifacts
```

Without `make`, run the same targets directly, e.g.
`uv run python -m pharmacy_demand_forecasting.pipeline --stage all`. A full run takes about
15 minutes on a laptop (most of it is LightGBM on 1,115 stores × 4 cutoffs);
`PDF_N_STORES=60 ... --fast` finishes in about a minute and is what CI runs.

## Results

All tables are produced by `make pipeline` (`data/artifacts/report.md`) and recorded in
[`docs/findings.md`](docs/findings.md).

### Store sales — daily, 42-day horizon, 1,115 stores, cutoffs 2015-02-13 … 2015-06-19

| Model | WAPE | MASE | RMSSE | Bias | Scaled pinball | P10–P90 coverage |
|---|---|---|---|---|---|---|
| Seasonal naive (m=7) | 16.94% | 0.725 | 0.756 | +8.7% | 0.0494 | 82.2% |
| Seasonal exponential smoothing | 15.56% | 0.662 | 0.672 | +8.2% | 0.0441 | 81.7% |
| Moving average (28 d) | 17.32% | 0.742 | 0.782 | −2.2% | 0.0556 | 85.8% |
| Global LightGBM, L2 point | 8.77% | 0.384 | 0.408 | −1.4% | — | — |
| **Global LightGBM, P50 + conformal P10/P90** | **8.67%** | **0.380** | **0.404** | −2.1% | **0.0275** | 85.9% |

### ATC drug classes — daily units, 28-day horizon, 8 classes, cutoffs 2019-06-18 … 2019-09-10

| Model | WAPE | MASE | RMSSE | Bias | Scaled pinball | P10–P90 coverage |
|---|---|---|---|---|---|---|
| Seasonal naive (m=7) | 60.11% | 0.974 | 0.932 | +4.3% | 0.1861 | 86.2% |
| Seasonal exponential smoothing | 45.22% | 0.725 | 0.684 | +2.7% | 0.1461 | 85.0% |
| Moving average (28 d) | 45.34% | 0.746 | 0.699 | −1.0% | 0.1460 | 85.6% |
| Global LightGBM, L2 point | **42.25%** | 0.720 | 0.684 | +1.0% | — | — |
| **Global LightGBM, P50 + conformal P10/P90** | 42.48% | **0.703** | **0.669** | −4.6% | **0.1316** | **80.6%** |

Daily counts for a single pharmacy are close to their Poisson noise floor, so the margin over
smoothing baselines is small here; the larger value is the calibrated interval, which drives
the reorder policy below.

### Hierarchical reconciliation (WAPE by level)

| Method | Stores: chain total (weekly) | Store type | Store | ATC: total (daily) | Rx/OTC | Class |
|---|---|---|---|---|---|---|
| Base forecasts (incoherent) | 4.44% | 2.90% | 5.93% | 19.56% | 25.09% | 42.48% |
| Bottom-up | 3.18% | 3.19% | 5.93% | 19.67% | 25.25% | 42.48% |
| OLS | 4.03% | 4.09% | 6.86% | 19.28% | 25.05% | 42.96% |
| WLS (structural) | 2.71% | 2.73% | 5.76% | **19.16%** | **25.02%** | 42.59% |
| MinTrace-shrink, in-sample residuals | **2.22%** | **2.27%** | 9.52% | 19.49% | 25.32% | 43.19% |
| MinTrace-shrink, out-of-sample residuals | 2.60% | 2.62% | 5.88% | 19.44% | 25.41% | 42.73% |

Estimating the MinT covariance from in-sample residuals made individual stores much worse
(5.9% → 9.5%) because the boosted aggregate model overfits its own training rows. Switching to
out-of-sample residuals from the conformal calibration window fixes this: the reconciled
forecasts then beat the base forecasts at every level of the store hierarchy.

### Inventory policy simulation — 8 ATC classes, 52 weeks (2018-09-26 → 2019-09-24)

Periodic review every R = 7 days, lost sales.
- **Policy A:** `MA28·(R+L) + z_α·σ28·√(R+L)`.
- **Policy B:** the sum of P50 forecasts over R + L, plus the α-quantile of standardised
  protection-interval forecast error. That quantile is calibrated out-of-sample on the
  preceding year.

Policy B is evaluated **at Policy A's average inventory** by sweeping its safety multiplier.

| Lead time | Service level | A: avg inventory (units) | A: stockout days | B: stockout days @ same inventory | Reduction | A: fill rate | B: fill rate @ same inventory |
|---|---|---|---|---|---|---|---|
| 2 d | 90% | 331.9 | 90 | 40.0 | 55.6% | 96.5% | 96.6% |
| 2 d | 95% | 363.4 | 59 | 28.5 | 51.7% | 97.3% | 97.1% |
| 2 d | 98% | 400.3 | 36 | 18.9 | 47.6% | 98.0% | 97.5% |
| 5 d | 90% | 364.6 | 102 | 53.1 | 47.9% | 95.3% | 95.3% |
| 5 d | 95% | 400.9 | 76 | 44.8 | 41.1% | 96.2% | 95.8% |
| 5 d | 98% | 443.1 | 55 | 32.2 | 41.4% | 96.9% | 96.3% |
| 7 d | 90% | 382.4 | 117 | 65.2 | 44.3% | 94.5% | 94.5% |
| 7 d | 95% | 422.3 | 80 | 46.5 | 41.9% | 95.4% | 95.1% |
| 7 d | 98% | 468.2 | 58 | 37.5 | 35.3% | 96.3% | 95.6% |

Stockout days are counted over 8 classes × 364 days. A per-class diagnostic shows that the
forecast policy holds less stock of the high-volume N02BE class (~47% of units) and more of the
low-volume classes, where most stockout days disappear. Fill rate is unit-weighted, so it barely
moves (and drops by up to 0.7 pp at the 98% level). Pick the metric your service agreement is
written in.

## Design decisions

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-thin-databricks-notebooks.md) | Logic in a tested package; notebooks are thin Databricks source-format wrappers |
| [0002](docs/adr/0002-pandas-duckdb-vs-spark.md) | pandas / pyarrow / DuckDB locally, table-shaped layers that map to Delta |
| [0003](docs/adr/0003-rolling-origin-backtest.md) | Every number comes from a 4-cutoff rolling-origin backtest |
| [0004](docs/adr/0004-feature-leakage-testing.md) | Origin-anchored features, proven leak-free by target poisoning (`y[t+1:] = 999999`) |

Other choices worth knowing:
- **Direct multi-horizon** global model with the horizon as a feature. All series are scaled
  by their 56-day mean at the forecast origin, so one model serves stores of very different sizes.
- **Closed days are null, not zero.** They are excluded from training and scoring, and their
  forecast is set to 0 because the trading calendar is known in advance.
- **Split-conformal (CQR) calibration** of P10/P90, using models trained only on data before
  a held-out calibration window.
- Baselines get **empirical prediction intervals**, so they are scored on the same pinball and
  coverage metrics as LightGBM.

## Data

| Dataset | Used for | Default source in this repo |
|---|---|---|
| Rossmann Store Sales schema (1,115 stores, 2013-01-01 → 2015-07-31) | Store forecasting | Seeded generator `io/synthetic_data.py` |
| Pharma Sales (ATC) schema (8 classes, 2014-01-02 → 2019-10-08) | Class forecasting, inventory | Seeded generator |
| German public holidays (`holidays` package) | Calendar features | `holidays` |
| Weekly influenza-like-illness signal (FluNet-style) | Lagged exogenous feature | Seeded generator |

**All reported numbers are on seeded synthetic data**, generated to match the real datasets'
schemas and main patterns: promotions on alternate weeks, closed Sundays and holidays,
refurbishment closures, the 180-store gap in H2 2014, competitor openings, winter respiratory
peaks and spring antihistamine peaks. Synthetic data is cleaner than reality, so expect higher
error on the real Kaggle files. To run on them, use `scripts/download_kaggle.sh` (needs Kaggle
credentials); the pipeline picks up the CSVs in `data/raw/` automatically.

## Repository layout

```text
src/pharmacy_demand_forecasting/
  io/          seeded generators, bronze ingestion
  validation/  silver cleaning + pandera schemas
  eda/         DuckDB analysis
  features/    dense panels, gold origin-anchored features
  models/      baselines, global LightGBM, hierarchy, tracking/registry
  backtest/    metrics, rolling-origin engine
  inventory/   (R, S) simulator, policies, matched-inventory comparison
  reporting/   Markdown report, Streamlit dashboard
  pipeline.py  CLI entry point (stages = notebooks)
notebooks/     01_bronze_ingest … 09_report (Databricks source format)
conf/          horizons, cutoffs, lead times, service levels, LightGBM params
tests/         59 tests: leakage, schemas, metrics, models, hierarchy, inventory, e2e
docs/          design.md, adr/, findings.md
```

## Limitations

- Results are on synthetic data; the generator encodes assumptions (multiplicative promo
  uplift, negative-binomial counts) that make the patterns learnable.
- The ATC series is a single pharmacy; reorder results are for 8 class-level series, not SKUs.
- The inventory simulation assumes lost sales, deterministic lead times and no order minimums
  or pack sizes.
- Store-level P10–P90 coverage is 85.9%, above the 80% target. The conformal offset is learned
  from only 4 calibration origins and varies between cutoffs.
- The Databricks bundle is validated structurally (tests check every notebook is wired in).
  It has not been deployed to a workspace from this repo.

## License

| Component | License |
|---|---|
| This repository's code | MIT |
| Rossmann Store Sales data (if downloaded) | Kaggle competition rules — not redistributed |
| Pharma Sales data (if downloaded) | Per its Kaggle dataset page — not redistributed |
| `holidays`, LightGBM, pandas, DuckDB, pandera, MLflow, Streamlit, Plotly | Their respective open-source licenses (MIT / Apache-2.0 / BSD) |
