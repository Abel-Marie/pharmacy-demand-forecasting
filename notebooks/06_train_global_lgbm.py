# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Global LightGBM
# MAGIC Train the global point and P10/P50/P90 quantile models at the latest cutoff and show feature importance.

# COMMAND ----------

from pharmacy_demand_forecasting.backtest.engine import make_cutoffs
from pharmacy_demand_forecasting.config import get_settings
from pharmacy_demand_forecasting.models.lgbm import feature_importance
from pharmacy_demand_forecasting.pipeline import dataset_runs

settings = get_settings()
for name, run in dataset_runs(settings).items():
    cutoff = make_cutoffs(run.panel.n_dates, run.spec)[-1]
    fitted = run.factory.fit(run.panel, cutoff, run.spec.horizon)
    print(name, "conformal offset:", round(fitted.conformal_offset, 4))
    print(feature_importance(fitted).head(15).to_string(index=False))
