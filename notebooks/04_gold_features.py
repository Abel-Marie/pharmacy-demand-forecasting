# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Gold features
# MAGIC Origin-anchored lag, rolling, Fourier, holiday and promotion features for the latest cutoff.

# COMMAND ----------

from pharmacy_demand_forecasting.config import get_settings
from pharmacy_demand_forecasting.pipeline import dataset_runs, stage_gold

settings = get_settings()
stage_gold(settings, dataset_runs(settings))
