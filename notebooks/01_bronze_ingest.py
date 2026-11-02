# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Bronze ingest
# MAGIC Land raw Kaggle CSVs (or the seeded generator output) as bronze tables with lineage columns.

# COMMAND ----------

from pharmacy_demand_forecasting.config import get_settings
from pharmacy_demand_forecasting.io.bronze import ingest_bronze

settings = get_settings()
paths = ingest_bronze(settings)
for name, path in paths.items():
    print(name, path)
