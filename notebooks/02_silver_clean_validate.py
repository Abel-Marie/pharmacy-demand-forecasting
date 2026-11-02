# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Silver clean + validate
# MAGIC Type, calendar-complete and pandera-validate the silver tables; closed days are flagged, not zero.

# COMMAND ----------

from pharmacy_demand_forecasting.config import get_settings
from pharmacy_demand_forecasting.validation.silver import build_silver

settings = get_settings()
paths = build_silver(settings)
for name, path in paths.items():
    print(name, path)
