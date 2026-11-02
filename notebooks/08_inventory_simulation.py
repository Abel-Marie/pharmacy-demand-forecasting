# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Inventory simulation
# MAGIC (R, S) policy simulation on the ATC classes: z-sigma vs forecast-quantile policy at matched inventory.

# COMMAND ----------

from pharmacy_demand_forecasting.config import get_settings
from pharmacy_demand_forecasting.pipeline import stage_inventory

settings = get_settings()
table = stage_inventory(settings)
table
