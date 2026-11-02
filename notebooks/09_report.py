# Databricks notebook source
# MAGIC %md
# MAGIC # 09 · Report
# MAGIC Render the Markdown report from backtest and inventory artifacts.

# COMMAND ----------

from pharmacy_demand_forecasting.config import get_settings
from pharmacy_demand_forecasting.reporting.report import build_report

settings = get_settings()
path = build_report(settings)
print(open(path, encoding="utf-8").read())
