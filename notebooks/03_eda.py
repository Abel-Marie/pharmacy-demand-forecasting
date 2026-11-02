# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Exploratory data analysis
# MAGIC Store seasonality, promotion uplift, holiday effects and ATC drug-class patterns.
# MAGIC All logic lives in `pharmacy_demand_forecasting.eda.analysis`.

# COMMAND ----------

from pharmacy_demand_forecasting.config import get_settings
from pharmacy_demand_forecasting.eda.analysis import eda_report, run_eda

settings = get_settings()
results = run_eda(settings)

# COMMAND ----------

for name, df in results.items():
    print(f"== {name} ==")
    print(df.round(3).to_string())

# COMMAND ----------

eda_report(results, settings.artifacts_dir / "eda.md")
