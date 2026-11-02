.PHONY: setup data pipeline run eval test lint format typecheck dashboard reproduce clean

setup:
	uv sync --all-groups --all-extras

data:
	uv run python -m pharmacy_demand_forecasting.pipeline --stage data

pipeline:
	uv run python -m pharmacy_demand_forecasting.pipeline --stage all

run: pipeline

eval:
	uv run python -m pharmacy_demand_forecasting.pipeline --stage eval

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

format:
	uv run ruff format .
	uv run ruff check --fix .

dashboard:
	uv run streamlit run src/pharmacy_demand_forecasting/reporting/dashboard.py

reproduce: setup data test pipeline

clean:
	rm -rf data/bronze data/silver data/gold data/artifacts mlruns
