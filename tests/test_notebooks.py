"""Notebooks are thin Databricks source-format wrappers (ADR 0001) wired into the bundle."""

from __future__ import annotations

import ast
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.py"))


def test_nine_notebooks_in_source_format() -> None:
    assert [p.name[:2] for p in NOTEBOOKS] == [f"{i:02d}" for i in range(1, 10)]
    for nb in NOTEBOOKS:
        text = nb.read_text(encoding="utf-8")
        assert text.startswith("# Databricks notebook source\n"), nb.name
        assert "# COMMAND ----------" in text, nb.name


def test_notebooks_contain_no_logic() -> None:
    for nb in NOTEBOOKS:
        tree = ast.parse(nb.read_text(encoding="utf-8"))
        defs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.ClassDef)]
        assert not defs, f"{nb.name} defines functions/classes; move them into the package"
        imports = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert all((i.module or "").startswith("pharmacy_demand_forecasting") for i in imports), (
            nb.name
        )


def test_bundle_runs_every_notebook_once() -> None:
    bundle = yaml.safe_load((ROOT / "databricks.yml").read_text(encoding="utf-8"))
    tasks = bundle["resources"]["jobs"]["pharmacy_demand_forecasting"]["tasks"]
    paths = [Path(t["notebook_task"]["notebook_path"]).name for t in tasks]
    assert sorted(paths) == [p.name for p in NOTEBOOKS]
    keys = {t["task_key"] for t in tasks}
    for t in tasks:
        for dep in t.get("depends_on", []):
            assert dep["task_key"] in keys
