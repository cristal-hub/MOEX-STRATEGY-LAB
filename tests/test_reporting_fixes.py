"""Тесты исправлений Stage 2.1: D4 (точность CSV) и отчётность сессий.

Воспроизводимость outcomes.csv проверяется сквозным тестом
(test_pipeline_end_to_end::test_outcomes_csv_reproduces_aggregates).
"""
import json

import numpy as np
import pandas as pd

from research.reporting import write_csv

VALUES = [0.1234567890123456, -9.87654321098765e-07, 1e-13, 123456.7890123456,
          3.333333333333333e-05, 0.0, -1.0]


def test_csv_float64_roundtrip_full_precision(tmp_path):
    # D4: %.17g сохраняет биты float64 — пересчёт из CSV не зависит от округления
    df = pd.DataFrame({"x": np.array(VALUES, dtype=float)})
    path = tmp_path / "precision.csv"
    write_csv(path, df)
    back = pd.read_csv(path, float_precision="round_trip")
    for original, restored in zip(df["x"], back["x"]):
        assert original == restored or (np.isnan(original) and np.isnan(restored))


def test_csv_float64_bit_identical(tmp_path):
    df = pd.DataFrame({"x": np.array(VALUES, dtype=float)})
    path = tmp_path / "precision.csv"
    write_csv(path, df)
    back = pd.read_csv(path, float_precision="round_trip")
    assert np.array_equal(df["x"].to_numpy(), back["x"].to_numpy())


def test_csv_int_columns_stay_integers(tmp_path):
    df = pd.DataFrame({"n": [1, 2, 3], "x": [0.5, 1.5, 2.5]})
    path = tmp_path / "mixed.csv"
    write_csv(path, df)
    text = path.read_text(encoding="utf-8")
    assert "1,0.5" in text and "3,2.5" in text  # int без десятичной части


def test_empty_csv_writes_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    write_csv(path, pd.DataFrame())
    assert path.exists() and path.read_text(encoding="utf-8") == ""
