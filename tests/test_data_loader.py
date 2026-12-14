"""Тесты загрузчика CSV: форматы, ошибки, сохранение исходных файлов."""
import hashlib

import pandas as pd
import pytest
from conftest import PROJECT_ROOT

from research import data_loader

INSTR = [{"ticker": "SBER"}, {"ticker": "GAZP"}]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_load_single_file_with_ticker_column(tmp_path):
    path = tmp_path / "any.csv"
    path.write_text(
        "timestamp,ticker,open,high,low,close,volume\n"
        "2025-06-02 10:00,SBER,1.0,1.1,0.9,1.05,100\n"
        "2025-06-02 10:05,SBER,1.05,1.2,1.0,1.15,200\n", encoding="utf-8")
    df, info = data_loader.load_csv(path, INSTR)
    assert len(df) == 2
    assert set(df["ticker"]) == {"SBER"}
    assert df["close"].tolist() == [1.05, 1.15]
    assert info["ticker_source"] == "column"
    assert info["unparsable_numeric"] == {}


def test_load_single_file_ticker_from_filename(tmp_path):
    path = tmp_path / "SBER_5m.csv"
    path.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2025-06-02 10:00,1,1,1,1,10\n", encoding="utf-8")
    df, info = data_loader.load_csv(path, INSTR)
    assert set(df["ticker"]) == {"SBER"}
    assert info["ticker_source"] == "filename"


def test_missing_required_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("timestamp,open,high,low,close\n2025-06-02 10:00,1,1,1,1\n",
                    encoding="utf-8")
    with pytest.raises(data_loader.DataLoadError, match="обязательные поля"):
        data_loader.load_csv(path, INSTR)


def test_unknown_ticker_in_file_without_column_raises(tmp_path):
    path = tmp_path / "XXXX_5m.csv"
    path.write_text("timestamp,open,high,low,close,volume\n2025-06-02 10:00,1,1,1,1,1\n",
                    encoding="utf-8")
    with pytest.raises(data_loader.DataLoadError, match="не определяется"):
        data_loader.load_csv(path, INSTR)


def test_bad_values_become_nan_and_are_counted(tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text(
        "timestamp,ticker,open,high,low,close,volume\n"
        "2025-06-02 10:00,SBER,1,1,1,n/a,100\n"
        "not-a-date,SBER,1,1,1,1,100\n", encoding="utf-8")
    df, info = data_loader.load_csv(path, INSTR)
    assert len(df) == 2  # строки НЕ удаляются молча
    assert pd.isna(df["close"].iloc[0])
    assert pd.isna(df["timestamp"].iloc[1])
    assert info["unparsable_numeric"]["close"] == 1
    assert info["unparsable_timestamps"] == 1


def test_combined_multi_ticker_file(tmp_path):
    path = tmp_path / "combined.csv"
    path.write_text(
        "timestamp,ticker,open,high,low,close,volume\n"
        "2025-06-02 10:00,SBER,1,1,1,1,10\n"
        "2025-06-02 10:00,GAZP,2,2,2,2,20\n", encoding="utf-8")
    frames, logs = data_loader.load_all_raw(tmp_path, INSTR)
    assert set(frames) == {"SBER", "GAZP"}
    assert frames["GAZP"]["close"].iloc[0] == 2.0


def test_unknown_ticker_skipped_with_warning(tmp_path):
    path = tmp_path / "combined.csv"
    path.write_text(
        "timestamp,ticker,open,high,low,close,volume\n"
        "2025-06-02 10:00,SBER,1,1,1,1,10\n"
        "2025-06-02 10:00,NOTCFG,1,1,1,1,10\n", encoding="utf-8")
    frames, logs = data_loader.load_all_raw(tmp_path, INSTR)
    assert set(frames) == {"SBER"}
    assert any(l["level"] == "warning" and "NOTCFG" in l["message"] for l in logs)


def test_duplicate_ticker_files_second_ignored(tmp_path):
    (tmp_path / "SBER_5m.csv").write_text(
        "timestamp,open,high,low,close,volume\n2025-06-02 10:00,1,1,1,1,10\n", encoding="utf-8")
    (tmp_path / "SBER_second.csv").write_text(
        "timestamp,open,high,low,close,volume\n2025-06-02 10:10,1,1,1,1,10\n", encoding="utf-8")
    frames, logs = data_loader.load_all_raw(tmp_path, INSTR)
    assert len(frames["SBER"]) == 1
    assert any("проигнорирован" in l["message"] for l in logs)


def test_source_files_not_modified(tmp_path):
    path = tmp_path / "SBER_5m.csv"
    path.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2025-06-02 10:00,1,1,1,n/a,10\n"
        "bad,1,1,1,1,10\n", encoding="utf-8")
    before = _sha(path)
    data_loader.load_all_raw(tmp_path, INSTR)
    assert _sha(path) == before


def test_empty_raw_dir(tmp_path):
    frames, logs = data_loader.load_all_raw(tmp_path, INSTR)
    assert frames == {}
    assert any(l["level"] == "error" for l in logs)
