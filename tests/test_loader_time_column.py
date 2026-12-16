"""Регрессионные тесты Stage 2: колонка 'time' в реальных MOEX CSV.

Реальные выгрузки имеют заголовок time,open,high,low,close,volume,is_complete
и ISO 8601 aware UTC метки (2024-11-14T04:00:00+00:00). Раньше загрузчик
отклонял их ("отсутствуют обязательные поля: timestamp") и молча использовал
демо-файлы. Все тесты — небольшие синтетические CSV во временных каталогах;
пользовательские данные не читаются.
"""
import hashlib
import json

import pandas as pd
import pytest
from conftest import PROJECT_ROOT
from research import data_loader
from research.config import load_research_settings

INSTR = [{"ticker": t} for t in ("GAZP", "LKOH", "ROSN", "SBER", "VTBR")]


def _settings():
    return load_research_settings(PROJECT_ROOT / "config")


def _moex_csv(rows=3, start_hour_utc=4, ticker=None):
    lines = ["time,open,high,low,close,volume,is_complete"]
    for i in range(rows):
        ts = f"2024-11-14T0{start_hour_utc}:0{i}:00+00:00"
        line = f"{ts},{100 + i},{101 + i},{99 + i},{100.5 + i},{15000 + i},true"
        lines.append(line if ticker is None else f"{line},{ticker}")
    return "\n".join(lines) + "\n"


def _stamp_csv(header, *rows):
    return "\n".join([header, *rows]) + "\n"


# 1. CSV с колонкой 'time' корректно загружается
def test_time_column_csv_loads(tmp_path):
    path = tmp_path / "GAZP_5m.csv"
    path.write_text(_moex_csv(), encoding="utf-8")
    df, info = data_loader.load_csv(path, INSTR)
    assert len(df) == 3
    assert "timestamp" in df.columns
    assert df["close"].tolist() == [100.5, 101.5, 102.5]
    assert info["time_column_renamed"] is True
    assert info["extra_columns"] == ["is_complete"]


# 2. CSV с колонкой 'timestamp' продолжает загружаться
def test_timestamp_column_still_loads(tmp_path):
    path = tmp_path / "GAZP_5m.csv"
    path.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2025-06-02 10:00,1,1,1,1,10\n"
        "2025-06-02 10:05,1,1,1,2,10\n", encoding="utf-8")
    df, info = data_loader.load_csv(path, INSTR)
    assert len(df) == 2
    assert info["time_column_renamed"] is False
    assert info["extra_columns"] == []
    assert df["close"].tolist() == [1.0, 2.0]


def test_missing_both_time_columns_still_raises(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("open,high,low,close\n1,1,1,1\n", encoding="utf-8")
    with pytest.raises(data_loader.DataLoadError, match="обязательные поля"):
        data_loader.load_csv(path, INSTR)


# 7. ISO 8601 aware UTC -> Europe/Moscow по aware_tz_policy=convert
def test_utc_aware_iso8601_converted_to_moscow(tmp_path):
    path = tmp_path / "GAZP_5m.csv"
    path.write_text(_moex_csv(), encoding="utf-8")
    df, info = data_loader.load_csv(path, INSTR, tz_policy=dict(_settings()["time_filter"]))
    ts = df["timestamp"]
    assert getattr(ts.dtype, "tz", None) is not None
    assert str(ts.dtype.tz) == "Europe/Moscow"
    # 2024-11-14T04:00:00+00:00 -> 07:00 Moscow (UTC+3)
    assert str(ts.iloc[0]) == "2024-11-14 07:00:00+03:00"
    assert info["tz_aware_timestamps"] == 3
    assert info["tz_normalized"] == "aware -> Europe/Moscow"


# 4. Реальный файл с 'time' приоритетнее демо-файла того же тикера
def test_real_time_file_beats_demo_file(tmp_path):
    (tmp_path / "GAZP_5m.csv").write_text(_moex_csv(), encoding="utf-8")
    (tmp_path / "GAZP_synthetic_demo_5m.csv").write_text(
        _stamp_csv("timestamp,open,high,low,close,volume",
                   "2025-06-02 10:00,9,9,9,9,1",
                   "2025-06-02 10:05,9,9,9,9.9,1"), encoding="utf-8")
    frames, logs = data_loader.load_all_raw(tmp_path, INSTR, tz_policy=dict(_settings()["time_filter"]))
    assert set(frames) == {"GAZP"}
    assert frames["GAZP"].attrs["source_file"] == "GAZP_5m.csv"
    assert frames["GAZP"].attrs["data_origin"] == "real"
    assert frames["GAZP"]["close"].tolist() == [100.5, 101.5, 102.5]
    assert any("приоритет реальных данных" in l["message"] for l in logs)
    # отчёт загрузчика показывает выбранный файл и происхождение
    chosen = [l for l in logs if l["level"] == "info" and l["ticker"] == "GAZP"]
    assert any("GAZP_5m.csv" in l["message"] and "реальный CSV" in l["message"]
               for l in chosen)


# 5. Невалидный реальный файл не подменяется демо тихо
def test_broken_real_file_not_silently_replaced_by_demo(tmp_path):
    # реальный файл с колонкой 'close' опечатан -> DataLoadError
    (tmp_path / "GAZP_5m.csv").write_text(
        "time,open,high,low,cloze,volume\n"
        "2024-11-14T04:00:00+00:00,1,1,1,1,1\n", encoding="utf-8")
    (tmp_path / "GAZP_synthetic_demo_5m.csv").write_text(
        _stamp_csv("timestamp,open,high,low,close,volume",
                   "2025-06-02 10:00,9,9,9,9,1",
                   "2025-06-02 10:05,9,9,9,9.9,1"), encoding="utf-8")
    frames, logs = data_loader.load_all_raw(tmp_path, INSTR, tz_policy=dict(_settings()["time_filter"]))
    assert "GAZP" not in frames  # тихой подмены нет
    errs = [l for l in logs if l["level"] == "error"]
    assert any("GAZP_5m.csv" in l["message"] for l in errs)
    assert any("не загружены" in l["message"] and "НЕ используются" in l["message"]
               and "GAZP_synthetic_demo_5m.csv" in l["message"] for l in errs)


# 6. Все пять реальных имён файлов распознаются независимо
def test_all_five_real_ticker_files_discovered(tmp_path):
    for t in ("GAZP", "LKOH", "ROSN", "SBER", "VTBR"):
        (tmp_path / f"{t}_5m.csv").write_text(_moex_csv(rows=4), encoding="utf-8")
    frames, logs = data_loader.load_all_raw(tmp_path, INSTR, tz_policy=dict(_settings()["time_filter"]))
    assert set(frames) == {"GAZP", "LKOH", "ROSN", "SBER", "VTBR"}
    for t, name in (("GAZP", "GAZP_5m.csv"), ("LKOH", "LKOH_5m.csv"),
                    ("ROSN", "ROSN_5m.csv"), ("SBER", "SBER_5m.csv"),
                    ("VTBR", "VTBR_5m.csv")):
        assert frames[t].attrs["source_file"] == name
        assert frames[t].attrs["data_origin"] == "real"
        assert len(frames[t]) == 4
    assert sum(1 for l in logs if l["level"] == "info" and "реальный CSV" in l["message"]) == 5


# 8. Отсутствие одного тикера не ломает обработку остальных
def test_missing_ticker_does_not_break_others(tmp_path):
    for t in ("GAZP", "SBER"):
        (tmp_path / f"{t}_5m.csv").write_text(_moex_csv(), encoding="utf-8")
    frames, logs = data_loader.load_all_raw(tmp_path, INSTR, tz_policy=dict(_settings()["time_filter"]))
    assert set(frames) == {"GAZP", "SBER"}
    assert frames["SBER"]["close"].tolist() == [100.5, 101.5, 102.5]


# 5-бис: только демо-файл — используется по обычным правилам, происхождение явно
def test_demo_only_ticker_explicitly_marked(tmp_path):
    (tmp_path / "SBER_synthetic_demo_5m.csv").write_text(
        _stamp_csv("timestamp,open,high,low,close,volume",
                   "2025-06-02 10:00,9,9,9,9,1",
                   "2025-06-02 10:05,9,9,9,9.9,1"), encoding="utf-8")
    frames, logs = data_loader.load_all_raw(tmp_path, INSTR, tz_policy=dict(_settings()["time_filter"]))
    assert frames["SBER"].attrs["data_origin"] == "demo"
    chosen = [l for l in logs if l["level"] == "info" and l["ticker"] == "SBER"]
    assert any("ДЕМО-данные" in l["message"] for l in chosen)


# data_origin доходит до data_summary в pipeline (критерий 2 и 5)
def test_data_origin_reaches_pipeline_summary(tmp_path):
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "tools"))
    import generate_synthetic_data as gen
    from research.config import load_instruments, load_research_settings
    from research.pipeline import run_pipeline

    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    days = pd.bdate_range("2025-06-02", periods=10)
    # GAZP — реальный файл MOEX-формата: колонка time, ISO 8601 UTC
    g = gen.generate_ticker("GAZP", 100.0, days, seed=7)
    g["timestamp"] = (pd.to_datetime(g["timestamp"]).dt.tz_localize("Europe/Moscow")
                      .dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%S+00:00"))
    g["is_complete"] = "true"
    g.to_csv(raw_dir / "GAZP_5m.csv", index=False, lineterminator="\n")
    # SBER — только демо-файл
    gen.generate_ticker("SBER", 250.0, days, seed=8).to_csv(
        raw_dir / "SBER_synthetic_demo_5m.csv", index=False, lineterminator="\n")

    settings = load_research_settings(PROJECT_ROOT / "config")
    instruments = load_instruments(PROJECT_ROOT / "config")
    res = run_pipeline(settings, instruments, PROJECT_ROOT / "config",
                       project_root=tmp_path, stage="full")
    ds = res["data_summary"]
    assert ds["GAZP"]["source_file"] == "GAZP_5m.csv"
    assert ds["GAZP"]["data_origin"] == "real"
    assert ds["SBER"]["source_file"] == "SBER_synthetic_demo_5m.csv"
    assert ds["SBER"]["data_origin"] == "demo"
    json.dumps(ds)  # сериализуемо для отчётов


# исходные CSV не изменяются (и real, и demo)
def test_source_files_not_modified_real_and_demo(tmp_path):
    real = tmp_path / "GAZP_5m.csv"
    demo = tmp_path / "GAZP_synthetic_demo_5m.csv"
    real.write_text(_moex_csv(), encoding="utf-8")
    demo.write_text(_stamp_csv("timestamp,open,high,low,close,volume",
                               "2025-06-02 10:00,9,9,9,9,1",
                               "2025-06-02 10:05,9,9,9,9.9,1"), encoding="utf-8")
    before = (hashlib.sha256(real.read_bytes()).hexdigest(),
              hashlib.sha256(demo.read_bytes()).hexdigest())
    data_loader.load_all_raw(tmp_path, INSTR, tz_policy=dict(_settings()["time_filter"]))
    after = (hashlib.sha256(real.read_bytes()).hexdigest(),
             hashlib.sha256(demo.read_bytes()).hexdigest())
    assert before == after
