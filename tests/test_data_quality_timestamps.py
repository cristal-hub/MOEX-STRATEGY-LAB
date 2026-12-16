"""Тесты периода в отчёте качества данных (Stage 1).

Дефект: stats.first_timestamp/last_timestamp становились null для aware-
фреймов (после введения tz-политики — для всех тикеров). Регрессия: корректные
временные метки не превращаются в null; naive интерпретируются по
naive_tz_policy (не UTC); исходный и отфильтрованный периоды разделены явно.
"""
import hashlib
import json

import pandas as pd

from conftest import PROJECT_ROOT, make_df
from research.config import load_research_settings
from research.data_validation import quality_markdown, validate_all, validate_ticker


def _settings():
    return load_research_settings(PROJECT_ROOT / "config")


def _naive_frame():
    df = make_df([("2026-09-14 10:05:00", 100.0, 101.0, 99.0, 100.5, 1000),
                  ("2026-09-14 10:10:00", 100.5, 101.5, 100.0, 101.0, 1100),
                  ("2026-09-14 10:15:00", 101.0, 102.0, 100.5, 101.5, 900)])
    df["ticker"] = "TEST"
    return df


# ТЗ 8: naive timestamps — по naive_tz_policy, не UTC
def test_naive_timestamps_reported_with_policy_note():
    rep = validate_ticker("TEST", _naive_frame(), _settings())
    st = rep["stats"]
    assert st["first_timestamp"] == "2026-09-14 10:05:00"
    assert st["last_timestamp"] == "2026-09-14 10:15:00"
    assert st["timestamp_tz"].startswith("timestamp naive")
    assert "naive_tz_policy=assume_moscow" in st["timestamp_tz"]
    assert "Europe/Moscow" in st["timestamp_tz"]
    assert "не UTC" in st["timestamp_tz"]
    assert "period_scope" in st and "raw_loaded_data" in st["period_scope"]


# ТЗ 8: aware timestamps (Europe/Moscow) — со смещением в значении
def test_aware_moscow_timestamps_reported():
    df = _naive_frame()
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize("Europe/Moscow")
    rep = validate_ticker("TEST", df, _settings())
    st = rep["stats"]
    assert st["first_timestamp"] == "2026-09-14 10:05:00+03:00"
    assert st["last_timestamp"] == "2026-09-14 10:15:00+03:00"
    assert "aware" in st["timestamp_tz"] and "aware_tz_policy=convert" in st["timestamp_tz"]


def test_aware_utc_timestamps_reported_as_is():
    # валидатор честно показывает зону фрейма; приведение к политике —
    # обязанность загрузчика (покрыто тестами session_policy)
    df = _naive_frame()
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize("UTC")
    rep = validate_ticker("TEST", df, _settings())
    st = rep["stats"]
    assert st["first_timestamp"] == "2026-09-14 10:05:00+00:00"
    assert st["last_timestamp"] == "2026-09-14 10:15:00+00:00"


# ТЗ 9: регрессия — корректные метки не превращаются в null
def test_regression_no_null_timestamps_in_json_and_md():
    reports, summary = validate_all({"TEST": _naive_frame()}, _settings())
    payload = json.loads(json.dumps({"summary": summary, "reports": reports}))
    st = payload["reports"]["TEST"]["stats"]
    assert st["first_timestamp"] is not None and st["last_timestamp"] is not None
    md = quality_markdown(reports, summary)
    assert "None … None" not in md
    assert "2026-09-14 10:05:00" in md and "2026-09-14 10:15:00" in md
    assert "период исходных данных (до исследовательской фильтрации)" in md


# ТЗ 7: периоды исходных и отфильтрованных данных разделены в json и md
def test_raw_and_filtered_periods_are_separate(tmp_path):
    # Создаём входные CSV отдельно от запуска pipeline, чтобы снять SHA256
    # ДО анализа и действительно проверить, что pipeline их не меняет.
    import sys
    from test_segment_boundaries import _mini_pipeline
    from research.config import load_instruments, load_research_settings
    from research.pipeline import run_pipeline

    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    days = pd.bdate_range("2025-06-02", periods=10)
    sys.path.insert(0, str(PROJECT_ROOT / "tools"))
    import generate_synthetic_data as gen
    for k, (ticker, price) in enumerate(gen.DEFAULT_TICKERS[:2]):
        gen.generate_ticker(ticker, price, days, seed=42 + k).to_csv(
            raw_dir / f"{ticker}_synthetic_demo_5m.csv",
            index=False, lineterminator="\\n")

    csvs = sorted(raw_dir.glob("*.csv"))
    assert csvs, "тестовые входные CSV должны быть созданы до запуска pipeline"
    hashes_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in csvs}

    settings = load_research_settings(PROJECT_ROOT / "config")
    instruments = load_instruments(PROJECT_ROOT / "config")
    res = run_pipeline(settings, instruments, PROJECT_ROOT / "config",
                       project_root=tmp_path, stage="full")

    # Исходные CSV не изменены pipeline.
    hashes_after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in csvs}
    assert hashes_after == hashes_before

    for ticker, rep in res["quality_reports"].items():
        st = rep["stats"]
        assert st["first_timestamp"] is not None and st["last_timestamp"] is not None
        assert st["first_timestamp"].endswith("+03:00")  # naive -> assume_moscow
        fp = rep["filtered_period"]
        assert fp["rows"] > 0 and fp["rows"] <= st["rows"]
        f = res["analysis_frames"][ticker]
        assert fp["rows"] == len(f)
        assert fp["first_timestamp"] == str(f["timestamp"].iloc[0])
        assert fp["last_timestamp"] == str(f["timestamp"].iloc[-1])

    # data_quality.json содержит оба периода
    import io
    from research.reporting import write_reports
    exp_dir = write_reports(res, tmp_path / "reports", "analyze", "stage1",
                            allow_overwrite=True, project_root=tmp_path)
    dq = json.loads((exp_dir / "data_quality.json").read_text(encoding="utf-8"))
    g = dq["reports"]["SBER"]
    assert "raw_loaded_data" in g["stats"]["period_scope"]
    assert g["filtered_period"]["rows"] > 0
    md = (exp_dir / "data_quality.md").read_text(encoding="utf-8")
    assert "период анализа (после исследовательской фильтрации)" in md
