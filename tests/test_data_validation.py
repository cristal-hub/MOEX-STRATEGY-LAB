"""Тесты валидации качества данных."""
import pandas as pd

from research import data_validation as dv
from conftest import make_df, fast_settings

CFG = fast_settings()


def _rep(df, ticker="TEST"):
    return dv.validate_ticker(ticker, df, CFG)


def test_clean_data_is_ok():
    df = make_df([
        ("2025-06-02 10:00", 10, 11, 9.5, 10.5, 100),
        ("2025-06-02 10:05", 10.5, 11, 10, 10.8, 110),
        ("2025-06-02 10:10", 10.8, 11, 10, 10.9, 90),
    ])
    rep = _rep(df)
    assert rep["status"] == "ok"
    assert rep["stats"]["median_interval_minutes"] == 5.0


def test_ohlc_violation_detected():
    df = make_df([
        ("2025-06-02 10:00", 10, 11, 9.5, 10.5, 100),
        # close выше high — нарушение
        ("2025-06-02 10:05", 10.5, 11, 10, 12.0, 110),
        ("2025-06-02 10:10", 10.8, 11, 10, 10.9, 90),
    ])
    rep = _rep(df)
    codes = {e["code"] for e in rep["errors"]}
    assert "OHLC_VIOLATION" in codes
    assert rep["stats"]["ohlc_violations"] == 1
    assert rep["errors"][0]["examples"][0]["file_row"] == 3  # вторая строка данных


def test_nonpositive_price_and_negative_volume():
    df = make_df([
        ("2025-06-02 10:00", 10, 11, 9.5, 10.5, 100),
        ("2025-06-02 10:05", 10.5, 11, 0, 0.0, -5),
        ("2025-06-02 10:10", 10.8, 11, 10, 10.9, 90),
    ])
    codes = {e["code"] for e in _rep(df)["errors"]}
    assert "NONPOSITIVE_PRICE" in codes and "NEGATIVE_VOLUME" in codes


def test_zero_volume_is_warning_not_error():
    df = make_df([
        ("2025-06-02 10:00", 10, 11, 9.5, 10.5, 100),
        ("2025-06-02 10:05", 10.5, 11, 10, 10.8, 0),
        ("2025-06-02 10:10", 10.8, 11, 10, 10.9, 90),
    ])
    rep = _rep(df)
    assert rep["status"] == "warnings"
    assert any(w["code"] == "ZERO_VOLUME" for w in rep["warnings"])


def test_exact_and_conflicting_duplicates():
    df = make_df([
        ("2025-06-02 10:00", 10, 11, 9.5, 10.5, 100),
        ("2025-06-02 10:05", 10.5, 11, 10, 10.8, 110),
        ("2025-06-02 10:05", 10.5, 11, 10, 10.8, 110),  # точный дубликат
        ("2025-06-02 10:10", 10.8, 11, 10, 10.9, 90),
        ("2025-06-02 10:10", 10.8, 11, 10, 11.5, 90),   # конфликт
    ])
    rep = _rep(df)
    codes_e = {e["code"] for e in rep["errors"]}
    codes_w = {w["code"] for w in rep["warnings"]}
    assert "DUPLICATE_CONFLICT" in codes_e
    assert "DUPLICATE_EXACT" in codes_w
    assert rep["stats"]["conflicting_duplicates"] == 2  # обе строки конфликта
    assert rep["stats"]["exact_duplicates"] == 1


def test_order_violation_detected():
    df = make_df([
        ("2025-06-02 10:00", 10, 11, 9.5, 10.5, 100),
        ("2025-06-02 10:10", 10.8, 11, 10, 10.9, 90),
        ("2025-06-02 10:05", 10.5, 11, 10, 10.8, 110),
    ])
    rep = _rep(df)
    assert any(w["code"] == "ORDER_VIOLATION" and w["count"] == 1
               for w in rep["warnings"])


def test_gap_detected():
    df = make_df([
        ("2025-06-02 10:00", 10, 11, 9.5, 10.5, 100),
        ("2025-06-02 10:05", 10.5, 11, 10, 10.8, 110),
        ("2025-06-02 12:35", 10.8, 11, 10, 10.9, 90),
        ("2025-06-02 12:40", 10.9, 11, 10, 10.95, 80),
    ])
    rep = _rep(df)
    gaps = [w for w in rep["warnings"] if w["code"] == "GAPS"]
    assert gaps and gaps[0]["count"] == 1
    assert gaps[0]["examples"][0]["gap_minutes"] == 150.0


def test_naive_and_regular_order_passes():
    df = make_df([
        ("2025-06-02 10:00", 10, 11, 9.5, 10.5, 100),
        ("2025-06-02 10:05", 10.5, 11, 10, 10.8, 110),
    ])
    assert _rep(df)["status"] == "ok"


def test_tz_alignment_detects_shift():
    base = pd.Timestamp("2025-06-02 10:00")
    rows_a = [(base + pd.Timedelta(minutes=5 * i), 10, 11, 9.5, 10.5, 100)
              for i in range(6)]
    rows_b = [((base + pd.Timedelta(hours=3, minutes=5 * i)), 10, 11, 9.5, 10.5, 100)
              for i in range(6)]
    frames = {"AAA": make_df([(str(t), o, h, l, c, v) for t, o, h, l, c, v in rows_a]),
              "BBB": make_df([(str(t), o, h, l, c, v) for t, o, h, l, c, v in rows_b])}
    res = dv.analyze_tz_alignment(frames, CFG)
    other = res["tickers"][[t for t in res["tickers"]][0]]
    assert other["best_shift_hours"] in (3, -3) or other["best_shift_hours"] == \
        (3 if res["reference_ticker"] == "AAA" else -3)
    assert other["best_match"] > other["match_at_zero"]


def test_validate_all_summary_and_markdown():
    df = make_df([
        ("2025-06-02 10:00", 10, 11, 9.5, 10.5, 100),
        ("2025-06-02 10:05", 10.5, 11, 10, 10.8, 110),
        ("2025-06-02 10:10", 10.8, 11, 10, 10.9, 90),
    ], ticker="AAA")
    frames = {"AAA": df}
    reports, summary = dv.validate_all(frames, CFG)
    assert summary["status_ok"] == 1
    md = dv.quality_markdown(reports, summary)
    assert "AAA" in md and "медианный интервал" in md
