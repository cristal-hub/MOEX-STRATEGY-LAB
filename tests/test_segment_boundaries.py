"""Тесты границ IS / Validation / OOS для окон результатов.

ТЗ: сегмент события — по timestamp возникновения; окно каждого горизонта
обязано целиком лежать в сегменте события; пересёкшее границу окно невалидно
ПО ГОРИЗОНТУ (событие не удаляется); continuity_id работает независимо.
"""
import numpy as np
import pandas as pd

from conftest import make_df
from research.event_study import run_event_study
from research.statistics import (assign_segments, horizon_stats, excursion_stats,
                                 segment_boundaries)

SEGC = {"is": 0.6, "val": 0.2, "oos": 0.2}
Q5 = [0.05, 0.25, 0.5, 0.75, 0.95]


def _frame(nbars=40, start="2026-11-05 10:00"):
    """Растущие цены, шаг 5 минут, один continuity_id (одна сессия)."""
    stamps = [(pd.Timestamp(start) + pd.Timedelta(minutes=5 * i)).strftime("%Y-%m-%d %H:%M:%S")
              for i in range(nbars)]
    closes = [100.0 + 0.1 * i for i in range(nbars)]
    rows = []
    prev = closes[0]
    for ts, c in zip(stamps, closes):
        rows.append((ts, prev, c + 0.5, c - 0.5, c, 1000.0))
        prev = c
    df = make_df(rows)
    df["continuity_id"] = "TEST_2026-11-05_main_001"
    return df


def _bounds():
    df = _frame()
    return segment_boundaries(df["timestamp"].iloc[0], df["timestamp"].iloc[-1], SEGC)


def _run(bars, horizons, direction="up", bounds=True, df=None):
    df = _frame() if df is None else df
    rows = [{"ticker": "TEST", "timestamp": df["timestamp"].iloc[b], "bar_index": b,
             "event_type": "X", "direction": direction,
             "price": float(df["close"].iloc[b])} for b in bars]
    ev = pd.DataFrame(rows)
    seg_bounds = _bounds() if bounds else None
    return df, run_event_study(df, ev, horizons, segment_bounds=seg_bounds)


def test_geometry_of_boundaries():
    # 40 баров по 5 мин = 195 мин: is_end = 60% = 117 мин, val_end = +39 мин
    is_end, val_end = _bounds()
    assert is_end == pd.Timestamp("2026-11-05 11:57:00")
    assert val_end == pd.Timestamp("2026-11-05 12:36:00")


# 1. Окно полностью внутри IS — валидно
def test_window_inside_is_valid():
    df, out = _run([5], [5])
    r = out.iloc[0]
    assert bool(r["window_complete_h5"])
    assert not bool(r["window_crosses_segment_h5"])
    assert not bool(r["window_crosses_continuity_h5"])
    assert pd.isna(r["exclusion_reason_h5"])
    assert np.isfinite(r["fwd_ret_h5"])
    assert r["window_end_ts_h5"] == pd.Timestamp("2026-11-05 10:50:00")
    assert r["window_start_ts_h5"] == pd.Timestamp("2026-11-05 10:30:00")


# 2. Окно IS -> Validation — невалидно
def test_window_is_to_val_invalid():
    df, out = _run([19], [5])   # бар 19 = 11:35; окно бары 20-24, конец 12:00 >= is_end 11:57
    r = out.iloc[0]
    assert not bool(r["window_complete_h5"])
    assert bool(r["window_crosses_segment_h5"])
    assert r["exclusion_reason_h5"] == "crosses_segment_boundary"
    assert pd.isna(r["fwd_ret_h5"])
    assert pd.isna(r["outcome_class_h5"])
    # событие в IS (11:35 < is_end 11:57), окно ушло в Validation
    assert r["timestamp"] == pd.Timestamp("2026-11-05 11:35:00")
    assert r["window_end_ts_h5"] == pd.Timestamp("2026-11-05 12:00:00")
    assert r["window_end_ts_h5"] >= _bounds()[0]


# 3. Окно полностью внутри Validation — валидно
def test_window_inside_val_valid():
    df, out = _run([24], [5])
    r = out.iloc[0]
    is_end, val_end = _bounds()
    assert r["timestamp"] >= is_end and r["timestamp"] < val_end  # событие в Validation
    assert bool(r["window_complete_h5"])
    assert not bool(r["window_crosses_segment_h5"])
    assert r["window_end_ts_h5"] < val_end
    assert np.isfinite(r["fwd_ret_h5"])


# 4. Окно Validation -> OOS — невалидно
def test_window_val_to_oos_invalid():
    df, out = _run([30], [5])
    r = out.iloc[0]
    val_end = _bounds()[1]
    assert r["timestamp"] < val_end <= r["window_end_ts_h5"]  # событие в Val, окно в OOS
    assert not bool(r["window_complete_h5"])
    assert bool(r["window_crosses_segment_h5"])
    assert r["exclusion_reason_h5"] == "crosses_segment_boundary"
    assert pd.isna(r["fwd_ret_h5"])


# 5. Окно полностью внутри OOS — валидно
def test_window_inside_oos_valid():
    df, out = _run([33], [5])
    r = out.iloc[0]
    assert r["timestamp"] >= _bounds()[1]  # событие в OOS
    assert bool(r["window_complete_h5"])
    assert not bool(r["window_crosses_segment_h5"])
    assert np.isfinite(r["fwd_ret_h5"])


# 6. Разные горизонты одного события имеют разный статус валидности
def test_different_horizons_different_validity():
    df, out = _run([16], [1, 3, 5, 10])   # бар 16 = 11:20
    r = out.iloc[0]
    assert bool(r["window_complete_h1"])            # конец 11:25 < is_end 11:57
    assert bool(r["window_complete_h3"])            # конец 11:35
    assert bool(r["window_complete_h5"])            # конец 11:45 < is_end 11:57
    assert not bool(r["window_complete_h10"])       # конец 12:10 >= is_end 11:57
    assert bool(r["window_crosses_segment_h10"])
    assert not bool(r["window_crosses_segment_h5"])
    assert not bool(r["window_crosses_segment_h3"])
    assert r["exclusion_reason_h10"] == "crosses_segment_boundary"
    assert pd.isna(r["exclusion_reason_h5"])


# 7. Событие не удаляется при невалидном окне
def test_event_kept_with_invalid_window():
    df, out = _run([19], [3, 5])
    assert len(out) == 1                            # событие на месте
    r = out.iloc[0]
    assert pd.isna(r["fwd_ret_h5"]) and np.isfinite(r["fwd_ret_h3"])
    assert r["exclusion_reason_h5"] == "crosses_segment_boundary"
    assert r["event_type"] == "X" and r["ticker"] == "TEST"


# 8. Статистика не учитывает невалидные окна
def _outcomes_with_segments(bars, horizons):
    df, out = _run(bars, horizons)
    ts_start, ts_end = df["timestamp"].iloc[0], df["timestamp"].iloc[-1]
    return assign_segments(out, ts_start, ts_end, SEGC)


def test_statistics_excludes_crossed_windows():
    outcomes = _outcomes_with_segments([5, 6, 19], [1, 5])
    stats = horizon_stats(outcomes, Q5, min_sample=1)
    is_h1 = stats[(stats["segment"] == "is") & (stats["horizon"] == 1)].iloc[0]
    is_h5 = stats[(stats["segment"] == "is") & (stats["horizon"] == 5)].iloc[0]
    all_h5 = stats[(stats["segment"] == "ALL") & (stats["horizon"] == 5)].iloc[0]
    assert is_h1["n"] == 3                          # все окна валидны
    assert is_h5["n"] == 2                          # пересекшее границу окно исключено
    assert all_h5["n"] == 2                         # и из pooled ALL тоже (не двоится)
    est = excursion_stats(outcomes, Q5, min_sample=1)
    e_is_h5 = est[(est["segment"] == "is") & (est["horizon"] == 5)].iloc[0]
    assert e_is_h5["n_complete"] == 2 and e_is_h5["n_partial_excluded"] == 1


def test_no_outcome_in_two_segments():
    outcomes = _outcomes_with_segments([5, 6, 19, 24, 30, 33], [5])
    # событие относится ровно к одному сегменту (по timestamp)
    assert set(outcomes["segment"].unique()) <= {"is", "val", "oos"}
    assert outcomes["segment"].notna().all()
    # валидные окна по сегментам не пересекаются: их сумма = валидным в pooled
    stats = horizon_stats(outcomes, Q5, min_sample=1)
    h5 = stats[stats["horizon"] == 5]
    seg_sum = int(h5[h5["segment"] != "ALL"]["n"].sum())
    all_n = int(h5[h5["segment"] == "ALL"]["n"].iloc[0])
    assert seg_sum == all_n > 0


# 9. Границы continuity_id работают независимо от IS/Val/OOS
def test_continuity_and_segment_checks_independent():
    df = _frame(30)
    # две сессии внутри IS: main_001 (бары 0-9), evening_001 (бары 10-29)
    df["continuity_id"] = ["TEST_2026-11-05_main_001"] * 10 + \
                          ["TEST_2026-11-05_evening_001"] * 20
    df2, out = _run([8], [5], df=df)   # окно баров 9-13 пересекает смену сессии
    r = out.iloc[0]
    is_end = _bounds()[0]
    assert pd.Timestamp(r["window_end_ts_h5"]) < is_end      # сегмент IS/Val/OOS не пересекается
    assert not bool(r["window_crosses_segment_h5"])
    assert bool(r["window_crosses_continuity_h5"])
    assert r["exclusion_reason_h5"] == "crosses_continuity"
    assert not bool(r["window_complete_h5"])


# 10. Результат воспроизводится при повторном запуске
def _mini_pipeline(tmp_path):
    import sys
    from pathlib import Path
    from conftest import PROJECT_ROOT
    sys.path.insert(0, str(PROJECT_ROOT / "tools"))
    import generate_synthetic_data as gen
    from research.config import load_instruments, load_research_settings
    from research.pipeline import run_pipeline

    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    days = pd.bdate_range("2025-06-02", periods=10)
    for k, (ticker, price) in enumerate(gen.DEFAULT_TICKERS[:2]):
        gen.generate_ticker(ticker, price, days, seed=42 + k).to_csv(
            raw_dir / f"{ticker}_synthetic_demo_5m.csv", index=False, lineterminator="\n")
    settings = load_research_settings(PROJECT_ROOT / "config")
    instruments = load_instruments(PROJECT_ROOT / "config")
    return run_pipeline(settings, instruments, PROJECT_ROOT / "config",
                        project_root=tmp_path, stage="full")


def test_pipeline_reproducible_and_report_consistent(tmp_path):
    res1 = _mini_pipeline(tmp_path / "run1")
    res2 = _mini_pipeline(tmp_path / "run2")
    assert res1["outcomes"].equals(res2["outcomes"])          # побайтная воспроизводимость
    assert res1["segment_window_report"] == res2["segment_window_report"]

    # новые поля присутствуют в outcomes, события сохраняются все
    out = res1["outcomes"]
    assert "window_crosses_segment_h10" in out.columns
    assert "exclusion_reason_h10" in out.columns
    assert "window_start_ts_h10" in out.columns and "window_end_ts_h10" in out.columns
    assert len(out) == len(res1["events"])

    # структурная согласованность отчёта
    swr = res1["segment_window_report"]
    assert swr["events_on_segment_boundaries"] > 0            # границы реально работают
    for h_str, rep in swr["per_horizon"].items():
        excluded_total = rep["events_total"] - rep["valid_windows"]
        # у каждого невалидного окна ровно одна причина (приоритет: конец
        # выборки -> continuity -> граница сегмента); наложение флагов
        # возможно, поэтому флаги сверяем с распределением причин попарно
        assert sum(rep["reasons"].values()) == excluded_total
        seg_reasons = sum(v for k, v in rep["reasons"].items()
                          if "crosses_segment_boundary" in str(k))
        cont_reasons = sum(v for k, v in rep["reasons"].items()
                           if "crosses_continuity" in str(k))
        # при наложении причин строка комбинируется ("crosses_continuity+..."),
        # поэтому сверяем по вхождению подстроки
        assert seg_reasons == rep["excluded_crossing_segment"]
        assert cont_reasons == rep["excluded_crossing_continuity"]
        assert rep["reasons"].get("partial_end_of_data", 0) == rep["excluded_partial_end"]
        seg_valid = sum(swr["valid_by_segment"][s][h_str]
                        for s in swr["valid_by_segment"])
        assert seg_valid == rep["valid_windows"]              # ни один результат не в двух сегментах


def test_assign_segments_labels_unchanged_by_windows():
    # разметка сегментов зависит ТОЛЬКО от timestamp события (правила 1-3 ТЗ)
    df, out = _run([16, 30], [5])
    ts_start, ts_end = df["timestamp"].iloc[0], df["timestamp"].iloc[-1]
    seg = assign_segments(out, ts_start, ts_end, SEGC)
    assert seg.set_index("bar_index")["segment"].to_dict() == {16: "is", 30: "val"}
