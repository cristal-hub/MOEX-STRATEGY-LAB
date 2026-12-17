"""Тесты исследовательской временной политики (REGULAR_SESSION_ONLY).

Покрывают ТЗ §9: будни/выходные, праздники (включая дополнительные сессии
биржи в праздник), границы 10:00/23:00, разделение основной и вечерней сессий,
разные continuity_id, плановые перерывы против реальных пропусков,
naive/aware/mixed временные зоны, защиту календаря от молчаливого применения.
"""
import pandas as pd
import pytest
from pathlib import Path

from research import data_loader, session_policy
from research.config import ConfigError, DEFAULT_SETTINGS, load_research_settings

INSTR = [{"ticker": "TEST"}, {"ticker": "OTHER"}]

PROJECT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _tf(**overrides):
    """Активная политика по умолчанию с календарём-минимумом."""
    tf = {**DEFAULT_SETTINGS["time_filter"]}
    tf["enabled"] = True
    tf["calendar"] = {"name": "test", "version": "test_v1", "source": "тест",
                      "holidays": ["2026-11-04"]}
    tf.update(overrides)
    return tf


def _bars(stamps, ticker="TEST"):
    return pd.DataFrame({
        "timestamp": pd.to_datetime(stamps),
        "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0,
        "ticker": ticker,
    })


def _filtered(df, tf=None):
    return session_policy.apply_time_filter(df, tf or _tf())


# ---------- окно 10:00 … 23:00 (исключительно) ----------

def test_bar_at_10_00_included_and_09_55_excluded():
    df = _bars(["2026-11-05 09:55:00", "2026-11-05 10:00:00", "2026-11-05 10:05:00"])
    out, rep = _filtered(df)
    assert out["timestamp"].dt.time.astype(str).tolist() == ["10:00:00", "10:05:00"]
    assert rep["excluded_out_of_window_rows"] == 1


def test_bar_at_23_00_excluded_and_22_55_included():
    df = _bars(["2026-11-05 22:55:00", "2026-11-05 23:00:00", "2026-11-05 23:05:00"])
    out, rep = _filtered(df)
    assert out["timestamp"].dt.time.astype(str).tolist() == ["22:55:00"]
    assert rep["excluded_out_of_window_rows"] == 2


# ---------- будни и выходные ----------

def test_weekend_excluded_always_even_if_exchange_traded():
    # суббота/воскресенье: даже если в данных есть строки (дополнительная
    # сессия биржи), исследовательский набор их исключает
    df = _bars(["2026-11-07 12:00:00", "2026-11-08 12:00:00",   # сб, вс
                "2026-11-09 12:00:00"])                          # пн
    out, rep = _filtered(df)
    assert out["timestamp"].dt.day_of_week.tolist() == [0]
    assert rep["excluded_weekend_rows"] == 2
    assert set(rep["weekend_dates_with_rows"]) == {"2026-11-07", "2026-11-08"}


def test_exclusion_reasons_are_disjoint_and_complete():
    df = _bars(["2026-11-07 12:00:00",        # суббота
                "2026-11-04 12:00:00",        # государственный праздник (ср)
                "2026-11-05 08:00:00",        # будний день вне окна
                "2026-11-05 12:00:00"])       # остаётся
    out, rep = _filtered(df)
    assert len(out) == 1
    assert rep["rows_before"] == rep["rows_after"] + rep["excluded_weekend_rows"] \
        + rep["excluded_holiday_rows"] + rep["excluded_out_of_window_rows"]
    assert (rep["excluded_weekend_rows"], rep["excluded_holiday_rows"],
            rep["excluded_out_of_window_rows"]) == (1, 1, 1)


# ---------- государственные праздники ----------

def test_state_holiday_excluded_even_with_exchange_rows():
    # 2026-11-04 — государственный праздник; в данных есть строки (биржа
    # проводила дополнительную сессию) — политика всё равно исключает, но
    # отчёт различает «праздник» и «фактическая сессия биржи»
    df = _bars(["2026-11-04 11:00:00", "2026-11-04 20:00:00", "2026-11-05 11:00:00"])
    out, rep = _filtered(df)
    assert len(out) == 1 and out["timestamp"].iloc[0].day == 5
    assert rep["excluded_holiday_rows"] == 2
    assert rep["holiday_dates_with_rows"] == {"2026-11-04": 2}


def test_holiday_on_weekend_counted_once_as_weekend():
    # 2026-11-04 в 2026 году — среда; проверяем приоритет причин на синтетике:
    # субботний праздник считается выходным (одна причина), не дважды
    tf = _tf(calendar={"name": "t", "version": "v1", "source": "s",
                       "holidays": ["2026-11-07"]})
    df = _bars(["2026-11-07 12:00:00"])
    out, rep = session_policy.apply_time_filter(df, tf)
    assert len(out) == 0
    assert rep["excluded_weekend_rows"] == 1 and rep["excluded_holiday_rows"] == 0


# ---------- continuity_id: сессии и пропуски ----------

def test_main_and_evening_get_different_continuity_id():
    df = _bars([f"2026-11-05 18:{m:02d}:00" for m in range(0, 60, 5)] +
               [f"2026-11-05 19:{m:02d}:00" for m in range(0, 60, 5)])
    out, rep = session_policy.assign_continuity(df, "TEST", _tf())
    ids = out["continuity_id"].tolist()
    assert len(set(ids)) == 2
    assert ids[0].endswith("_main_001") and ids[-1].endswith("_evening_001")
    assert rep["main_evening_transitions"] == 1
    assert rep["real_intra_session_gaps"] == 0  # плановая граница не разрыв


def test_continuous_session_single_segment():
    df = _bars([f"2026-11-05 10:{m:02d}:00" for m in range(0, 60, 5)] +
               [f"2026-11-05 11:{m:02d}:00" for m in range(0, 30, 5)])
    out, rep = session_policy.assign_continuity(df, "TEST", _tf())
    assert len(set(out["continuity_id"])) == 1
    assert rep["segments_count"] == 1


def test_real_gap_inside_session_splits_continuity():
    stamps = [f"2026-11-05 10:{m:02d}:00" for m in range(0, 30, 5)]
    stamps += ["2026-11-05 10:50:00", "2026-11-05 10:55:00"]  # дыра 20 мин
    df = _bars(stamps)
    out, rep = session_policy.assign_continuity(df, "TEST", _tf())
    assert len(set(out["continuity_id"])) == 2
    assert rep["real_intra_session_gaps"] == 1
    assert rep["real_gap_details"][0]["minutes"] == 25.0


def test_small_gap_below_threshold_does_not_split():
    stamps = [f"2026-11-05 10:{m:02d}:00" for m in range(0, 30, 5)]
    stamps += ["2026-11-05 10:40:00", "2026-11-05 10:45:00"]  # дыра 10 мин
    df = _bars(stamps)
    out, rep = session_policy.assign_continuity(df, "TEST", _tf())
    assert len(set(out["continuity_id"])) == 1
    assert rep["real_intra_session_gaps"] == 0


def test_overnight_is_planned_break_not_real_gap():
    df = _bars(["2026-11-05 22:50:00", "2026-11-05 22:55:00",
                "2026-11-06 10:00:00", "2026-11-06 10:05:00"])
    out, rep = session_policy.assign_continuity(df, "TEST", _tf())
    assert len(set(out["continuity_id"])) == 2  # разные даты = разные сегменты
    assert rep["overnight_day_transitions"] == 1
    assert rep["real_intra_session_gaps"] == 0


# ---------- временные зоны ----------

def test_naive_localized_to_moscow_by_explicit_policy():
    ts = pd.Series(pd.to_datetime(["2026-11-05 10:00:00", "2026-11-05 12:00:00"]))
    out = session_policy.normalize_timestamps(ts, _tf())
    assert isinstance(out.dtype, pd.DatetimeTZDtype)
    assert str(out.dtype.tz) == "Europe/Moscow"
    assert out.dt.hour.tolist() == [10, 12]  # wall time не сдвинулся


def test_aware_utc_converted_to_moscow():
    ts = pd.Series(pd.to_datetime(["2026-11-05 07:00:00+00:00"]))
    out = session_policy.normalize_timestamps(ts, _tf())
    assert isinstance(out.dtype, pd.DatetimeTZDtype)
    assert str(out.dtype.tz) == "Europe/Moscow"
    assert out.dt.hour.tolist() == [10]  # 07:00 UTC = 10:00 MSK


def test_naive_with_error_policy_raises():
    ts = pd.Series(pd.to_datetime(["2026-11-05 10:00:00"]))
    with pytest.raises(ValueError, match="наивная"):
        session_policy.normalize_timestamps(ts, _tf(naive_tz_policy="error"))


def test_loader_mix_naive_and_aware_in_one_file_raises(tmp_path):
    path = tmp_path / "TEST_5m.csv"
    path.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2026-11-05 10:00:00,1,1,1,1,10\n"
        "2026-11-05 10:05:00+03:00,1,1,1,1,10\n", encoding="utf-8")
    with pytest.raises(data_loader.DataLoadError, match="смешение"):
        data_loader.load_csv(path, INSTR)


def test_loader_normalizes_naive_and_aware_files_to_moscow(tmp_path):
    # смешение зон МЕЖДУ файлами обрабатывается политикой, а не молча
    (tmp_path / "TEST_5m.csv").write_text(
        "timestamp,open,high,low,close,volume\n"
        "2026-11-05 10:00:00,1,1,1,1,10\n", encoding="utf-8")
    (tmp_path / "OTHER_5m.csv").write_text(
        "timestamp,open,high,low,close,volume\n"
        "2026-11-05 07:00:00+00:00,2,2,2,2,20\n", encoding="utf-8")
    frames, _ = data_loader.load_all_raw(tmp_path, INSTR, tz_policy=_tf())
    assert isinstance(frames["TEST"]["timestamp"].dtype, pd.DatetimeTZDtype)
    assert str(frames["TEST"]["timestamp"].dtype.tz) == "Europe/Moscow"
    assert frames["TEST"]["timestamp"].iloc[0] == pd.Timestamp("2026-11-05 10:00:00+03:00")
    # aware-файл конвертирован: 07:00 UTC -> 10:00 MSK
    assert isinstance(frames["OTHER"]["timestamp"].dtype, pd.DatetimeTZDtype)
    assert str(frames["OTHER"]["timestamp"].dtype.tz) == "Europe/Moscow"
    assert frames["OTHER"]["timestamp"].iloc[0] == pd.Timestamp("2026-11-05 10:00:00+03:00")


def test_loader_without_policy_keeps_naive(tmp_path):
    (tmp_path / "TEST_5m.csv").write_text(
        "timestamp,open,high,low,close,volume\n"
        "2026-11-05 10:00:00,1,1,1,1,10\n", encoding="utf-8")
    frames, _ = data_loader.load_all_raw(tmp_path, INSTR)
    assert getattr(frames["TEST"]["timestamp"].dtype, "tz", None) is None


# ---------- календарь: запрет молчаливого применения ----------

def test_enabled_filter_requires_calendar_version_and_source(tmp_path):
    with pytest.raises(ConfigError, match="version и"):
        load_research_settings(tmp_path, overrides={
            "time_filter": {"enabled": True,
                            "calendar": {"name": "x", "version": "", "source": "",
                                         "holidays": ["2026-11-04"]}}})


def test_enabled_filter_requires_nonempty_holiday_list(tmp_path):
    with pytest.raises(ConfigError, match="пустой список праздников"):
        load_research_settings(tmp_path, overrides={
            "time_filter": {"enabled": True,
                            "calendar": {"name": "x", "version": "v", "source": "s",
                                         "holidays": []}}})


def test_invalid_time_boundaries_rejected(tmp_path):
    with pytest.raises(ConfigError, match="HH:MM"):
        load_research_settings(tmp_path, overrides={
            "time_filter": {"enabled": True, "start_inclusive": "25:00",
                            "calendar": {"name": "x", "version": "v", "source": "s",
                                         "holidays": ["2026-11-04"]}}})


def test_project_settings_validate_with_filter_enabled():
    # конфигурация проекта валидна: календарь явный, границы корректные
    settings = load_research_settings(PROJECT_CONFIG_DIR)
    assert settings["time_filter"]["enabled"] is True
    assert settings["time_filter"]["calendar"]["version"]
    assert "2026-11-04" in settings["time_filter"]["calendar"]["holidays"]
