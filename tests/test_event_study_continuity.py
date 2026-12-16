"""Тесты event study на границах непрерывных сегментов (continuity_id).

ТЗ §9: разделение основной/вечерней сессий, запрет пересечения outcome windows
между сегментами, сохранение истории rolling-индикаторов.
"""
import numpy as np
import pandas as pd

from research import event_study as es
from research import features as ft
from conftest import fast_settings, make_df


def _session_df():
    """Два дня: main 18:00-18:55 (12 баров), evening 19:00-19:55 (12 баров)
    следующего блока и main второго дня. Возвращает (df с признаками, events)."""
    stamps = [f"2026-11-05 18:{m:02d}:00" for m in range(0, 60, 5)]      # 0-11 main д.1
    stamps += [f"2026-11-05 19:{m:02d}:00" for m in range(0, 60, 5)]     # 12-23 evening д.1
    stamps += [f"2026-11-06 10:{m:02d}:00" for m in range(0, 60, 5)]     # 24-35 main д.2
    closes = [100.0 + 0.1 * i for i in range(len(stamps))]
    rows = []
    prev = closes[0]
    for ts, c in zip(stamps, closes):
        rows.append((ts, prev, c + 0.5, c - 0.5, c, 1000.0))
        prev = c
    df = make_df(rows)
    df["continuity_id"] = session_ids(df)
    return df


def session_ids(df):
    """Простая эталонная разметка для теста: дата+сессия (19:00 — граница)."""
    ids = []
    for ts in df["timestamp"]:
        part = "evening" if ts.time() >= pd.Timestamp("19:00").time() else "main"
        ids.append(f"T_{ts.date()}_{part}_001")
    return ids


def _events_at(bars, direction="up", etype="x"):
    df = _session_df()
    rows = []
    for b in bars:
        rows.append({"ticker": "TEST", "timestamp": df["timestamp"].iloc[b],
                     "bar_index": b, "event_type": etype, "direction": direction,
                     "price": float(df["close"].iloc[b])})
    ev = pd.DataFrame(rows)
    f = ft.add_features(df, fast_settings()["features"], [1])
    return f, ev


def test_window_crossing_main_evening_boundary_is_incomplete():
    # событие на баре 10 (18:50, main д.1): окно h=3 задевает evening (бары 12-14)
    f, ev = _events_at([10])
    out = es.run_event_study(f, ev, [1, 2, 3])
    r = out.iloc[0]
    assert bool(r["window_complete_h1"])            # бар 11 ещё main
    assert not bool(r["window_complete_h2"])        # бар 12 уже evening
    assert bool(r["window_crosses_continuity_h2"])
    assert not bool(r["window_complete_h3"])
    assert bool(r["window_crosses_continuity_h3"])
    assert np.isnan(r["fwd_ret_h3"])                # невалидное окно → нет fwd


def test_window_inside_session_stays_complete():
    f, ev = _events_at([2])
    out = es.run_event_study(f, ev, [5])
    r = out.iloc[0]
    assert bool(r["window_complete_h5"])
    assert not bool(r["window_crosses_continuity_h5"])
    assert np.isfinite(r["fwd_ret_h5"])


def test_window_crossing_day_boundary_is_incomplete():
    # событие на последнем баре evening д.1 (бар 23): любой h задевает main д.2
    f, ev = _events_at([23])
    out = es.run_event_study(f, ev, [1])
    r = out.iloc[0]
    assert not bool(r["window_complete_h1"])
    assert bool(r["window_crosses_continuity_h1"])
    assert np.isnan(r["fwd_ret_h1"])


def test_no_continuity_column_preserves_old_behavior():
    # обратная совместимость: без continuity_id окна ведут себя как раньше
    df = _session_df().drop(columns=["continuity_id"])
    f = ft.add_features(df, fast_settings()["features"], [1])
    ev = pd.DataFrame([{"ticker": "TEST", "timestamp": f["timestamp"].iloc[10],
                        "bar_index": 10, "event_type": "x", "direction": "up",
                        "price": float(f["close"].iloc[10])}])
    out = es.run_event_study(f, ev, [3])
    r = out.iloc[0]
    assert bool(r["window_complete_h3"])
    assert not bool(r["window_crosses_continuity_h3"])


def test_outcome_class_classification():
    f, ev = _events_at([2])  # up-событие, цены растут → continuation
    out = es.run_event_study(f, ev, [1])
    assert out.iloc[0]["outcome_class_h1"] == "continuation"

    f2, ev2 = _events_at([2], direction="down")
    out2 = es.run_event_study(f2, ev2, [1])  # цены растут → для down это reversal
    assert out2.iloc[0]["outcome_class_h1"] == "reversal"

    f3, ev3 = _events_at([2], direction="neutral")
    out3 = es.run_event_study(f3, ev3, [1])
    assert pd.isna(out3.iloc[0]["outcome_class_h1"])  # neutral: не определено


def test_rolling_history_is_not_reset_at_session_boundary():
    # 12 баров main + 12 баров evening одного дня: разогрев ATR завершён в main,
    # поэтому на первом баре evening atr конечен — история НЕ сбрасывается
    f, _ = _events_at([])
    msg = "ATR на первом баре evening должен наследовать историю main-сессии"
    assert np.isfinite(f["atr"].iloc[12]), msg
    assert np.isfinite(f["atr"].iloc[13])
    # колонка continuity_id сохранена после add_features (не сброшена)
    assert "continuity_id" in f.columns


def test_pipeline_events_carry_continuity_id():
    """Сквозной факт: события, созданные детекторами, несут continuity_id."""
    from research import market_events as me
    f, _ = _events_at([])
    ev = me.detect_events(f, "TEST", fast_settings()["detectors"])
    assert len(ev) > 0
    assert "continuity_id" in ev.columns
    assert set(ev["continuity_id"]).issubset(set(f["continuity_id"]))
