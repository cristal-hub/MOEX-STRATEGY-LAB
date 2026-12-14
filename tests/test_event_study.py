"""Тесты event study: ручной сценарий с известными будущими экстремумами."""
import numpy as np
import pandas as pd

from research import event_study as es
from research import features as ft
from conftest import make_df, fast_settings

ROWS = [
    ("2025-06-02 10:00", 100.0, 100.5, 99.5, 100.0, 100),
    ("2025-06-02 10:05", 100.0, 100.5, 99.5, 100.0, 100),
    ("2025-06-02 10:10", 100.0, 101.5, 99.5, 100.0, 100),   # бар события (i=2)
    ("2025-06-02 10:15", 100.0, 102.0, 99.0, 101.0, 100),   # +1
    ("2025-06-02 10:20", 101.0, 103.0, 100.5, 102.0, 100),  # +2
    ("2025-06-02 10:25", 102.0, 102.5, 100.8, 101.0, 100),  # +3
    ("2025-06-02 10:30", 101.0, 104.0, 101.0, 103.5, 100),  # +4
    ("2025-06-02 10:35", 103.5, 103.8, 102.2, 103.0, 100),  # +5
    ("2025-06-02 10:40", 103.0, 103.2, 101.5, 102.0, 100),
    ("2025-06-02 10:45", 102.0, 102.2, 101.8, 102.0, 100),
]

HORIZONS = [1, 2, 3, 5]


def _events(*specs):
    rows = []
    df = make_df(ROWS)
    for bar, etype, direction in specs:
        rows.append({"ticker": "TEST", "timestamp": df["timestamp"].iloc[bar],
                     "bar_index": bar, "event_type": etype, "direction": direction,
                     "price": float(df["close"].iloc[bar])})
    return pd.DataFrame(rows)


def _outcomes():
    df = ft.add_features(make_df(ROWS), fast_settings()["features"], [1])
    ev = _events((2, "manual_up", "up"), (2, "manual_down", "down"),
                 (2, "manual_neutral", "neutral"), (8, "late_up", "up"),
                 (9, "last_up", "up"))
    return es.run_event_study(df, ev, HORIZONS)


def _get(out, etype):
    return out[out["event_type"] == etype].iloc[0]


def test_mfe_mae_and_returns_up():
    out = _outcomes()
    r = _get(out, "manual_up")
    assert np.isclose(r["max_up_move_h1"], 0.02)          # high бара +1 = 102
    assert np.isclose(r["max_down_move_h1"], 0.01)        # low бара +1 = 99
    assert np.isclose(r["fwd_ret_h1"], 0.01)
    assert np.isclose(r["max_up_move_h5"], 0.04)          # high 104 на +4
    assert np.isclose(r["mfe_h5"], 0.04)
    assert np.isclose(r["mae_h5"], 0.01)
    assert r["time_to_mfe_h5"] == 4.0                     # 104 достигнуто на 4-м баре
    assert r["time_to_mae_h5"] == 1.0
    assert np.isclose(r["fwd_ret_h5"], 103.0 / 100.0 - 1)
    assert np.isclose(r["max_drawdown_h5"], -0.01)
    assert np.isclose(r["max_continuation_h5"], 0.035)    # close 103.5 на +4
    assert bool(r["window_complete_h5"])


def test_mfe_in_atr_units():
    out = _outcomes()
    r = _get(out, "manual_up")
    # ATR(i=2) = (1 + 1 + 2)/3 = 4/3; atr_frac = 4/300
    expected = 0.02 / (4.0 / 300.0)
    assert np.isclose(r["mfe_atr_h1"], expected)
    assert np.isclose(r["mae_atr_h1"], expected / 2)


def test_down_direction_swaps_mfe_mae():
    out = _outcomes()
    r = _get(out, "manual_down")
    assert np.isclose(r["mfe_h1"], 0.01)   # благоприятное для down = движение вниз
    assert np.isclose(r["mae_h1"], 0.02)
    assert r["time_to_mfe_h1"] == 1.0
    assert np.isclose(r["max_continuation_h1"], -0.01)  # close-ов вниз не было


def test_neutral_event_has_no_mfe_but_both_sides():
    out = _outcomes()
    r = _get(out, "manual_neutral")
    assert np.isnan(r["mfe_h1"]) and np.isnan(r["mae_h1"])
    assert np.isnan(r["time_to_mfe_h1"])
    assert np.isclose(r["max_up_move_h1"], 0.02)
    assert np.isclose(r["max_down_move_h1"], 0.01)
    assert np.isclose(r["fwd_ret_h1"], 0.01)


def test_current_bar_not_used_as_future():
    rows = list(ROWS[:6])
    # бар события с огромным high: если бы текущий бар попал в окно, max_up был бы 0.05
    rows[2] = ("2025-06-02 10:10", 100.0, 105.0, 99.5, 100.0, 100)
    df = ft.add_features(make_df(rows), fast_settings()["features"], [1])
    ev = _events((2, "x", "up"))
    ev["price"] = 100.0
    out = es.run_event_study(df, ev, [1, 2])
    r = out.iloc[0]
    assert np.isclose(r["max_up_move_h1"], 102.0 / 100.0 - 1)   # future high 102, НЕ 105
    assert np.isclose(r["max_up_move_h2"], 103.0 / 100.0 - 1)   # max(high +1, +2) = 103


def test_partial_windows_flagged_and_limited():
    out = _outcomes()
    r = _get(out, "late_up")            # событие на баре 8 из 10 (0..9)
    assert bool(r["window_complete_h1"])
    assert np.isclose(r["max_up_move_h1"], 102.2 / 102.0 - 1)
    assert not bool(r["window_complete_h2"])     # бара +2 не существует
    assert np.isnan(r["fwd_ret_h2"])             # форвард-доходность только для полных окон
    assert np.isclose(r["max_up_move_h2"], 102.2 / 102.0 - 1)  # по доступному хвосту
    last = _get(out, "last_up")         # событие на последнем баре
    assert not bool(last["window_complete_h1"])
    assert np.isnan(last["max_up_move_h1"])
    assert np.isnan(last["fwd_ret_h1"])


def test_event_counts_table():
    out = _outcomes()
    out["segment"] = "is"
    counts = es.event_counts(out)
    assert len(counts) == 5  # manual_up, manual_down, manual_neutral, late_up, last_up
    assert counts["n"].sum() == 5
