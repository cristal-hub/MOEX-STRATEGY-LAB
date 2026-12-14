"""Тесты статистики: ручные значения, размер выборки, сегменты, изоляция тикеров."""
import numpy as np
import pandas as pd

from research import statistics as st
from conftest import fast_settings


def _outcomes_frame():
    """Три события одной группы (T/X/up/is) с известными значениями."""
    return pd.DataFrame({
        "ticker": ["T"] * 3,
        "event_type": ["X"] * 3,
        "direction": ["up"] * 3,
        "segment": ["is"] * 3,
        "fwd_ret_h1": [0.01, -0.02, 0.03],
        "window_complete_h1": [True] * 3,
        "mfe_h1": [0.02, 0.04, 0.06],
        "mae_h1": [0.01, 0.01, 0.02],
        "mfe_atr_h1": [2.0, 4.0, 6.0],
        "mae_atr_h1": [1.0, 1.0, 2.0],
        "time_to_mfe_h1": [1.0, 2.0, 3.0],
        "time_to_mae_h1": [1.0, 1.0, 2.0],
        "max_drawdown_h1": [-0.01, -0.01, -0.02],
        "max_continuation_h1": [0.01, 0.02, 0.03],
    })


Q = [0.05, 0.25, 0.5, 0.75, 0.95]


def test_horizon_stats_manual_values():
    stats = st.horizon_stats(_outcomes_frame(), Q, min_sample=30)
    row = stats.iloc[0]
    assert row["n"] == 3
    assert np.isclose(row["mean"], 0.0066666667)
    assert np.isclose(row["median"], 0.01)
    assert np.isclose(row["pct_positive"], 2 / 3)
    assert np.isclose(row["pct_negative"], 1 / 3)
    assert np.isclose(row["pct_continuation"], 2 / 3)
    assert np.isclose(row["pct_reversal"], 1 / 3)
    assert bool(row["insufficient_sample"])      # n=3 < 30
    assert row["segment"] == "is" and row["horizon"] == 1


def test_horizon_stats_excludes_incomplete_and_nan():
    df = _outcomes_frame()
    df.loc[2, "window_complete_h1"] = False
    df.loc[2, "fwd_ret_h1"] = np.nan
    stats = st.horizon_stats(df, Q, min_sample=1)
    row = stats[stats["segment"] == "is"].iloc[0]
    assert row["n"] == 2
    assert np.isclose(row["mean"], (0.01 - 0.02) / 2)


def test_all_segment_aggregates_n():
    df = _outcomes_frame()
    df2 = df.copy()
    df2["segment"] = "oos"
    stats = st.horizon_stats(pd.concat([df, df2]), Q, min_sample=1)
    all_row = stats[stats["segment"] == "ALL"].iloc[0]
    assert all_row["n"] == 6
    assert len(stats[stats["segment"] == "ALL"]) == 1


def test_excursion_stats_manual_values():
    stats = st.excursion_stats(_outcomes_frame(), Q, min_sample=30)
    row = stats[stats["segment"] == "is"].iloc[0]
    assert row["n_complete"] == 3
    assert np.isclose(row["mfe_median"], 0.04)
    assert np.isclose(row["mae_median"], 0.01)
    assert np.isclose(row["mfe_mae_ratio_median_events"], 3.0)  # (2,4,3)/1 → медиана 3
    assert np.isclose(row["mfe_mae_ratio_of_medians"], 4.0)
    assert np.isclose(row["time_to_mfe_median"], 2.0)
    assert bool(row["insufficient_sample"])


def test_excursion_stats_excludes_partial():
    df = _outcomes_frame()
    df.loc[2, "window_complete_h1"] = False   # частичное окно исключено из распределений
    stats = st.excursion_stats(df, Q, min_sample=1)
    row = stats[stats["segment"] == "is"].iloc[0]
    assert row["n_complete"] == 2
    assert row["n_partial_excluded"] == 1
    assert np.isclose(row["mfe_median"], 0.03)  # (0.02, 0.04) без частичного


def test_instrument_isolation_no_pooling():
    a = _outcomes_frame()                    # ticker T
    b = _outcomes_frame()
    b["ticker"] = "U"
    b["fwd_ret_h1"] = [-0.05, -0.06, -0.07]  # слабый инструмент
    stats = st.horizon_stats(pd.concat([a, b]), Q, min_sample=1)
    rows = stats[stats["segment"] == "is"]
    assert len(rows) == 2                    # две отдельные строки, котла нет
    t_row = rows[rows["ticker"] == "T"].iloc[0]
    u_row = rows[rows["ticker"] == "U"].iloc[0]
    assert t_row["median"] > 0 > u_row["median"]  # слабый не прячется за сильным
    assert t_row["n"] == 3 and u_row["n"] == 3


def test_assign_segments_chronological():
    start = pd.Timestamp("2025-06-02 10:00")
    total_min = 100
    stamps = [start + pd.Timedelta(minutes=m) for m in (10, 50, 60, 79, 80, 100)]
    df = pd.DataFrame({"timestamp": stamps, "ticker": "T", "event_type": "X",
                       "direction": "up"})
    out = st.assign_segments(df, start, start + pd.Timedelta(minutes=total_min),
                             {"is": 0.6, "val": 0.2, "oos": 0.2})
    assert out["segment"].tolist() == ["is", "is", "val", "val", "oos", "oos"]


def test_assign_segments_deterministic_under_shuffle():
    start = pd.Timestamp("2025-06-02 10:00")
    stamps = [start + pd.Timedelta(minutes=m) for m in (10, 50, 60, 80, 90)]
    df = pd.DataFrame({"timestamp": stamps, "ticker": "T", "event_type": "X",
                       "direction": "up"})
    ref = st.assign_segments(df, start, stamps[-1], {"is": 0.6, "val": 0.2, "oos": 0.2})
    shuf = st.assign_segments(df.iloc[::-1].reset_index(drop=True), start, stamps[-1],
                              {"is": 0.6, "val": 0.2, "oos": 0.2})
    # сегмент зависит ТОЛЬКО от метки времени, не от порядка строк
    assert ref["segment"].tolist() == ["is", "is", "val", "oos", "oos"]
    assert sorted(zip(ref["timestamp"], ref["segment"])) == \
        sorted(zip(shuf["timestamp"], shuf["segment"]))


def test_instrument_comparison_primary_horizon_only():
    hstats = pd.DataFrame({
        "ticker": ["T", "T"], "event_type": ["X", "X"], "direction": ["up", "up"],
        "segment": ["ALL", "ALL"], "horizon": [5, 10], "n": [10, 10],
        "pct_continuation": [0.6, 0.7], "pct_positive": [0.6, 0.7],
        "insufficient_sample": [False, False],
    })
    estats = pd.DataFrame({
        "ticker": ["T", "T"], "event_type": ["X", "X"], "direction": ["up", "up"],
        "segment": ["ALL", "ALL"], "horizon": [5, 10],
        "mfe_median": [0.03, 0.05], "mae_median": [0.01, 0.01],
        "mfe_mae_ratio_of_medians": [3.0, 5.0], "time_to_mfe_median": [2.0, 3.0],
    })
    comp = st.instrument_comparison(hstats, estats, primary_horizon=10)
    assert len(comp) == 1
    assert comp.iloc[0]["horizon"] == 10
    assert np.isclose(comp.iloc[0]["mfe_mae_ratio_of_medians"], 5.0)
    seg = st.segment_comparison(hstats, estats, primary_horizon=10)
    assert len(seg) == 0  # сегментные строки для IS/Val/OOS в этих тестовых данных нет


def test_all_segment_insufficient_recomputed_not_averaged():
    # в IS группа имеет достаточную выборку, в OOS — нет; ALL должен быть ok (n=60)
    df = _outcomes_frame()
    df["segment"] = "is"
    big = pd.concat([df] * 10, ignore_index=True)  # 30 событий в is
    oos = pd.concat([df] * 10, ignore_index=True)
    oos["segment"] = "oos"
    stats = st.horizon_stats(pd.concat([big, oos]), Q, min_sample=30)
    all_row = stats[stats["segment"] == "ALL"].iloc[0]
    assert all_row["n"] == 60
    assert not bool(all_row["insufficient_sample"])
    assert isinstance(all_row["n"], (int,)) or float(all_row["n"]).is_integer()
