"""Тесты исправлений Stage 2.1: D1 (pooled медианы/квантили) и D2 (neutral)."""
import numpy as np
import pandas as pd

from research import statistics as st

Q = [0.05, 0.25, 0.5, 0.75, 0.95]


def _outcomes_two_segments():
    """is: медиана 0.2 (n=3); val: медиана 20.0 (n=3).

    Взвешенное среднее сегментных медиан = 10.1, pooled-медиана = 5.15 —
    значения различаются, что и проверяет исправление D1.
    """
    df = pd.DataFrame({
        "ticker": ["T"] * 6,
        "event_type": ["X"] * 6,
        "direction": ["up"] * 6,
        "segment": ["is"] * 3 + ["val"] * 3,
        "fwd_ret_h1": [0.1, 0.2, 0.3, 10.0, 20.0, 30.0],
        "window_complete_h1": [True] * 6,
        "mfe_h1": [0.01, 0.02, 0.03, 1.0, 2.0, 3.0],
        "mae_h1": [0.005, 0.01, 0.02, 0.5, 1.0, 2.0],
        "mfe_atr_h1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "mae_atr_h1": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
        "time_to_mfe_h1": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        "time_to_mae_h1": [1.0, 1.0, 2.0, 1.0, 1.0, 2.0],
        "max_drawdown_h1": [-0.01, -0.01, -0.02, -0.1, -0.1, -0.2],
        "max_continuation_h1": [0.01, 0.02, 0.03, 0.1, 0.2, 0.3],
    })
    return df


# ---------- D1: horizon_stats ----------

def test_all_median_is_pooled_not_weighted_average():
    stats = st.horizon_stats(_outcomes_two_segments(), Q, min_sample=1)
    all_row = stats[stats["segment"] == "ALL"].iloc[0]
    pooled = np.array([0.1, 0.2, 0.3, 10.0, 20.0, 30.0])
    assert np.isclose(all_row["median"], np.median(pooled))          # 5.15
    assert not np.isclose(all_row["median"], (0.2 + 20.0) / 2)       # не среднее медиан
    assert all_row["n"] == 6


def test_all_quantiles_pooled():
    stats = st.horizon_stats(_outcomes_two_segments(), Q, min_sample=1)
    all_row = stats[stats["segment"] == "ALL"].iloc[0]
    pooled = np.array([0.1, 0.2, 0.3, 10.0, 20.0, 30.0])
    for q in Q:
        assert np.isclose(all_row[f"q{int(round(q * 100))}"], np.quantile(pooled, q))


def test_all_mean_std_pooled_and_flag_recomputed():
    stats = st.horizon_stats(_outcomes_two_segments(), Q, min_sample=5)
    all_row = stats[stats["segment"] == "ALL"].iloc[0]
    pooled = np.array([0.1, 0.2, 0.3, 10.0, 20.0, 30.0])
    assert np.isclose(all_row["mean"], pooled.mean())
    assert np.isclose(all_row["std"], pooled.std(ddof=1))
    assert not bool(all_row["insufficient_sample"])  # n=6 >= 5


def test_all_row_exists_once_and_after_segment_rows():
    stats = st.horizon_stats(_outcomes_two_segments(), Q, min_sample=1)
    assert len(stats[stats["segment"] == "ALL"]) == 1
    assert stats["segment"].iloc[-1] == "ALL"        # ALL добавляются после сегментных


# ---------- D1: excursion_stats ----------

def test_excursion_all_pooled_median_and_ratio():
    stats = st.excursion_stats(_outcomes_two_segments(), Q, min_sample=1)
    all_row = stats[stats["segment"] == "ALL"].iloc[0]
    mfe = np.array([0.01, 0.02, 0.03, 1.0, 2.0, 3.0])
    mae = np.array([0.005, 0.01, 0.02, 0.5, 1.0, 2.0])
    assert np.isclose(all_row["mfe_median"], np.median(mfe))
    assert np.isclose(all_row["mae_median"], np.median(mae))
    assert np.isclose(all_row["mfe_q25"], np.quantile(mfe, 0.25))
    assert np.isclose(all_row["mae_q75"], np.quantile(mae, 0.75))
    # ratio_of_medians на ALL — отношение POOLED медиан, не среднее отношений
    assert np.isclose(all_row["mfe_mae_ratio_of_medians"],
                      np.median(mfe) / np.median(mae))
    seg_rows = stats[stats["segment"] != "ALL"]
    weighted = float((seg_rows["mfe_mae_ratio_of_medians"]
                      * seg_rows["n_complete"]).sum() / seg_rows["n_complete"].sum())
    assert not np.isclose(all_row["mfe_mae_ratio_of_medians"], weighted)
    assert all_row["n_complete"] == 6 and all_row["n_partial_excluded"] == 0


def test_excursion_all_time_to_mfe_pooled():
    stats = st.excursion_stats(_outcomes_two_segments(), Q, min_sample=1)
    all_row = stats[stats["segment"] == "ALL"].iloc[0]
    assert np.isclose(all_row["time_to_mfe_median"], np.median([1.0, 2.0, 3.0, 1.0, 2.0, 3.0]))


def test_instrument_comparison_uses_pooled_all():
    h = st.horizon_stats(_outcomes_two_segments(), Q, min_sample=1)
    e = st.excursion_stats(_outcomes_two_segments(), Q, min_sample=1)
    comp = st.instrument_comparison(h, e, primary_horizon=1)
    row = comp.iloc[0]
    assert np.isclose(row["mfe_median"], 0.515)  # pooled (0.03+1)/2
    assert row["n"] == 6


def test_instruments_still_not_pooled_together():
    a = _outcomes_two_segments()
    b = _outcomes_two_segments()
    b["ticker"] = "U"
    b["fwd_ret_h1"] = [-0.1, -0.2, -0.3, -10.0, -20.0, -30.0]
    stats = st.horizon_stats(pd.concat([a, b]), Q, min_sample=1)
    all_rows = stats[stats["segment"] == "ALL"]
    assert sorted(all_rows["ticker"]) == ["T", "U"]  # отдельные pooled-строки
    t_row = all_rows[all_rows["ticker"] == "T"].iloc[0]
    u_row = all_rows[all_rows["ticker"] == "U"].iloc[0]
    assert t_row["median"] > 0 > u_row["median"]     # слабый инструмент не прячется


# ---------- D2: neutral ----------

def _neutral_outcomes():
    df = _outcomes_two_segments()
    df["direction"] = "neutral"
    return df


def test_neutral_continuation_and_reversal_are_nan_not_zero():
    stats = st.horizon_stats(_neutral_outcomes(), Q, min_sample=1)
    for segment in ("is", "ALL"):
        row = stats[stats["segment"] == segment].iloc[0]
        assert pd.isna(row["pct_continuation"])
        assert pd.isna(row["pct_reversal"])
        # измеримые величины остаются измеримыми
        assert np.isfinite(row["pct_positive"]) and np.isfinite(row["mean"])


def test_neutral_segment_rows_also_nan():
    stats = st.horizon_stats(_neutral_outcomes(), Q, min_sample=1)
    is_row = stats[stats["segment"] == "is"].iloc[0]
    assert pd.isna(is_row["pct_continuation"]) and pd.isna(is_row["pct_reversal"])


def test_up_direction_keeps_measured_continuation():
    stats = st.horizon_stats(_outcomes_two_segments(), Q, min_sample=1)
    all_row = stats[stats["segment"] == "ALL"].iloc[0]
    assert np.isclose(all_row["pct_continuation"], 1.0)   # все fwd > 0
    assert np.isclose(all_row["pct_reversal"], 0.0)       # реальный ноль допустим
