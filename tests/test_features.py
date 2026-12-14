"""Тесты признаков: TR/ATR (ручной расчёт), свечи, объём, динамика, no-look-ahead."""
import numpy as np
import pandas as pd

from research import features as ft
from conftest import bar_series, make_df


def test_true_range_manual():
    df = make_df([
        ("2025-06-02 10:00", 10, 12, 9, 11, 100),    # TR = 12-9 = 3
        ("2025-06-02 10:05", 11, 14, 10, 13, 100),   # TR = max(4, |14-11|=3, |10-11|=1) = 4
        ("2025-06-02 10:10", 13, 13.5, 8, 9, 100),   # TR = max(5.5, |13.5-13|, |8-13|=5) = 5.5
    ])
    tr = ft.compute_true_range(df)
    assert tr[0] == 3.0
    assert tr[1] == 4.0
    assert np.isclose(tr[2], 5.5)


def test_wilder_atr_manual():
    # TR = [2,1,3,3,3], period=3:
    # ATR[2] = SMA(2,1,3) = 2.0; ATR[3] = (2*2+3)/3 = 7/3; ATR[4] = (7/3*2+3)/3 = 23/9
    atr = ft.wilder_atr(np.array([2.0, 1.0, 3.0, 3.0, 3.0]), 3)
    assert np.isnan(atr[0]) and np.isnan(atr[1])
    assert np.isclose(atr[2], 2.0)
    assert np.isclose(atr[3], 7.0 / 3.0)
    assert np.isclose(atr[4], 23.0 / 9.0)


def test_wilder_atr_short_series():
    atr = ft.wilder_atr(np.array([2.0, 1.0]), 3)
    assert np.isnan(atr).all()


def test_atr_frac_and_pct():
    closes = [100.0] * 12 + [101.0]
    df = bar_series(closes)
    f = ft.add_features(df, {"atr_period": 3, "atr_method": "wilder",
                             "atr_change_lag": 3, "hv_window": 5,
                             "vol_ma_window": 3, "vol_max_window": 3,
                             "atr_rank_window": 5, "ret_horizons": [1, 3],
                             "local_extreme_window": 3, "peak_window": 3,
                             "bars_per_day": 105, "annualization_days": 252})
    # серия flat: close=100, spread 0.5 → TR = 1.0 (h-l=1; |h-prev_c|=0.5)
    # ATR[2] = 1.0; далее тоже 1.0
    assert np.isclose(f["atr"].iloc[3], 1.0)
    assert np.isclose(f["atr_frac"].iloc[3], 0.01)
    assert np.isclose(f["atr_pct"].iloc[3], 1.0)
    # hv на flat-серии с одним сдвигом 101 → std > 0
    assert f["hv_per_bar_pct"].iloc[-1] > 0


def test_candle_features_doji_and_normal():
    df = make_df([
        ("2025-06-02 10:00", 10, 11, 9, 10, 100),    # doji: body=0, range=2
        ("2025-06-02 10:05", 10, 12, 10, 11.5, 100),  # body 1.5, range 2, upper 0.5, lower 0
    ])
    f = ft.add_features(df, {"atr_period": 3, "atr_method": "sma", "atr_change_lag": 3,
                             "hv_window": 5, "vol_ma_window": 3, "vol_max_window": 3,
                             "atr_rank_window": 5, "ret_horizons": [1, 3],
                             "local_extreme_window": 3, "peak_window": 3,
                             "bars_per_day": 105, "annualization_days": 252})
    assert f["body"].iloc[0] == 0.0
    assert f["close_position"].iloc[0] == 0.5  # защита от деления на ноль
    assert f["body_to_range"].iloc[0] == 0.0
    assert f["bar_direction"].iloc[1] == 1.0
    assert np.isclose(f["body_to_range"].iloc[1], 0.75)
    assert np.isclose(f["upper_shadow"].iloc[1], 0.5)
    assert np.isclose(f["lower_shadow"].iloc[1], 0.0)
    assert np.isclose(f["close_position"].iloc[1], 0.75)


def test_volume_features_previous_window_only():
    df = make_df([
        ("2025-06-02 10:00", 10, 11, 9, 10, 100),
        ("2025-06-02 10:05", 10, 11, 9, 10, 200),
        ("2025-06-02 10:10", 10, 11, 9, 10, 300),
        ("2025-06-02 10:15", 10, 11, 9, 10, 0),      # текущий объём 0, среднее прошлых = 200
        ("2025-06-02 10:20", 10, 11, 9, 10, 400),
    ])
    f = ft.add_features(df, {"atr_period": 3, "atr_method": "sma", "atr_change_lag": 3,
                             "hv_window": 5, "vol_ma_window": 3, "vol_max_window": 3,
                             "atr_rank_window": 5, "ret_horizons": [1, 3],
                             "local_extreme_window": 3, "peak_window": 3,
                             "bars_per_day": 105, "annualization_days": 252})
    assert np.isnan(f["vol_ma_prev"].iloc[0:2]).all()
    assert np.isclose(f["vol_ma_prev"].iloc[3], 200.0)   # бары 0..2, БЕЗ текущего
    assert np.isnan(f["rel_volume"].iloc[0:2]).all()
    assert np.isclose(f["rel_volume"].iloc[3], 0.0)
    assert np.isclose(f["rel_volume"].iloc[4], 400.0 / 166.6666667)  # среднее vol[1..3]
    assert np.isclose(f["vol_change"].iloc[4], 400.0)
    assert np.isclose(f["vol_vs_max_prev"].iloc[4], 400.0 / 300.0)  # max прошлых 3 = 300


def test_returns_and_local_extremes():
    closes = [100, 100, 100, 110, 110, 110, 90, 90, 90, 90]
    df = bar_series(closes)
    f = ft.add_features(df, {"atr_period": 3, "atr_method": "sma", "atr_change_lag": 3,
                             "hv_window": 5, "vol_ma_window": 3, "vol_max_window": 3,
                             "atr_rank_window": 5, "ret_horizons": [3],
                             "local_extreme_window": 3, "peak_window": 3,
                             "bars_per_day": 105, "annualization_days": 252})
    assert np.isclose(f["ret_3"].iloc[3], 0.10)          # close_3 / close_0 - 1
    assert np.isnan(f["ret_3"].iloc[0])
    # local_max_prev в баре 4 = max(high баров 1..3) = 110+0.5
    assert np.isclose(f["local_max_prev"].iloc[4], 110.5)
    assert np.isclose(f["dist_to_local_max"].iloc[4], 110 / 110.5 - 1)
    # drawdown_from_peak в баре 6: peak за 3 бара (4,5,6) = 110 → 90/110-1
    assert np.isclose(f["drawdown_from_peak"].iloc[6], 90 / 110 - 1)
    assert f["bars_since_peak"].iloc[6] == 2.0           # пик в баре 4 (первый из равных)
    assert f["bars_since_trough"].iloc[9] == 2.0         # минимум в баре 7 (argmin берёт первый из равных)


def test_rolling_pctile_rank_manual():
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    r = ft.rolling_pctile_rank(v, 3)
    assert np.isnan(r[:3]).all()
    assert r[3] == 1.0          # прошлое [1,2,3] все < 4
    assert r[4] == 1.0
    r2 = ft.rolling_pctile_rank(np.array([3.0, 3.0, 3.0, 3.0]), 3)
    assert r2[3] == 0.0         # строго меньших нет


def test_no_lookahead_truncation():
    """Признаки на усечённой выборке == префикс признаков на полной выборке."""
    rng = np.random.default_rng(7)
    closes = list(np.round(100 + np.cumsum(rng.normal(0, 1, 60)), 2))
    df = bar_series(closes)
    cfg = {"atr_period": 5, "atr_method": "wilder", "atr_change_lag": 5,
           "hv_window": 8, "vol_ma_window": 6, "vol_max_window": 6,
           "atr_rank_window": 10, "ret_horizons": [1, 3, 6],
           "local_extreme_window": 5, "peak_window": 7,
           "bars_per_day": 105, "annualization_days": 252}
    full = ft.add_features(df, cfg)
    cut = 40
    part = ft.add_features(df.iloc[:cut].reset_index(drop=True), cfg)
    cols = [c for c in full.columns if c not in ("timestamp", "ticker", "open",
                                                 "high", "low", "close", "volume")]
    for col in cols:
        a = full[col].iloc[:cut].to_numpy(float)
        b = part[col].to_numpy(float)
        mask = ~(np.isnan(a) | np.isnan(b))
        assert np.allclose(a[mask], b[mask], rtol=0, atol=1e-12), \
            f"look-ahead в признаке {col}"


def test_cross_sectional_relative_volatility():
    idx = pd.date_range("2025-06-02 10:00", periods=4, freq="5min")

    def frame(vals):
        return pd.DataFrame({"timestamp": idx, "atr_pct": vals})

    frames = {"AAA": frame([2.0, 4.0, 2.0, 4.0]), "BBB": frame([2.0, 2.0, 4.0, 4.0])}
    frames = ft.add_cross_sectional_relative_volatility(frames)
    med = [2.0, 3.0, 3.0, 4.0]
    assert np.allclose(frames["AAA"]["rel_vol_xsec"], np.array([1.0, 4 / 3, 2 / 3, 1.0]))
    assert np.allclose(frames["BBB"]["rel_vol_xsec"], np.array([1.0, 2 / 3, 4 / 3, 1.0]))
    del med


def test_cross_sectional_single_ticker_is_nan():
    frames = {"AAA": pd.DataFrame({"timestamp": pd.date_range("2025-06-02 10:00",
                                                              periods=3, freq="5min"),
                                   "atr_pct": [1.0, 2.0, 3.0]})}
    frames = ft.add_cross_sectional_relative_volatility(frames)
    assert frames["AAA"]["rel_vol_xsec"].isna().all()
