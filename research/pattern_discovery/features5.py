"""Stage 5: собственный слой признаков (поверх Stage 1 add_features).

ВСЕ признаки используют только бары <= t (формулы — config5.FEATURES_S5 /
FEATURES_BINARY; окна объёма строятся по ПРЕДЫДУЩИМ барам: shift(1) перед
rolling). Warmup: признаки содержат NaN, пока окно не заполнено — такие
наблюдения исключаются из конкретного признака, не искажая остальные.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_stage5_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет признаки Stage 5 (config5.FEATURES_S5/FEATURES_BINARY)."""
    out = df.copy().reset_index(drop=True)
    o = out["open"].to_numpy(float)
    h = out["high"].to_numpy(float)
    l = out["low"].to_numpy(float)
    c = out["close"].to_numpy(float)
    v = out["volume"].to_numpy(float)
    atr = out["atr"].to_numpy(float)
    rng = out["range"].to_numpy(float)
    body = out["body"].to_numpy(float)          # close - open
    bdir = out["bar_direction"].to_numpy(float)  # sign(close - open)
    rel_vol = out["rel_volume"].to_numpy(float)

    s_close = out["close"]
    s_range = out["range"].astype(float)
    s_vol = out["volume"].astype(float)
    v_prev = s_vol.shift(1)  # предыдущие бары для всех объёмных окон

    # --- цена и структура свечей
    out["range_over_atr"] = np.where(np.isfinite(atr) & (atr > 0), rng / np.where(atr > 0, atr, np.nan), np.nan)
    out["range_change_3"] = s_range / s_range.shift(3) - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        out["upper_shadow_ratio"] = np.where(rng > 0, (h - np.maximum(o, c)) / np.where(rng > 0, rng, np.nan), 0.0)
        out["lower_shadow_ratio"] = np.where(rng > 0, (np.minimum(o, c) - l) / np.where(rng > 0, rng, np.nan), 0.0)
        out["signed_body_ratio"] = np.where(rng > 0, body / np.where(rng > 0, rng, np.nan), 0.0)
    # streak: длина серии однонаправленных close, со знаком
    d_close = np.sign(np.diff(c, prepend=np.nan))
    grp = (d_close != np.roll(d_close, 1)).astype(int)
    grp[0] = 1
    run_id = np.cumsum(grp)
    run_len = pd.Series(run_id).groupby(run_id).cumcount() + 1
    out["streak_signed"] = np.where(d_close > 0, run_len,
                                    np.where(d_close < 0, -run_len, 0.0))
    flip = (d_close[1:] != d_close[:-1]).astype(float)
    flip6 = pd.Series(np.concatenate([[np.nan], flip])).rolling(6, min_periods=6).mean()
    out["alternation_6"] = flip6.to_numpy()
    roll_max_c = s_close.rolling(24, min_periods=24).max()
    roll_min_c = s_close.rolling(24, min_periods=24).min()
    out["price_compression_24"] = np.where(roll_min_c > 0,
                                           roll_max_c / np.where(roll_min_c > 0, roll_min_c, np.nan) - 1.0,
                                           np.nan)
    mean_range_prev = s_range.shift(1).rolling(24, min_periods=24).mean()
    out["range_rel_mean_24"] = np.where(mean_range_prev > 0, s_range / np.where(mean_range_prev > 0, mean_range_prev, np.nan), np.nan)
    if "ret_3" in out.columns:
        out["accel_ret_3"] = out["ret_3"] - out["ret_3"].shift(3)
    else:
        out["accel_ret_3"] = np.nan

    # --- объём (только прошлые бары)
    z_mean = v_prev.rolling(24, min_periods=24).mean()
    z_std = v_prev.rolling(24, min_periods=24).std(ddof=1)
    out["vol_z_24"] = np.where(z_std > 0, (s_vol - z_mean) / np.where(z_std > 0, z_std, np.nan), np.nan)
    mean_v3_prev = v_prev.rolling(3, min_periods=3).mean()
    out["vol_burst_3"] = np.where(mean_v3_prev > 0, s_vol / np.where(mean_v3_prev > 0, mean_v3_prev, np.nan), np.nan)
    mean_v6_prev = v_prev.rolling(6, min_periods=6).mean()
    mean_v12_prev = v_prev.rolling(12, min_periods=12).mean()
    out["vol_decay_6_12"] = np.where(mean_v12_prev > 0, mean_v6_prev / np.where(mean_v12_prev > 0, mean_v12_prev, np.nan), np.nan)
    mean_v24_prev = v_prev.rolling(24, min_periods=24).mean()
    out["vol_trend_6_24"] = np.where(mean_v24_prev > 0, mean_v6_prev / np.where(mean_v24_prev > 0, mean_v24_prev, np.nan), np.nan)
    out["signed_rel_volume"] = bdir * rel_vol

    # --- волатильность
    out["atr_change_6"] = pd.Series(atr).pct_change(6).to_numpy()
    atr_ma50 = out["atr"].rolling(50, min_periods=50).mean()
    out["atr_ratio_50"] = np.where(atr_ma50 > 0, out["atr"] / np.where(atr_ma50 > 0, atr_ma50, np.nan), np.nan)
    hv = out["hv_per_bar_pct"].astype(float)
    hv_ma50 = hv.rolling(50, min_periods=50).mean()
    out["hv_ratio_50"] = np.where(hv_ma50 > 0, hv / np.where(hv_ma50 > 0, hv_ma50, np.nan), np.nan)

    # --- составные
    if "ret_6" in out.columns:
        out["comp_price_vol"] = np.sign(out["ret_6"].fillna(0).to_numpy()) * out["vol_z_24"].to_numpy()
    else:
        out["comp_price_vol"] = np.nan
    out["comp_range_vol"] = out["range_over_atr"] * out["rel_volume"]
    out["comp_squeeze"] = out["atr_pct_rank_in_window"].astype(float) * out["price_compression_24"]
    out["comp_body_vol"] = out["body_to_range"].astype(float) * out["rel_volume"]
    out["comp_vol_atr"] = out["rel_volume"] * out["atr_ratio_50"]

    # --- бинарные шаблоны
    up3 = (d_close > 0).astype(int)
    dn3 = (d_close < 0).astype(int)
    out["seq3_up"] = (pd.Series(up3).rolling(3, min_periods=3).sum() == 3).astype(bool)
    out["seq3_dn"] = (pd.Series(dn3).rolling(3, min_periods=3).sum() == 3).astype(bool)
    max_rng3 = s_range.rolling(3, min_periods=3).max()
    out["narrow3"] = (max_rng3 < 0.6 * mean_range_prev).where(mean_range_prev.notna())
    vol_spike = rel_vol >= 2.0
    out["volspike_up"] = pd.Series(vol_spike & (bdir > 0))
    out["volspike_dn"] = pd.Series(vol_spike & (bdir < 0))
    out["inside_bar"] = pd.Series((h < np.roll(h, 1)) & (l > np.roll(l, 1)))
    out.loc[0, "inside_bar"] = False
    out["outside_bar"] = pd.Series((h > np.roll(h, 1)) & (l < np.roll(l, 1)))
    out.loc[0, "outside_bar"] = False
    for col in ("seq3_up", "seq3_dn", "narrow3", "volspike_up", "volspike_dn",
                "inside_bar", "outside_bar"):
        out[col] = out[col].astype("boolean")
    return out
