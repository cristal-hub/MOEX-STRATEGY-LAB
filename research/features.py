"""Расчёт исследовательских признаков.

Ключевое правило: признаки в момент t используют только данные до t включительно
(никакого заглядывания в будущее). Скользящие окна требуют полного наполнения
(min_periods = window) — на разогреве стоит NaN, а не "частичное" значение.

Деление на ноль защищено: там, где знаменатель равен 0 или не определён,
результат NaN (или нейтральное значение, если это оговорено в описании колонки).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def wilder_atr(tr_values: np.ndarray, period: int) -> np.ndarray:
    """Классический ATR Уайлдера: первый ATR = SMA(TR, period), далее
    ATR_t = (ATR_{t-1} * (period - 1) + TR_t) / period."""
    tr = np.asarray(tr_values, dtype=float)
    n = tr.size
    out = np.full(n, np.nan)
    if period <= 0:
        raise ValueError("ATR период должен быть положительным")
    if n < period:
        return out
    out[period - 1] = float(np.mean(tr[:period]))
    coef = (period - 1) / period
    for i in range(period, n):
        out[i] = out[i - 1] * coef + tr[i] / period
    return out


def rolling_pctile_rank(values: np.ndarray, window: int) -> np.ndarray:
    """Доля значений прошлого окна (без текущего), строго меньших текущего.
    В окне разогрева — NaN. Только прошлое: окно = значения [i-window, i-1]."""
    v = np.asarray(values, dtype=float)
    n = v.size
    out = np.full(n, np.nan)
    if window <= 0 or n <= window:
        return out
    for i in range(window, n):
        w = v[i - window:i]
        cur = v[i]
        if np.isnan(cur):
            continue
        valid = w[~np.isnan(w)]
        if valid.size == 0:
            continue
        out[i] = float(np.mean(valid < cur))
    return out


def bars_since_extreme(values: np.ndarray, window: int, mode: str) -> np.ndarray:
    """Сколько баров назад (внутри окна из последних `window` баров, включая
    текущий) находился экстремум. 0 = текущий бар. NaN при разогреве/NaN во входе."""
    v = np.asarray(values, dtype=float)
    n = v.size
    out = np.full(n, np.nan)
    if window <= 1 or n < window:
        return out
    sw = np.lib.stride_tricks.sliding_window_view(v, window)
    idx = np.argmax(sw, axis=1) if mode == "max" else np.argmin(sw, axis=1)
    out[window - 1:] = (window - 1) - idx.astype(float)
    has_nan = np.isnan(sw).any(axis=1)
    out[window - 1:][has_nan] = np.nan
    return out


def compute_true_range(df: pd.DataFrame) -> np.ndarray:
    """TR: max(high - low, |high - prev_close|, |low - prev_close|).
    Для первого бара (нет предыдущего закрытия) TR = high - low."""
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    tr = h - l
    if len(tr) > 1:
        prev_c = c[:-1]
        tr[1:] = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - prev_c),
                                    np.abs(l[1:] - prev_c)])
    return tr


def add_features(df: pd.DataFrame, fcfg: Dict[str, Any],
                 extra_ret_horizons: List[int] | None = None) -> pd.DataFrame:
    """Добавляет признаковые колонки к отсортированному фрейму одного тикера.

    Возвращает КОПИЮ с ResetIndex. Колонки описаны в README (раздел 'Методики').
    """
    out = df.copy().reset_index(drop=True)
    o = out["open"].to_numpy(float)
    h = out["high"].to_numpy(float)
    l = out["low"].to_numpy(float)
    c = out["close"].to_numpy(float)
    v = out["volume"].to_numpy(float)
    s_close = out["close"]
    s_high, s_low, s_vol = out["high"], out["low"], out["volume"]

    period = int(fcfg["atr_period"])
    tr = compute_true_range(out)
    out["tr"] = tr
    if fcfg["atr_method"] == "wilder":
        out["atr"] = wilder_atr(tr, period)
    else:
        out["atr"] = pd.Series(tr).rolling(period, min_periods=period).mean().to_numpy()
    atr = out["atr"].to_numpy()
    atr_frac = np.where((c > 0) & np.isfinite(atr), atr / c, np.nan)
    out["atr_frac"] = atr_frac
    out["atr_pct"] = atr_frac * 100.0

    lag = int(fcfg.get("atr_change_lag", period))
    out["atr_pct_change"] = out["atr_pct"] - out["atr_pct"].shift(lag)
    rank_window = int(fcfg["atr_rank_window"])
    out["atr_pct_rank_in_window"] = rolling_pctile_rank(out["atr_pct"].to_numpy(), rank_window)

    # Историческая волатильность: std лог-доходностей за окно (полное окно).
    lr = np.log(s_close / s_close.shift(1))
    hv = lr.rolling(int(fcfg["hv_window"]), min_periods=int(fcfg["hv_window"])).std(ddof=1)
    out["hv_per_bar_pct"] = hv * 100.0
    bars_per_year = float(fcfg["bars_per_day"]) * float(fcfg["annualization_days"])
    out["hv_annualized_pct"] = hv * np.sqrt(bars_per_year) * 100.0

    # Свечная структура (защита от деления на ноль).
    body = c - o
    rng = h - l
    out["body"] = body
    out["body_abs"] = np.abs(body)
    out["range"] = rng
    out["upper_shadow"] = h - np.maximum(o, c)
    out["lower_shadow"] = np.minimum(o, c) - l
    out["close_position"] = np.where(rng > 0, (c - l) / np.where(rng > 0, rng, 1.0), 0.5)
    out["body_to_range"] = np.where(rng > 0, np.abs(body) / np.where(rng > 0, rng, 1.0), 0.0)
    out["bar_direction"] = np.sign(body)

    # Объём: среднее и максимум по ПРЕДЫДУЩИМ барам (текущий не включается).
    w_vol = int(fcfg["vol_ma_window"])
    vol_ma_prev = s_vol.shift(1).rolling(w_vol, min_periods=w_vol).mean()
    out["vol_ma_prev"] = vol_ma_prev
    out["rel_volume"] = np.where(vol_ma_prev > 0, s_vol / np.where(vol_ma_prev > 0, vol_ma_prev, np.nan), np.nan)
    out["vol_change"] = s_vol - s_vol.shift(1)
    prev_vol = s_vol.shift(1)
    out["vol_change_pct"] = np.where(prev_vol > 0, out["vol_change"] / np.where(prev_vol > 0, prev_vol, np.nan), np.nan)
    w_vmax = int(fcfg["vol_max_window"])
    vol_max_prev = s_vol.shift(1).rolling(w_vmax, min_periods=w_vmax).max()
    out["vol_vs_max_prev"] = np.where(vol_max_prev > 0, s_vol / np.where(vol_max_prev > 0, vol_max_prev, np.nan), np.nan)

    # Динамика цены: изменения за n баров (только прошлое).
    horizons = sorted(set(int(x) for x in fcfg["ret_horizons"])
                      | set(int(x) for x in (extra_ret_horizons or [])))
    for n in horizons:
        out[f"ret_{n}"] = s_close / s_close.shift(n) - 1.0

    # Локальные экстремумы ПРЕДЫДУЩИХ баров (текущий бар исключён).
    w_ext = int(fcfg["local_extreme_window"])
    local_max = s_high.shift(1).rolling(w_ext, min_periods=w_ext).max()
    local_min = s_low.shift(1).rolling(w_ext, min_periods=w_ext).min()
    out["local_max_prev"] = local_max
    out["local_min_prev"] = local_min
    out["dist_to_local_max"] = np.where(local_max > 0, s_close / np.where(local_max > 0, local_max, np.nan) - 1.0, np.nan)
    out["dist_to_local_min"] = np.where(local_min > 0, s_close / np.where(local_min > 0, local_min, np.nan) - 1.0, np.nan)

    # Глубина отката и длительность движения (окно включает текущий бар).
    w_peak = int(fcfg["peak_window"])
    peak = s_close.rolling(w_peak, min_periods=w_peak).max()
    trough = s_close.rolling(w_peak, min_periods=w_peak).min()
    out["drawdown_from_peak"] = np.where(peak > 0, s_close / np.where(peak > 0, peak, np.nan) - 1.0, np.nan)
    out["bars_since_peak"] = bars_since_extreme(c, w_peak, "max")
    out["bars_since_trough"] = bars_since_extreme(c, w_peak, "min")
    return out


def add_cross_sectional_relative_volatility(frames: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Относительная волатильность инструмента: atr_pct / медиана atr_pct всех
    инструментов на той же метке времени. Если инструментов < 2 — колонка NaN."""
    if len(frames) < 2:
        for f in frames.values():
            f["rel_vol_xsec"] = np.nan
        return frames
    parts = []
    for ticker, f in frames.items():
        parts.append(pd.DataFrame({
            "timestamp": f["timestamp"], "ticker": ticker, "atr_pct": f["atr_pct"]}))
    combined = pd.concat(parts, ignore_index=True)
    med = combined.groupby("timestamp")["atr_pct"].median()
    for f in frames.values():
        base = f["timestamp"].map(med)
        f["rel_vol_xsec"] = np.where(base > 0, f["atr_pct"] / np.where(base > 0, base, np.nan), np.nan)
    return frames


def features_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Компактная сводка по признакам одного тикера (для отчётов и GLM-пакета)."""
    cols = ["atr_pct", "hv_per_bar_pct", "rel_volume", "rel_vol_xsec",
            "body_to_range", "close_position"]
    rows = len(df)
    out: Dict[str, Any] = {"rows": rows,
                           "first_timestamp": str(df["timestamp"].iloc[0]),
                           "last_timestamp": str(df["timestamp"].iloc[-1])}
    for col in cols:
        if col in df.columns:
            s = df[col].dropna()
            out[col + "__median"] = round(float(s.median()), 6) if len(s) else None
            out[col + "__mean"] = round(float(s.mean()), 6) if len(s) else None
            out[col + "__coverage"] = round(float(len(s)) / rows, 4) if rows else None
    return out
