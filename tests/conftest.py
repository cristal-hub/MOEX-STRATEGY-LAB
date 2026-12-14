"""Общие помощники тестов: синтетические OHLCV-фреймы с известными значениями."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.config import DEFAULT_SETTINGS  # noqa: E402


def make_df(rows, ticker="TEST"):
    """rows: список кортежей (timestamp_str, open, high, low, close, volume)."""
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["ticker"] = ticker
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col])
    return df


def fast_settings():
    """Настройки с маленькими окнами — чтобы тестовые серии из ~30 баров
    проходили разогрев."""
    s = copy.deepcopy(DEFAULT_SETTINGS)
    s["features"].update({
        "atr_period": 3, "atr_change_lag": 3, "hv_window": 5,
        "vol_ma_window": 3, "vol_max_window": 3, "atr_rank_window": 5,
        "ret_horizons": [1, 3], "local_extreme_window": 3, "peak_window": 3,
    })
    s["detectors"].update({
        "impulse": {"lookback": 1, "atr_mult": 2.0},
        "pullback": {"impulse_lookback": 1, "impulse_atr_mult": 2.0,
                     "recent_bars": 3, "depth_atr_mult": 0.5},
        "breakout": {"window": 3, "cooldown_bars": 0},
        "volatility_squeeze": {"window": 5, "percentile": 0.2, "cooldown_bars": 0},
        "volatility_expansion": {"window": 5, "percentile": 0.8, "cooldown_bars": 0},
        "high_volume": {"window": 3, "mult": 2.0, "cooldown_bars": 0},
        "directional_sequence": {"count": 3, "cooldown_bars": 0},
        "return_to_range": {"window": 3, "cooldown_bars": 0},
    })
    s["statistics"]["min_sample_size"] = 5
    return s


def bar_series(closes, volume=1000, start="2025-06-02 10:00", spread=0.5, ticker="TEST"):
    """Простая серия баров: high=close+spread, low=close-spread, open=prev close."""
    rows = []
    prev = closes[0]
    for i, c in enumerate(closes):
        ts = (pd.Timestamp(start) + pd.Timedelta(minutes=5 * i)).isoformat(sep=" ")
        rows.append((ts, prev, c + spread, c - spread, c, volume))
        prev = c
    return make_df(rows, ticker=ticker)


@pytest.fixture()
def fast_cfg():
    return fast_settings()
