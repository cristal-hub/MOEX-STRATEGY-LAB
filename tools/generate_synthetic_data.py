#!/usr/bin/env python3
"""Генератор СИНТЕТИЧЕСКИХ демо-данных (детерминированный, по seed).

Создаёт CSV в формате лаборатории (timestamp, ticker, open, high, low, close,
volume) для демонстрации и тестов. Данные ИСКУССТВЕННЫЕ и не связаны с реальными
котировками. Реальные данные владелец загружает в data/raw вручную.

Примеры:
  python tools/generate_synthetic_data.py
  python tools/generate_synthetic_data.py --days 20 --seed 42 --dirty
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TICKERS = [("SBER", 250.0), ("GAZP", 130.0), ("LKOH", 6000.0)]
BARS_PER_DAY = 105  # 10:00..18:40 шаг 5 минут включительно


def session_timestamps(day: pd.Timestamp) -> pd.DatetimeIndex:
    start = day.replace(hour=10, minute=0)
    return pd.date_range(start, periods=BARS_PER_DAY, freq="5min")


def generate_ticker(ticker: str, base_price: float, days: pd.DatetimeIndex,
                    seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bars_per_day = BARS_PER_DAY
    n_total = len(days) * bars_per_day
    # внутридневной профиль волатильности: активнее открытие и закрытие
    u = np.linspace(0.0, 1.0, bars_per_day)
    intraday = 0.6 + 1.2 * (np.exp(-u * 4) + np.exp(-(1 - u) * 4))
    sigma = 0.0009 * np.tile(intraday, len(days))
    # редкие импульсы (детерминированные по seed)
    impulses = np.zeros(n_total)
    imp_idx = rng.choice(np.arange(30, n_total - 30),
                         size=max(1, n_total // 250), replace=False)
    impulses[imp_idx] = rng.normal(0, 0.004, size=len(imp_idx))
    noise = rng.normal(0, 1, n_total)
    log_ret = sigma * noise + impulses
    close = base_price * np.exp(np.cumsum(log_ret))

    open_ = np.empty(n_total)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    wick = np.abs(rng.normal(0, 0.0007, n_total)) * close
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick

    # объёмы: лог-нормальные с кластеризацией и всплесками на импульсах
    base_log_vol = np.log(50000.0)
    vol_log = np.empty(n_total)
    prev = base_log_vol
    for i in range(n_total):
        shock = 1.5 * abs(impulses[i]) / 0.004
        prev = 0.85 * prev + 0.15 * base_log_vol + rng.normal(0, 0.35) + shock * 0.4
        vol_log[i] = prev
    volume = np.clip(np.exp(vol_log), 1000, 5_000_000).round().astype(int)

    timestamps = np.concatenate([session_timestamps(d).to_numpy() for d in days])
    df = pd.DataFrame({
        "timestamp": timestamps,
        "ticker": ticker,
        "open": open_.round(2),
        "high": high.round(2),
        "low": low.round(2),
        "close": close.round(2),
        "volume": volume,
    })
    # защита от нарушения OHLC после округления
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    return df


def make_dirty(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Добавляет известные проблемы для демонстрации валидации (громко, без правок)."""
    rng = np.random.default_rng(seed + 7)
    df = df.copy()
    i = 50
    df.loc[i, "high"] = df.loc[i, "close"] - 1.0          # нарушение OHLC
    j = 120
    df.loc[j, "volume"] = -500                             # отрицательный объём
    df = pd.concat([df.iloc[:300], df.iloc[[299]], df.iloc[300:]], ignore_index=True)  # точный дубликат
    # нарушение порядка: переставим две строки местами
    a, b = 400, 401
    df.loc[[a, b]] = df.loc[[b, a]].to_numpy()
    # конфликтующий дубликат: тот же timestamp, другие значения
    row = df.iloc[600].copy()
    row["close"] = row["close"] * 1.1
    row["high"] = max(row["open"], row["close"]) + 1
    row["low"] = min(row["open"], row["close"]) - 1
    split = 601
    df = pd.concat([df.iloc[:split], pd.DataFrame([row]), df.iloc[split:]],
                   ignore_index=True)
    # не-числовое значение
    df["close"] = df["close"].astype(object)
    df.loc[800, "close"] = "n/a"
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description="Синтетические демо-данные (RESEARCH ONLY)")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "raw"))
    ap.add_argument("--days", type=int, default=20, help="торговых дней (пн-пт)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dirty", action="store_true",
                    help="добавить известные проблемы данных в файл LKOH")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 20 торговых дней пн-пт, начиная с понедельника (детерминированно)
    start = pd.Timestamp("2025-06-02")
    days = pd.bdate_range(start, periods=args.days)
    for k, (ticker, price) in enumerate(DEFAULT_TICKERS):
        df = generate_ticker(ticker, price, days, seed=args.seed + 1000 * k)
        if args.dirty and ticker == "LKOH":
            df = make_dirty(df, seed=args.seed)
        suffix = "_dirty_demo" if (args.dirty and ticker == "LKOH") else "_synthetic_demo"
        path = out_dir / f"{ticker}{suffix}_5m.csv"
        df.to_csv(path, index=False, lineterminator="\n")
        print(f"записан {path.name}: {len(df)} строк "
              f"({df['timestamp'].min()} … {df['timestamp'].max()})")
    print("Данные СИНТЕТИЧЕСКИЕ и детерминированы seed'ом.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
