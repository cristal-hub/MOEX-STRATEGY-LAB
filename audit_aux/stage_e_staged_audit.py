#!/usr/bin/env python3
"""Stage E: аудит реальных staged-CSV (timezone-улики, семантика бара,
структура gaps под текущей логикой, пересечение границ сегментов окнами).
Только чтение снапшота; запуск вне каталога снапшота; PYTHONDONTWRITEBYTECODE=1.
"""
import sys, json
import numpy as np
import pandas as pd

SNAP = "/home/z/my-project/stage_e/snapshot/MOEX-STRATEGY-LAB"
sys.path.insert(0, SNAP)
from research import features as ft, market_events as me  # noqa: E402

cfg = json.load(open(f"{SNAP}/config/research_settings.json"))
FC, DC = cfg["features"], cfg["detectors"]

TICKS = ["GAZP", "LKOH", "ROSN", "SBER", "VTBR"]

print("== 1. Формат и загрузка (BOM/кавычки/dtype) ==")
frames = {}
for t in TICKS:
    raw = pd.read_csv(f"{SNAP}/data/raw/{t}_5m.csv", dtype=str, keep_default_na=False)
    cols_ok = list(raw.columns) == ["timestamp", "ticker", "open", "high", "low", "close", "volume"]
    ts = pd.to_datetime(raw["timestamp"], errors="coerce", format="mixed", dayfirst=False)
    frames[t] = raw.assign(timestamp=ts)
    print(f"{t}: строк {len(raw)} | колонки после чтения = {list(raw.columns)} | "
          f"BOM обработан: {cols_ok} | NaT: {int(ts.isna().sum())} | "
          f"naive: {getattr(ts.dtype, 'tz', None) is None} | "
          f"формат строк: '{raw['timestamp'].iloc[0]}'")

print("\n== 2. Покрытие суток и календарные улики ==")
for t in TICKS:
    ts = frames[t]["timestamp"]
    days = ts.dt.normalize()
    nd = days.nunique()
    per_day = ts.groupby(days).agg(["min", "max"])
    starts = per_day["min"].dt.time.value_counts()
    ends = per_day["max"].dt.time.value_counts()
    wd = ts.dt.dayofweek.unique()
    bars_per_day = len(ts) / nd
    print(f"\n{t}: дней {nd} | строк/день в среднем {bars_per_day:.1f} | "
          f"дни недели: {sorted(int(w) for w in wd)}")
    print(f"  первые бары дня (топ): {starts.head(3).to_dict()}")
    print(f"  последние бары дня (топ): {ends.head(3).to_dict()}")
    h0900 = ts.dt.hour.value_counts().sort_index()
    print(f"  строки по часам: {dict(h0900)}")
    hol = ts[ts.dt.date.astype(str) == "2026-11-04"]
    print(f"  строк 2026-11-04 (праздник, ср): {len(hol)}")
    nov7 = ts[ts.dt.date.astype(str) == "2026-11-07"]
    print(f"  строк 2026-11-07 (сб): {len(nov7)} | 2026-11-08 (вс): "
          f"{len(ts[ts.dt.date.astype(str) == '2026-11-08'])}")

print("\n== 3. GAPS под текущей логикой (>15 мин и >3×медианы) ==")
for t in TICKS:
    ts = frames[t]["timestamp"].sort_values().reset_index(drop=True)
    diffs = ts.diff().dropna()
    med = diffs.median()
    gaps = diffs[(diffs > pd.Timedelta(minutes=15)) & (diffs > 3.0 * med)]
    from collections import Counter
    lab = Counter()
    ex = []
    for i in gaps.index:
        t0, t1 = ts.iloc[i - 1], ts.iloc[i]
        if t0.date() != t1.date():
            k = "cross_day"
        else:
            k = "intraday"
        lab[k] += 1
        ex.append(f"{t0}->{t1} ({(t1 - t0).total_seconds()/60:.0f}м)")
    print(f"\n{t}: медиана {med} | GAPS: {len(gaps)} | {dict(lab)}")
    for e in ex[:6]:
        print("   ", e)
    if len(ex) > 6:
        print(f"    … ещё {len(ex) - 6}")

print("\n== 4. Синхронизация множеств timestamp между инструментами ==")
base = frames["SBER"]["timestamp"]
sets = {t: set(frames[t]["timestamp"]) for t in TICKS}
for t in TICKS:
    inter = len(sets[t] & sets["SBER"])
    print(f"{t} vs SBER: пересечение {inter} | только у {t}: {len(sets[t] - sets['SBER'])} | "
          f"только у SBER: {len(sets['SBER'] - sets[t])}")

print("\n== 5. События на реальных данных: пересечение границ сегментов окнами ==")
for t in ["SBER", "GAZP"]:
    df = frames[t][["timestamp", "ticker", "open", "high", "low", "close", "volume"]].copy()
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    df["volume"] = df["volume"].astype(float)
    f = ft.add_features(df, FC)
    ev = me.detect_events(f, t, DC)
    ts_arr = pd.DatetimeIndex(f["timestamp"])
    tdiff = ts_arr.to_series().diff().to_numpy()
    boundary = tdiff > np.timedelta64(15 * 60 * 10**9, "ns")
    day_change = np.zeros(len(f), dtype=bool)
    day_change[1:] = ts_arr[1:].date != ts_arr[:-1].date
    res = {}
    for h in (1, 2, 3, 5, 10, 20):
        idx = ev["bar_index"].to_numpy()
        cross = np.zeros(len(idx), dtype=bool)
        inside = 0
        for j, i in enumerate(idx):
            e = i + h
            if e <= len(f) - 1:
                inside += 1
                if boundary[i + 1:e + 1].any() or day_change[i + 1:e + 1].any():
                    cross[j] = True
        res[h] = (inside, int(cross.sum()))
    print(f"\n{t}: событий {len(ev)} (реальные данные)")
    for h, (tot, c) in res.items():
        print(f"  h={h:2d}: полных окон {tot:5d} | пересекают смену дня/разрыв>15м: "
              f"{c:4d} ({c / max(tot, 1):.1%})")

print("\n== 6. Равенство чисел строк (заявление пользователя) ==")
print({t: len(frames[t]) for t in TICKS})
