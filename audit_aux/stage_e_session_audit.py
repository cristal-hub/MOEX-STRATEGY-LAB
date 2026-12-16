#!/usr/bin/env python3
"""Stage E: проверка временной модели на демонстрационных CSV + количественная
оценка пересечения границ сессий форвард-окнами событий. Только чтение репозитория.
Запуск из каталога вне репозитория; PYTHONDONTWRITEBYTECODE=1.
"""
import sys
import numpy as np
import pandas as pd

REPO = "/home/z/my-project/stage_e/repo"
sys.path.insert(0, REPO)
from research import features as ft, market_events as me  # noqa: E402
import json  # noqa: E402

cfg = json.load(open(f"{REPO}/config/research_settings.json"))
FC, DC = cfg["features"], cfg["detectors"]
pd.set_option("display.width", 220)

print("== 1. Формат и содержимое демонстрационных CSV ==")
for name in ("SBER_synthetic_demo_5m", "GAZP_synthetic_demo_5m", "LKOH_dirty_demo_5m"):
    raw = pd.read_csv(f"{REPO}/data/raw/{name}.csv")
    s = raw["timestamp"].head(3).tolist()
    ts = pd.to_datetime(raw["timestamp"], errors="coerce", format="mixed", dayfirst=False)
    days = ts.dt.date
    hours = ts.dt.hour
    session_rows = ((ts.dt.dayofweek < 5) & (hours >= 10) & (hours < 23)).sum()
    print(f"\n{name}: строк {len(raw)} | примеры: {s}")
    print(f"  naive: {getattr(ts.dtype, 'tz', None) is None} | дней: {days.nunique()} | "
          f"дни недели: {sorted(set(ts.dt.dayofweek.unique()))}")
    print(f"  строк вне 10:00-23:00 пн-пт: {len(raw) - session_rows} "
          f"(ночь/выходные, до фильтрации)")
    per_day = ts.groupby(days).agg(["min", "max"])
    print(f"  покрытие внутри дня: начало {per_day['min'].min().time()}, "
          f"конец {per_day['max'].max().time()}")
    diffs = ts.sort_values().diff().dropna()
    med = diffs.median()
    gaps = diffs[(diffs > pd.Timedelta(minutes=15)) & (diffs > 3.0 * med)]
    print(f"  медианный интервал: {med} | GAPS по текущей логике (>15м и >3×медиана): {len(gaps)}")
    if len(gaps):
        ts_sorted = ts.sort_values().reset_index(drop=True)
        pos = {t: i for i, t in enumerate(ts_sorted)}
        lab = []
        for d in gaps.index:
            i = pos[ts.loc[d]]
            t0, t1 = ts_sorted.iloc[i - 1], ts_sorted.iloc[i]
            cross_day = t0.date() != t1.date()
            wd = t1.dayofweek
            lab.append("weekend" if cross_day and wd >= 5 else
                       ("overnight" if cross_day else "intraday_break"))
        print(f"  классификация этих GAPS: {pd.Series(lab).value_counts().to_dict()}")

print("\n== 2. События на демо-данных: пересечение границ сегментов ==")
for name in ("SBER_synthetic_demo_5m", "GAZP_synthetic_demo_5m"):
    raw = pd.read_csv(f"{REPO}/data/raw/{name}.csv")
    ts = pd.to_datetime(raw["timestamp"], format="%Y-%m-%d %H:%M:%S")
    df = raw.copy()
    df["timestamp"] = ts
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    f = ft.add_features(df, FC)
    ev = me.detect_events(f, name.split("_")[0], DC)
    ts_arr = f["timestamp"].to_numpy()
    day_arr = pd.Series(ts).dt.dayofweek.to_numpy()
    tdiff = pd.Series(ts).diff().to_numpy()
    boundary = tdiff > np.timedelta64(15 * 60 * 10**9, "ns")
    res = {}
    for h in (1, 2, 3, 5, 10, 20):
        idx = ev["bar_index"].to_numpy()
        end = idx + h
        inside = end <= len(f) - 1
        cross = np.zeros(len(idx), dtype=bool)
        ok = inside
        for j, (i, e) in enumerate(zip(idx, end)):
            if i + 1 <= e <= len(f) - 1 and boundary[i + 1:e + 1].any():
                cross[j] = True
        res[h] = (int(cross.sum()), int(inside.sum()))
    print(f"\n{name.split('_')[0]}: событий {len(ev)}")
    for h, (c, tot) in res.items():
        print(f"  h={h:2d}: полных окон {tot:5d} | из них пересекают разрыв >15мин "
              f"(ночь/выходной/перерыв): {c:4d} ({c / max(tot, 1):.1%})")

print("\n== 3. Гипотетический фильтр 10:00-23:00 пн-пт (без календаря) ==")
for name in ("SBER_synthetic_demo_5m",):
    raw = pd.read_csv(f"{REPO}/data/raw/{name}.csv")
    ts = pd.to_datetime(raw["timestamp"], format="%Y-%m-%d %H:%M:%S")
    keep = (ts.dt.dayofweek < 5) & (ts.dt.hour >= 10) & (ts.dt.hour < 23)
    filt = ts[keep].sort_values().reset_index(drop=True)
    d2 = filt.diff().dropna()
    med2 = d2.median()
    gaps2 = d2[(d2 > pd.Timedelta(minutes=15)) & (d2 > 3.0 * med2)]
    print(f"{name}: после фильтра строк {keep.sum()}/{len(raw)} | "
          f"GAPS по текущей логике: {len(gaps2)} — из них это РЕАЛЬНЫЕ потери? "
          f"нет различения плановых перерывов в текущем коде")
    if len(gaps2):
        times = filt.iloc[[gaps2.index[0] - 1 if gaps2.index[0] > 0 else 0]]
        print("  пример: разрывы вокруг", [str(filt.iloc[max(i - 1, 0)].time()) + "->" +
              str(filt.iloc[i].time()) if i < len(filt) else "" for i in gaps2.index[:5]])
