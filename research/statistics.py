"""Статистика по группам событий.

Правила:
  * рядом с каждым результатом показывается размер выборки (n / n_complete);
  * группы с n_complete < min_sample_size помечаются 'insufficient' — вывод о
    закономерности по ним делать нельзя;
  * инструменты НЕ объединяются в общий котёл: каждая строка статистики
    привязана к конкретному тикеру. Сравнение инструментов — отдельная
    таблица, где каждый инструмент это отдельная строка;
  * сегменты IS/Val/OOS назначаются хронологически по метке времени события
    (никакого перемешивания); 'ALL' — объединение всех сегментов по одному
    тикеру, помечен явно.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def assign_segments(outcomes: pd.DataFrame, ts_start, ts_end,
                    seg_cfg: Dict[str, float]) -> pd.DataFrame:
    """Хронологическое разделение IS/Val/OOS по метке времени события."""
    out = outcomes.copy()
    if len(out) == 0:
        out["segment"] = []
        return out
    ts = pd.to_datetime(out["timestamp"])
    total = (pd.Timestamp(ts_end) - pd.Timestamp(ts_start)).total_seconds()
    if total <= 0:
        out["segment"] = "is"
        return out
    is_end = pd.Timestamp(ts_start) + pd.Timedelta(seconds=total * seg_cfg["is"])
    val_end = is_end + pd.Timedelta(seconds=total * seg_cfg["val"])

    def label(t) -> str:
        if t < is_end:
            return "is"
        if t < val_end:
            return "val"
        return "oos"

    out["segment"] = [label(t) for t in ts]
    return out


def _append_all_segments(stats: pd.DataFrame, min_sample: int) -> pd.DataFrame:
    """Добавляет строки segment='ALL' (объединение сегментов одного тикера).
    Счётчики суммируются как целые; insufficient_sample пересчитывается по
    суммарной выборке, а не усредняется."""
    if len(stats) == 0:
        return stats
    key = ["ticker", "event_type", "direction"] + \
        [c for c in ("horizon",) if c in stats.columns]
    value_cols = [c for c in stats.columns if c not in key + ["segment"]]
    weight_col = next((c for c in ("n", "n_complete", "n_events")
                       if c in stats.columns), None)
    count_cols = {"n", "n_events", "n_complete", "n_partial_excluded"}
    insuf_base = "n_complete" if "n_complete" in stats.columns else weight_col
    all_rows = []
    for keys, g in stats.groupby(key, sort=True):
        row = dict(zip(key, keys if len(key) > 1 else (keys[0],)))
        row["segment"] = "ALL"
        for c in value_cols:
            if c in count_cols:
                row[c] = int(g[c].sum())
            elif c == "insufficient_sample":
                base = g[insuf_base].sum() if insuf_base else 0
                row[c] = bool(int(base) < min_sample)
            elif weight_col is None:
                row[c] = float(g[c].mean(skipna=True)) if g[c].notna().any() else np.nan
            else:
                # агрегация по сегментам взвешенно по размеру выборки
                w = g[weight_col].to_numpy(float)
                vals = g[c].to_numpy(float)
                ok = np.isfinite(vals) & (w > 0)
                row[c] = float(np.average(vals[ok], weights=w[ok])) if ok.any() else np.nan
        all_rows.append(row)
    return pd.concat([stats, pd.DataFrame(all_rows)], ignore_index=True)


def horizon_stats(outcomes: pd.DataFrame, quantiles: List[float],
                  min_sample: int) -> pd.DataFrame:
    """Статистика форвард-доходностей по (ticker, event_type, direction, segment, horizon)."""
    if len(outcomes) == 0:
        return pd.DataFrame()
    horizons = sorted({int(c[len("fwd_ret_h"):]) for c in outcomes.columns
                       if c.startswith("fwd_ret_h")})
    frames = []
    for h in horizons:
        frames.append(pd.DataFrame({
            "ticker": outcomes["ticker"], "event_type": outcomes["event_type"],
            "direction": outcomes["direction"], "segment": outcomes["segment"],
            "horizon": h,
            "fwd": outcomes[f"fwd_ret_h{h}"],
            "complete": outcomes[f"window_complete_h{h}"].astype(bool),
        }))
    long = pd.concat(frames, ignore_index=True)
    long = long[long["complete"] & long["fwd"].notna()]
    rows = []
    keys = ["ticker", "event_type", "direction", "segment", "horizon"]
    for gk, g in long.groupby(keys, sort=True):
        v = g["fwd"].to_numpy(float)
        n = len(v)
        row = dict(zip(keys, gk))
        row["n"] = n
        row["mean"] = float(np.mean(v))
        row["median"] = float(np.median(v))
        row["std"] = float(np.std(v, ddof=1)) if n > 1 else np.nan
        for q in quantiles:
            row[f"q{int(round(q * 100))}"] = float(np.quantile(v, q))
        row["pct_positive"] = float(np.mean(v > 0))
        row["pct_negative"] = float(np.mean(v < 0))
        if gk[2] == "up":
            cont, rev = v > 0, v < 0
        elif gk[2] == "down":
            cont, rev = v < 0, v > 0
        else:
            cont = rev = np.zeros(n, dtype=bool)
        row["pct_continuation"] = float(np.mean(cont)) if n else np.nan
        row["pct_reversal"] = float(np.mean(rev)) if n else np.nan
        row["insufficient_sample"] = bool(n < min_sample)
        rows.append(row)
    stats = pd.DataFrame(rows)
    return _append_all_segments(stats, min_sample)


def excursion_stats(outcomes: pd.DataFrame, quantiles: List[float],
                    min_sample: int) -> pd.DataFrame:
    """MFE/MAE по (ticker, event_type, direction, segment, horizon).

    Распределения считаются только по ПОЛНЫМ окнам (частичные исключаются и
    учитываются отдельно, чтобы не смещать распределение вниз).
    """
    if len(outcomes) == 0:
        return pd.DataFrame()
    horizons = sorted({int(c[len("mfe_h"):]) for c in outcomes.columns if c.startswith("mfe_h")})
    frames = []
    for h in horizons:
        frames.append(pd.DataFrame({
            "ticker": outcomes["ticker"], "event_type": outcomes["event_type"],
            "direction": outcomes["direction"], "segment": outcomes["segment"],
            "horizon": h,
            "mfe": outcomes[f"mfe_h{h}"], "mae": outcomes[f"mae_h{h}"],
            "mfe_atr": outcomes[f"mfe_atr_h{h}"], "mae_atr": outcomes[f"mae_atr_h{h}"],
            "tt_mfe": outcomes[f"time_to_mfe_h{h}"], "tt_mae": outcomes[f"time_to_mae_h{h}"],
            "max_drawdown": outcomes[f"max_drawdown_h{h}"],
            "max_cont": outcomes[f"max_continuation_h{h}"],
            "complete": outcomes[f"window_complete_h{h}"].astype(bool),
        }))
    long = pd.concat(frames, ignore_index=True)
    rows = []
    keys = ["ticker", "event_type", "direction", "segment", "horizon"]
    for gk, g in long.groupby(keys, sort=True):
        n_events = len(g)
        full = g[g["complete"] & g["mfe"].notna()]
        n = len(full)
        row = dict(zip(keys, gk))
        row["n_events"] = n_events
        row["n_complete"] = n
        row["n_partial_excluded"] = n_events - n
        if n == 0:
            rows.append(row)
            continue
        mfe, mae = full["mfe"].to_numpy(float), full["mae"].to_numpy(float)
        ratio_ok = np.isfinite(mae) & (mae > 0) & np.isfinite(mfe)
        ratios = mfe[ratio_ok] / mae[ratio_ok] if ratio_ok.any() else np.array([])
        row["mfe_mean"] = float(np.mean(mfe))
        row["mfe_median"] = float(np.median(mfe))
        row["mfe_q25"] = float(np.quantile(mfe, quantiles[1]))
        row["mfe_q75"] = float(np.quantile(mfe, quantiles[3]))
        row["mae_mean"] = float(np.mean(mae))
        row["mae_median"] = float(np.median(mae))
        row["mae_q25"] = float(np.quantile(mae, quantiles[1]))
        row["mae_q75"] = float(np.quantile(mae, quantiles[3]))
        row["mfe_mae_ratio_median_events"] = float(np.median(ratios)) if len(ratios) else np.nan
        row["mfe_mae_ratio_of_medians"] = (float(np.median(mfe)) / float(np.median(mae))
                                           if float(np.median(mae)) != 0 else np.nan)
        for col, name in (("mfe_atr", "mfe_atr_median"), ("mae_atr", "mae_atr_median"),
                          ("tt_mfe", "time_to_mfe_median"), ("tt_mae", "time_to_mae_median"),
                          ("max_drawdown", "max_drawdown_median"),
                          ("max_cont", "max_continuation_median")):
            v = full[col].to_numpy(float)
            v = v[np.isfinite(v)]
            row[name] = float(np.median(v)) if len(v) else np.nan
        row["insufficient_sample"] = bool(n < min_sample)
        rows.append(row)
    stats = pd.DataFrame(rows)
    return _append_all_segments(stats, min_sample)


def instrument_comparison(hstats: pd.DataFrame, estats: pd.DataFrame,
                          primary_horizon: int) -> pd.DataFrame:
    """Сравнение инструментов: каждая строка — один инструмент (без объединения).

    Берётся segment='ALL', горизонт = primary_horizon.
    """
    if len(hstats) == 0 or len(estats) == 0:
        return pd.DataFrame()
    h = hstats[(hstats["segment"] == "ALL") & (hstats["horizon"] == primary_horizon)]
    e = estats[(estats["segment"] == "ALL") & (estats["horizon"] == primary_horizon)]
    cols_h = ["ticker", "event_type", "direction", "n", "pct_continuation",
              "pct_positive", "insufficient_sample"]
    cols_e = ["ticker", "event_type", "direction", "mfe_median", "mae_median",
              "mfe_mae_ratio_of_medians", "time_to_mfe_median"]
    merged = h[cols_h].merge(e[cols_e], on=["ticker", "event_type", "direction"],
                             how="outer", sort=True)
    merged["horizon"] = primary_horizon
    merged["segment"] = "ALL"
    return merged


def segment_comparison(hstats: pd.DataFrame, estats: pd.DataFrame,
                       primary_horizon: int) -> pd.DataFrame:
    """Результаты по временным сегментам IS/Val/OOS отдельно (primary horizon)."""
    if len(hstats) == 0 or len(estats) == 0:
        return pd.DataFrame()
    h = hstats[(hstats["horizon"] == primary_horizon) & (hstats["segment"] != "ALL")]
    e = estats[(estats["horizon"] == primary_horizon) & (estats["segment"] != "ALL")]
    cols_h = ["ticker", "event_type", "direction", "segment", "n",
              "pct_continuation", "pct_positive", "insufficient_sample"]
    cols_e = ["ticker", "event_type", "direction", "segment", "mfe_median",
              "mae_median", "mfe_mae_ratio_of_medians"]
    merged = h[cols_h].merge(e[cols_e], on=["ticker", "event_type", "direction", "segment"],
                             how="outer", sort=True)
    merged["horizon"] = primary_horizon
    return merged
