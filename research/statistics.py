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
    тикеру, помечен явно;
  * D1: строки segment='ALL' считаются ПО ОБЪЕДИНЁННЫМ исходным наблюдениям
    (pooled), а не как взвешенные агрегаты статистик отдельных сегментов —
    медиана объединённой выборки не равна взвешенному среднему медиан;
  * D2: для событий direction='neutral' продолжение/разворот не определены —
    выводится NaN/пусто, а не 0.0 (отсутствие наблюдения не равно нулевому
    значению).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def segment_boundaries(ts_start, ts_end, seg_cfg: Dict[str, float]):
    """Моменты границ IS/Val/OOS (хронологические, по времени).

    Возвращает (is_end, val_end) или None, если период вырожден
    (ts_end <= ts_start) — тогда все события считаются сегментом 'is',
    как и раньше в assign_segments. Функция используется и для разметки
    сегментов, и для проверки пересечения окон результатов
    (research/event_study) — границы везде одни и те же.
    """
    ts_start, ts_end = pd.Timestamp(ts_start), pd.Timestamp(ts_end)
    total = (ts_end - ts_start).total_seconds()
    if total <= 0:
        return None
    is_end = ts_start + pd.Timedelta(seconds=total * seg_cfg["is"])
    val_end = is_end + pd.Timedelta(seconds=total * seg_cfg["val"])
    return is_end, val_end


def assign_segments(outcomes: pd.DataFrame, ts_start, ts_end,
                    seg_cfg: Dict[str, float]) -> pd.DataFrame:
    """Хронологическое разделение IS/Val/OOS по метке времени события.

    Сегмент присваивается ТОЛЬКО по timestamp возникновения события (правила
    1–3 ТЗ); окно результата при этом может уходить в следующий сегмент —
    такие окна отдельно помечаются невалидными по горизонту в
    research/event_study, разметка событий здесь не меняется.
    """
    out = outcomes.copy()
    if len(out) == 0:
        out["segment"] = []
        return out
    ts = pd.to_datetime(out["timestamp"])
    bounds = segment_boundaries(ts_start, ts_end, seg_cfg)
    if bounds is None:
        out["segment"] = "is"
        return out
    is_end, val_end = bounds

    def label(t) -> str:
        if t < is_end:
            return "is"
        if t < val_end:
            return "val"
        return "oos"

    out["segment"] = [label(t) for t in ts]
    return out


def _horizon_row(keys: Dict[str, Any], v: np.ndarray, quantiles: List[float],
                 min_sample: int) -> Dict[str, Any]:
    """Статистики одной группы по объединённым наблюдениям v (D1/D2)."""
    n = len(v)
    row = dict(keys)
    row["n"] = n
    row["mean"] = float(np.mean(v))
    row["median"] = float(np.median(v))
    row["std"] = float(np.std(v, ddof=1)) if n > 1 else np.nan
    for q in quantiles:
        row[f"q{int(round(q * 100))}"] = float(np.quantile(v, q))
    row["pct_positive"] = float(np.mean(v > 0))
    row["pct_negative"] = float(np.mean(v < 0))
    direction = keys.get("direction")
    if direction == "up":
        cont, rev = v > 0, v < 0
    elif direction == "down":
        cont, rev = v < 0, v > 0
    else:
        # D2: нейтральное событие не имеет направления продолжения/разворота;
        # выводим NaN ('не определено'), а не 0.0.
        cont = rev = None
    row["pct_continuation"] = float(np.mean(cont)) if cont is not None else np.nan
    row["pct_reversal"] = float(np.mean(rev)) if rev is not None else np.nan
    row["insufficient_sample"] = bool(n < min_sample)
    return row


def horizon_stats(outcomes: pd.DataFrame, quantiles: List[float],
                  min_sample: int) -> pd.DataFrame:
    """Статистика форвард-доходностей по (ticker, event_type, direction, segment, horizon).

    Строки segment='ALL' считаются по объединённым наблюдениям всех сегментов
    ОДНОГО тикера (pooled-медианы и квантили, D1), не усреднением сегментных
    значений. Инструменты между собой не объединяются.
    """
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
        rows.append(_horizon_row(dict(zip(keys, gk)), g["fwd"].to_numpy(float),
                                 quantiles, min_sample))
    stats = pd.DataFrame(rows)
    pooled_keys = ["ticker", "event_type", "direction", "horizon"]
    all_rows = []
    for gk, g in long.groupby(pooled_keys, sort=True):
        all_rows.append(_horizon_row({**dict(zip(pooled_keys, gk)), "segment": "ALL"},
                                     g["fwd"].to_numpy(float), quantiles, min_sample))
    if all_rows:
        stats = pd.concat([stats, pd.DataFrame(all_rows)], ignore_index=True)
    return stats


def _excursion_row(keys: Dict[str, Any], g: pd.DataFrame,
                   quantiles: List[float], min_sample: int) -> Dict[str, Any]:
    """Статистики MFE/MAE одной группы по ПОЛНЫМ окнам (D1)."""
    n_events = len(g)
    full = g[g["complete"] & g["mfe"].notna()]
    n = len(full)
    row = dict(keys)
    row["n_events"] = n_events
    row["n_complete"] = n
    row["n_partial_excluded"] = n_events - n
    if n == 0:
        return row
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
    return row


def excursion_stats(outcomes: pd.DataFrame, quantiles: List[float],
                    min_sample: int) -> pd.DataFrame:
    """MFE/MAE по (ticker, event_type, direction, segment, horizon).

    Распределения считаются только по ПОЛНЫМ окнам (частичные исключаются и
    учитываются отдельно, чтобы не смещать распределение вниз). Строки
    segment='ALL' — по объединённым полным окнам одного тикера (pooled, D1).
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
        rows.append(_excursion_row(dict(zip(keys, gk)), g, quantiles, min_sample))
    stats = pd.DataFrame(rows)
    pooled_keys = ["ticker", "event_type", "direction", "horizon"]
    all_rows = []
    for gk, g in long.groupby(pooled_keys, sort=True):
        all_rows.append(_excursion_row({**dict(zip(pooled_keys, gk)), "segment": "ALL"},
                                       g, quantiles, min_sample))
    if all_rows:
        stats = pd.concat([stats, pd.DataFrame(all_rows)], ignore_index=True)
    return stats


def instrument_comparison(hstats: pd.DataFrame, estats: pd.DataFrame,
                          primary_horizon: int) -> pd.DataFrame:
    """Сравнение инструментов: каждая строка — один инструмент (без объединения).

    Берётся segment='ALL', горизонт = primary_horizon. Начиная с исправления D1
    значения segment='ALL' — pooled-статистики по объединённым наблюдениям
    инструмента (не взвешенные средние сегментных значений).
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
