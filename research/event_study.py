"""Event study: что происходило с ценой ПОСЛЕ найденной ситуации.

Правила отсутствия look-ahead bias:
  * текущая свеча события (t) не входит в наблюдаемое будущее — окно начинается
    с бара t+1;
  * окна ограничены доступной историей; окно, которому не хватает баров в конце
    выборки, помечается как неполное (window_complete=False) и не попадает в
    статистические распределения как "полноценное";
  * MFE/MAE измеряются от цены закрытия бара события (event close).

Определения (см. также README, раздел 'Методики'):
  max_up_move   = max(high_{t+1..t+h}) / close_t - 1   (может быть < 0, если цена
                  ни разу не поднялась выше close_t — это информативно)
  max_down_move = 1 - min(low_{t+1..t+h}) / close_t
  fwd_ret_h     = close_{t+h} / close_t - 1            (только полные окна)
  mfe / mae     = благоприятное/неблагоприятное движение ОТНОСИТЕЛЬНО направления
                  события; для direction='neutral' mfe/mae = NaN (доступны
                  max_up_move/max_down_move для обеих сторон)
  max_drawdown  = min(low_{t+1..t+h}) / close_t - 1    (просадка ниже цены события)
  max_continuation = максимальное продолжение по CLOSE в направлении события
"""
from __future__ import annotations

from typing import Any, List

import numpy as np
import pandas as pd


def run_event_study(df: pd.DataFrame, events: pd.DataFrame,
                    horizons: List[int]) -> pd.DataFrame:
    """Для каждого события события тикера считает последующую динамику.

    df — отсортированный признаковый фрейм тикера; events — события этого тикера.
    Возвращает события + колонки результатов с суффиксом '_h{horizon}'.
    """
    out_rows: List[Dict[str, Any]] = []
    if len(events) == 0:
        return pd.DataFrame()
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    close = df["close"].to_numpy(float)
    atr_frac_all = df["atr_frac"].to_numpy(float) if "atr_frac" in df.columns \
        else np.full(len(df), np.nan)
    n = len(df)

    for _, ev in events.iterrows():
        i = int(ev["bar_index"])
        direction = ev["direction"]
        c0 = close[i]
        af = atr_frac_all[i] if i < n else np.nan
        row: Dict[str, Any] = {k: ev[k] for k in
                               ("ticker", "timestamp", "bar_index", "event_type",
                                "direction", "price") + tuple(ev.index[6:])}
        row["event_close"] = float(c0)

        for h in horizons:
            end = i + h
            complete = end <= n - 1
            last = min(end, n - 1)
            fut_high_max = fut_low_min = np.nan
            fwd_ret = np.nan
            time_up = time_dn = np.nan
            max_drawdown = np.nan
            max_cont = np.nan
            if last > i:
                seg_h = high[i + 1:last + 1]
                seg_l = low[i + 1:last + 1]
                seg_c = close[i + 1:last + 1]
                fut_high_max = float(seg_h.max())
                fut_low_min = float(seg_l.min())
                time_up = int(np.argmax(seg_h == fut_high_max)) + 1
                time_dn = int(np.argmax(seg_l == fut_low_min)) + 1
                max_drawdown = fut_low_min / c0 - 1.0
                if complete:
                    fwd_ret = close[end] / c0 - 1.0
                if direction == "up":
                    max_cont = float(seg_c.max()) / c0 - 1.0
                elif direction == "down":
                    max_cont = 1.0 - float(seg_c.min()) / c0
            max_up = fut_high_max / c0 - 1.0 if np.isfinite(fut_high_max) else np.nan
            max_dn = 1.0 - fut_low_min / c0 if np.isfinite(fut_low_min) else np.nan

            if direction == "up":
                mfe, mae, tt_mfe, tt_mae = max_up, max_dn, time_up, time_dn
            elif direction == "down":
                mfe, mae, tt_mfe, tt_mae = max_dn, max_up, time_dn, time_up
            else:  # neutral: обе стороны исследуются через max_up/max_down
                mfe = mae = tt_mfe = tt_mae = np.nan

            mfe_atr = mfe / af if np.isfinite(mfe) and np.isfinite(af) and af > 0 else np.nan
            mae_atr = mae / af if np.isfinite(mae) and np.isfinite(af) and af > 0 else np.nan

            row[f"max_up_move_h{h}"] = max_up
            row[f"max_down_move_h{h}"] = max_dn
            row[f"fwd_ret_h{h}"] = fwd_ret
            row[f"mfe_h{h}"] = mfe
            row[f"mae_h{h}"] = mae
            row[f"mfe_atr_h{h}"] = mfe_atr
            row[f"mae_atr_h{h}"] = mae_atr
            row[f"time_to_mfe_h{h}"] = float(tt_mfe) if tt_mfe == tt_mfe else np.nan
            row[f"time_to_mae_h{h}"] = float(tt_mae) if tt_mae == tt_mae else np.nan
            row[f"max_drawdown_h{h}"] = max_drawdown
            row[f"max_continuation_h{h}"] = max_cont
            row[f"window_complete_h{h}"] = bool(complete and last > i)
        out_rows.append(row)

    return pd.DataFrame(out_rows)


def event_counts(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Количество событий по (ticker, event_type, direction, segment)."""
    if len(outcomes) == 0:
        return pd.DataFrame(columns=["ticker", "event_type", "direction", "segment", "n"])
    grp = (outcomes.groupby(["ticker", "event_type", "direction", "segment"], sort=True)
           .size().reset_index(name="n"))
    return grp
