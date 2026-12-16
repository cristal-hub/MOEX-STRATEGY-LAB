"""Детекторы рыночных ситуаций (НЕ торговые сигналы).

Детекторы только отмечают ситуации для последующего статистического
исследования (event study). Это не сигналы, не стратегия и не рекомендации.

Пороговые значения задаются в config/research_settings.json → "detectors".
Все детекторы используют только данные до момента t включительно.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

CONTEXT_COLUMNS = ["atr", "atr_frac", "atr_pct", "rel_volume", "ret_1", "ret_6",
                   "dist_to_local_max", "dist_to_local_min", "hv_per_bar_pct",
                   "bar_direction"]


def apply_cooldown(positions: List[int], cooldown_bars: int) -> List[int]:
    """Оставляет события так, чтобы между ними прошло > cooldown_bars баров."""
    kept: List[int] = []
    last = -10 ** 12
    for i in positions:
        if i - last > cooldown_bars:
            kept.append(i)
            last = i
    return kept


def _mask_positions(mask: pd.Series) -> List[int]:
    return [int(i) for i in np.nonzero(mask.fillna(False).to_numpy())[0]]


def _impulse_masks(f: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, pd.Series]:
    k = int(cfg["impulse"]["lookback"])
    mult = float(cfg["impulse"]["atr_mult"])
    ret = f.get(f"ret_{k}")
    atr_frac = f["atr_frac"]
    ok = ret.notna() & atr_frac.notna() & (atr_frac > 0)
    return {
        "impulse_up": (ret >= mult * atr_frac) & ok,
        "impulse_down": (ret <= -mult * atr_frac) & ok,
    }


def detect_events(f: pd.DataFrame, ticker: str, dcfg: Dict[str, Any]) -> pd.DataFrame:
    """Возвращает таблицу событий одного тикера по признаковому фрейму f.

    Колонки: ticker, timestamp, bar_index, event_type, direction, price + контекст.
    direction: 'up' / 'down' / 'neutral' — направление триггера, НЕ рекомендация.
    """
    rows: List[Dict[str, Any]] = []
    direction = f["bar_direction"]
    atr_frac = f["atr_frac"]

    # 1/2. Импульсные движения
    impulses = _impulse_masks(f, dcfg)
    for etype, mask in impulses.items():
        positions = apply_cooldown(_mask_positions(mask), 0)
        rows += _event_rows(f, ticker, positions, etype,
                            "up" if etype == "impulse_up" else "down")

    # 3. Откат после импульса
    pc = dcfg["pullback"]
    imp_lookback = int(pc["impulse_lookback"])
    imp_mult = float(pc["impulse_atr_mult"])
    k = int(dcfg["impulse"]["lookback"])
    ret = f.get(f"ret_{imp_lookback}", f.get(f"ret_{k}"))
    ok = ret.notna() & atr_frac.notna() & (atr_frac > 0)
    imp_up = ((ret >= imp_mult * atr_frac) & ok).astype(float)
    imp_down = ((ret <= -imp_mult * atr_frac) & ok).astype(float)
    recent = int(pc["recent_bars"])
    depth = float(pc["depth_atr_mult"])
    ret1, af = f["ret_1"], atr_frac
    ok1 = ret1.notna() & af.notna() & (af > 0)
    hist_up = imp_up.shift(1).rolling(recent, min_periods=1).max() == 1.0
    hist_down = imp_down.shift(1).rolling(recent, min_periods=1).max() == 1.0
    pb_up = _mask_positions(hist_up & (ret1 <= -depth * af) & ok1)
    pb_down = _mask_positions(hist_down & (ret1 >= depth * af) & ok1)
    rows += _event_rows(f, ticker, pb_up, "pullback_after_up_impulse", "down")
    rows += _event_rows(f, ticker, pb_down, "pullback_after_down_impulse", "up")

    # 4/5. Пробой локального максимума/минимума
    w = int(dcfg["breakout"]["window"])
    cd = int(dcfg["breakout"].get("cooldown_bars", 0))
    lm, lmin = f["local_max_prev"], f["local_min_prev"]
    cross_up = (f["close"] > lm) & (f["close"].shift(1) <= lm.shift(1)) \
        & lm.notna() & lm.shift(1).notna()
    cross_dn = (f["close"] < lmin) & (f["close"].shift(1) >= lmin.shift(1)) \
        & lmin.notna() & lmin.shift(1).notna()
    rows += _event_rows(f, ticker, apply_cooldown(_mask_positions(cross_up), cd),
                        "breakout_local_high", "up")
    rows += _event_rows(f, ticker, apply_cooldown(_mask_positions(cross_dn), cd),
                        "breakout_local_low", "down")

    # 6/7. Сжатие/расширение волатильности (ранг atr_pct в прошлом окне)
    for etype, cfg_name, cmp_op in (("volatility_squeeze", "volatility_squeeze", "le"),
                                    ("volatility_expansion", "volatility_expansion", "ge")):
        cfg = dcfg[cfg_name]
        rank = f["atr_pct_rank_in_window"]
        cond = (rank <= float(cfg["percentile"])) if cmp_op == "le" \
            else (rank >= float(cfg["percentile"]))
        cond = cond & rank.notna()
        positions = apply_cooldown(_mask_positions(cond), int(cfg.get("cooldown_bars", 0)))
        rows += _event_rows(f, ticker, positions, etype, "neutral")

    # 8. Повышенный относительный объём
    hv = dcfg["high_volume"]
    rel_vol = f["rel_volume"]
    cond = (rel_vol >= float(hv["mult"])) & rel_vol.notna()
    positions = apply_cooldown(_mask_positions(cond), int(hv.get("cooldown_bars", 0)))
    rows += _event_rows(f, ticker, positions, "high_relative_volume", "neutral")

    # 9. Последовательность направленных свечей
    scfg = dcfg["directional_sequence"]
    cnt = int(scfg["count"])
    cd_seq = int(scfg.get("cooldown_bars", 0))
    for s_value, s_name in ((1.0, "up"), (-1.0, "down")):
        is_s = (direction == s_value).astype(float)
        run = is_s.rolling(cnt, min_periods=cnt).sum()
        prev_dir = direction.shift(cnt)
        fire = (run == float(cnt)) & ~(prev_dir == s_value)
        positions = apply_cooldown(_mask_positions(fire), cd_seq)
        rows += _event_rows(f, ticker, positions, "directional_sequence", s_name)

    # 10. Возврат к локальному диапазону
    rcfg = dcfg["return_to_range"]
    cd_r = int(rcfg.get("cooldown_bars", 0))
    lm_np = f["local_max_prev"].to_numpy(float)
    lmin_np = f["local_min_prev"].to_numpy(float)
    close_np = f["close"].to_numpy(float)
    above = (close_np > lm_np) & np.isfinite(lm_np)
    below = (close_np < lmin_np) & np.isfinite(lmin_np)
    above_prev = np.concatenate(([False], above[:-1]))
    below_prev = np.concatenate(([False], below[:-1]))
    reenter_from_above = above_prev & ~above & np.isfinite(lm_np)
    reenter_from_below = below_prev & ~below & np.isfinite(lmin_np)
    rows += _event_rows(f, ticker, apply_cooldown(_mask_positions(pd.Series(reenter_from_above)), cd_r),
                        "return_to_local_range_from_above", "down")
    rows += _event_rows(f, ticker, apply_cooldown(_mask_positions(pd.Series(reenter_from_below)), cd_r),
                        "return_to_local_range_from_below", "up")

    events = pd.DataFrame(rows)
    if len(events):
        events = events.sort_values(["bar_index", "event_type"], kind="mergesort")
        events = events.reset_index(drop=True)
    return events


def _event_rows(f: pd.DataFrame, ticker: str, positions: List[int],
                event_type: str, direction: str) -> List[Dict[str, Any]]:
    rows = []
    has_cid = "continuity_id" in f.columns
    for i in positions:
        row: Dict[str, Any] = {
            "ticker": ticker,
            "timestamp": f["timestamp"].iloc[i],
            "bar_index": int(i),
            "event_type": event_type,
            "direction": direction,
            "price": float(f["close"].iloc[i]),
        }
        if has_cid:
            # непрерывный сегмент события: окна результатов не должны его покидать
            row["continuity_id"] = str(f["continuity_id"].iloc[i])
        for col in CONTEXT_COLUMNS:
            val = f[col].iloc[i] if col in f.columns else np.nan
            row[col] = float(val) if pd.notna(val) else np.nan
        rows.append(row)
    return rows
