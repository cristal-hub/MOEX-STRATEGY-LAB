"""Stage 5: целевые переменные «сильное будущее движение» (pre-registered).

Методика (STAGE5_METHODOLOGY.md, раздел 2):
  r_atr(t,h) = (Close[t+h] - Close[t]) / ATR14[t],  ATR — Wilder на барах <= t.
  up:   r_atr >= +thr   (thr ∈ {1.5, 2.0, 2.5} ATR)
  down: r_atr <= -thr
Для close-to-close исходов up/down взаимоисключаются по построению.
Будущие High/Low используются ТОЛЬКО как отдельные диагностические метрики
MFE/MAE (max favorable / adverse excursion в ATR), не как целевая переменная
и не как признаки; они могут превышать порог в обе стороны одновременно
внутри одного окна — это нормальная ситуация для экскурсий и она не влияет
на close-to-close разметку.

Окно (t, t+h] обязано целиком лежать в одном блоке (continuity_id × segment):
иначе наблюдение исключается со статусом причины (crosses_block /
insufficient_future). Блоки — непрерывные диапазоны строк (проверяется
тестами), поэтому равенство block_id на t и t+h гарантирует целость окна.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from . import config5


def _forward_extreme(arr: np.ndarray, h: int, kind: str) -> np.ndarray:
    """max/min по окну [t+1, t+h]; где окно недоступно целиком — NaN внизу,
    частичные хвостовые окна допустимы (они всё равно отсекаются exc_ok)."""
    n = len(arr)
    op = np.fmax if kind == "max" else np.fmin
    out = None
    for k in range(1, min(h, max(n - 1, 1)) + 1):
        shifted = np.full(n, np.nan)
        if k <= n - 1:
            shifted[:n - k] = arr[k:]
        out = shifted if out is None else op(out, shifted)
    if out is None:
        out = np.full(n, np.nan)
    return out


def build_targets(bars: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Длинная таблица наблюдений: строка на (тикер, бар t, горизонт h).

    Колонки: ticker, bar_index, timestamp, segment, block_id, horizon,
    atr, close_t, r_atr, up_/dn_ на каждый порог, mfe_atr, mae_atr, status.
    Статусы: ok | insufficient_future | atr_not_ready (прогрев ATR).
    Наблюдения с пересечением границы блока НЕ попадают в таблицу вообще
    (это исключение по правилам ТЗ), число таких случаев возвращается в
    meta-словаре отчёта (см. build_targets_with_meta).
    """
    tgt, meta = build_targets_with_meta(bars)
    return tgt


def build_targets_with_meta(bars: Dict[str, pd.DataFrame]
                            ) -> tuple[pd.DataFrame, Dict[str, object]]:
    horizons = list(config5.HORIZONS)
    thr_list = list(config5.THRESHOLDS_ATR)
    parts = []
    crossed_total = 0
    for ticker in sorted(bars):
        f = bars[ticker]
        n = len(f)
        close = f["close"].to_numpy(float)
        atr = f["atr"].to_numpy(float)
        block = f["block_id"].to_numpy()
        ts = f["timestamp"].to_numpy()
        seg = f["segment"].to_numpy()
        high = f["high"].to_numpy(float)
        low = f["low"].to_numpy(float)
        idx = np.arange(n)

        # окно из h будущих баров целиком в том же блоке
        for h in horizons:
            end = idx + h
            has_future = end <= n - 1
            safe_end = np.minimum(end, n - 1)
            same_block = has_future & (block[safe_end] == block)
            crossed_total += int((has_future & ~same_block).sum())

            atr_ok = np.isfinite(atr) & (atr > 0)
            status = np.where(same_block & atr_ok, "ok",
                              np.where(~has_future, "insufficient_future",
                                       np.where(~atr_ok, "atr_not_ready",
                                                "crosses_block")))
            ok = status == "ok"
            if not ok.any():
                continue

            fut_close = close[np.minimum(end, n - 1)]
            r_atr = np.where(ok, (fut_close - close) / np.where(atr_ok, atr, np.nan),
                             np.nan)
            # MFE/MAE по барам t+1..t+h (диагностика, не целевая переменная).
            # Прямое окно: max/min по high/low со сдвигами 1..h; fmax/fmin
            # игнорируют NaN, хвост (нет будущих баров) остаётся NaN.
            fut_hi = _forward_extreme(high, h, "max")
            fut_lo = _forward_extreme(low, h, "min")
            # окно экскурсии тоже обязано быть внутри блока
            exc_ok = ok & has_future
            mfe = np.where(exc_ok, (fut_hi - close) / np.where(atr_ok, atr, np.nan), np.nan)
            mae = np.where(exc_ok, (close - fut_lo) / np.where(atr_ok, atr, np.nan), np.nan)

            row = pd.DataFrame({
                "ticker": ticker,
                "bar_index": idx[ok],
                "timestamp": ts[ok],
                "segment": seg[ok],
                "block_id": block[ok],
                "horizon": h,
                "atr": atr[ok],
                "close_t": close[ok],
                "r_atr": r_atr[ok],
                "mfe_atr": mfe[ok],
                "mae_atr": mae[ok],
                "status": "ok",
            })
            for thr in thr_list:
                row[f"up_{str(thr).replace('.', '_')}"] = r_atr[ok] >= thr
                row[f"dn_{str(thr).replace('.', '_')}"] = r_atr[ok] <= -thr
            parts.append(row)
    if not parts:
        return pd.DataFrame(), {"bars_crossing_block": crossed_total,
                                "n_observations": 0}
    tgt = pd.concat(parts, ignore_index=True)
    bad_seg = set(tgt["segment"].unique()) - {"is", "val", "oos"}
    if bad_seg:
        raise RuntimeError(f"неизвестный сегмент в данных: {sorted(bad_seg)} "
                           f"(fail closed)")
    meta = {"bars_crossing_block": crossed_total,
            "n_observations": int(len(tgt))}
    return tgt, meta


def base_rates(tgt: pd.DataFrame) -> pd.DataFrame:
    """Базовые вероятности P(up)/P(down) по (тикер × сегмент × горизонт × порог)."""
    grp_cols = ["ticker", "segment", "horizon"]
    rows = []
    for thr in config5.THRESHOLDS_ATR:
        u = f"up_{str(thr).replace('.', '_')}"
        d = f"dn_{str(thr).replace('.', '_')}"
        for frame, kind in ((tgt, "ticker"), (tgt.assign(ticker="ALL"), "pooled")):
            g = frame.groupby(grp_cols, sort=True)
            n = g.size().astype(float)
            n_up = g[u].sum().astype(float)
            n_dn = g[d].sum().astype(float)
            part = pd.DataFrame({"n": n, "n_up": n_up, "n_dn": n_dn,
                                 "kind": kind, "thr": thr}).reset_index()
            part["p_up"] = part["n_up"] / part["n"]
            part["p_dn"] = part["n_dn"] / part["n"]
            rows.append(part[grp_cols + ["kind", "thr", "n", "p_up", "p_dn"]])
    long = pd.concat(rows, ignore_index=True)
    wide = long.pivot_table(index=grp_cols + ["kind", "n"], columns="thr",
                            values=["p_up", "p_dn"], aggfunc="first").reset_index()
    wide.columns = [f"{v}_{t}" if t != "" else v
                    for v, t in zip(wide.columns.get_level_values(0),
                                    wide.columns.get_level_values(1))]
    return wide.sort_values(grp_cols + ["kind"]).reset_index(drop=True)
