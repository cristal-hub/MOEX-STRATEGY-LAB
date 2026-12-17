"""Синтетические фикстуры Stage 4 с заранее известными ожидаемыми результатами.

Без сети и брокерских библиотек: только pandas/numpy + локальные временные
каталоги. Два уровня:
  * модульные — ручные бары (OHLC задаются явно) + state machine исполнения;
  * интеграционные — синтетические CSV -> настоящий конвейер Stage 2
    (research.pipeline.run_pipeline) -> отчёт Stage 2 -> Stage 4.

Интеграционные данные: неделя 2026-02-16..2026-02-20 (пн-пт, без праздников
календаря rf_statutory_v1), плоские бары с редкими импульсами, чтобы детекторы
Stage 2 гарантированно давали события up/down в каждом сегменте.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from research.config import PROJECT_ROOT, load_research_settings
from research.trade_mechanics.market_data import TickerBars


def ts(day: str, hhmm: str) -> pd.Timestamp:
    """Наивная метка времени Moscow-дня (данные Stage 2 naive -> MSK по политике)."""
    return pd.Timestamp(f"{day} {hhmm}:00")


def bars_frame(rows: List[Dict[str, Any]], atr_values: Optional[List[float]] = None,
               cid_prefix: str = "TEST") -> pd.DataFrame:
    """Фрейм баров из явных строк: day, hhmm, o, h, l, c, v, cid, seg.

    continuity_id/segment_label задаются ПОЛНОСТЬЮ вручную — тесты контролируют
    блоки. ATR подставляется явно (atr_values) или константой 1.0.
    """
    f = pd.DataFrame({
        "timestamp": [ts(r["day"], r["hhmm"]) for r in rows],
        "open": [float(r["o"]) for r in rows],
        "high": [float(r["h"]) for r in rows],
        "low": [float(r["l"]) for r in rows],
        "close": [float(r["c"]) for r in rows],
        "volume": [float(r.get("v", 1000)) for r in rows],
        "continuity_id": [r.get("cid", f"{cid_prefix}_d1") for r in rows],
        "segment_label": [r.get("seg", "is") for r in rows],
    })
    if atr_values is None:
        f["atr"] = 1.0
    else:
        f["atr"] = [float(a) if a is not None else np.nan for a in atr_values]
    return f


def blocks_from_frame(f: pd.DataFrame) -> List[tuple]:
    """Разрыв блока при смене continuity_id или segment (логика market_data)."""
    cid = f["continuity_id"].to_numpy()
    seg = f["segment_label"].to_numpy()
    ranges = []
    start = 0
    for i in range(1, len(f)):
        if cid[i] != cid[i - 1] or seg[i] != seg[i - 1]:
            ranges.append((start, i))
            start = i
    ranges.append((start, len(f)))
    return ranges


def fake_bars(rows: List[Dict[str, Any]], atr_values: Optional[List[float]] = None,
              ticker: str = "TEST") -> TickerBars:
    """TickerBars для модульных тестов (frame + блоки из ручных строк)."""
    f = bars_frame(rows, atr_values, cid_prefix=ticker)
    return TickerBars(ticker=ticker, frame=f, source_file="synthetic",
                      data_origin="synthetic", block_ranges=blocks_from_frame(f))


def events_frame(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    ev = pd.DataFrame(rows)
    ev = ev.sort_values(["ticker", "timestamp"], kind="mergesort").reset_index(drop=True)
    return ev


def event_row(day: str, hhmm: str, direction: str = "up",
              event_type: str = "impulse_up", ticker: str = "TEST",
              segment: str = "is") -> Dict[str, Any]:
    return {"timestamp": ts(day, hhmm), "ticker": ticker, "event_type": event_type,
            "direction": direction, "segment": segment}


# ----------------------------------------------------- интеграция со Stage 2

def write_5m_csv(path: Path, rows: List[Dict[str, Any]], ticker: str = "TEST") -> None:
    """CSV в формате реальных выгрузок Stage 2 (naive Moscow, кавычки, BOM нет)."""
    lines = ['"timestamp","ticker","open","high","low","close","volume"']
    for r in rows:
        lines.append(f'"{r["day"]} {r["hhmm"]}:00","{ticker}",{r["o"]},{r["h"]},'
                     f'{r["l"]},{r["c"]},{r.get("v", 1000)}')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def flat_bar(day: str, hhmm: str, px: float, cid: Optional[str] = None,
             seg: Optional[str] = None, v: float = 1000.0) -> Dict[str, Any]:
    """Плоский бар: диапазон 1.0 вокруг цены (TR ≈ 1, atr_frac ≈ 0.01)."""
    r = {"day": day, "hhmm": hhmm, "o": px, "h": round(px + 0.5, 6),
         "l": round(px - 0.5, 6), "c": px, "v": v}
    if cid:
        r["cid"] = cid
    if seg:
        r["seg"] = seg
    return r


def generate_week(ticker: str = "TEST") -> List[Dict[str, Any]]:
    """Неделя детерминированных баров с импульсами в is/val/oos.

    Структура дня (main 10:00-11:30 -> 19 баров; evening 19:00-19:20 -> 5 баров;
    evening_start=19:00 => бары 19:00+ попадают в вечерний continuity_id):
      * пн: плоские бары (разогрев ATR(14), событий импульса нет);
      * вт 10:20-10:40: импульс ВВЕРХ (+1.6% за бар, ret_3 >> 2*atr_frac);
      * ср 10:20-10:40: импульс ВНИЗ;
      * чт 10:20-10:40: импульс ВВЕРХ (попадает в VAL по хронологии);
      * пт 10:20-10:40: импульс ВНИЗ и вечерний импульс ВВЕРХ (OOS).
    Возврат: строки в формате CSV (без cid/seg — их рассчитает Stage 2).
    """
    days = ["2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20"]
    rows: List[Dict[str, Any]] = []
    px = 100.0
    # основная сессия 10:00..11:30 (19 баров), вечерняя 19:00..19:20 (5 баров)
    main_slots = ([(("10"), m) for m in range(0, 60, 5)]
                  + [(("11"), m) for m in range(0, 35, 5)])
    evening_slots = [("19", m) for m in range(0, 25, 5)]

    def emit(day: str, slots, price_fn, only=None) -> None:
        nonlocal px
        for hh, mm in slots:
            if only is not None and mm not in only:
                continue
            o = price_fn(px)
            rows.append({"day": day, "hhmm": f"{hh}:{mm:02d}", "o": round(o, 6),
                         "h": round(o + 0.5, 6), "l": round(o - 0.5, 6),
                         "c": round(o, 6)})
            px = o

    flat = lambda p: p + 0.0
    up = lambda p: p * 1.016
    dn = lambda p: p * 0.984
    dn5 = lambda p: p * 0.985
    up15 = lambda p: p * 1.015
    impulse_only = {20, 25, 30, 35, 40}
    for i, day in enumerate(days):
        if i == 0:  # плоский понедельник: разогрев ATR(14), импульсов нет
            emit(day, main_slots, flat)
            emit(day, evening_slots, flat)
        elif i == 1:  # вторник: импульс ВВЕРХ 10:20-10:40
            emit(day, main_slots, flat, only={m for _, m in main_slots} - impulse_only)
            emit(day, main_slots, up, only=impulse_only)
            emit(day, evening_slots, flat)
        elif i == 2:  # среда: импульс ВНИЗ
            emit(day, main_slots, flat, only={m for _, m in main_slots} - impulse_only)
            emit(day, main_slots, dn, only=impulse_only)
            emit(day, evening_slots, flat)
        elif i == 3:  # четверг: импульс ВВЕРХ (VAL)
            emit(day, main_slots, flat, only={m for _, m in main_slots} - impulse_only)
            emit(day, main_slots, up, only=impulse_only)
            emit(day, evening_slots, flat)
        else:  # пятница: импульсы в OOS (вниз утром, вверх вечером)
            emit(day, main_slots, flat, only={m for _, m in main_slots} - impulse_only)
            emit(day, main_slots, dn5, only=impulse_only)
            emit(day, evening_slots, up15, only={0, 5, 10})
            emit(day, evening_slots, flat, only={15, 20})
    return rows


def build_stage2_report(tmp_path: Path,
                        rows_by_ticker: Dict[str, List[Dict[str, Any]]],
                        overrides: Optional[Dict[str, Any]] = None) -> Path:
    """Синтетический Stage 2 прогон (настоящие модули Stage 2) -> каталог отчёта."""
    from research.pipeline import run_pipeline
    from research.reporting import write_reports

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for ticker, rows in rows_by_ticker.items():
        write_5m_csv(raw_dir / f"{ticker}_5m.csv", rows, ticker)
    settings = load_research_settings(PROJECT_ROOT / "config",
                                      overrides=overrides)
    settings = json.loads(json.dumps(settings))
    settings["data"]["raw_dir"] = str(raw_dir)
    settings["data"]["reports_dir"] = str(tmp_path / "reports")
    instruments = [{"ticker": t} for t in sorted(rows_by_ticker)]
    results = run_pipeline(settings, instruments, tmp_path / "config",
                           project_root=tmp_path, stage="full")
    exp_dir = write_reports(results, Path(settings["data"]["reports_dir"]),
                            "python run_lab.py analyze", "synthetic stage4 fixture",
                            allow_overwrite=True, project_root=tmp_path)
    return exp_dir
