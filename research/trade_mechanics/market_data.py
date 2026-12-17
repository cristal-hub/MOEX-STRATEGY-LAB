"""Stage 4: подготовка рыночных данных и контекста Stage 2 (READ ONLY).

Гарантии:
  * исходные CSV и файлы отчёта Stage 2 открываются ТОЛЬКО на чтение;
  * настройки (временная политика, доли сегментов, features, analysis) берутся
    ИЗ config_snapshot.json отчёта Stage 2 — Stage 4 не inventирует политику;
  * конвейер подготовки баров повторяет Stage 2 по шагам, переиспользуя
    модули Stage 2 без изменений: data_loader.load_all_raw ->
    data_validation.validate_all -> pipeline.prepare_analysis_frame ->
    session_policy.apply_time_filter -> session_policy.assign_continuity ->
    features.add_features (ATR);
  * границы IS/VAL/OOS восстанавливаются детерминированно из того же периода
    данных и тех же долей (statistics.segment_boundaries) и ОБЯЗАТЕЛЬНО
    сверяются с метками segment в outcomes.csv Stage 2: любое расхождение —
    fail closed (границы не «новые», это те же границы Stage 2);
  * любые проблемы данных громко фиксируются; ни одна сделка не может
    пересечь границу continuity_id, сессии или сегмента (домен сделки — блок
    одинаковых (continuity_id, segment)).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from research import data_loader, data_validation, features, pipeline, session_policy
from research.config import load_instruments, load_research_settings
from research.statistics import segment_boundaries

from .models import DIRECTION_BY_EVENT, LONG, SHORT, TradeMechanicsError

STAGE2_REQUIRED_FILES = ["outcomes.csv", "config_snapshot.json",
                         "run_metadata.json", "input_hashes.json"]
EVENT_COLUMNS = ["timestamp", "ticker", "event_type", "direction", "segment"]


@dataclass
class TickerBars:
    """Подготовленные бары одного тикера + производные индексы."""
    ticker: str
    frame: pd.DataFrame                 # timestamp, o/h/l/c/v, continuity_id, atr, segment
    source_file: str
    data_origin: str
    block_ranges: List[Tuple[int, int]] = field(default_factory=list)  # [start, end) домены сделок

    def block_of(self, bar_idx: int) -> Optional[Tuple[int, int]]:
        for start, end in self.block_ranges:
            if start <= bar_idx < end:
                return (start, end)
        return None


@dataclass
class MarketContext:
    """Полный контекст Stage 4: настройки Stage 2 + события + бары + границы."""
    stage2_report_dir: Path
    stage2_experiment_id: str
    settings: Dict[str, Any]            # snapshot настроек Stage 2
    instruments: List[Dict[str, Any]]
    events: pd.DataFrame                # timestamp/ticker/event_type/direction/segment
    bars: Dict[str, TickerBars]
    is_end: pd.Timestamp
    val_end: pd.Timestamp
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    load_log: List[Dict[str, Any]] = field(default_factory=list)
    prep_notes: List[str] = field(default_factory=list)

    def segment_of(self, ts: pd.Timestamp) -> str:
        if ts < self.is_end:
            return "is"
        if ts < self.val_end:
            return "val"
        return "oos"


def load_stage2_report(report_dir: Path) -> Dict[str, Any]:
    """Читает отчёт Stage 2 (outcomes + настройки) только на чтение."""
    report_dir = Path(report_dir)
    missing = [f for f in STAGE2_REQUIRED_FILES if not (report_dir / f).exists()]
    if missing:
        raise TradeMechanicsError(
            f"{report_dir}: нет файлов отчёта Stage 2: {', '.join(missing)}")
    try:
        snapshot = _read_json(report_dir / "config_snapshot.json")
        meta = _read_json(report_dir / "run_metadata.json")
        hashes = _read_json(report_dir / "input_hashes.json")
    except (ValueError, OSError) as exc:
        raise TradeMechanicsError(f"{report_dir}: снимок Stage 2 не читается: {exc}") from exc
    settings = snapshot.get("settings")
    if not isinstance(settings, dict):
        raise TradeMechanicsError(
            f"{report_dir}/config_snapshot.json: нет секции 'settings' — файл не является "
            f"снимком Stage 2")
    try:
        outcomes = pd.read_csv(report_dir / "outcomes.csv",
                               usecols=lambda c: c in EVENT_COLUMNS, dtype=str)
    except (ValueError, pd.errors.ParserError) as exc:
        raise TradeMechanicsError(f"{report_dir}/outcomes.csv не читается: {exc}") from exc
    absent = [c for c in EVENT_COLUMNS if c not in outcomes.columns]
    if absent:
        raise TradeMechanicsError(
            f"{report_dir}/outcomes.csv: нет колонок: {', '.join(absent)}")
    return {"report_dir": report_dir, "settings": settings, "meta": meta,
            "hashes": hashes, "outcomes": outcomes,
            "experiment_id": str(meta.get("experiment_id") or report_dir.name)}


def _read_json(path: Path) -> Any:
    import json
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _parse_events(outcomes: pd.DataFrame, ctx_period: Optional[Tuple]) -> pd.DataFrame:
    """Нормализация событий Stage 2: ts aware Europe/Moscow, направление."""
    ev = outcomes.copy()
    ev["timestamp"] = pd.to_datetime(ev["timestamp"], format="mixed", errors="coerce")
    if getattr(ev["timestamp"].dtype, "tz", None) is None:
        ev["timestamp"] = ev["timestamp"].dt.tz_localize("Europe/Moscow")
    else:
        ev["timestamp"] = ev["timestamp"].dt.tz_convert("Europe/Moscow")
    ev["ticker"] = ev["ticker"].str.strip().str.upper()
    ev["event_type"] = ev["event_type"].str.strip()
    ev["direction"] = ev["direction"].str.strip().str.lower()
    ev["segment"] = ev["segment"].str.strip().str.lower()
    bad_seg = sorted(set(ev["segment"]) - {"is", "val", "oos"})
    if bad_seg:
        raise TradeMechanicsError(
            f"outcomes.csv: неизвестные segment: {', '.join(bad_seg)}")
    bad_dir = sorted(set(ev["direction"]) - set(DIRECTION_BY_EVENT) - {"neutral"})
    if bad_dir:
        raise TradeMechanicsError(
            f"outcomes.csv: неизвестные direction: {', '.join(bad_dir)}")
    ev = ev.dropna(subset=["timestamp"]).sort_values(
        ["ticker", "timestamp"], kind="mergesort").reset_index(drop=True)
    return ev


def prepare_market_data(raw_dir: Path, stage2: Dict[str, Any],
                        notes_capacity: int = 200) -> Tuple[Dict[str, TickerBars], MarketContext]:
    """Повторяет подготовку данных Stage 2 и строит домены сделок (блоки).

    Возвращает (bars_by_ticker, MarketContext). Любое расхождение с отчётом
    Stage 2 (метки segment событий, настройки политики) — fail closed.
    """
    report_dir: Path = stage2["report_dir"]
    settings = stage2["settings"]
    events = _parse_events(stage2["outcomes"], None)

    # instruments берём из снимка Stage 2 (тот же набор тикеров, что в прогоне)
    instruments = stage2.get("instruments_snapshot")
    if instruments is None:
        instruments = [{"ticker": t} for t in sorted(events["ticker"].unique())]

    tf_cfg = settings.get("time_filter") or {}
    if not tf_cfg.get("enabled"):
        raise TradeMechanicsError(
            "time_filter отключён в снимке Stage 2 — Stage 4 требует активную "
            "исследовательскую временную политику (10:00-23:00, сессии, continuity_id)")
    tz_policy = dict(tf_cfg)

    raw_dir = Path(raw_dir)
    frames, load_log = data_loader.load_all_raw(raw_dir, instruments, tz_policy=tz_policy)
    quality_reports, _ = data_validation.validate_all(frames, settings)

    policy = settings.get("analysis") or {}
    bars: Dict[str, TickerBars] = {}
    analysis_frames: Dict[str, pd.DataFrame] = {}
    for ticker in sorted(frames):
        report = quality_reports[ticker]
        prepared, prep_notes = pipeline.prepare_analysis_frame(
            ticker, frames[ticker], report, policy)
        for n in prep_notes:
            load_log.append({"level": "info", "file": None, "ticker": ticker,
                             "message": n})
        if prepared is None:
            continue
        f_tf, f_rep = session_policy.apply_time_filter(prepared, tf_cfg)
        if len(f_tf) < 3:
            load_log.append({"level": "warning", "file": None, "ticker": ticker,
                             "message": "после временной фильтрации осталось <3 строк — тикер пропущен"})
            continue
        f_tf, seg_rep = session_policy.assign_continuity(f_tf, ticker, tf_cfg)
        analysis_frames[ticker] = f_tf
        load_log.append({"level": "info", "file": frames[ticker].attrs.get("source_file", ""),
                         "ticker": ticker,
                         "message": f"баров после политики: {len(f_tf)}; "
                                    f"continuity-сегментов: {seg_rep.get('segments_count')}"})

    if not analysis_frames:
        raise TradeMechanicsError("нет пригодных баров ни по одному тикеру — анализ невозможен")

    # Период и границы — ТАК ЖЕ, как в pipeline Stage 2: min/max меток времени
    # анализа всех тикеров + доли segments из снимка Stage 2.
    all_ts = pd.concat([f["timestamp"] for f in analysis_frames.values()],
                       ignore_index=True)
    period_start, period_end = all_ts.min(), all_ts.max()
    bounds = segment_boundaries(period_start, period_end, settings["segments"])
    if bounds is None:
        raise TradeMechanicsError("вырожденный период данных — границы сегментов не определены")
    is_end, val_end = bounds

    # ATR и производные колонки — тем же кодом Stage 2 (features.add_features).
    for ticker, frame in analysis_frames.items():
        feat = features.add_features(frame, settings["features"])
        seg_labels = np.array([_seg_label(t, is_end, val_end) for t in feat["timestamp"]])
        feat = feat.copy()
        feat["segment_label"] = seg_labels
        # блоки (continuity_id, segment): разрыв по любому из двух
        cid = feat["continuity_id"].to_numpy()
        seg = feat["segment_label"]
        ranges: List[Tuple[int, int]] = []
        start = 0
        for i in range(1, len(feat)):
            if cid[i] != cid[i - 1] or seg[i] != seg[i - 1]:
                ranges.append((start, i))
                start = i
        ranges.append((start, len(feat)))
        bars[ticker] = TickerBars(
            ticker=ticker, frame=feat,
            source_file=str(frames[ticker].attrs.get("source_file", "")),
            data_origin=str(frames[ticker].attrs.get("data_origin", "")),
            block_ranges=ranges)

    ctx = MarketContext(
        stage2_report_dir=report_dir, stage2_experiment_id=stage2["experiment_id"],
        settings=settings, instruments=instruments, events=events, bars=bars,
        is_end=is_end, val_end=val_end, period_start=period_start,
        period_end=period_end, load_log=load_log)

    # события тикеров без подготовленных баров не могут моделироваться молча:
    # расхождение с отчётом Stage 2 -> fail closed
    missing_tickers = sorted(set(events["ticker"].unique()) - set(bars))
    if missing_tickers:
        problems = [f"{l.get('ticker') or ''}: {l['message']}"
                    for l in load_log
                    if l.get("level") == "error"
                    or (l.get("ticker") in missing_tickers
                        and l.get("level") == "warning")]
        raise TradeMechanicsError(
            f"тикеры из событий Stage 2 не имеют подготовленных баров: "
            f"{', '.join(missing_tickers)}; события терять молча запрещено. "
            f"Проблемы данных: {' | '.join(problems[:5]) or 'см. load_log'}")

    # ---- обязательная сверка границ с разметкой Stage 2 (fail closed) ----
    mismatch = _verify_event_segments(ctx)
    if mismatch:
        raise TradeMechanicsError(
            "метки segment событий Stage 2 не совпадают с границами, "
            f"восстановленными из периода данных: {mismatch}; подготовка данных "
            f"отличается от Stage 2 — запуск запрещён (fail closed)")
    return bars, ctx


def _seg_label(ts: pd.Timestamp, is_end, val_end) -> str:
    if ts < is_end:
        return "is"
    if ts < val_end:
        return "val"
    return "oos"


def _verify_event_segments(ctx: MarketContext) -> str:
    """Сверка segment-меток событий Stage 2 с восстановленными границами."""
    ev = ctx.events
    labels = []
    for t, ts in zip(ev["ticker"], ev["timestamp"]):
        labels.append(_seg_label(pd.Timestamp(ts), ctx.is_end, ctx.val_end))
    bad = ev["segment"].to_numpy() != np.array(labels)
    if bad.any():
        example_idx = int(np.nonzero(bad)[0][0])
        return (f"событие {ev['ticker'].iloc[example_idx]} "
                f"{ev['timestamp'].iloc[example_idx]}: в outcomes.csv segment="
                f"{ev['segment'].iloc[example_idx]}, восстановлено {labels[example_idx]}; "
                f"всего расхождений: {int(bad.sum())} из {len(ev)}")
    return ""


def resolve_stage2_input_hashes(report_dir: Path) -> Dict[str, str]:
    """SHA256 входных файлов Stage 2 (читаются как данные, только чтение)."""
    from research.data_loader import sha256_file
    out = {}
    for f in STAGE2_REQUIRED_FILES:
        p = Path(report_dir) / f
        if p.exists():
            out[f] = sha256_file(p)
    return out
