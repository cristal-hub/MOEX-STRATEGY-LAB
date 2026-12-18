"""Stage 5: построение исследовательского фрейма (данные Stage 1/2, read-only).

Точная репликация конвейера данных Stage 2 (research/pipeline.py):
load_all_raw → validate_all → prepare_analysis_frame → apply_time_filter →
assign_continuity → add_features. Код Stage 1–2 импортируется и вызывается
как есть; ничего в нём не меняется. Поверх — собственные признаки Stage 5
(features5.add_stage5_features) и разбиение на блоки
(continuity_id × сегмент IS/VAL/OOS).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from research import data_loader, data_validation, session_policy
from research.config import load_instruments, load_research_settings
from research.features import add_features
from research.data_validation import validate_all
from research.pipeline import prepare_analysis_frame
from research.statistics import segment_boundaries

from . import config5


class Stage5Error(RuntimeError):
    """Fail-closed ошибка Stage 5 (плохие данные/нарушенные предположения)."""


@dataclass
class Stage5Frame:
    """Фреймы и метаданные одного запуска Stage 5."""
    bars: Dict[str, pd.DataFrame] = field(default_factory=dict)
    is_end: Optional[pd.Timestamp] = None
    val_end: Optional[pd.Timestamp] = None
    period: Tuple[str, str] = ("", "")
    reports: Dict[str, object] = field(default_factory=dict)


def build_frames(config_dir, data_dir) -> Stage5Frame:
    """Загрузка и подготовка баров всех реальных тикеров (без событий Stage 2)."""
    settings = load_research_settings(config_dir)
    instruments = load_instruments(config_dir)
    tf_cfg = settings.get("time_filter") or {}
    tz_policy = dict(tf_cfg) if tf_cfg.get("enabled") else None
    frames, load_log = data_loader.load_all_raw(data_dir, instruments,
                                                tz_policy=tz_policy)
    demo_used = [t for t, f in frames.items()
                 if f.attrs.get("data_origin") == "demo"]
    if demo_used:
        raise Stage5Error(
            f"Stage 5 работает только с реальными данными; для тикеров {demo_used} "
            f"найдены только demo-файлы (fail closed)")
    quality, quality_summary = validate_all(frames, settings)
    analysis_frames: Dict[str, pd.DataFrame] = {}
    notes_all: List[str] = []
    for ticker in sorted(frames):
        codes = {e["code"] for e in quality[ticker]["errors"]}
        if "DUPLICATE_CONFLICT" in codes and \
                settings["analysis"].get("exclude_ticker_on_conflicting_duplicates", True):
            # Stage 5 исследует согласованность ПЯТИ тикеров: продолжать на
            # усечённом наборе молча недопустимо — fail closed.
            raise Stage5Error(
                f"{ticker}: конфликтующие дубликаты (timestamp с разными OHLCV) — "
                f"исследование на неполном наборе тикеров не запускается; "
                f"требуется ручная проверка данных (fail closed)")
        prepared, notes = prepare_analysis_frame(ticker, frames[ticker],
                                                 quality[ticker],
                                                 settings["analysis"])
        notes_all.extend(notes)
        if prepared is not None:
            analysis_frames[ticker] = prepared
    if not analysis_frames:
        raise Stage5Error("нет тикеров после очистки данных (fail closed)")

    filtered: Dict[str, pd.DataFrame] = {}
    session_reports: Dict[str, Dict] = {}
    if tf_cfg.get("enabled"):
        for ticker in sorted(analysis_frames):
            f_tf, f_rep = session_policy.apply_time_filter(
                analysis_frames[ticker], tf_cfg)
            if len(f_tf) < 3:
                raise Stage5Error(
                    f"{ticker}: после временной фильтрации осталось {len(f_tf)} "
                    f"строк — тикер непригоден (fail closed)")
            f_tf, seg_rep = session_policy.assign_continuity(f_tf, ticker, tf_cfg)
            f_rep.update(seg_rep)
            filtered[ticker] = f_tf
            session_reports[ticker] = f_rep
    else:
        # Политика выключена: continuity всё равно нужен (разрез по дате/сессии).
        for ticker in sorted(analysis_frames):
            f_tf, seg_rep = session_policy.assign_continuity(
                analysis_frames[ticker], ticker, tf_cfg)
            filtered[ticker] = f_tf
            session_reports[ticker] = {"enabled": False, **seg_rep}
    if not filtered:
        raise Stage5Error("нет тикеров после временной фильтрации (fail closed)")

    out = Stage5Frame()
    out.reports["quality_summary"] = quality_summary
    out.reports["load_log"] = load_log
    out.reports["analysis_notes"] = notes_all
    out.reports["session_filter"] = session_reports
    out.reports["settings_used"] = {
        "features": settings["features"], "segments": settings["segments"],
        "time_filter_enabled": bool(tf_cfg.get("enabled"))}

    all_ts = pd.concat([f["timestamp"] for f in filtered.values()])
    ts_start, ts_end = all_ts.min(), all_ts.max()
    bounds = segment_boundaries(ts_start, ts_end, settings["segments"])
    if bounds is None:
        raise Stage5Error("вырожденный период данных (fail closed)")
    out.is_end, out.val_end = bounds
    out.period = (str(ts_start), str(ts_end))

    fcfg = dict(settings["features"])
    for ticker in sorted(filtered):
        f = add_features(filtered[ticker], fcfg,
                         extra_ret_horizons=config5.BASE_EXTRA_RET_HORIZONS)
        from .features5 import add_stage5_features
        f = add_stage5_features(f)
        seg = np.where(f["timestamp"] < out.is_end, "is",
                       np.where(f["timestamp"] < out.val_end, "val", "oos"))
        f = f.copy()
        f["segment"] = seg
        f["block_id"] = f["continuity_id"].astype(str) + "|" + f["segment"]
        out.bars[ticker] = f.reset_index(drop=True)
    return out


def block_sizes(frame: pd.DataFrame) -> Dict[str, int]:
    return {str(k): int(v) for k, v in
            frame["block_id"].value_counts().sort_index().items()}
