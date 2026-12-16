"""Конвейер исследования: загрузка → валидация → признаки → события →
event study → статистика. Используется всеми командами run_lab.py.

Политика целостности данных при анализе (всё громко и попадает в отчёты):
  * конфликтующие дубликаты (один timestamp — разные OHLCV) → тикер исключается
    из анализа автоматически выбрать "правильную" строку невозможно;
  * полные дубликаты строк → удаляются с указанием количества;
  * строки с ошибками (NaT/NaN, нарушение OHLC, цена <= 0, объём < 0) →
    удаляются с указанием количества (если analysis.drop_error_rows);
  * исходные файлы при этом никогда не изменяются.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import research
from research import data_loader, data_validation, event_study, features, market_events, session_policy
from research.config import PROJECT_ROOT

INTERVAL_LABELS = {1: "1m", 5: "5m", 10: "10m", 15: "15m", 30: "30m", 60: "1h",
                   120: "2h", 240: "4h", 1440: "1d"}


class PipelineError(RuntimeError):
    pass


def collect_input_hashes(raw_files: List[Path], project_root: Path) -> Dict[str, Any]:
    files = {str(p.relative_to(project_root)): data_loader.sha256_file(p)
             for p in sorted(raw_files)}
    code_paths = sorted(list((project_root / "research").glob("*.py"))
                        + [project_root / "run_lab.py"])
    code = {str(p.relative_to(project_root)): data_loader.sha256_file(p)
            for p in code_paths if p.exists()}
    return {"files": files, "code": code,
            "python": sys.version.split()[0],
            "pandas": pd.__version__, "numpy": np.__version__,
            "lab_version": research.__version__}


def compute_experiment_id(input_hashes: Dict[str, Any], settings: Dict[str, Any]) -> str:
    payload = json.dumps({"hashes": input_hashes, "settings": settings},
                         sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def prepare_analysis_frame(ticker: str, df: pd.DataFrame, report: Dict[str, Any],
                           policy: Dict[str, Any]) -> tuple[Optional[pd.DataFrame], List[str]]:
    notes: List[str] = []
    codes = {e["code"] for e in report["errors"]}
    if "DUPLICATE_CONFLICT" in codes and policy.get("exclude_ticker_on_conflicting_duplicates", True):
        notes.append(f"{ticker}: исключён из анализа — конфликтующие дубликаты "
                     f"(timestamp с разными OHLCV); требуется ручная проверка данных")
        return None, notes

    work = df.copy()
    exact = data_validation.check_duplicates(work)[0]
    n_exact = int(exact.sum())
    if n_exact and policy.get("drop_exact_duplicates", True):
        work = work[~exact]
        notes.append(f"{ticker}: удалено {n_exact} полных дубликатов строк (громко, "
                     f"исходный файл не изменён)")
    elif n_exact:
        notes.append(f"{ticker}: {n_exact} полных дубликатов оставлены "
                     f"(analysis.drop_exact_duplicates=false)")

    if policy.get("drop_error_rows", True):
        # Pandas may expose a read-only NumPy view here; request an owned,
        # writable boolean array before combining masks in-place.
        bad = work["timestamp"].isna().to_numpy(dtype=bool, copy=True)
        for col in ("open", "high", "low", "close", "volume"):
            bad |= work[col].isna().to_numpy(dtype=bool, copy=False)
        bad |= data_validation.check_ohlc(work)
        nonpos, neg_vol, _ = data_validation.check_nonpositive(work)
        bad |= nonpos | neg_vol
        n_bad = int(bad.sum())
        if n_bad:
            work = work[~bad]
            notes.append(f"{ticker}: удалено {n_bad} строк с ошибками "
                         f"(NaT/NaN, нарушение OHLC, цена<=0 или объём<0); "
                         f"список проблем в отчёте качества")

    work = work.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    if len(work) < 3:
        notes.append(f"{ticker}: исключён из анализа — после очистки осталось "
                     f"{len(work)} строк")
        return None, notes
    return work, notes


def _interval_label(minutes: Optional[float]) -> str:
    if not minutes:
        return "unknown"
    if minutes in INTERVAL_LABELS:
        return INTERVAL_LABELS[minutes]
    if minutes < 60:
        return f"{minutes:g}m"
    hours = minutes / 60
    return f"{hours:g}h" if hours == int(hours) else f"{minutes:g}m"


def run_pipeline(settings: Dict[str, Any], instruments: List[Dict[str, Any]],
                 config_dir: Path, project_root: Path = PROJECT_ROOT,
                 stage: str = "full") -> Dict[str, Any]:
    """stage='validate' — только загрузка и валидация; stage='full' — весь конвейер."""
    raw_dir = Path(settings["data"]["raw_dir"])
    if not raw_dir.is_absolute():
        raw_dir = project_root / raw_dir
    warnings: List[Dict[str, str]] = []
    analysis_log: List[str] = []

    raw_files = data_loader.discover_csv_files(raw_dir)
    input_hashes = collect_input_hashes(raw_files, project_root)
    experiment_id = compute_experiment_id(input_hashes, settings)

    tf_cfg = settings.get("time_filter") or {}
    tz_policy = dict(tf_cfg) if tf_cfg.get("enabled") else None
    frames, load_log = data_loader.load_all_raw(raw_dir, instruments, tz_policy=tz_policy)
    for entry in load_log:
        if entry["level"] in ("warning", "error"):
            warnings.append({"source": "data_loader", "message": f"{entry['file']}: {entry['message']}"})

    if not raw_files:
        warnings.append({"source": "data_loader",
                         "message": "в data/raw нет CSV-файлов; положите данные вручную (см. README)"})
    configured = {i["ticker"] for i in instruments}
    missing = sorted(configured - set(frames))
    if missing:
        warnings.append({"source": "data_loader",
                         "message": f"для тикеров нет данных: {', '.join(missing)}"})

    quality_reports, quality_summary = data_validation.validate_all(frames, settings)
    for ticker, rep in quality_reports.items():
        for item in rep["errors"]:
            warnings.append({"source": "validation", "message": f"{ticker}: [{item['code']}] {item['message']}"})
        for item in rep["warnings"]:
            warnings.append({"source": "validation", "message": f"{ticker}: [{item['code']}] {item['message']}"})

    results: Dict[str, Any] = {
        "status": "ok",
        "experiment_id": experiment_id,
        "input_hashes": input_hashes,
        "settings": settings,
        "instruments": instruments,
        "load_log": load_log,
        "quality_reports": quality_reports,
        "quality_summary": quality_summary,
        "analysis_log": analysis_log,
        "warnings": warnings,
        "stage": stage,
    }

    policy = settings["analysis"]
    analysis_frames: Dict[str, pd.DataFrame] = {}
    for ticker in sorted(frames):
        report = quality_reports[ticker]
        prepared, notes = prepare_analysis_frame(ticker, frames[ticker], report, policy)
        analysis_log.extend(notes)
        if prepared is not None:
            analysis_frames[ticker] = prepared
    for note in analysis_log:
        warnings.append({"source": "analysis_policy", "message": note})

    # Исследовательская временная политика (REGULAR_SESSION_ONLY): только
    # пн–пт, 10:00 включительно … 23:00 исключительно, обычные календарные
    # рабочие дни; государственные праздники исключаются, даже если биржа
    # проводит дополнительные сессии. Фильтрация выполняется В ПАМЯТИ после
    # загрузки — исходные CSV не изменяются. Основная и вечерняя сессии
    # получают разные continuity_id; реальные внутрисессионные пропуски тоже
    # разрезают сегменты. Rolling-признаки при этом НЕ сбрасываются на
    # границах сессий (история сохраняется, look-ahead отсутствует).
    session_filter_report: Dict[str, Any] = {"enabled": bool(tf_cfg.get("enabled"))}
    if session_filter_report["enabled"]:
        session_filter_report["policy"] = session_policy.summarize_policy(tf_cfg)
        filtered_frames: Dict[str, pd.DataFrame] = {}
        per_ticker: Dict[str, Dict[str, Any]] = {}
        for ticker in sorted(analysis_frames):
            f_tf, f_rep = session_policy.apply_time_filter(analysis_frames[ticker], tf_cfg)
            if len(f_tf) < 3:
                analysis_log.append(
                    f"{ticker}: исключён из анализа — после исследовательской временной "
                    f"фильтрации осталось {len(f_tf)} строк")
                continue
            f_tf, seg_rep = session_policy.assign_continuity(f_tf, ticker, tf_cfg)
            f_rep.update(seg_rep)
            filtered_frames[ticker] = f_tf
            per_ticker[ticker] = f_rep
        analysis_frames = filtered_frames
        session_filter_report["tickers"] = per_ticker
        session_filter_report["totals"] = session_policy.aggregate_reports(per_ticker)
        warnings.append({"source": "session_policy",
                         "message": "исследовательская временная политика активна: "
                                    "GAPS-предупреждения валидатора относятся к НЕфильтрованным "
                                    "данным; плановые перерывы и исключённые интервалы "
                                    "классифицированы в разделе 'session_filter' отчёта качества"})
    results["session_filter_report"] = session_filter_report
    results["analysis_frames"] = analysis_frames
    if session_filter_report.get("enabled"):
        # Период ПОСЛЕ исследовательской фильтрации — отдельным полем отчёта
        # качества: stats.first/last_timestamp относятся к исходным данным
        # (period_scope), filtered_period — к данным анализа (req.7 ТЗ Stage 1).
        for ticker, rep in quality_reports.items():
            f = analysis_frames.get(ticker)
            if f is not None and len(f):
                rep["filtered_period"] = {
                    "rows": int(len(f)),
                    "first_timestamp": str(f["timestamp"].iloc[0]),
                    "last_timestamp": str(f["timestamp"].iloc[-1]),
                }
            else:
                rep["filtered_period"] = {"rows": 0,
                                          "first_timestamp": None,
                                          "last_timestamp": None}

    if not analysis_frames:
        results["status"] = "no_analyzable_data"
        return results
    if stage == "validate":
        return results

    fcfg = dict(settings["features"])
    needed_k = {int(settings["detectors"]["impulse"]["lookback"]),
                int(settings["detectors"]["pullback"]["impulse_lookback"])}
    extra = sorted(needed_k - set(int(x) for x in fcfg["ret_horizons"]))

    feature_frames = {t: features.add_features(df, fcfg, extra_ret_horizons=extra)
                      for t, df in sorted(analysis_frames.items())}
    feature_frames = features.add_cross_sectional_relative_volatility(feature_frames)
    results["feature_frames"] = feature_frames
    results["features_summaries"] = {t: features.features_summary(f) for t, f in feature_frames.items()}

    events_parts = [market_events.detect_events(f, t, settings["detectors"])
                    for t, f in sorted(feature_frames.items())]
    events = pd.concat([e for e in events_parts if len(e)], ignore_index=True) \
        if any(len(e) for e in events_parts) else pd.DataFrame()
    results["events"] = events

    horizons = list(settings["event_study"]["horizons"])
    # Период данных и хронологические границы IS/Val/OOS считаются ДО event
    # study: те же границы использует statistics.assign_segments, поэтому
    # разметка событий и проверка окон согласованы.
    all_ts = pd.concat([f["timestamp"] for f in feature_frames.values()], ignore_index=True)
    ts_start, ts_end = all_ts.min(), all_ts.max()
    from research.statistics import segment_boundaries
    seg_bounds = segment_boundaries(ts_start, ts_end, settings["segments"])

    outcome_parts = []
    for ticker, f in sorted(feature_frames.items()):
        ev = events[events["ticker"] == ticker] if len(events) else pd.DataFrame()
        res = event_study.run_event_study(f, ev, horizons, segment_bounds=seg_bounds)
        if len(res):
            outcome_parts.append(res)
    outcomes = pd.concat(outcome_parts, ignore_index=True) if outcome_parts else pd.DataFrame()

    if len(outcomes):
        outcomes = statistics_assign_segments(outcomes, ts_start, ts_end, settings["segments"])
    results["outcomes"] = outcomes
    results["period"] = {"start": str(ts_start), "end": str(ts_end)}
    results["event_counts"] = event_study.event_counts(outcomes)
    results["segment_window_report"] = segment_window_report(outcomes, horizons)

    if len(outcomes) == 0:
        warnings.append({"source": "event_study",
                         "message": "события не найдены — проверьте данные и пороги детекторов"})

    from research import statistics as stats_module
    qs = settings["statistics"]
    results["stats_horizon"] = stats_module.horizon_stats(outcomes, qs["quantiles"], qs["min_sample_size"])
    results["stats_excursion"] = stats_module.excursion_stats(outcomes, qs["quantiles"], qs["min_sample_size"])
    primary = int(settings["event_study"]["primary_horizon"])
    results["primary_horizon"] = primary
    results["instrument_comparison"] = stats_module.instrument_comparison(
        results["stats_horizon"], results["stats_excursion"], primary)
    results["segment_comparison"] = stats_module.segment_comparison(
        results["stats_horizon"], results["stats_excursion"], primary)

    if len(results["stats_excursion"]):
        n_insufficient = int(results["stats_excursion"]["insufficient_sample"].sum())
        if n_insufficient:
            warnings.append({"source": "statistics",
                             "message": f"{n_insufficient} групп(а) с недостаточной выборкой "
                                        f"(n < {qs['min_sample_size']}) — выводы по ним недопустимы"})

    data_summary = {}
    for ticker, f in analysis_frames.items():
        diffs = f["timestamp"].diff().dropna()
        med = diffs.median() if len(diffs) else None
        med_min = med.total_seconds() / 60 if med is not None and pd.notna(med) else None
        data_summary[ticker] = {
            "rows": int(len(f)), "first": str(f["timestamp"].iloc[0]),
            "last": str(f["timestamp"].iloc[-1]),
            "median_interval_minutes": round(med_min, 1) if med_min else None,
            "timeframe": _interval_label(med_min),
            "source_file": frames[ticker].attrs.get("source_file", ""),
            "data_origin": frames[ticker].attrs.get("data_origin", ""),
        }
        if per_ticker := session_filter_report.get("tickers", {}).get(ticker):
            data_summary[ticker]["segments_count"] = per_ticker["segments_count"]
            data_summary[ticker]["rows_before_time_filter"] = per_ticker["rows_before"]
    results["data_summary"] = data_summary
    return results


def statistics_assign_segments(outcomes: pd.DataFrame, ts_start, ts_end,
                               seg_cfg: Dict[str, float]) -> pd.DataFrame:
    from research.statistics import assign_segments
    return assign_segments(outcomes, ts_start, ts_end, seg_cfg)


def segment_window_report(outcomes: pd.DataFrame, horizons: List[int]) -> Dict[str, Any]:
    """Отчёт о валидности окон результатов на границах IS/Val/OOS.

    Показывает: события на границах сегментов; исключённые окна по каждому
    горизонту с распределением причин; оставшиеся валидные результаты по
    каждому сегменту и горизонту. Событие при невалидном окне НЕ удаляется —
    оно остаётся в outcomes.csv с причиной (exclusion_reason_h*).
    """
    rep: Dict[str, Any] = {"per_horizon": {}, "events_on_segment_boundaries": 0,
                           "valid_by_segment": {}, "events_by_segment": {}}
    if len(outcomes) == 0:
        return rep
    cross_cols = [f"window_crosses_segment_h{h}" for h in horizons
                  if f"window_crosses_segment_h{h}" in outcomes.columns]
    if cross_cols:
        rep["events_on_segment_boundaries"] = int(
            outcomes[cross_cols].astype(bool).any(axis=1).sum())
    for h in horizons:
        cs_col, cc_col = f"window_crosses_segment_h{h}", f"window_crosses_continuity_h{h}"
        reason_col, wc_col = f"exclusion_reason_h{h}", f"window_complete_h{h}"
        reason = outcomes[reason_col].astype("object")
        rep["per_horizon"][str(h)] = {
            "events_total": int(len(outcomes)),
            "valid_windows": int(outcomes[wc_col].astype(bool).sum()),
            "excluded_crossing_segment": int(outcomes[cs_col].astype(bool).sum())
            if cs_col in outcomes.columns else 0,
            "excluded_crossing_continuity": int(outcomes[cc_col].astype(bool).sum())
            if cc_col in outcomes.columns else 0,
            "excluded_partial_end": int((reason == "partial_end_of_data").sum()),
            "reasons": {str(k): int(v) for k, v in
                        reason.dropna().value_counts().items()},
        }
    if "segment" in outcomes.columns:
        for seg, g in outcomes.groupby("segment", sort=True):
            rep["valid_by_segment"][str(seg)] = {
                str(h): int(g[f"window_complete_h{h}"].astype(bool).sum())
                for h in horizons}
            rep["events_by_segment"][str(seg)] = int(len(g))
    return rep
