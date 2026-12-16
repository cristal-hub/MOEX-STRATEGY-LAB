"""Формирование отчётов запуска в reports/<experiment_id>/.

Правила:
  * старые отчёты не заменяются без явного --allow-overwrite: при совпадении
    experiment_id создаётся каталог с суффиксом -2, -3, ...;
  * run_utc (время запуска) пишется только в run_metadata.json; все
    аналитические таблицы детерминированы содержимым данных и настроек;
  * CSV пишутся с полной точностью float64 (float_format='%.17g', исправление
    D4: независимое воспроизведение не зависит от округления до 6 знаков)
    и сортировкой; per-event результаты сохраняются в outcomes.csv (D3).
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import research
from research import data_validation
from research.config import PROJECT_ROOT


def md_table(df: pd.DataFrame, max_rows: int = 40, float_fmt: str = "{:.4f}") -> str:
    """Простая детерминированная markdown-таблица без внешних зависимостей."""
    if df is None or len(df) == 0:
        return "_пусто_"
    show = df.head(max_rows)
    def fmt(v):
        if isinstance(v, float):
            if v != v:
                return "NaN"
            return float_fmt.format(v)
        return str(v)
    headers = list(show.columns)
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in show.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in headers) + " |")
    if len(df) > max_rows:
        lines.append(f"_показаны первые {max_rows} строк из {len(df)} (полная таблица в CSV)_")
    return "\n".join(lines)


def resolve_experiment_dir(base_dir: Path, experiment_id: str,
                           allow_overwrite: bool) -> Path:
    """reports/<id> или суффикс -2..N; замена только при allow_overwrite=True."""
    base_dir.mkdir(parents=True, exist_ok=True)
    target = base_dir / experiment_id
    if not target.exists():
        target.mkdir(parents=True)
        return target
    if allow_overwrite:
        for p in target.iterdir():
            if p.is_file():
                p.unlink()
        return target
    n = 2
    while (base_dir / f"{experiment_id}-{n}").exists():
        n += 1
    target = base_dir / f"{experiment_id}-{n}"
    target.mkdir(parents=True)
    return target


def write_json(path: Path, obj: Any) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, sort_keys=True, indent=2, default=str)


def write_csv(path: Path, df: Optional[pd.DataFrame]) -> None:
    path = Path(path)
    if df is None or len(df) == 0:
        path.write_text("", encoding="utf-8", newline="\n")
        return
    # D4: %.17g сохраняет точность float64 (round-trip), чтобы статистику
    # можно было независимо воспроизвести из CSV без повторного запуска.
    df.to_csv(path, index=False, float_format="%.17g", encoding="utf-8",
              lineterminator="\n")


def _df_or_empty(df):
    return df if df is not None and len(df) else pd.DataFrame()


def session_filter_markdown(sfr: Optional[Dict[str, Any]]) -> str:
    """Раздел отчёта качества: исследовательская временная политика (§7 ТЗ).

    Разделяет плановые перерывы, исключённые выходные/праздники (включая
    дополнительные сессии биржи в эти даты) и реальные внутрисессионные
    пропуски данных. Плановый перерыв не считается повреждением данных.
    """
    if not sfr or not sfr.get("enabled"):
        return ""
    lines = ["", "## Исследовательская временная фильтрация (REGULAR_SESSION_ONLY)", ""]
    pol = sfr.get("policy") or {}
    lines.append(f"- политика: пн–пт, {pol.get('start_inclusive')} включительно … "
                 f"{pol.get('end_exclusive')} исключительно; зона {pol.get('tz')}; "
                 f"граница основной/вечерняя сессия: {pol.get('evening_start')} "
                 f"(разные continuity_id)")
    lines.append(f"- календарь государственных праздников: {pol.get('calendar_name')} "
                 f"версия {pol.get('calendar_version')} ({pol.get('calendar_source')}); "
                 f"праздники исключаются даже при наличии дополнительных сессий биржи; "
                 f"праздник ≠ «нет торгов на бирже» — фактические сессии биржи в "
                 f"праздничные даты фиксируются ниже")
    lines.append(f"- временные метки: {pol.get('naive_tz_policy')} / "
                 f"{pol.get('aware_tz_policy')} → {pol.get('tz')} (naive интерпретируются "
                 f"как московское время ТОЛЬКО по явной политике — это допущение, "
                 f"не подтверждение поставщика данных)")
    tot = sfr.get("totals") or {}
    lines.append(f"- строк до фильтра: {tot.get('rows_before', 0)}; после: "
                 f"{tot.get('rows_after', 0)}; исключено: выходные "
                 f"{tot.get('excluded_weekend_rows', 0)}, праздники "
                 f"{tot.get('excluded_holiday_rows', 0)}, вне окна "
                 f"{tot.get('excluded_out_of_window_rows', 0)}")
    lines.append(f"- непрерывных сегментов (continuity_id): {tot.get('segments_count', 0)}; "
                 f"переходов через сутки: {tot.get('overnight_day_transitions', 0)}; "
                 f"границ основная↔вечерняя: {tot.get('main_evening_transitions', 0)}; "
                 f"реальных внутрисессионных пропусков: "
                 f"{tot.get('real_intra_session_gaps', 0)}")
    for ticker, rep in sorted((sfr.get("tickers") or {}).items()):
        hol = rep.get("holiday_dates_with_rows") or {}
        weekend = rep.get("weekend_dates_with_rows") or []
        if hol:
            lines.append(f"- {ticker}: строки в государственные праздники (фактические "
                         f"сессии биржи, исключённые исследовательской политикой): " +
                         ", ".join(f"{d}: {n} строк" for d, n in hol.items()))
        if weekend:
            lines.append(f"- {ticker}: строки в выходные (дополнительные сессии биржи, "
                         f"исключены всегда): {', '.join(weekend)}")
        for g in rep.get("real_gap_details", []):
            lines.append(f"- {ticker}: реальный пропуск данных внутри сессии: "
                         f"{g['from']} → {g['to']} ({g['minutes']} мин) — continuity_id "
                         f"разрезан, окна результатов через него не строятся")
    lines.append("")
    lines.append("Примечание: GAPS-предупреждения валидатора относятся к НЕфильтрованным "
                 "данным; приведённые выше счётчики классифицируют интервалы по "
                 "исследовательской политике.")
    lines.append("")
    return "\n".join(lines)


def write_reports(results: Dict[str, Any], reports_dir: Path,
                  command: str, note: str, allow_overwrite: bool,
                  project_root: Path = PROJECT_ROOT) -> Path:
    base = Path(reports_dir)
    if not base.is_absolute():
        base = project_root / base
    exp_dir = resolve_experiment_dir(base, results["experiment_id"], allow_overwrite)

    settings = results["settings"]
    write_json(exp_dir / "run_metadata.json", {
        "experiment_id": results["experiment_id"],
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command, "note": note,
        "stage": results.get("stage", "full"),
        "lab_version": research.__version__,
        "python": sys.version.split()[0], "pandas": pd.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "time_filter": (results.get("session_filter_report") or {}).get("policy"),
        "time_filter_enabled": bool((results.get("session_filter_report") or {}).get("enabled")),
    })
    write_json(exp_dir / "input_hashes.json", results["input_hashes"])
    write_json(exp_dir / "config_snapshot.json",
               {"settings": settings, "instruments": results["instruments"]})

    quality = results["quality_reports"]
    write_json(exp_dir / "data_quality.json",
               {"summary": results["quality_summary"], "reports": quality,
                "session_filter": results.get("session_filter_report")})
    sfr_md = session_filter_markdown(results.get("session_filter_report"))
    (exp_dir / "data_quality.md").write_text(
        data_validation.quality_markdown(quality, results["quality_summary"]) + sfr_md,
        encoding="utf-8", newline="\n")

    write_csv(exp_dir / "features_summary.csv", pd.DataFrame(
        [{"ticker": t, **s} for t, s in sorted(results.get("features_summaries", {}).items())]))
    write_csv(exp_dir / "events.csv", _df_or_empty(results.get("events")))
    # D3: полный набор индивидуальных результатов — агрегаты воспроизводятся
    # из этого файла без повторного запуска конвейера.
    write_csv(exp_dir / "outcomes.csv", _df_or_empty(results.get("outcomes")))
    write_csv(exp_dir / "event_counts.csv", _df_or_empty(results.get("event_counts")))
    write_csv(exp_dir / "stats_by_horizon.csv", _df_or_empty(results.get("stats_horizon")))
    write_csv(exp_dir / "excursion_stats.csv", _df_or_empty(results.get("stats_excursion")))
    write_csv(exp_dir / "instrument_comparison.csv", _df_or_empty(results.get("instrument_comparison")))
    write_csv(exp_dir / "segment_comparison.csv", _df_or_empty(results.get("segment_comparison")))

    warnings = results.get("warnings", [])
    wlines = ["# Предупреждения и ограничения текущего запуска", ""]
    if not warnings:
        wlines.append("Предупреждений нет.")
    for w in warnings:
        wlines.append(f"- [{w['source']}] {w['message']}")
    wlines.append("")
    wlines.append("Общие ограничения этапа 1 (см. README): RESEARCH ONLY; отсутствие "
                  "look-ahead контролируется тестами; частичные окна не включаются в "
                  "распределения; данные — синтетические или предоставленные владельцем.")
    (exp_dir / "warnings.md").write_text("\n".join(wlines), encoding="utf-8", newline="\n")

    (exp_dir / "analysis_report.md").write_text(
        _analysis_markdown(results, command, note), encoding="utf-8", newline="\n")
    return exp_dir


def _segment_window_markdown(swr: Optional[Dict[str, Any]]) -> List[str]:
    """Раздел отчёта: валидность окон результатов на границах IS/Val/OOS.

    События размечаются сегментом по timestamp возникновения; окно горизонта,
    пересёкшее границу сегмента события, признаётся невалидным ПО ГОРИЗОНТУ
    (событие не удаляется — остаётся в outcomes.csv с причиной исключения).
    """
    if not swr:
        return []
    lines: List[str] = ["### 6.1 Валидность окон на границах IS/Validation/OOS", ""]
    lines.append("Сегмент события — по timestamp возникновения (хронологически, "
                 "без перемешивания). Окно горизонта обязано целиком лежать в "
                 "сегменте события: пересёкшее границу is_end/val_end окно "
                 "исключается из статистики этого сегмента и из pooled-строк "
                 "segment=ALL (один результат не может попасть в два сегмента). "
                 "Проверка выполняется отдельно для каждого горизонта; событие "
                 "сохраняется в outcomes.csv с причиной исключения.")
    lines.append("")
    lines.append(f"- события на границах сегментов (есть хотя бы одно "
                 f"пересекшее границу окно): **{swr.get('events_on_segment_boundaries', 0)}**")
    rows = []
    for h, rep in sorted((swr.get("per_horizon") or {}).items(),
                         key=lambda kv: int(kv[0])):
        rows.append({"horizon": int(h), **rep})
    if rows:
        df = pd.DataFrame(rows)
        df = df.rename(columns={
            "events_total": "событий", "valid_windows": "валидных окон",
            "excluded_crossing_segment": "исключено: пересекает IS/Val/OOS",
            "excluded_crossing_continuity": "исключено: пересекает continuity",
            "excluded_partial_end": "исключено: конец выборки"})
        parts_cols = ["horizon", "событий", "валидных окон",
                      "исключено: пересекает IS/Val/OOS",
                      "исключено: пересекает continuity", "исключено: конец выборки"]
        lines.append(md_table(df[parts_cols], max_rows=20))
        reason_rows = []
        for h, rep in sorted((swr.get("per_horizon") or {}).items(),
                             key=lambda kv: int(kv[0])):
            for r, n in sorted((rep.get("reasons") or {}).items()):
                reason_rows.append({"horizon": int(h), "причина": r, "окон": n})
        if reason_rows:
            lines.append("")
            lines.append("Распределение причин исключения:")
            lines.append("")
            lines.append(md_table(pd.DataFrame(reason_rows), max_rows=30))
        seg_rows = []
        for seg, per_h in sorted((swr.get("valid_by_segment") or {}).items()):
            row = {"segment": seg, "событий": (swr.get("events_by_segment") or {}).get(seg)}
            for h, n in per_h.items():
                row[f"valid_h{h}"] = n
            seg_rows.append(row)
        if seg_rows:
            lines.append("")
            lines.append("Оставшиеся валидные результаты по сегментам и горизонтам:")
            lines.append("")
            lines.append(md_table(pd.DataFrame(seg_rows), max_rows=10))
    lines.append("")
    return lines


def _analysis_markdown(results: Dict[str, Any], command: str, note: str) -> str:
    parts: List[str] = []
    parts.append(f"# Отчёт исследования MOEX-STRATEGY-LAB")
    parts.append("")
    parts.append(f"- experiment_id: **{results['experiment_id']}**")
    parts.append(f"- команда: `{command}`")
    if note:
        parts.append(f"- примечание: {note}")
    parts.append(f"- статус: {results.get('status')}")
    parts.append(f"- период данных: {results.get('period', {}).get('start')} … "
                 f"{results.get('period', {}).get('end')}")
    parts.append("")
    parts.append("## 1. Инструменты и данные")
    parts.append("")
    ds = results.get("data_summary", {})
    if ds:
        df = pd.DataFrame([{"ticker": t, **v} for t, v in sorted(ds.items())])
        parts.append(md_table(df))
    else:
        parts.append("_нет загруженных данных_")
    parts.append("")
    parts.append("## 2. Качество данных")
    parts.append("")
    qs = results["quality_summary"]
    parts.append(f"Инструментов с ошибками данных: {qs['status_errors']}; "
                 f"с предупреждениями: {qs['status_warnings']}; чистых: {qs['status_ok']}. "
                 f"Подробности: data_quality.md / data_quality.json.")
    sfr = results.get("session_filter_report")
    if sfr and sfr.get("enabled"):
        parts.append("")
        parts.append("### 2.1 Исследовательская временная фильтрация")
        parts.append("")
        tot = sfr.get("totals") or {}
        pol = sfr.get("policy") or {}
        parts.append(f"Политика: пн–пт, {pol.get('start_inclusive')} включительно … "
                     f"{pol.get('end_exclusive')} исключительно; официальные праздники "
                     f"исключаются (в т.ч. при дополнительных сессиях биржи); зона "
                     f"{pol.get('tz')}; основная/вечерняя сессии разделяются по "
                     f"{pol.get('evening_start')} (разные continuity_id).")
        parts.append(f"Строк до фильтра: {tot.get('rows_before', 0)}; после: "
                     f"{tot.get('rows_after', 0)}; исключено: выходные "
                     f"{tot.get('excluded_weekend_rows', 0)}, праздники "
                     f"{tot.get('excluded_holiday_rows', 0)}, вне окна "
                     f"{tot.get('excluded_out_of_window_rows', 0)}; сегментов "
                     f"{tot.get('segments_count', 0)}; реальных внутрисессионных "
                     f"пропусков {tot.get('real_intra_session_gaps', 0)}. "
                     f"Окна результатов не пересекают границы сегментов; "
                     f"исключённые окна учитываются как n_partial_excluded / "
                     f"window_crosses_continuity. Подробности: data_quality.md.")
    parts.append("")
    for note_item in results.get("analysis_log", []):
        parts.append(f"- политика анализа: {note_item}")
    parts.append("")
    parts.append("## 3. Найденные события")
    parts.append("")
    parts.append(md_table(results.get("event_counts")))
    parts.append("")
    parts.append("## 4. Статистика MFE/MAE (segment=ALL, primary horizon)")
    parts.append("")
    estats = results.get("stats_excursion")
    if estats is not None and len(estats):
        ph = results["primary_horizon"]
        sel = estats[(estats["segment"] == "ALL") & (estats["horizon"] == ph)]
        cols = [c for c in ["ticker", "event_type", "direction", "n_complete",
                            "mfe_median", "mae_median", "mfe_mae_ratio_of_medians",
                            "time_to_mfe_median", "insufficient_sample"] if c in sel.columns]
        parts.append(md_table(sel[cols]))
    else:
        parts.append("_события не найдены_")
    parts.append("")
    parts.append("## 5. Сравнение инструментов")
    parts.append("")
    parts.append(md_table(results.get("instrument_comparison")))
    parts.append("")
    parts.append("## 6. Временные сегменты (IS / Validation / OOS)")
    parts.append("")
    parts.append(md_table(results.get("segment_comparison")))
    parts.append("")
    parts.extend(_segment_window_markdown(results.get("segment_window_report")))
    parts.append("")
    parts.append("## 7. Предупреждения")
    parts.append("")
    for w in results.get("warnings", []):
        parts.append(f"- [{w['source']}] {w['message']}")
    if not results.get("warnings"):
        parts.append("- нет")
    parts.append("")
    parts.append("## 8. Воспроизводимость")
    parts.append("")
    parts.append(f"- experiment_id рассчитан из SHA256 данных, настроек и кода; "
                 f"повторный запуск с теми же входами даёт тот же id и идентичные таблицы")
    parts.append(f"- хеши: input_hashes.json; конфигурация: config_snapshot.json")
    parts.append(f"- хеши входных файлов: см. input_hashes.json (алгоритм SHA256)")
    parts.append("")
    parts.append("Это исследовательский отчёт. Он не содержит торговых сигналов и не "
                 "является инвестиционной рекомендацией.")
    return "\n".join(parts)
