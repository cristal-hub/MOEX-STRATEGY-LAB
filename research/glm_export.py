"""Экспорт компактного исследовательского пакета для GLM.

Принципы:
  * в пакет НЕ попадают сырые свечи — только сводки, события и статистика;
  * детерминированность: одинаковые данные и настройки дают побайтно одинаковые
    файлы (без времени запуска, с фиксированной сортировкой и точностью);
  * пакет кладётся в glm_reports/<experiment_id>/.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from research.reporting import resolve_experiment_dir, write_csv, write_json


def _df_or_empty(df):
    return df if df is not None and len(df) else pd.DataFrame()


def export_glm_package(results: Dict[str, Any], glm_reports_dir: Path,
                       allow_overwrite: bool, project_root: Path) -> Path:
    base = Path(glm_reports_dir)
    if not base.is_absolute():
        base = project_root / base
    exp_dir = resolve_experiment_dir(base, results["experiment_id"], allow_overwrite)

    settings = results["settings"]
    write_json(exp_dir / "instruments.json", results["instruments"])
    write_csv(exp_dir / "instruments.csv", pd.DataFrame(results["instruments"]))
    write_json(exp_dir / "data_quality.json",
               {"summary": results["quality_summary"], "reports": results["quality_reports"]})
    write_csv(exp_dir / "features_summary.csv", pd.DataFrame(
        [{"ticker": t, **s} for t, s in sorted(results.get("features_summaries", {}).items())]))
    write_csv(exp_dir / "events.csv", _df_or_empty(results.get("events")))
    write_csv(exp_dir / "outcomes.csv", _df_or_empty(results.get("outcomes")))
    write_csv(exp_dir / "event_counts.csv", _df_or_empty(results.get("event_counts")))
    write_csv(exp_dir / "stats_by_horizon.csv", _df_or_empty(results.get("stats_horizon")))
    write_csv(exp_dir / "excursion_stats.csv", _df_or_empty(results.get("stats_excursion")))
    write_csv(exp_dir / "instrument_comparison.csv", _df_or_empty(results.get("instrument_comparison")))
    write_csv(exp_dir / "segment_comparison.csv", _df_or_empty(results.get("segment_comparison")))

    (exp_dir / "limitations_and_warnings.md").write_text(
        _limitations_markdown(results), encoding="utf-8", newline="\n")
    (exp_dir / "00_OVERVIEW.md").write_text(
        _overview_markdown(results), encoding="utf-8", newline="\n")
    return exp_dir


def _overview_markdown(results: Dict[str, Any]) -> str:
    settings = results["settings"]
    ph = results.get("primary_horizon")
    parts: List[str] = []
    parts.append("# GLM-пакет MOEX-STRATEGY-LAB (RESEARCH ONLY)")
    parts.append("")
    parts.append(f"- experiment_id: **{results['experiment_id']}** (детерминированный, "
                 f"рассчитан из SHA256 данных, настроек и кода)")
    parts.append(f"- период данных: {results.get('period', {}).get('start')} … "
                 f"{results.get('period', {}).get('end')}")
    timeframe_summary = ", ".join(
        "{}: {}".format(t, v["timeframe"])
        for t, v in sorted(results.get("data_summary", {}).items())
    ) or "нет данных"
    parts.append(f"- таймфреймы (по медианному интервалу): {timeframe_summary}")
    parts.append(f"- горизонт анализа (primary): {ph} баров; все горизонты: "
                 f"{settings['event_study']['horizons']}")
    parts.append("- данные: OHLCV, загруженные владельцем проекта из файлов "
                 "(автоматическая загрузка из интернета отсутствует)")
    parts.append("")
    parts.append("## 1. Краткое описание датасета")
    parts.append("")
    ds = results.get("data_summary", {})
    if ds:
        parts.append("| ticker | строк | начало | конец | интервал (медиана, мин) | таймфрейм | файл |")
        parts.append("|---|---|---|---|---|---|---|")
        for t, v in sorted(ds.items()):
            parts.append(f"| {t} | {v['rows']} | {v['first']} | {v['last']} | "
                         f"{v['median_interval_minutes']} | {v['timeframe']} | {v['source_file']} |")
    else:
        parts.append("_нет загруженных данных_")
    parts.append("")
    parts.append("## 2. Состав инструментов")
    parts.append("")
    for inst in results["instruments"]:
        has_data = inst["ticker"] in ds
        parts.append(f"- **{inst['ticker']}** — {inst.get('name', '')}; "
                     f"ожидаемый таймфрейм: {inst.get('expected_timeframe', '?')}; "
                     f"данные в этом запуске: {'есть' if has_data else 'ОТСУТСТВУЮТ'}")
    parts.append("")
    parts.append("## 3. Качество данных (кратко)")
    parts.append("")
    qs = results["quality_summary"]
    parts.append(f"- ok: {qs['status_ok']}, предупреждения: {qs['status_warnings']}, "
                 f"ошибки: {qs['status_errors']} (полный отчёт: data_quality.json)")
    for note in results.get("analysis_log", []):
        parts.append(f"- {note}")
    parts.append("")
    parts.append("## 4. Найденные события")
    parts.append("")
    ec = results.get("event_counts")
    if ec is not None and len(ec):
        parts.append(_plain_table(ec))
    else:
        parts.append("_события не найдены_")
    parts.append("")
    parts.append("## 5. Ключевая статистика (segment=ALL, primary horizon)")
    parts.append("")
    estats = results.get("stats_excursion")
    if estats is not None and len(estats):
        sel = estats[(estats["segment"] == "ALL") & (estats["horizon"] == ph)]
        cols = [c for c in ["ticker", "event_type", "direction", "n_complete", "n_partial_excluded",
                            "mfe_median", "mae_median", "mfe_mae_ratio_of_medians",
                            "time_to_mfe_median", "insufficient_sample"] if c in sel.columns]
        parts.append(_plain_table(sel[cols]))
    else:
        parts.append("_статистика пуста_")
    parts.append("")
    parts.append("## 6. Файлы пакета")
    parts.append("")
    parts.append("- `instruments.csv/json` — состав инструментов")
    parts.append("- `data_quality.json` — полный отчёт качества данных")
    parts.append("- `features_summary.csv` — сводки рассчитанных признаков по инструментам "
                 "(сырые свечи и полные массивы признаков в пакет НЕ включены)")
    parts.append("- `events.csv` — все события с контекстом; `event_counts.csv` — количество")
    parts.append("- `outcomes.csv` — ПОЛНЫЙ набор индивидуальных результатов каждого события "
                 "(сегмент IS/Val/OOS, continuity_id, все горизонты, MFE/MAE, fwd_ret, "
                 "флаги полноты окна); агрегированные таблицы воспроизводятся из этого "
                 "файла без повторного запуска конвейера")
    parts.append("- `stats_by_horizon.csv` — форвард-статистика по горизонтам")
    parts.append("- `excursion_stats.csv` — MFE/MAE, время до экстремумов, просадки")
    parts.append("- `instrument_comparison.csv` — сравнение инструментов (каждый — отдельная строка)")
    parts.append("- `segment_comparison.csv` — результаты по IS / Validation / OOS")
    parts.append("- `limitations_and_warnings.md` — ограничения и предупреждения")
    parts.append("")
    parts.append("## 7. Как работать с пакетом")
    parts.append("")
    parts.append("Следуйте шаблону GLM_RESEARCH_PROMPT_TEMPLATE.md в корне проекта. "
                 "Ключевые правила: не выдумывать отсутствующие результаты; не делать "
                 "выводов при недостаточной выборке (колонка insufficient_sample, n); "
                 "отличать корреляцию от причинности; сравнивать инструменты; "
                 "не объявлять стратегию прибыльной — это исследовательские измерения.")
    return "\n".join(parts)


def _plain_table(df: pd.DataFrame, max_rows: int = 60) -> str:
    show = df.head(max_rows)
    headers = list(show.columns)

    def fmt(v):
        if isinstance(v, float):
            return "NaN" if v != v else f"{v:.6f}"
        return str(v)

    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in show.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in headers) + " |")
    if len(df) > max_rows:
        lines.append(f"_показаны первые {max_rows} из {len(df)} строк (полная таблица в CSV)_")
    return "\n".join(lines)


def _limitations_markdown(results: Dict[str, Any]) -> str:
    parts: List[str] = []
    parts.append("# Ограничения и предупреждения исследования")
    parts.append("")
    parts.append("## Специфические для этого запуска")
    parts.append("")
    warnings = results.get("warnings", [])
    if not warnings:
        parts.append("- предупреждений нет")
    for w in warnings:
        parts.append(f"- [{w['source']}] {w['message']}")
    parts.append("")
    parts.append("## Методологические ограничения (этап 1)")
    parts.append("")
    parts.append("- RESEARCH ONLY: измерения, не сигналы и не стратегия; никакой торговли.")
    parts.append("- Пороги детекторов заданы конфигурацией, а не оптимизацией по прибыли.")
    parts.append("- Исследовательская временная политика (если активна, см. run_metadata/"
                 "data_quality): пн–пт 10:00–23:00 (Москва), официальные праздники исключены "
                 "даже при дополнительных сессиях биржи; основная и вечерняя сессии — разные "
                 "непрерывные сегменты (continuity_id); окна результатов не пересекают их "
                 "границы. Исследовательская политика НЕ равна торговому календарю биржи: "
                 "строки в праздничные даты означают фактические (дополнительные) сессии "
                 "биржи, исключённые политикой пользователя.")
    parts.append("- Naive-метки времени интерпретируются как Europe/Moscow по явной "
                 "политике (assume_moscow) — это документированное допущение, а не "
                 "подтверждение поставщика данных.")
    parts.append("- Статистика segment='ALL' считается по объединённым наблюдениям "
                 "(pooled), а не усреднением сегментных значений (исправление D1); "
                 "для neutral-событий продолжение/разворот выводятся как пустые значения, "
                 "а не 0.0 (исправление D2); индивидуальные результаты сохранены в "
                 "outcomes.csv (D3); CSV пишутся с полной точностью float64 (D4).")
    parts.append("- MFE/MAE считают экстремумы high/low после события; цена исполнения "
                 "и проскальзывание не моделируются — величины это НЕ доходности.")
    parts.append("- Частичные окна в конце выборки исключены из распределений "
                 "(колонки n_partial_excluded).")
    parts.append("- События могут перекрываться по времени — наблюдения не независимы; "
                 "учитывайте это при интерпретации.")
    parts.append("- Низкая выборка: группы с insufficient_sample=true не интерпретируются.")
    parts.append("- Out-of-Sample не использовался для выбора порогов; при изменении "
                 "порогов после просмотра OOS требуется новый OOS-период.")
    parts.append("- Данные предоставлены владельцем; качество зависит от источника "
                 "(см. data_quality.json).")
    return "\n".join(parts)
