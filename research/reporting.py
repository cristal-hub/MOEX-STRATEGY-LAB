"""Формирование отчётов запуска в reports/<experiment_id>/.

Правила:
  * старые отчёты не заменяются без явного --allow-overwrite: при совпадении
    experiment_id создаётся каталог с суффиксом -2, -3, ...;
  * run_utc (время запуска) пишется только в run_metadata.json; все
    аналитические таблицы детерминированы содержимым данных и настроек;
  * CSV пишутся с фиксированной точностью (float_format='%.6f') и сортировкой.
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
    df.to_csv(path, index=False, float_format="%.6f", encoding="utf-8",
              lineterminator="\n")


def _df_or_empty(df):
    return df if df is not None and len(df) else pd.DataFrame()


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
    })
    write_json(exp_dir / "input_hashes.json", results["input_hashes"])
    write_json(exp_dir / "config_snapshot.json",
               {"settings": settings, "instruments": results["instruments"]})

    quality = results["quality_reports"]
    write_json(exp_dir / "data_quality.json",
               {"summary": results["quality_summary"], "reports": quality})
    (exp_dir / "data_quality.md").write_text(
        data_validation.quality_markdown(quality, results["quality_summary"]),
        encoding="utf-8", newline="\n")

    write_csv(exp_dir / "features_summary.csv", pd.DataFrame(
        [{"ticker": t, **s} for t, s in sorted(results.get("features_summaries", {}).items())]))
    write_csv(exp_dir / "events.csv", _df_or_empty(results.get("events")))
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
