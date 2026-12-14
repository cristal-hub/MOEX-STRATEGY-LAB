#!/usr/bin/env python3
"""CLI-интерфейс MOEX-STRATEGY-LAB (RESEARCH ONLY).

Команды:
  python run_lab.py validate     — загрузка + отчёт качества данных
  python run_lab.py analyze      — полный конвейер + отчёты в reports/
  python run_lab.py export-glm   — полный конвейер + GLM-пакет в glm_reports/

Общие флаги:
  --config-dir PATH   каталог конфигурации (по умолчанию config)
  --data-dir PATH     переопределить каталог данных (по умолчанию из settings)
  --experiment NAME   применить overrides из experiments/NAME.json
  --note TEXT         примечание к запуску (попадает в run_metadata)
  --allow-overwrite   разрешить замену отчётов с тем же experiment_id
                      (без этого флага создаётся суффикс -2, -3, ...)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from research import __version__
from research.config import PROJECT_ROOT, load_experiment, load_instruments, load_research_settings
from research.glm_export import export_glm_package
from research.pipeline import PipelineError, run_pipeline
from research.reporting import write_reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_lab.py",
        description="MOEX-STRATEGY-LAB — исследовательская лаборатория (RESEARCH ONLY, "
                    "без торговли, брокера и исполнения)")
    parser.add_argument("--version", action="version", version=f"moex-strategy-lab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("validate", "проверить качество данных"),
                            ("analyze", "полный исследовательский прогон"),
                            ("export-glm", "прогон + экспорт GLM-пакета")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config-dir", default="config")
        p.add_argument("--data-dir", default=None)
        p.add_argument("--experiment", default=None)
        p.add_argument("--note", default="")
        p.add_argument("--allow-overwrite", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    project_root = PROJECT_ROOT

    try:
        overrides = {}
        note = args.note
        if args.experiment:
            exp = load_experiment(args.experiment)
            overrides = exp["overrides"]
            note = note or exp["note"]
        config_dir = Path(args.config_dir)
        if not config_dir.is_absolute():
            config_dir = project_root / config_dir
        settings = load_research_settings(config_dir, overrides=overrides)
        instruments = load_instruments(config_dir)
        if args.data_dir:
            settings["data"]["raw_dir"] = args.data_dir
    except (FileNotFoundError, ValueError) as exc:
        print(f"ОШИБКА конфигурации: {exc}", file=sys.stderr)
        return 1

    stage = "validate" if args.command == "validate" else "full"
    command = f"python run_lab.py {args.command}"

    try:
        results = run_pipeline(settings, instruments, config_dir,
                               project_root=project_root, stage=stage)
    except PipelineError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1

    quality = results["quality_reports"]
    print(f"\n== Качество данных ==")
    for ticker, rep in sorted(quality.items()):
        n_err = len(rep["errors"])
        n_warn = len(rep["warnings"])
        print(f"  {ticker:<8} строк={rep['rows']:<7} статус={rep['status']:<8} "
              f"ошибок={n_err} предупреждений={n_warn}")

    if args.command == "validate":
        exp_dir = write_reports(results, Path(settings["data"]["reports_dir"]),
                                command, note, args.allow_overwrite, project_root)
        print(f"\nОтчёт валидации: {exp_dir}")
        status = 0 if results["quality_summary"]["status_errors"] == 0 else 1
        if status:
            print("Есть тикеры с ошибками данных — см. data_quality.md", file=sys.stderr)
        return status

    if results["status"] == "no_analyzable_data":
        exp_dir = write_reports(results, Path(settings["data"]["reports_dir"]),
                                command, note, args.allow_overwrite, project_root)
        print(f"\nНет данных, пригодных для анализа. Отчёт: {exp_dir}", file=sys.stderr)
        return 1

    print(f"\n== События ==")
    ec = results.get("event_counts")
    if ec is not None and len(ec):
        agg = ec.groupby(["ticker", "event_type", "direction"], sort=True)["n"].sum()
        for (ticker, etype, direction), n in agg.items():
            print(f"  {ticker:<8} {etype:<32} {direction:<7} n={n} (всего по сегментам)")
    else:
        print("  событий не найдено")

    exp_dir = write_reports(results, Path(settings["data"]["reports_dir"]),
                            command, note, args.allow_overwrite, project_root)
    print(f"\nОтчёты: {exp_dir}")

    if args.command == "export-glm":
        glm_dir = export_glm_package(results, Path(settings["data"]["glm_reports_dir"]),
                                     args.allow_overwrite, project_root)
        print(f"GLM-пакет: {glm_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
