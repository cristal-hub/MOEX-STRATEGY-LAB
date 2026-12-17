#!/usr/bin/env python3
"""Stage 3 CLI: анализ устойчивости событий существующего отчёта Stage 2.

Запуск (Windows 10 / Python 3.11):

    py -3.11 run_robustness.py --report-dir reports/f34e52ec9562 --calendar-dir data/raw

Результаты: robustness_reports/<experiment_id>/ (при повторном запуске —
<experiment_id>_r2, _r3, ...; защита от перезаписи; явная перезапись:
--overwrite).

RESEARCH ONLY: не ищет стратегию, не оптимизирует параметры, не торгует,
не обращается к сети и брокерам. Stage 2 (отчёты и код) не изменяется.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from research import robustness

LAB_ROOT = Path(__file__).resolve().parent


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 3: устойчивость событий отчёта Stage 2 "
                    "(MBB по датам, BH FDR; RESEARCH ONLY)")
    parser.add_argument("--report-dir", required=True,
                        help="каталог отчёта Stage 2, например reports/f34e52ec9562")
    parser.add_argument("--calendar-dir", required=True,
                        help="каталог с исходными реальными 5m CSV Stage 2; SHA256 сверяется с input_hashes.json")
    parser.add_argument("--config", default=str(LAB_ROOT / "config" / "robustness_settings.json"),
                        help="конфиг Stage 3 (по умолчанию config/robustness_settings.json)")
    parser.add_argument("--output-root", default=str(LAB_ROOT / "robustness_reports"),
                        help="корень вывода (по умолчанию robustness_reports)")
    parser.add_argument("--overwrite", action="store_true",
                        help="явно перезаписать существующий каталог результата")
    args = parser.parse_args(argv)

    report_dir = Path(args.report_dir)
    if not report_dir.is_absolute():
        report_dir = LAB_ROOT / report_dir
    calendar_dir = Path(args.calendar_dir)
    if not calendar_dir.is_absolute():
        calendar_dir = LAB_ROOT / calendar_dir
    try:
        cfg = robustness.load_robustness_config(Path(args.config))
        result = robustness.analyze_report(
            report_dir, cfg=cfg, config_path=None,
            output_root=Path(args.output_root), overwrite=args.overwrite,
            lab_root=LAB_ROOT, calendar_dir=calendar_dir)
    except robustness.RobustnessError as exc:
        print(f"[stage3] ОШИБКА: {exc}", file=sys.stderr)
        return 1

    out = result["output_dir"]
    print(f"[stage3] источник: experiment_id {result['meta']['source_experiment_id']} "
          f"({report_dir})")
    print(f"[stage3] горизонт H{result['meta']['horizon']}; "
          f"групп OOS: {int((result['by_event']['segment'] == 'oos').sum())}; "
          f"в семействе FDR: {result['n_family']}; "
          f"прошло FDR: {result['n_passed']}; недостаточных: {result['n_insufficient']}")
    calendar_source = result["meta"].get("calendar_source", {}).get("source", "unknown")
    print(f"[stage3] календарь: {calendar_source}")
    print(f"[stage3] результаты: {out}")
    print("[stage3] статусы — исследовательские метки, не торговые сигналы.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
