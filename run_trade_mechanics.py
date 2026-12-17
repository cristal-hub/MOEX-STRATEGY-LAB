#!/usr/bin/env python3
"""CLI-интерфейс Stage 4: механика сделки (RESEARCH ONLY).

Команды:
  python run_trade_mechanics.py validate  --report-dir reports/<id> [--data-dir PATH]
  python run_trade_mechanics.py run --experiment A --report-dir reports/<id> [--data-dir PATH]
  python run_trade_mechanics.py run --experiment B|C|D ...
  python run_trade_mechanics.py run --all --report-dir reports/<id>

Флаги:
  --report-dir PATH    каталог отчёта Stage 2 (источник событий, настроек и границ)
  --data-dir PATH      каталог исходных 5m CSV (по умолчанию data/raw из настроек)
  --config PATH        файл настроек Stage 4 (по умолчанию config/trade_mechanics_settings.json)
  --report-root PATH   каталог вывода (по умолчанию trade_mechanics_reports)
  --note TEXT          примечание (в metadata)
  --allow-overwrite    разрешить перезапись каталога эксперимента

Fail closed: при любой ошибке запуск останавливается; --all НЕ продолжает
следующий эксперимент после сбоя текущего. Существующие результаты по
умолчанию не перезаписываются (суффикс -2, -3, ...).

Ограничения: RESEARCH ONLY; данные только читаются; CSV only; без сети,
брокера, ордеров и реальных денег; результаты — исследовательские метрики,
не торговые сигналы.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

from research import __version__ as lab_version
from research.config import PROJECT_ROOT
from research.trade_mechanics import __version__ as stage4_version
from research.trade_mechanics.experiments import EXPERIMENT_ORDER
from research.trade_mechanics.market_data import prepare_market_data, load_stage2_report
from research.trade_mechanics.models import TradeMechanicsError
from research.trade_mechanics.reporting import run_and_report
from research.trade_mechanics.simulation import run_experiment
from research.trade_mechanics.validation import (load_stage4_settings,
                                                 validate_inputs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_trade_mechanics.py",
        description="Stage 4: механика сделки (RESEARCH ONLY, без сети/брокера/"
                    "ордеров; события Stage 2 — заранее определённые триггеры)")
    parser.add_argument("--version", action="version",
                        version=f"moex-strategy-lab stage4 {stage4_version} "
                                f"(lab {lab_version})")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("validate", "проверить входные данные и конфигурацию "
                                         "без проведения экспериментов"),
                            ("run", "запуск эксперимента A/B/C/D или --all")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--report-dir", required=True,
                       help="каталог отчёта Stage 2 (outcomes.csv, config_snapshot.json, "
                            "run_metadata.json, input_hashes.json)")
        p.add_argument("--data-dir", default=None,
                       help="каталог исходных 5m CSV (по умолчанию data/raw)")
        p.add_argument("--config", default="config/trade_mechanics_settings.json",
                       help="настройки Stage 4")
        p.add_argument("--report-root", default=None,
                       help="каталог вывода (по умолчанию trade_mechanics_reports)")
        p.add_argument("--note", default="")
        p.add_argument("--allow-overwrite", action="store_true")
        if name == "run":
            p.add_argument("--experiment", default=None,
                           help="A | B | C | D (отдельный эксперимент)")
            p.add_argument("--all", action="store_true",
                           help="запустить все эксперименты в порядке A -> B -> C -> D")
    return parser


def _resolve_raw_dir(cfg: Dict, args) -> Path:
    raw_dir = Path(args.data_dir) if args.data_dir else Path(cfg["data"]["raw_dir"])
    if not raw_dir.is_absolute():
        raw_dir = PROJECT_ROOT / raw_dir
    return raw_dir


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    started = time.time()
    try:
        cfg = load_stage4_settings(_config_path(args))
        raw_dir = _resolve_raw_dir(cfg, args)
        report_dir = Path(args.report_dir)
        if not report_dir.is_absolute():
            report_dir = Path.cwd() / report_dir
        if args.command == "validate":
            summary = validate_inputs(report_dir, raw_dir, cfg)
            _print_validate(summary, cfg)
            return 0
        # ---- run ----
        if getattr(args, "all", False):
            letters = list(EXPERIMENT_ORDER)
        else:
            letter = str(args.experiment or "").upper()
            if letter in EXPERIMENT_ORDER:
                letters = [letter]
            else:
                raise TradeMechanicsError(
                    "--experiment: допустимо A, B, C, D; либо используйте флаг "
                    "--all для запуска A -> B -> C -> D")
        report_root = (Path(args.report_root) if args.report_root
                       else Path(cfg["data"]["trade_mechanics_reports_dir"]))
        if not report_root.is_absolute():
            report_root = Path.cwd() / report_root

        stage2 = load_stage2_report(report_dir)
        bars, ctx = prepare_market_data(raw_dir, stage2)
        n_events = int(len(ctx.events))
        print(f"[stage4] источник: Stage 2 {ctx.stage2_experiment_id} "
              f"({report_dir}); событий: {n_events}; тикеров с барами: {len(bars)}; "
              f"границы: is_end {ctx.is_end}, val_end {ctx.val_end}")
        raw_hashes = _raw_hashes(raw_dir)
        outputs: list[str] = []
        for ltr in letters:
            res = run_experiment(ltr, ctx, cfg)
            target = run_and_report(ltr, ctx, cfg, res, started, raw_hashes,
                                    report_root, args.allow_overwrite)
            outputs.append(str(target))
            print(f"[stage4] эксперимент {ltr}: сделок {len(res['trades'])}; "
                  f"комбинаций {len(res['combos'])}; отчёт: {target}")
        if args.note:
            print(f"[stage4] note: {args.note}")
        print(f"[stage4] статусы — исследовательские метрики, не торговые сигналы; "
              f"результаты не являются утверждением о прибыльности.")
        return 0
    except TradeMechanicsError as exc:
        print(f"ОШИБКА Stage 4 (fail closed): {exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as exc:
        print(f"ОШИБКА конфигурации/данных: {exc}", file=sys.stderr)
        return 1


def _config_path(args) -> Path:
    p = Path(args.config)
    return p if p.is_absolute() else Path.cwd() / p


def _raw_hashes(raw_dir: Path) -> dict:
    from research.data_loader import discover_csv_files, sha256_file
    return {p.name: sha256_file(p) for p in discover_csv_files(raw_dir)}


def _print_validate(summary: dict, cfg: dict) -> None:
    print(f"[stage4] validate OK: Stage 2 {summary['stage2_experiment_id']}; "
          f"событий {summary['events_rows']}; "
          f"по направлению: {summary['events_by_direction']}; "
          f"по сегментам: {summary['events_by_segment']}")
    print(f"[stage4] тикеры с барами: {summary['tickers_with_bars']}; "
          f"баров: {summary['bars_per_ticker']}; блоков: {summary['blocks_per_ticker']}")
    print(f"[stage4] период {summary['period']['start']} … {summary['period']['end']}; "
          f"границы {summary['segment_boundaries']} (сверены с Stage 2)")
    print(f"[stage4] происхождение данных: {summary['data_origin']}")
    print(f"[stage4] сценарий издержек: {cfg['costs']}")


if __name__ == "__main__":
    sys.exit(main())
