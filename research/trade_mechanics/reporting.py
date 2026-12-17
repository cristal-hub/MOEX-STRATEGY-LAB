"""Stage 4: запись отчётов эксперимента (10 обязательных файлов).

Каждый запуск эксперимента пишет в собственный каталог
trade_mechanics_reports/<TM{X}_{stage2_id}> (защита от перезаписи: _r2, _r3…).
Файл без данных создаётся с заголовками и причиной в отчёте.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from research.reporting import resolve_experiment_dir

from . import __version__
from .execution import CostModel
from .experiments import Combo, EXPERIMENT_TITLES
from .market_data import STAGE2_REQUIRED_FILES
from .metrics import METRIC_COLUMNS, compute_metrics
from .models import (REASON_LABELS, Diagnostics, ExclusionRecord,
                     TradeMechanicsError, TradeRecord)

PARAM_COLS = ["sl_atr_mult", "breakeven_trigger_r", "trailing_activation_r",
              "trailing_distance_atr"]
KEY_METRICS = ["n_trades", "win_rate_net", "mean_return_net_pct",
               "median_return_net_pct", "profit_factor_net", "expectancy_r_net",
               "max_drawdown_pct", "exit_stop_hit", "exit_forced_segment"]
SEGMENTS = ("is", "val", "oos")


def _fmt(x: Any, nd: int = 6) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and not np.isfinite(x):
        return ""
    return f"{float(x):.{nd}f}"


def _write_csv(path: Path, rows: List[Dict[str, Any]], columns: List[str]) -> int:
    """UTF-8, LF (совместимо с Windows). Возвращает число строк данных."""
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return int(len(df))


def _combo_params_row(combo: Combo) -> Dict[str, Any]:
    return {"combo_id": combo.combo_id, **combo.params()}


def aggregate_exclusions(exclusions: List[ExclusionRecord]
                         ) -> List[Dict[str, Any]]:
    """Агрегация исключений: combo-независимые причины дедуплицируются в COMMON,
    combo-зависимые (позиция открыта) агрегируются по (combo, ticker, reason)."""
    common_seen: Dict[Tuple, Dict[str, Any]] = {}
    per_combo: Dict[Tuple, Dict[str, Any]] = {}
    for e in exclusions:
        if e.reason_code == "event_skipped_position_open":
            key = (e.combo_id, e.ticker, e.reason_code)
            agg = per_combo.setdefault(key, {
                "combo_id": e.combo_id, "ticker": e.ticker,
                "event_type": "", "direction": "", "segment": e.segment,
                "event_ts": "", "reason_code": e.reason_code,
                "reason_label": REASON_LABELS.get(e.reason_code, e.reason_code),
                "detail": "события, пропущенные из-за открытой позиции по тикеру",
                "count": 0})
            agg["count"] += 1
        else:
            key = (e.ticker, str(e.event_ts), e.reason_code)
            if key not in common_seen:
                row = e.to_row()
                row["combo_id"] = "COMMON"
                row["reason_label"] = REASON_LABELS.get(e.reason_code, e.reason_code)
                row["count"] = 1
                common_seen[key] = row
    rows = list(common_seen.values()) + list(per_combo.values())
    rows.sort(key=lambda r: (r["ticker"], r["reason_code"], r["combo_id"], r["event_ts"]))
    return rows


def _metrics_group(trades: List[TradeRecord], exclusions: List[ExclusionRecord]
                   ) -> Dict[str, Any]:
    return compute_metrics(trades, len(exclusions))


def run_and_report(letter: str, ctx, cfg: Dict[str, Any], experiment_result: Dict[str, Any],
                   started: float, raw_hashes: Dict[str, str], report_root: Path,
                   allow_overwrite: bool = False) -> Path:
    """Запись всех 10 файлов отчёта эксперимента (результат уже посчитан)."""
    report_root = Path(report_root)
    if not report_root.is_absolute():
        report_root = Path.cwd() / report_root
    exp_id_str = f"TM_{letter}_{ctx.stage2_experiment_id}"
    target = resolve_experiment_dir(report_root, exp_id_str, allow_overwrite)
    target.mkdir(parents=True, exist_ok=True)

    trades: List[TradeRecord] = experiment_result["trades"]
    exclusions: List[ExclusionRecord] = experiment_result["exclusions"]
    diagnostics: Dict[Tuple[str, str], Diagnostics] = experiment_result["diagnostics"]
    combos: List[Combo] = experiment_result["combos"]
    costs = CostModel(
        commission_bps=cfg["costs"]["commission_bps"],
        slippage_bps=cfg["costs"]["slippage_bps"],
        spread_mode=cfg["costs"]["spread_mode"],
        spread_half_bps=cfg["costs"]["spread_half_bps"])

    # индексы сделок/исключений по группам
    trades_by: Dict[Tuple[str, str], List[TradeRecord]] = {}
    trades_by_ticker: Dict[Tuple[str, str, str], List[TradeRecord]] = {}
    for t in trades:
        trades_by.setdefault((t.combo_id, t.segment), []).append(t)
        trades_by_ticker.setdefault((t.combo_id, t.ticker, t.segment), []).append(t)
    excl_by: Dict[Tuple[str, str], List[ExclusionRecord]] = {}
    for e in exclusions:
        excl_by.setdefault((e.combo_id, e.segment), []).append(e)
        excl_by.setdefault(("COMMON", e.segment), []).append(e)

    # ------------------------------------------------ trade_results.csv
    trade_rows = [t.to_row() for t in trades]
    _write_csv(target / "trade_results.csv", trade_rows, TradeRecord.TRADE_COLUMNS)

    # --------------------------------------------- experiment_summary.csv
    summary_rows: List[Dict[str, Any]] = []
    for combo in combos:
        for seg in SEGMENTS:
            m = _metrics_group(trades_by.get((combo.combo_id, seg), []),
                               excl_by.get((combo.combo_id, seg), []))
            summary_rows.append({"combo_id": combo.combo_id, "experiment": letter,
                                 "segment": seg, **combo.params(), **m})
    _write_csv(target / "experiment_summary.csv", summary_rows,
               ["combo_id", "experiment", "segment"] + PARAM_COLS + METRIC_COLUMNS)

    # -------------------------------------------- parameter_comparison.csv
    pc_rows: List[Dict[str, Any]] = []
    for combo in combos:
        row = _combo_params_row(combo)
        for seg in SEGMENTS:
            m = _metrics_group(trades_by.get((combo.combo_id, seg), []),
                               excl_by.get((combo.combo_id, seg), []))
            for k in ("n_trades", "win_rate_net", "mean_return_net_pct",
                      "profit_factor_net", "expectancy_r_net", "max_drawdown_pct"):
                row[f"{seg}_{k}"] = m[k]
        pc_rows.append(row)
    pc_cols = (["combo_id"] + PARAM_COLS +
               [f"{seg}_{k}" for seg in SEGMENTS
                for k in ("n_trades", "win_rate_net", "mean_return_net_pct",
                          "profit_factor_net", "expectancy_r_net", "max_drawdown_pct")])
    _write_csv(target / "parameter_comparison.csv", pc_rows, pc_cols)

    # ---------------------------------------------- segment_comparison.csv
    sc_rows: List[Dict[str, Any]] = []
    tickers = sorted(ctx.bars)
    for combo in combos:
        for ticker in tickers:
            row = {"combo_id": combo.combo_id, "ticker": ticker}
            for seg in SEGMENTS:
                g = trades_by_ticker.get((combo.combo_id, ticker, seg), [])
                ex = [e for e in excl_by.get((combo.combo_id, seg), [])
                      if e.ticker == ticker]
                m = _metrics_group(g, ex)
                for k in ("n_trades", "win_rate_net", "mean_return_net_pct",
                          "expectancy_r_net", "max_drawdown_pct"):
                    row[f"{seg}_{k}"] = m[k]
            sc_rows.append(row)
    sc_cols = (["combo_id", "ticker"] +
               [f"{seg}_{k}" for seg in SEGMENTS
                for k in ("n_trades", "win_rate_net", "mean_return_net_pct",
                          "expectancy_r_net", "max_drawdown_pct")])
    _write_csv(target / "segment_comparison.csv", sc_rows, sc_cols)

    # ----------------------------------------------------- exclusions.csv
    _write_csv(target / "exclusions.csv", aggregate_exclusions(exclusions),
               ExclusionRecord.EXCLUSION_COLUMNS)

    # ------------------------------------------- execution_diagnostics.csv
    diag_rows = [d.to_row(cid, seg) for (cid, seg), d in sorted(diagnostics.items())]
    _write_csv(target / "execution_diagnostics.csv", diag_rows, Diagnostics.DIAG_COLUMNS)

    # ---------------------------------------------- input_hashes.json + snapshot
    stage2_hashes = {
        f: _sha256(Path(ctx.stage2_report_dir) / f)
        for f in STAGE2_REQUIRED_FILES
        if (Path(ctx.stage2_report_dir) / f).exists()}
    input_hashes = {
        "raw_csv": raw_hashes,
        "stage2_report_inputs": stage2_hashes,
        "stage2_report_dir": str(ctx.stage2_report_dir),
    }
    (target / "input_hashes.json").write_text(
        json.dumps(input_hashes, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    snapshot = {
        "stage4_version": __version__,
        "experiment": letter,
        "experiment_title": EXPERIMENT_TITLES[letter],
        "stage4_settings": cfg,
        "combos": [_combo_params_row(c) for c in combos],
        "stage2_settings_snapshot": {"segments": ctx.settings.get("segments"),
                                     "time_filter": ctx.settings.get("time_filter"),
                                     "features": ctx.settings.get("features"),
                                     "analysis": ctx.settings.get("analysis")},
        "resolved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (target / "config_snapshot.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # --------------------------------------------------------- metadata
    n_events_total = int(len(ctx.events))
    dir_counts = ctx.events["direction"].value_counts().to_dict()
    metadata = {
        "stage4_version": __version__,
        "experiment_id": exp_id_str,
        "experiment": letter,
        "experiment_title": EXPERIMENT_TITLES[letter],
        "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "mode": "RESEARCH ONLY (без сети, брокера, ордеров и реальных денег)",
        "random_seed": cfg.get("random_seed"),
        "deterministic": True,
        "randomness_note": "модель детерминирована; seed фиксируется для совместимости",
        "source_protection": ctx.source_protection,
        "source_stage2_experiment_id": ctx.stage2_experiment_id,
        "source_stage2_report_dir": str(ctx.stage2_report_dir),
        "raw_csv": {k: {"sha256": v} for k, v in raw_hashes.items()},
        "stage2_input_sha256": stage2_hashes,
        "atr": {"period": int(ctx.settings["features"]["atr_period"]),
                "method": str(ctx.settings["features"].get("atr_method", "wilder")),
                "source": "features.add_features Stage 2 (тот же атрибут, что у детекторов)"},
        "costs": {"commission_bps": costs.commission_bps,
                  "slippage_bps": costs.slippage_bps,
                  "spread_mode": costs.spread_mode,
                  "spread_half_bps": costs.spread_half_bps,
                  "note": "сценарные параметры; данные не содержат bid/ask"},
        "entry_model": "next_bar_open",
        "event_policy": cfg.get("entry", {}),
        "parameters": {"sl_multipliers": [c.sl_mult for c in combos],
                       "breakeven_triggers_r": sorted({c.be_trigger_r for c in combos
                                                       if c.be_trigger_r is not None}),
                       "trailing_activations_r": sorted({c.trail_activation_r for c in combos
                                                         if c.trail_activation_r is not None}),
                       "trailing_distances_atr": sorted({c.trail_atr for c in combos
                                                         if c.trail_atr is not None})},
        "segments": {"fractions": ctx.settings.get("segments"),
                     "period_start": str(ctx.period_start), "period_end": str(ctx.period_end),
                     "is_end": str(ctx.is_end), "val_end": str(ctx.val_end),
                     "verified_against_stage2_labels": True},
        "source_events_total": n_events_total,
        "source_events_by_direction": {k: int(v) for k, v in dir_counts.items()},
        "trades_simulated": int(len(trades)),
        "exclusions_total_rows": int(len(exclusions)),
        "tickers": tickers,
        "runtime_seconds": round(time.time() - started, 2),
        "output_files": ["trade_mechanics_report.md", "trade_results.csv",
                         "experiment_summary.csv", "parameter_comparison.csv",
                         "segment_comparison.csv", "exclusions.csv",
                         "execution_diagnostics.csv", "trade_mechanics_metadata.json",
                         "config_snapshot.json", "input_hashes.json"],
    }
    (target / "trade_mechanics_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    _write_report_md(target, letter, ctx, cfg, combos, trades_by, excl_by,
                     diagnostics, metadata, costs, summary_rows)
    return target


def _sha256(path: Path) -> str:
    from research.data_loader import sha256_file
    return sha256_file(Path(path))


def _write_report_md(target: Path, letter: str, ctx, cfg, combos, trades_by,
                     excl_by, diagnostics, metadata, costs, summary_rows) -> None:
    """trade_mechanics_report.md — итоговый отчёт эксперимента."""
    parts: List[str] = [
        f"# Stage 4 ({letter}): механика сделки — {EXPERIMENT_TITLES[letter]}",
        "",
        "**RESEARCH ONLY.** Это исследовательские метрики механики сделки, НЕ "
        "торговые сигналы, НЕ рекомендация и НЕ утверждение о гарантированной "
        "или ожидаемой прибыльности. Результаты описательные: никаких тестов "
        "значимости здесь не выполняется, отбор конфигураций по OOS запрещён и "
        "не проводился.",
        "",
        f"Источник событий: отчёт Stage 2 **{ctx.stage2_experiment_id}** "
        f"(события — заранее определённые исследовательские триггеры; детекторы "
        f"Stage 2 не изменялись). Период данных: {metadata['segments']['period_start']} "
        f"… {metadata['segments']['period_end']}; границы: is_end "
        f"{metadata['segments']['is_end']}, val_end {metadata['segments']['val_end']} "
        f"(восстановлены из периода Stage 2 и сверены с метками segment "
        f"outcomes.csv — расхождений нет).",
        "",
        f"Версия Stage 4: `{__version__}`; Python {metadata['python']}; "
        f"детерминированный прогон без случайности (seed "
        f"{cfg.get('random_seed')} зафиксирован, но не используется моделью).",
        "",
        "## Модель (кратко; полная методология — STAGE4_METHODLOGY.md)",
        "",
        "- вход: Next Bar Open после закрытия сигнального 5m-бара; up → long, "
        "down → short, neutral → не открывается; вторая позиция по тикеру "
        "пока открыта первая — запрещена (пропуск с явной причиной);",
        "- начальный SL: entry ± sl_mult × ATR(14) Stage 2 (ATR сигнального "
        "бара, только прошлые данные); стоп двигается только в сторону "
        "уменьшения риска;",
        "- Breakeven: при достижении порога R стоп переносится к цене входа; "
        "обратные перемещения запрещены; издержки учитываются отдельно — "
        "выход по цене входа не равен нулевому финансовому результату;",
        "- Trailing: активация по порогу R, новый стоп = экстремум с момента "
        "активации ∓ дистанция × ATR(последний завершённый бар);",
        "- исполнение: консервативное по OHLC (гэп через стоп — по Open; "
        "порядок «обновление стопа/достижение» в одном баре — худший "
        "допустимый сценарий, счётчик в execution_diagnostics.csv); сделки не "
        "пересекают границу блока (continuity_id + segment); принудительное "
        "закрытие на конце блока по Close с отдельной причиной;",
        f"- издержки (сценарные, не фактические): комиссия "
        f"{costs.commission_bps} bps заполнения, проскальзывание "
        f"{costs.slippage_bps} bps, спред: режим {costs.spread_mode}"
        + (f" (half {costs.spread_half_bps} bps)" if costs.spread_mode == "fixed_half_bps"
           else " — нулевой сценарий для изолированного сравнения механик") + ".",
        "",
        "## Данные",
        "",
    ]
    for t, b in sorted(ctx.bars.items()):
        parts.append(f"- {t}: {len(b.frame)} баров, {len(b.block_ranges)} блоков "
                     f"(continuity_id × segment), источник {b.source_file} "
                     f"({b.data_origin}); ATR {metadata['atr']['period']} "
                     f"({metadata['atr']['method']}) — общий код Stage 2.")
    parts += ["", "## Результаты по сегментам (все комбинации)", ""]
    parts += [
        "| комбинация | сегмент | сделок | win% | mean net % | median net % | "
        "PF | expectancy R | maxDD п.п. | SL | BE | trail | forced |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        parts.append(
            f"| {r['combo_id']} | {r['segment']} | {r['n_trades']} "
            f"| {_fmt(r['win_rate_net'], 3)} | {_fmt(r['mean_return_net_pct'], 4)} "
            f"| {_fmt(r['median_return_net_pct'], 4)} "
            f"| {_fmt(r['profit_factor_net'], 3)} "
            f"| {_fmt(r['expectancy_r_net'], 4)} "
            f"| {_fmt(r['max_drawdown_pct'], 3)} "
            f"| {r['exit_stop_hit']} | {r['exit_breakeven_rule']} "
            f"| {r['exit_trailing_rule']} | {r['exit_forced_segment']} |")
    parts += [
        "",
        "Комментарий к таблице намеренно НЕ содержит утверждений вида «лучший "
        "вариант»: сравнение конфигураций — описательное (раздел 9 ТЗ); выбор "
        "по максимальной доходности OOS запрещён.",
        "",
        "## Исключения",
        "",
    ]
    agg = aggregate_exclusions(
        [e for seg in SEGMENTS for e in excl_by.get(("COMMON", seg), [])] +
        [e for (cid, seg), lst in excl_by.items() if cid != "COMMON" for e in lst])
    reason_totals: Dict[str, int] = {}
    for r in agg:
        reason_totals[r["reason_code"]] = reason_totals.get(r["reason_code"], 0) + int(r["count"])
    if reason_totals:
        for code, n in sorted(reason_totals.items(), key=lambda kv: -kv[1]):
            parts.append(f"- {REASON_LABELS.get(code, code)}: {n}")
        parts.append("")
        parts.append("Детали — exclusions.csv (combo-независимые причины "
                     "агрегированы как COMMON; пропуски из-за открытой позиции "
                     "агрегированы по комбинации и тикеру).")
    else:
        parts.append("- исключённых событий нет.")
    parts += ["", "## Диагностика исполнения", ""]
    diag_totals = {
        "ambiguous_same_bar_update_exits": sum(d.ambiguous_same_bar_update_exits
                                               for d in diagnostics.values()),
        "stop_gap_open_exits": sum(d.stop_gap_open_exits for d in diagnostics.values()),
        "forced_segment_exits": sum(d.forced_segment_exits for d in diagnostics.values()),
        "forced_data_exits": sum(d.forced_data_exits for d in diagnostics.values()),
        "be_activations": sum(d.be_activations for d in diagnostics.values()),
        "trail_activations": sum(d.trail_activations for d in diagnostics.values()),
    }
    for k, v in diag_totals.items():
        parts.append(f"- {k}: {v}")
    parts += [
        "",
        "`ambiguous_same_bar_update_exits` — число баров, где стоп одновременно "
        "обновлялся (BE/Trailing) и достигался: порядок событий внутри бара "
        "невосстановим по OHLC, применено консервативное правило (выход), "
        "случаи не скрыты.",
        "",
        "## Ограничения",
        "",
        "- Метрики описательные: статистическая значимость НЕ оценивается "
        "(задача Stage 4.1 — форма распределений и поведение механик); "
        "утверждений о прибыльности нет.",
        "- Издержки — сценарные параметры; данные не содержат bid/ask, "
        "спред не выдаётся за фактический.",
        "- OHLC-исполнение не видит внутрибарную траекторию; все "
        "неоднозначности разрешены консервативно (худший допустимый сценарий).",
        "- Сделки не пересекают continuity_id, сессии и границы IS/VAL/OOS "
        "(домен — блок continuity_id × segment); позиция на конце блока "
        "закрывается принудительно с отдельной причиной.",
        "- Результаты по OOS — независимая оценка заранее зафиксированных "
        "конфигураций; никакой подбор по OOS не выполнялся.",
        "",
        "## Файлы отчёта",
        "",
        "- trade_results.csv — сделки (по одной строке на сделку);",
        "- experiment_summary.csv — метрики по (комбинация × сегмент);",
        "- parameter_comparison.csv — комбинации с ключевыми метриками по сегментам;",
        "- segment_comparison.csv — комбинации × тикеры по сегментам;",
        "- exclusions.csv — исключённые события и причины;",
        "- execution_diagnostics.csv — счётчики консервативного исполнения;",
        "- trade_mechanics_metadata.json, config_snapshot.json, input_hashes.json.",
        "",
    ]
    (target / "trade_mechanics_report.md").write_text(
        "\n".join(parts), encoding="utf-8")
