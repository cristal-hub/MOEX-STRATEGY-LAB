"""Stage 4: проверка входных данных и конфигурации (команда validate).

validate выполняет ВСЕ проверки готовности данных без проведения
экспериментов: снимок Stage 2, события, подготовка баров той же политикой,
сверка границ IS/VAL/OOS с разметкой Stage 2 (fail closed), конфигурация
Stage 4. По умолчанию — fail closed: любая проблема -> понятная ошибка.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .experiments import verify_grids
from .execution import CostModel
from .market_data import (load_stage2_report, prepare_market_data,
                          resolve_stage2_input_hashes)
from .models import TradeMechanicsError

DEFAULT_SETTINGS: Dict[str, Any] = {
    "data": {
        "raw_dir": "data/raw",
        "trade_mechanics_reports_dir": "trade_mechanics_reports",
    },
    "costs": {
        "commission_bps": 0.0,
        "slippage_bps": 0.0,
        "spread_mode": "zero",
        "spread_half_bps": 0.0,
    },
    "entry": {
        "model": "next_bar_open",
        "on_position_open": "skip",
    },
    "risk": {"atr_period_source": "stage2_snapshot_features_atr_period"},
    "event_policy": {
        "comment": "события Stage 2 — заранее определённые исследовательские триггеры; "
                   "детекторы и пороги Stage 2 не изменяются",
    },
    "random_seed": 42,
    "experiments_order": ["A", "B", "C", "D"],
}

ALLOWED_SETTING_KEYS = {"data", "costs", "entry", "risk", "event_policy",
                        "random_seed", "experiments_order", "_comment",
                        "_comment_costs", "_comment_entry"}


def load_stage4_settings(path: Path) -> Dict[str, Any]:
    """DEFAULT_SETTINGS + trade_mechanics_settings.json (fail closed на лишние ключи)."""
    import json
    cfg = json.loads(json.dumps(DEFAULT_SETTINGS))
    path = Path(path)
    if path.exists():
        user = json.loads(path.read_text(encoding="utf-8"))
        unknown = sorted(k for k in user if k not in ALLOWED_SETTING_KEYS)
        if unknown:
            raise TradeMechanicsError(
                f"неизвестные ключи конфигурации Stage 4: {', '.join(unknown)}")
        for key, value in user.items():
            if key.startswith("_"):
                continue
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    validate_stage4_config(cfg)
    return cfg


def validate_stage4_config(cfg: Dict[str, Any]) -> None:
    """Структурная проверка конфигурации Stage 4 (без данных)."""
    if str(cfg.get("entry", {}).get("model", "next_bar_open")) != "next_bar_open":
        raise TradeMechanicsError(
            "entry.model: в Stage 4.1 поддерживается только 'next_bar_open'")
    if str(cfg.get("entry", {}).get("on_position_open", "skip")) != "skip":
        raise TradeMechanicsError(
            "entry.on_position_open: поддерживается только 'skip' (вторая позиция "
            "по тикеру до закрытия первой запрещена)")
    order = cfg.get("experiments_order")
    if list(order or []) != ["A", "B", "C", "D"]:
        raise TradeMechanicsError(
            "experiments_order должен быть ['A', 'B', 'C', 'D'] (зафиксированный порядок)")
    costs = CostModel(
        commission_bps=cfg["costs"]["commission_bps"],
        slippage_bps=cfg["costs"]["slippage_bps"],
        spread_mode=cfg["costs"]["spread_mode"],
        spread_half_bps=cfg["costs"]["spread_half_bps"])
    try:
        costs.validate()
    except ValueError as exc:
        raise TradeMechanicsError(str(exc)) from exc
    seed = int(cfg.get("random_seed", 42))
    if seed < 0:
        raise TradeMechanicsError("random_seed должен быть >= 0")
    # сетки экспериментов — зафиксированы ТЗ, расхождение = ошибка кода/конфига
    verify_grids()


def validate_inputs(report_dir: Path, raw_dir: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Полная проверка готовности данных (без экспериментов). Возвращает сводку."""
    summary: Dict[str, Any] = {}
    stage2 = load_stage2_report(report_dir)
    summary["stage2_experiment_id"] = stage2["experiment_id"]
    summary["stage2_report_dir"] = str(stage2["report_dir"])
    ev = stage2["outcomes"]
    summary["events_rows"] = int(len(ev))
    if len(ev):
        dir_counts = ev["direction"].str.strip().str.lower().value_counts().to_dict()
        seg_counts = ev["segment"].str.strip().str.lower().value_counts().to_dict()
        summary["events_by_direction"] = {k: int(v) for k, v in dir_counts.items()}
        summary["events_by_segment"] = {k: int(v) for k, v in seg_counts.items()}
    else:
        raise TradeMechanicsError(
            f"{report_dir}/outcomes.csv: нет строк событий — Stage 4 нечего моделировать")

    bars, ctx = prepare_market_data(raw_dir, stage2)
    summary["tickers_with_bars"] = sorted(bars)
    summary["bars_per_ticker"] = {t: int(len(b.frame)) for t, b in bars.items()}
    summary["blocks_per_ticker"] = {t: len(b.block_ranges) for t, b in bars.items()}
    summary["period"] = {"start": str(ctx.period_start), "end": str(ctx.period_end)}
    summary["segment_boundaries"] = {"is_end": str(ctx.is_end), "val_end": str(ctx.val_end)}
    summary["data_origin"] = {t: b.data_origin for t, b in bars.items()}
    summary["stage2_input_sha256"] = resolve_stage2_input_hashes(report_dir)
    summary["source_protection"] = ctx.source_protection
    # fail closed только по проблемам РЕАЛЬНО используемых файлов (или общих):
    # предупреждения о проигнорированных демо-файлах (демо не анализируются,
    # приоритет реальных данных — политика Stage 2) шумом не считаются
    chosen_files = {b.source_file for b in bars.values()}
    relevant = []
    for l in ctx.load_log:
        if l.get("level") not in ("warning", "error"):
            continue
        if l.get("file") is None or l.get("file") in chosen_files:
            relevant.append(f"{l.get('ticker') or ''}: {l['message']}")
    summary["data_warnings"] = relevant
    if relevant:
        raise TradeMechanicsError(
            "подготовка данных выявила проблемы (fail closed): "
            + " | ".join(relevant[:5]))
    return summary
