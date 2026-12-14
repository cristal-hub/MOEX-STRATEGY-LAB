"""Загрузка и валидация конфигурации.

Все параметры исследования задаются через config/*.json; значения по умолчанию
хранятся здесь и служат "шаблоном", поверх которого накладывается файл
пользователя. Код не содержит зашитых тикеров.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(ValueError):
    """Ошибка конфигурации (структура или значения недопустимы)."""


def load_json_file(path: Path) -> Any:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл конфигурации не найден: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Рекурсивно накладывает override на base (словари сливаются, остальное заменяется)."""
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


DEFAULT_SETTINGS: Dict[str, Any] = {
    "data": {"raw_dir": "data/raw", "reports_dir": "reports", "glm_reports_dir": "glm_reports"},
    "validation": {
        "max_gap_factor": 3.0,
        "min_gap_minutes": 15,
        "max_examples": 20,
        "tz_match_threshold": 0.9,
        "tz_improvement_threshold": 0.15,
    },
    "features": {
        "atr_period": 14,
        "atr_method": "wilder",
        "atr_change_lag": 14,
        "hv_window": 50,
        "vol_ma_window": 20,
        "vol_max_window": 20,
        "atr_rank_window": 50,
        "ret_horizons": [1, 3, 6, 12],
        "local_extreme_window": 20,
        "peak_window": 20,
        "bars_per_day": 105,
        "annualization_days": 252,
    },
    "detectors": {
        "impulse": {"lookback": 3, "atr_mult": 2.0},
        "pullback": {"impulse_lookback": 3, "impulse_atr_mult": 2.0,
                     "recent_bars": 10, "depth_atr_mult": 0.5},
        "breakout": {"window": 20, "cooldown_bars": 0},
        "volatility_squeeze": {"window": 50, "percentile": 0.2, "cooldown_bars": 5},
        "volatility_expansion": {"window": 50, "percentile": 0.8, "cooldown_bars": 5},
        "high_volume": {"window": 20, "mult": 2.0, "cooldown_bars": 5},
        "directional_sequence": {"count": 5, "cooldown_bars": 0},
        "return_to_range": {"window": 20, "cooldown_bars": 1},
    },
    "event_study": {"horizons": [1, 2, 3, 5, 10, 20], "primary_horizon": 10},
    "segments": {"is": 0.6, "val": 0.2, "oos": 0.2},
    "statistics": {"min_sample_size": 30, "quantiles": [0.05, 0.25, 0.5, 0.75, 0.95]},
    "analysis": {
        "drop_exact_duplicates": True,
        "drop_error_rows": True,
        "exclude_ticker_on_conflicting_duplicates": True,
    },
    "export": {"float_digits": 6},
}


def _validate_settings(settings: Dict[str, Any]) -> None:
    seg = settings["segments"]
    total = seg["is"] + seg["val"] + seg["oos"]
    if abs(total - 1.0) > 1e-9:
        raise ConfigError(f"segments: доли IS+Val+OOS должны давать 1.0, получено {total}")
    if min(seg.values()) < 0:
        raise ConfigError("segments: доли не могут быть отрицательными")

    horizons = settings["event_study"]["horizons"]
    if not horizons or any((not isinstance(h, int)) or h <= 0 for h in horizons):
        raise ConfigError("event_study.horizons: нужен непустой список положительных целых")
    if list(horizons) != sorted(set(horizons)):
        raise ConfigError("event_study.horizons: должны быть уникальными и по возрастанию")
    primary = settings["event_study"]["primary_horizon"]
    if primary not in horizons:
        raise ConfigError("event_study.primary_horizon должен входить в horizons")

    if settings["features"]["atr_method"] not in ("wilder", "sma"):
        raise ConfigError("features.atr_method: допустимо 'wilder' или 'sma'")

    sq = settings["detectors"]["volatility_squeeze"]
    ex = settings["detectors"]["volatility_expansion"]
    for name, perc in (("volatility_squeeze", sq["percentile"]),
                       ("volatility_expansion", ex["percentile"])):
        if not 0 < perc < 1:
            raise ConfigError(f"detectors.{name}.percentile должен быть в (0, 1), получено {perc}")
    if settings["detectors"]["impulse"]["atr_mult"] <= 0:
        raise ConfigError("detectors.impulse.atr_mult должен быть > 0")
    if settings["statistics"]["min_sample_size"] < 1:
        raise ConfigError("statistics.min_sample_size должен быть >= 1")


def load_research_settings(config_dir: Path, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Настройки по умолчанию + config/research_settings.json + overrides (эксперимент)."""
    base = json.loads(json.dumps(DEFAULT_SETTINGS))  # глубокая копия
    path = Path(config_dir) / "research_settings.json"
    if path.exists():
        base = deep_merge(base, load_json_file(path))
    if overrides:
        base = deep_merge(base, overrides)
    _validate_settings(base)
    return base


def load_instruments(config_dir: Path) -> List[Dict[str, Any]]:
    """Список инструментов из config/instruments.json. Тикеры всегда upper-case."""
    path = Path(config_dir) / "instruments.json"
    raw = load_json_file(path)
    items = raw.get("instruments") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise ConfigError("config/instruments.json: ожидается непустой список 'instruments'")
    out: List[Dict[str, Any]] = []
    seen = set()
    for item in items:
        if not isinstance(item, dict) or "ticker" not in item:
            raise ConfigError("config/instruments.json: каждая запись должна содержать 'ticker'")
        ticker = str(item["ticker"]).strip().upper()
        if not ticker:
            raise ConfigError("config/instruments.json: пустой тикер")
        if ticker in seen:
            raise ConfigError(f"config/instruments.json: тикер {ticker} указан дважды")
        seen.add(ticker)
        entry = {k: v for k, v in item.items() if k != "ticker"}
        entry = {"ticker": ticker, **entry}
        out.append(entry)
    return out


def load_experiment(experiment_name: str) -> Dict[str, Any]:
    """Читает experiments/<name>.json: {"note": ..., "overrides": {...настройки...}}."""
    path = PROJECT_ROOT / "experiments" / f"{experiment_name}.json"
    raw = load_json_file(path)
    if not isinstance(raw, dict):
        raise ConfigError(f"experiment {experiment_name}: ожидается JSON-объект")
    overrides = raw.get("overrides", {})
    if not isinstance(overrides, dict):
        raise ConfigError(f"experiment {experiment_name}: 'overrides' должен быть объектом")
    return {"note": str(raw.get("note", "")), "overrides": overrides}
