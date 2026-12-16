"""Stage 3: статистическая устойчивость найденных событий (RESEARCH ONLY).

Читает СУЩЕСТВУЮЩИЙ отчёт Stage 2 (outcomes.csv, config_snapshot.json,
run_metadata.json, input_hashes.json) и оценивает устойчивость уже найденных
событий. Pipeline Stage 2 повторно не запускается, исходные OHLCV не читаются,
не изменяет Stage 2, не ищет торговую стратегию и не оптимизирует параметры.

Метод (зафиксирован, параметры — в config/robustness_settings.json):

1. Первичная выборка: segment == 'oos', горизонт H<primary_horizon>,
   window_complete_h{H} == True, fwd_ret_h{H} не NaN. IS/Validation — только
   описательное сравнение (temporal_stability), без выбора порогов.
2. study_return: up -> +fwd_ret_h{H}; down -> -fwd_ret_h{H};
   neutral -> fwd_ret_h{H} (анализируется отдельно, continuation/reversal
   для neutral не рассчитываются). Положительный study_return — движение
   в направлении события.
3. Группы: ticker x event_type x direction x segment. Инструменты не
   объединяются: каждый тикер — отдельная единица анализа.
4. Неопределённость: Moving Block Bootstrap (MBB) по торговым датам
   (Europe/Moscow дата события):
     * временная последовательность группы — хронологически
       отсортированные уникальные даты с событиями этой группы;
     * блок — block_length_days последовательных элементов этой
       последовательности; число блоков на репликацию b = ceil(n_dates / L);
     * старты блоков выбираются равномерно с возвращением из
       1..n_dates-L+1; выбранная последовательность дат обрезается до
       n_dates (стандартный MBB);
     * ВСЕ события выбранной даты переносятся вместе; события одной даты
       не перемешиваются независимо;
     * bootstrap выполняется отдельно по каждому тикеру и группе и только
       внутри сегмента группы -> пересечение границ IS/Validation/OOS
       невозможно по построению;
     * IID-bootstrap по строкам не используется.
5. CI 95%: перцентильный метод по репликациям
   [Q_0.025(r), Q_0.975(r)] (без поправки на смещение — ограничение).
6. p-value: из центрированного bootstrap-распределения.
   r_b — средние репликаций (b = 1..B), r_hat — наблюдаемое среднее группы,
   z_b = r_b - mean_b(r) — центрированное распределение (шум вокруг нуля
   при H0: средний эффект = 0). Двусторонний p — дважды МЕНЬШИЙ хвост
   центрированного распределения за наблюдаемым значением:
     при r_hat > 0: p = min(1, 2 * (1 + #{z_b >=  r_hat}) / (B + 1))
     при r_hat < 0: p = min(1, 2 * (1 + #{z_b <=  r_hat}) / (B + 1))
     при r_hat == 0: p = 1 (нулевой эффект не отвергается).
   Поправка на конечное число репликаций — схема «+1» (add-one,
   Davison & Hinkley): минимальный двусторонний p = 2/(B+1) (при B=2000 —
   0.000999), p никогда не равен нулю.
7. Множественные проверки: Benjamini-Hochberg FDR по семейству всех
   ДОПУСТИМЫХ (достаточных) первичных OOS-групп на H10;
   q_i = min_{j>=i} ( m * p_(j) / j ) по возрастанию p, обрезается до 1.
   Недостаточные группы в семейство не включаются (причина — в warnings).
8. Статусы (не торговые сигналы): INSUFFICIENT_DATA, NOT_SIGNIFICANT,
   OOS_EFFECT_POSITIVE, OOS_EFFECT_NEGATIVE, CROSS_INSTRUMENT_INCONSISTENT,
   TEMPORAL_INSTABILITY. Приоритет присвоения задокументирован в
   _group_status.

Совместимость: Python 3.11, Windows 10; без сети, брокеров и торговых
объектов; CSV-only.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

STAGE3_VERSION = "stage3-1.0.0"
LAB_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_INPUT_FILES = ["outcomes.csv", "config_snapshot.json",
                        "run_metadata.json", "input_hashes.json"]
SEGMENTS = ("is", "val", "oos")
PRIMARY_SEGMENT = "oos"
DIRECTIONAL = ("up", "down")
ALL_DIRECTIONS = ("up", "down", "neutral")
# Подписи методов для bootstrap_results.csv (фиксируются в отчёте).
MBB_METHOD = "moving_block_bootstrap_dates"
CI_METHOD = "percentile"
PVALUE_METHOD = "centered_shift_add_one_two_sided"

DEFAULT_CONFIG: Dict[str, Any] = {
    "bootstrap_replicates": 2000,
    "block_length_days": 5,
    "random_seed": 42,
    "confidence_level": 0.95,
    "fdr_level": 0.05,
    # Достаточность группы: иначе INSUFFICIENT_DATA (не IID-замена).
    "min_events_for_stats": 10,          # минимум полных событий в группе
    "min_unique_dates_for_bootstrap": 15,  # >= 3 длин блока независимых дат
    "primary_horizon": 10,               # fallback, если нет в config_snapshot
}


class RobustnessError(Exception):
    """Некорректный вход Stage 3 (нет файлов/колонок отчёта Stage 2)."""


# ---------------------------------------------------------------- утилиты

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_robustness_config(path: Optional[Path]) -> Dict[str, Any]:
    """Конфигурация Stage 3: DEFAULT_CONFIG + переопределения из JSON-файла."""
    cfg = dict(DEFAULT_CONFIG)
    if path is not None:
        path = Path(path)
        if not path.exists():
            raise RobustnessError(f"конфиг Stage 3 не найден: {path}")
        user = json.loads(path.read_text(encoding="utf-8"))
        unknown = sorted(k for k in user
                         if not str(k).startswith("_") and k not in DEFAULT_CONFIG)
        if unknown:
            raise RobustnessError(
                f"неизвестные ключи конфига Stage 3: {', '.join(unknown)}")
        for key, value in user.items():
            if not str(key).startswith("_") and value is not None:
                cfg[key] = value
    ints = ("bootstrap_replicates", "block_length_days", "random_seed",
            "min_events_for_stats", "min_unique_dates_for_bootstrap",
            "primary_horizon")
    for key in ints:
        cfg[key] = int(cfg[key])
    for key in ("confidence_level", "fdr_level"):
        cfg[key] = float(cfg[key])
    if cfg["block_length_days"] < 1:
        raise RobustnessError("block_length_days должен быть >= 1")
    if not 0.0 < cfg["confidence_level"] < 1.0:
        raise RobustnessError("confidence_level должен быть в (0, 1)")
    if not 0.0 < cfg["fdr_level"] < 1.0:
        raise RobustnessError("fdr_level должен быть в (0, 1)")
    if cfg["bootstrap_replicates"] < 1:
        raise RobustnessError("bootstrap_replicates должен быть >= 1")
    return cfg


def load_stage2_inputs(report_dir: Path, cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Читает отчёт Stage 2 ОДИН раз, только необходимые колонки (память).

    Возвращает (events, meta): events — полный набор строк outcomes со
    study_return и торговой датой; meta — снимки метаданных и SHA256 входов.
    """
    report_dir = Path(report_dir)
    missing = [f for f in REQUIRED_INPUT_FILES if not (report_dir / f).exists()]
    if missing:
        raise RobustnessError(
            f"{report_dir}: нет файлов отчёта Stage 2: {', '.join(missing)}")

    horizon = cfg["primary_horizon"]
    ret_col = f"fwd_ret_h{horizon}"
    win_col = f"window_complete_h{horizon}"

    try:
        meta = {
            "config_snapshot": json.loads((report_dir / "config_snapshot.json")
                                          .read_text(encoding="utf-8")),
            "run_metadata": json.loads((report_dir / "run_metadata.json")
                                       .read_text(encoding="utf-8")),
        }
    except json.JSONDecodeError as exc:
        raise RobustnessError(f"{report_dir}: снимок JSON не читается: {exc}") from exc

    snapshot_horizon = (meta["config_snapshot"].get("settings", {})
                        .get("event_study", {}).get("primary_horizon"))
    horizon_notes: List[str] = []
    if snapshot_horizon is None:
        horizon_notes.append(
            f"primary_horizon нет в config_snapshot — используется {horizon} из конфига Stage 3")
    else:
        horizon = int(snapshot_horizon)
        cfg["primary_horizon"] = horizon
    ret_col = f"fwd_ret_h{horizon}"
    win_col = f"window_complete_h{horizon}"

    needed = ["timestamp", "ticker", "event_type", "direction", "segment",
              ret_col, win_col]
    # чтение один раз, только нужные колонки (не весь 127-колоночный файл)
    outcomes = pd.read_csv(report_dir / "outcomes.csv",
                           usecols=lambda c: c in needed, dtype=str)
    absent = [c for c in needed if c not in outcomes.columns]
    if absent:
        raise RobustnessError(
            f"{report_dir}/outcomes.csv: нет колонок: {', '.join(absent)}; "
            f"отчёт не соответствует горизонту H{horizon}")

    events = outcomes.copy()
    events[ret_col] = pd.to_numeric(events[ret_col], errors="coerce")
    events[win_col] = events[win_col].map(
        lambda v: str(v).strip().lower() in ("true", "1", "yes"))
    ts = pd.to_datetime(events["timestamp"], format="mixed", errors="coerce")
    if getattr(ts.dtype, "tz", None) is None:
        # naive метки в outcomes Stage 2 не ожидаются: считаем их Moscow
        horizon_notes.append("timestamps в outcomes.csv naive — интерпретированы как Europe/Moscow")
        ts = ts.dt.tz_localize("Europe/Moscow")
    else:
        ts = ts.dt.tz_convert("Europe/Moscow")
    events["timestamp"] = ts
    events["trade_date"] = ts.dt.date
    events["segment"] = events["segment"].str.strip().str.lower()
    events["direction"] = events["direction"].str.strip().str.lower()
    events["ticker"] = events["ticker"].str.strip().str.upper()
    events["event_type"] = events["event_type"].str.strip()

    bad_seg = sorted(set(events["segment"]) - set(SEGMENTS))
    if bad_seg:
        horizon_notes.append(f"неизвестные segment отброшены: {', '.join(bad_seg)}")
        events = events[events["segment"].isin(SEGMENTS)]
    bad_dir = sorted(set(events["direction"]) - set(ALL_DIRECTIONS))
    if bad_dir:
        horizon_notes.append(f"неизвестные direction отброшены: {', '.join(bad_dir)}")
        events = events[events["direction"].isin(ALL_DIRECTIONS)]

    # study_return: signed return (up: +fwd, down: -fwd, neutral: fwd)
    fwd = events[ret_col].to_numpy(dtype=float)
    direction = events["direction"].to_numpy()
    sign = np.where(direction == "down", -1.0, 1.0)  # up и neutral: +1
    events["study_return"] = sign * fwd

    meta["horizon"] = horizon
    meta["ret_col"] = ret_col
    meta["win_col"] = win_col
    meta["horizon_notes"] = horizon_notes
    meta["source_report_dir"] = str(report_dir)
    meta["source_experiment_id"] = str(meta["run_metadata"].get("experiment_id")
                                       or report_dir.name)
    meta["input_sha256"] = {f: sha256_file(report_dir / f)
                            for f in REQUIRED_INPUT_FILES}
    meta["outcomes_rows"] = int(len(events))
    return events, meta


# ------------------------------------------------------- описательные метки

def _sign(x: float) -> str:
    if not np.isfinite(x) or x == 0:
        return "0"
    return "+" if x > 0 else "-"


def descriptive_stats(sub: pd.DataFrame) -> Dict[str, Any]:
    """Описательные метрики группы (полные события, H<primary>)."""
    sr = sub["study_return"].to_numpy(dtype=float)
    per_date = sub.groupby("trade_date")["study_return"].mean()
    directional = sub["direction"].isin(DIRECTIONAL).all()
    stats = {
        "n_events": int(len(sub)),
        "n_dates": int(sub["trade_date"].nunique()),
        "mean_study_return": float(np.mean(sr)) if len(sr) else float("nan"),
        "median_study_return": float(np.median(sr)) if len(sr) else float("nan"),
        "std_study_return": float(np.std(sr, ddof=1)) if len(sr) > 1 else float("nan"),
        "positive_rate": float(np.mean(sr > 0)) if len(sr) else float("nan"),
        "negative_rate": float(np.mean(sr < 0)) if len(sr) else float("nan"),
        "mean_by_date": float(per_date.mean()) if len(per_date) else float("nan"),
    }
    if directional:
        stats["continuation_rate"] = float(np.mean(sr > 0)) if len(sr) else float("nan")
        stats["reversal_rate"] = float(np.mean(sr < 0)) if len(sr) else float("nan")
    else:
        # neutral: continuation/reversal не рассчитываются (NaN в CSV)
        stats["continuation_rate"] = float("nan")
        stats["reversal_rate"] = float("nan")
    return stats


def sufficiency(n_events: int, n_dates: int, cfg: Dict[str, Any]) -> Optional[str]:
    """Причина недостаточности группы или None, если группа допустима."""
    if n_events < cfg["min_events_for_stats"]:
        return f"events<{cfg['min_events_for_stats']} ({n_events})"
    if n_dates < cfg["min_unique_dates_for_bootstrap"]:
        return f"dates<{cfg['min_unique_dates_for_bootstrap']} ({n_dates})"
    return None


# ------------------------------------------------- Moving Block Bootstrap

def mbb_bootstrap_means(per_date: Dict[Any, np.ndarray], block_length: int,
                        n_replicates: int, rng: np.random.Generator,
                        return_indices: bool = False):
    """MBB по датам: средние репликаций (и выбранные индексы дат, опционально).

    per_date — {дата: массив study_return всех событий даты} в
    хронологическом порядке ключей. Блоки — block_length подряд идущих
    элементов; выборка с возвращением; обрезка до n дат. Все события даты
    переносятся вместе (единица ресэмплинга — дата, не строка).
    """
    dates = list(per_date.keys())
    n = len(dates)
    if n < block_length:
        raise RobustnessError(
            f"MBB невозможен: дат ({n}) меньше длины блока ({block_length})")
    counts = np.array([len(v) for v in per_date.values()], dtype=np.int64)
    values = np.concatenate([np.asarray(v, dtype=float) for v in per_date.values()])
    offsets = np.concatenate(([0], np.cumsum(counts)))
    n_blocks = int(math.ceil(n / block_length))
    starts = rng.integers(0, n - block_length + 1, size=(n_replicates, n_blocks))
    arange_block = np.arange(block_length)
    means = np.empty(n_replicates, dtype=float)
    picked_all: List[np.ndarray] = []
    for i in range(n_replicates):
        s = starts[i]
        idx = np.concatenate([s[b] + arange_block
                              for b in range(n_blocks)])[:n]
        lens = counts[idx]
        total = int(lens.sum())
        bases = np.repeat(offsets[idx] - np.concatenate(
            ([0], np.cumsum(lens)[:-1])), lens)
        vals = values[bases + np.arange(total)]
        means[i] = float(vals.mean()) if total else float("nan")
        if return_indices:
            picked_all.append(idx)
    return (means, picked_all) if return_indices else means


def bootstrap_pvalue(replicate_means: np.ndarray, observed_mean: float) -> float:
    """Двусторонний p из центрированного bootstrap-распределения (см. докстринг модуля).

    Меньший хвост центрированного шума за наблюдаемым значением, умноженный
    на 2 (двусторонняя гипотеза), с add-one поправкой на конечное B.
    """
    r = np.asarray(replicate_means, dtype=float)
    r = r[np.isfinite(r)]
    b = len(r)
    if b == 0:
        return float("nan")
    if observed_mean == 0 or not np.isfinite(observed_mean):
        return 1.0
    centered = r - r.mean()
    tail = (int(np.sum(centered >= observed_mean)) if observed_mean > 0
            else int(np.sum(centered <= observed_mean)))
    return float(min(1.0, 2.0 * (1.0 + tail) / (b + 1.0)))


def percentile_ci(replicate_means: np.ndarray, confidence_level: float) -> Tuple[float, float]:
    """Перцентильный CI по репликациям."""
    r = np.asarray(replicate_means, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return (float("nan"), float("nan"))
    alpha = (1.0 - confidence_level) / 2.0
    return (float(np.quantile(r, alpha)), float(np.quantile(r, 1.0 - alpha)))


def bootstrap_group(per_date: Dict[Any, np.ndarray], observed_mean: float,
                    cfg: Dict[str, Any], group_ordinal: int) -> Dict[str, Any]:
    """Полный bootstrap одной группы: детерминированный seed [seed, ordinal]."""
    rng = np.random.default_rng([cfg["random_seed"], group_ordinal])
    reps = mbb_bootstrap_means(per_date, cfg["block_length_days"],
                               cfg["bootstrap_replicates"], rng)
    ci_low, ci_high = percentile_ci(reps, cfg["confidence_level"])
    return {
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": bootstrap_pvalue(reps, observed_mean),
        "replicates": int(cfg["bootstrap_replicates"]),
        "block_length_days": int(cfg["block_length_days"]),
        "random_seed": int(cfg["random_seed"]),
        "replicate_means": reps,
    }


# ------------------------------------------------------- Benjamini-Hochberg

def benjamini_hochberg(pvalues: List[float]) -> np.ndarray:
    """BH q-values: q_(i) = min_{j>=i} ( m*p_(j)/j ), обрезка до 1."""
    p = np.asarray(list(pvalues), dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    q_ranked = ranked * m / np.arange(1, m + 1, dtype=float)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.minimum(q_ranked, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q_ranked
    return out


# ------------------------------------------------------------- orchestrator

def _fmt(x: Any, nd: int = 6) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    return f"{float(x):.{nd}f}"


def _group_status(row: Dict[str, Any], cross_verdict: str,
                  temporal_inconsistent: bool) -> str:
    """Приоритет статусов: INSUFFICIENT_DATA > NOT_SIGNIFICANT >
    CROSS_INSTRUMENT_INCONSISTENT > TEMPORAL_INSTABILITY > OOS_EFFECT_*."""
    if row["sufficiency_status"] == "INSUFFICIENT_DATA":
        return "INSUFFICIENT_DATA"
    if not row["fdr_passed"]:
        return "NOT_SIGNIFICANT"
    if cross_verdict == "inconsistent_sign":
        return "CROSS_INSTRUMENT_INCONSISTENT"
    if temporal_inconsistent:
        return "TEMPORAL_INSTABILITY"
    return ("OOS_EFFECT_POSITIVE"
            if row["mean_study_return"] > 0 else "OOS_EFFECT_NEGATIVE")


def analyze_report(report_dir: Path, cfg: Optional[Dict[str, Any]] = None,
                   config_path: Optional[Path] = None,
                   output_root: Optional[Path] = None,
                   overwrite: bool = False,
                   lab_root: Optional[Path] = None) -> Dict[str, Any]:
    """Полный Stage 3 анализ отчёта Stage 2 + запись файлов (без перезаписи).

    Если целевой каталог существует, новый запуск пишется в <id>_r2, _r3…
    (защита от перезаписи); явное перезапись — только overwrite=True.
    """
    started = time.time()
    cfg = dict(cfg or load_robustness_config(config_path))
    lab_root = Path(lab_root) if lab_root else LAB_ROOT
    events, meta = load_stage2_inputs(report_dir, cfg)
    horizon = meta["horizon"]
    ret_col = meta["ret_col"]

    warnings_lines: List[str] = list(meta["horizon_notes"])
    exp_id = meta["source_experiment_id"]
    if exp_id != Path(report_dir).name:
        warnings_lines.append(
            f"experiment_id в run_metadata ({exp_id}) не совпадает с именем "
            f"каталога отчёта ({Path(report_dir).name}); используется {exp_id}")

    # ------------------------------------------------ полные события H{horizon}
    complete = events[events[meta["win_col"]] & events["study_return"].notna()].copy()

    # ------------------------------------------- группы и описательные метрики
    group_keys = sorted({(t, e, d, s) for t, e, d, s in
                         complete[["ticker", "event_type", "direction", "segment"]]
                         .itertuples(index=False, name=None)})
    if not group_keys:
        raise RobustnessError(
            f"{report_dir}: в outcomes.csv нет полных событий на H{horizon} "
            f"({meta['win_col']}=True и {ret_col} не NaN) — анализ невозможен")
    rows: List[Dict[str, Any]] = []
    for key in group_keys:
        ticker, event_type, direction, segment = key
        sub = complete[(complete["ticker"] == ticker)
                       & (complete["event_type"] == event_type)
                       & (complete["direction"] == direction)
                       & (complete["segment"] == segment)]
        stats = descriptive_stats(sub)
        reason = sufficiency(stats["n_events"], stats["n_dates"], cfg)
        rows.append({
            "ticker": ticker, "event_type": event_type, "direction": direction,
            "segment": segment, **stats,
            "sufficiency_status": "INSUFFICIENT_DATA" if reason else "OK",
            "exclusion_reason": reason or "",
        })

    by_event = pd.DataFrame(rows)

    # --------------------------------- bootstrap: только первичные OOS-группы
    oos = by_event[by_event["segment"] == PRIMARY_SEGMENT].copy()
    oos = oos.sort_values(["ticker", "event_type", "direction"]).reset_index(drop=True)
    bootstrap_rows: List[Dict[str, Any]] = []
    for ordinal, row in oos.iterrows():
        key = (row["ticker"], row["event_type"], row["direction"])
        sub = complete[(complete["ticker"] == row["ticker"])
                       & (complete["event_type"] == row["event_type"])
                       & (complete["direction"] == row["direction"])
                       & (complete["segment"] == PRIMARY_SEGMENT)]
        if row["sufficiency_status"] != "OK":
            bootstrap_rows.append({
                "ticker": row["ticker"], "event_type": row["event_type"],
                "direction": row["direction"], "segment": PRIMARY_SEGMENT,
                "n_events": row["n_events"], "n_dates": row["n_dates"],
                "mean_study_return": row["mean_study_return"],
                "ci_low": float("nan"), "ci_high": float("nan"),
                "confidence_level": cfg["confidence_level"],
                "p_value": float("nan"),
                "replicates": 0, "block_length_days": cfg["block_length_days"],
                "random_seed": cfg["random_seed"],
                "sufficiency_status": "INSUFFICIENT_DATA", "exclusion_reason": row["exclusion_reason"],
            })
            continue
        per_date = {d: g["study_return"].to_numpy(dtype=float)
                    for d, g in sub.groupby("trade_date", sort=True)}
        bs = bootstrap_group(per_date, row["mean_study_return"], cfg, ordinal)
        bootstrap_rows.append({
            "ticker": row["ticker"], "event_type": row["event_type"],
            "direction": row["direction"], "segment": PRIMARY_SEGMENT,
            "n_events": row["n_events"], "n_dates": row["n_dates"],
            "mean_study_return": row["mean_study_return"],
            "ci_low": bs["ci_low"], "ci_high": bs["ci_high"],
            "confidence_level": cfg["confidence_level"],
            "p_value": bs["p_value"],
            "replicates": bs["replicates"],
            "block_length_days": bs["block_length_days"],
            "random_seed": bs["random_seed"],
            "sufficiency_status": "OK", "exclusion_reason": "",
        })

    bootstrap_df = pd.DataFrame(bootstrap_rows, columns=[
        "ticker", "event_type", "direction", "segment", "n_events", "n_dates",
        "mean_study_return", "ci_low", "ci_high", "confidence_level",
        "p_value", "replicates", "block_length_days", "random_seed",
        "sufficiency_status", "exclusion_reason"])
    # bootstrap-поля переносятся в by_event для первичных OOS-строк
    # (iterrows возвращает копию строки, поэтому переносим через merge)
    bs_cols = bootstrap_df[["ticker", "event_type", "direction",
                            "ci_low", "ci_high", "p_value",
                            "replicates", "block_length_days"]]
    by_event = by_event.merge(bs_cols, on=["ticker", "event_type", "direction"],
                              how="left")
    non_oos = by_event["segment"] != PRIMARY_SEGMENT
    by_event.loc[non_oos, ["ci_low", "ci_high", "p_value",
                           "replicates", "block_length_days"]] = float("nan")
    bs_index = {(r["ticker"], r["event_type"], r["direction"]): r
                for r in bootstrap_rows}

    # ------------------------------------------------------------- BH FDR
    family = oos[oos["sufficiency_status"] == "OK"].copy()
    pvals = [float(bs_index[(r["ticker"], r["event_type"], r["direction"])]["p_value"])
             for _, r in family.iterrows()]
    qvals = benjamini_hochberg(pvals)
    fdr_rows: List[Dict[str, Any]] = []
    for (_, r), p, q in zip(family.iterrows(), pvals, qvals):
        fdr_rows.append({
            "ticker": r["ticker"], "event_type": r["event_type"],
            "direction": r["direction"], "segment": PRIMARY_SEGMENT,
            "raw_p_value": p, "q_value_bh": float(q),
            "fdr_level": cfg["fdr_level"],
            "fdr_passed": bool(q <= cfg["fdr_level"]),
            "included": True, "exclusion_reason": "",
        })
    for _, r in oos[oos["sufficiency_status"] != "OK"].iterrows():
        fdr_rows.append({
            "ticker": r["ticker"], "event_type": r["event_type"],
            "direction": r["direction"], "segment": PRIMARY_SEGMENT,
            "raw_p_value": float("nan"), "q_value_bh": float("nan"),
            "fdr_level": cfg["fdr_level"], "fdr_passed": False,
            "included": False, "exclusion_reason": r["exclusion_reason"],
        })
    fdr_df = pd.DataFrame(fdr_rows, columns=[
        "ticker", "event_type", "direction", "segment", "raw_p_value",
        "q_value_bh", "fdr_level", "fdr_passed", "included", "exclusion_reason"])
    q_index = {(r["ticker"], r["event_type"], r["direction"]):
               (bool(r["fdr_passed"]), float(r["q_value_bh"]))
               for _, r in fdr_df.iterrows()}

    # --------------------------------------- межинструментальная устойчивость
    cross_rows: List[Dict[str, Any]] = []
    cross_verdict_index: Dict[Tuple[str, str], str] = {}
    for (event_type, direction), grp in by_event[by_event["segment"] == PRIMARY_SEGMENT] \
            .groupby(["event_type", "direction"]):
        insuf = grp[grp["sufficiency_status"] == "INSUFFICIENT_DATA"]
        ok = grp[grp["sufficiency_status"] == "OK"]
        tickers_pos = sorted(ok.loc[ok["mean_study_return"] > 0, "ticker"])
        tickers_neg = sorted(ok.loc[ok["mean_study_return"] < 0, "ticker"])
        tickers_zero = sorted(ok.loc[ok["mean_study_return"] == 0, "ticker"])
        fdr_passed_n = int(sum(q_index[(r["ticker"], event_type, direction)][0]
                               for _, r in ok.iterrows()))
        if len(ok) < 2:
            verdict = "insufficient_coverage" if len(ok) <= 1 and len(insuf) else "single_instrument"
        elif tickers_pos and tickers_neg:
            verdict = "inconsistent_sign"
        elif tickers_zero and (tickers_pos or tickers_neg):
            verdict = "mixed_with_zero"
        else:
            verdict = "consistent_sign"
        cross_verdict_index[(event_type, direction)] = verdict
        cross_rows.append({
            "event_type": event_type, "direction": direction,
            "instruments_total": int(len(grp)),
            "instruments_with_data": int(len(ok)),
            "instruments_positive_mean": len(tickers_pos),
            "instruments_negative_mean": len(tickers_neg),
            "instruments_zero_mean": len(tickers_zero),
            "instruments_fdr_passed": fdr_passed_n,
            "instruments_insufficient": int(len(insuf)),
            "sign_consistent": bool(len(ok) >= 2 and not (tickers_pos and tickers_neg)
                                    and not tickers_zero),
            "majority_sign": ("+" if len(tickers_pos) > len(tickers_neg)
                              else ("-" if len(tickers_neg) > len(tickers_pos) else "0")),
            "verdict": verdict,
            "tickers_positive": ", ".join(tickers_pos),
            "tickers_negative": ", ".join(tickers_neg),
            "tickers_zero_mean": ", ".join(tickers_zero),
            "tickers_insufficient": ", ".join(sorted(insuf["ticker"])),
        })
    cross_df = pd.DataFrame(cross_rows, columns=[
        "event_type", "direction", "instruments_total", "instruments_with_data",
        "instruments_positive_mean", "instruments_negative_mean",
        "instruments_zero_mean", "instruments_fdr_passed",
        "instruments_insufficient", "sign_consistent", "majority_sign",
        "verdict", "tickers_positive", "tickers_negative", "tickers_zero_mean",
        "tickers_insufficient"]).sort_values(["event_type", "direction"])

    # ------------------------------------------------- временная устойчивость
    temporal_rows: List[Dict[str, Any]] = []
    for (ticker, event_type, direction), grp in by_event.groupby(
            ["ticker", "event_type", "direction"]):
        seg_stats = {r["segment"]: r for _, r in grp.iterrows()}
        oos_row = seg_stats.get(PRIMARY_SEGMENT)
        oos_ok = oos_row is not None and oos_row["sufficiency_status"] == "OK"
        signs, comparable = {}, []
        for seg in SEGMENTS:
            r = seg_stats.get(seg)
            if r is not None and r["sufficiency_status"] == "OK" \
                    and r["n_events"] >= cfg["min_events_for_stats"]:
                signs[seg] = _sign(r["mean_study_return"])
                comparable.append(seg)
        sign_consistent = (len(signs) == len(SEGMENTS)
                           and len(set(signs.values())) == 1)
        sign_changed = bool(oos_ok and signs.get("oos") not in (None, "0")
                            and any(seg != PRIMARY_SEGMENT and seg in signs
                                    and signs[seg] not in ("0", signs["oos"])
                                    for seg in SEGMENTS))
        gaps = [abs(seg_stats[s]["mean_study_return"] - oos_row["mean_study_return"])
                for s in SEGMENTS
                if s != PRIMARY_SEGMENT and s in signs and oos_ok]
        for seg in SEGMENTS:
            r = seg_stats.get(seg)
            if r is None:
                continue
            temporal_rows.append({
                "ticker": ticker, "event_type": event_type,
                "direction": direction, "segment": seg,
                "n_events": r["n_events"], "n_dates": r["n_dates"],
                "mean_study_return": r["mean_study_return"],
                "median_study_return": r["median_study_return"],
                "positive_rate": r["positive_rate"],
                "continuation_rate": r["continuation_rate"],
                "reversal_rate": r["reversal_rate"],
                "sign_mean": _sign(r["mean_study_return"]),
                "sign_is": signs.get("is", "n/a"),
                "sign_val": signs.get("val", "n/a"),
                "sign_oos": signs.get("oos", "n/a"),
                "sign_consistent_across_segments": sign_consistent,
                "sign_changed_on_oos": sign_changed,
                "comparable_segments": ", ".join(comparable),
                "max_abs_mean_gap_vs_oos": max(gaps) if gaps else float("nan"),
            })
    temporal_df = pd.DataFrame(temporal_rows, columns=[
        "ticker", "event_type", "direction", "segment", "n_events", "n_dates",
        "mean_study_return", "median_study_return", "positive_rate",
        "continuation_rate", "reversal_rate", "sign_mean", "sign_is",
        "sign_val", "sign_oos", "sign_consistent_across_segments",
        "sign_changed_on_oos", "comparable_segments",
        "max_abs_mean_gap_vs_oos"]).sort_values(
        ["ticker", "event_type", "direction", "segment"])

    # ------------------------------------------------------------- статусы
    statuses: List[str] = []
    for _, r in by_event.iterrows():
        if r["segment"] != PRIMARY_SEGMENT:
            statuses.append("DESCRIPTIVE_ONLY")
            continue
        verdict = cross_verdict_index.get((r["event_type"], r["direction"]), "")
        tr = temporal_df[(temporal_df["ticker"] == r["ticker"])
                         & (temporal_df["event_type"] == r["event_type"])
                         & (temporal_df["direction"] == r["direction"])
                         & (temporal_df["segment"] == PRIMARY_SEGMENT)]
        temporal_inconsistent = bool(len(tr) and bool(tr.iloc[0]["sign_changed_on_oos"]))
        passed, _ = q_index.get((r["ticker"], r["event_type"], r["direction"]),
                                (False, float("nan")))
        statuses.append(_group_status({**r.to_dict(), "fdr_passed": passed},
                                      verdict, temporal_inconsistent))
    by_event["fdr_q_value"] = [q_index.get((r["ticker"], r["event_type"],
                                            r["direction"]), (False, float("nan")))[1]
                               if r["segment"] == PRIMARY_SEGMENT else float("nan")
                               for _, r in by_event.iterrows()]
    by_event["fdr_passed"] = [q_index.get((r["ticker"], r["event_type"],
                                           r["direction"]), (False, False))[0]
                              if r["segment"] == PRIMARY_SEGMENT else False
                              for _, r in by_event.iterrows()]
    by_event["status"] = statuses

    # ------------------------------------------------- выбор каталога вывода
    output_root = Path(output_root) if output_root else lab_root / "robustness_reports"
    output_root.mkdir(parents=True, exist_ok=True)
    target = output_root / exp_id
    notices: List[str] = []
    if target.exists() and not overwrite:
        n = 2
        while (output_root / f"{exp_id}_r{n}").exists():
            n += 1
        target = output_root / f"{exp_id}_r{n}"
        notices.append(
            f"каталог {exp_id} уже существует — результаты записаны в {target.name} "
            f"(защита от перезаписи; для явной перезаписи: --overwrite)")
    target.mkdir(parents=True, exist_ok=overwrite)

    n_family = int(len(family))
    n_passed = int(fdr_df["fdr_passed"].sum())
    n_insufficient = int((by_event[by_event["segment"] == PRIMARY_SEGMENT]
                          ["sufficiency_status"] == "INSUFFICIENT_DATA").sum())
    n_consistent = int((cross_df["verdict"] == "consistent_sign").sum())
    n_inconsistent = int((cross_df["verdict"] == "inconsistent_sign").sum())

    _write_outputs(target, cfg, meta, by_event, bootstrap_df, fdr_df,
                   cross_df, temporal_df, warnings_lines, horizon,
                   n_family, n_passed, n_insufficient, n_consistent,
                   n_inconsistent, started, ret_col, notices)

    return {
        "output_dir": target, "config": cfg, "meta": meta,
        "by_event": by_event, "bootstrap": bootstrap_df, "fdr": fdr_df,
        "cross": cross_df, "temporal": temporal_df,
        "n_family": n_family, "n_passed": n_passed,
        "n_insufficient": n_insufficient, "notices": notices,
        "renamed_from": exp_id if target.name != exp_id else None,
    }


def _write_outputs(target: Path, cfg: Dict[str, Any], meta: Dict[str, Any],
                   by_event: pd.DataFrame, bootstrap_df: pd.DataFrame,
                   fdr_df: pd.DataFrame, cross_df: pd.DataFrame,
                   temporal_df: pd.DataFrame, warnings_lines: List[str],
                   horizon: int, n_family: int, n_passed: int,
                   n_insufficient: int, n_consistent: int,
                   n_inconsistent: int, started: float, ret_col: str,
                   notices: List[str]) -> None:
    """Запись 8 файлов отчёта Stage 3 (UTF-8, LF — совместимо с Windows)."""
    exp_id = meta["source_experiment_id"]
    status_counts = by_event[by_event["segment"] == PRIMARY_SEGMENT]["status"] \
        .value_counts().to_dict()

    # CSV
    by_event.to_csv(target / "robustness_by_event.csv", index=False,
                    encoding="utf-8", lineterminator="\n")
    boot_out = bootstrap_df.copy()
    boot_out["method"] = MBB_METHOD
    boot_out["ci_method"] = CI_METHOD
    boot_out["pvalue_method"] = PVALUE_METHOD
    boot_out.to_csv(target / "bootstrap_results.csv", index=False,
                    encoding="utf-8", lineterminator="\n")
    fdr_df.to_csv(target / "fdr_results.csv", index=False,
                  encoding="utf-8", lineterminator="\n")
    cross_df.to_csv(target / "cross_instrument_stability.csv", index=False,
                    encoding="utf-8", lineterminator="\n")
    temporal_df.to_csv(target / "temporal_stability.csv", index=False,
                       encoding="utf-8", lineterminator="\n")

    # metadata
    metadata = {
        "stage3_version": STAGE3_VERSION,
        "source_experiment_id": exp_id,
        "source_report_dir": str(meta.get("source_report_dir", "")),
        "horizon": horizon,
        "ret_col": ret_col,
        "config": cfg,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "input_sha256": meta["input_sha256"],
        "outcomes_rows_read": meta["outcomes_rows"],
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - started, 2),
        "notices": notices,
        "groups_primary_oos": int((by_event["segment"] == PRIMARY_SEGMENT).sum()),
        "groups_fdr_family": n_family,
        "groups_fdr_passed": n_passed,
        "groups_insufficient": n_insufficient,
        "status_counts": {k: int(v) for k, v in sorted(status_counts.items())},
        "output_dir": target.name,
    }
    (target / "robustness_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # warnings.md
    warnings_md = ["# Предупреждения и ограничения Stage 3", ""]
    if warnings_lines:
        warnings_md += [f"- {w}" for w in warnings_lines] + [""]
    insuf = by_event[(by_event["segment"] == PRIMARY_SEGMENT)
                     & (by_event["sufficiency_status"] == "INSUFFICIENT_DATA")]
    if len(insuf):
        warnings_md += ["## Недостаточные группы (исключены из семейства FDR)", ""]
        for _, r in insuf.iterrows():
            warnings_md.append(
                f"- {r['ticker']} / {r['event_type']} / {r['direction']}: "
                f"{r['exclusion_reason']} — статистика не рассчитана, "
                f"IID-замена не использовалась")
        warnings_md.append("")
    warnings_md += [
        "## Ограничения метода",
        "",
        f"- CI — перцентильный (без поправки на смещение и ускорение); "
        f"уровень {cfg['confidence_level']}.",
        f"- p-value из центрированного bootstrap-распределения, схема add-one: "
        f"минимальный двусторонний p = 2/(B+1) = "
        f"{2.0 / (cfg['bootstrap_replicates'] + 1):.6f} при B="
        f"{cfg['bootstrap_replicates']}; p не бывает нулевым.",
        f"- MBB по торговым датам: последовательность — только даты с событиями "
        f"группы; блок {cfg['block_length_days']} дат; события одной даты "
        f"переносятся вместе; пересечение IS/Validation/OOS невозможно "
        f"(ресэмплинг внутри сегмента группы).",
        f"- Достаточность: >= {cfg['min_events_for_stats']} полных событий и "
        f">= {cfg['min_unique_dates_for_bootstrap']} уникальных дат "
        f"(>= 3 длин блока); иначе INSUFFICIENT_DATA без IID-замены.",
        "- BH FDR по всем допустимым первичным OOS-группам; IS/Validation "
        "не используются для сокращения семейства.",
        "- Описательные сравнения IS/Validation/OOS — диагностика, не отбор "
        "параметров. Статусы — исследовательские, не торговые сигналы.",
        "- Stage 2 не изменялся; pipeline повторно не запускался; сетевых "
        "обращений нет.",
        "",
    ]
    (target / "warnings.md").write_text("\n".join(warnings_md), encoding="utf-8")

    # -------------------------------------------------- robustness_report.md
    oos_sorted = by_event[by_event["segment"] == PRIMARY_SEGMENT] \
        .sort_values(["fdr_q_value", "ticker", "event_type", "direction"],
                     na_position="last")
    parts: List[str] = [
        "# Stage 3: анализ статистической устойчивости событий (RESEARCH ONLY)",
        "",
        f"Исходный отчёт Stage 2: experiment_id **{exp_id}**; "
        f"горизонт **H{horizon}** ({ret_col}); "
        f"seed {cfg['random_seed']}; B={cfg['bootstrap_replicates']}; "
        f"блок {cfg['block_length_days']} торговых дат.",
        "",
        f"Проверено групп (первичные OOS): **{int((by_event['segment'] == PRIMARY_SEGMENT).sum())}**; "
        f"в семействе FDR: **{n_family}**; прошло FDR<={cfg['fdr_level']}: **{n_passed}**; "
        f"недостаточных: **{n_insufficient}**.",
        "",
        "Статусы — исследовательские метки, НЕ торговые сигналы. Модуль не "
        "оптимизирует параметры и не ищет стратегию.",
        "",
        "## 1. Первичные группы OOS (H%d)" % horizon,
        "",
        "| тикер | событие | направление | n | дат | mean | median | %>0 | "
        "CI95 low | CI95 high | p | q(BH) | статус |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in oos_sorted.iterrows():
        parts.append(
            f"| {r['ticker']} | {r['event_type']} | {r['direction']} "
            f"| {r['n_events']} | {r['n_dates']} | {_fmt(r['mean_study_return'])} "
            f"| {_fmt(r['median_study_return'])} | {_fmt(r['positive_rate'], 3)} "
            f"| {_fmt(r['ci_low'])} | {_fmt(r['ci_high'])} "
            f"| {_fmt(r['p_value'], 4)} | {_fmt(r['fdr_q_value'], 4)} "
            f"| {r['status']} |")
    parts += [
        "",
        "Метод: MBB по датам (единица — торговая дата Europe/Moscow; все события "
        "даты вместе); CI — перцентильный; p — из центрированного "
        "bootstrap-распределения с add-one поправкой (минимальный p = "
        f"{2.0 / (cfg['bootstrap_replicates'] + 1):.6f}); BH FDR по "
        f"{n_family} допустимым группам.",
        "",
        "## 2. Межинструментальная устойчивость",
        "",
        "Инструменты не объединяются. Для каждого события: сколько тикеров "
        "показали положительный/отрицательный средний эффект и сколько прошли FDR.",
        "",
        "| событие | направление | тикеров с данными | + | - | прошло FDR | "
        "недостаточно | знак согласован | вердикт |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for _, r in cross_df.iterrows():
        parts.append(
            f"| {r['event_type']} | {r['direction']} | {r['instruments_with_data']} "
            f"| {r['instruments_positive_mean']} | {r['instruments_negative_mean']} "
            f"| {r['instruments_fdr_passed']} | {r['instruments_insufficient']} "
            f"| {'да' if r['sign_consistent'] else 'нет'} | {r['verdict']} |")
    parts += [
        "",
        f"Согласованность знака: consistent_sign — {n_consistent}; "
        f"inconsistent_sign — {n_inconsistent}. Событие не называется "
        "устойчивым на основании одного инструмента (verdict "
        "single_instrument/insufficient_coverage).",
        "",
        "## 3. Временная устойчивость (IS / Validation / OOS — описание)",
        "",
        "Диагностика без подбора параметров: сравнение знака среднего "
        "study_return по сегментам. Полные данные — temporal_stability.csv.",
        "",
    ]
    oos_temp = temporal_df[temporal_df["segment"] == PRIMARY_SEGMENT]
    n_temp_consistent = int(oos_temp["sign_consistent_across_segments"].sum())
    n_temp_changed = int(oos_temp["sign_changed_on_oos"].sum())
    parts += [
        f"- групп со сравнимыми IS/Val/OOS: {len(oos_temp)}; "
        f"знак одинаков во всех трёх сегментах: {n_temp_consistent}; "
        f"знак меняется на OOS относительно IS/Validation: {n_temp_changed}.",
        "",
        "## 4. Ограничения",
        "",
        "- Наблюдательные данные: ассоциации, не причинность; отсутствие "
        "статистической значимости не доказывает отсутствие эффекта.",
        "- CI перцентильный (без BCa); p-value гранулированы величиной "
        f"2/(B+1)={2.0 / (cfg['bootstrap_replicates'] + 1):.6f}.",
        "- MBB предполагает слабую зависимость за пределами блока "
        f"{cfg['block_length_days']} торговых дат; даты без событий не входят "
        "в последовательность.",
        "- Множественные проверки: BH контролирует FDR, не FWER.",
        "- IS/Validation использованы только описательно; пороги и детекторы "
        "Stage 2 не изменялись.",
        "",
        "## 5. Файлы отчёта",
        "",
        "- robustness_by_event.csv — все группы (все сегменты) с описательными "
        "метриками, bootstrap-полями (OOS) и статусами;",
        "- bootstrap_results.csv — CI, p-value, репликации, параметры;",
        "- fdr_results.csv — raw p и BH q (включая исключённые группы);",
        "- cross_instrument_stability.csv, temporal_stability.csv;",
        "- robustness_metadata.json — версии, параметры, seed, SHA256 входов;",
        "- warnings.md — ограничения и недостаточные выборки.",
        "",
    ]
    (target / "robustness_report.md").write_text(
        "\n".join(parts), encoding="utf-8")
