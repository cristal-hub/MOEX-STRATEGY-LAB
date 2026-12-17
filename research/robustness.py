"""Stage 3: статистическая устойчивость найденных событий (RESEARCH ONLY).

Читает СУЩЕСТВУЮЩИЙ отчёт Stage 2 (outcomes.csv, config_snapshot.json,
run_metadata.json, input_hashes.json) и оценивает устойчивость уже найденных
событий. Pipeline Stage 2 повторно не запускается. В Stage 3.2 исходные OHLCV читаются
только read-only для построения календаря; признаки и события повторно не считаются.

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
     * в CLI Stage 3.2 для каждого ticker x segment строится календарь по
       датам реальных исходных 5m CSV после точной очистки и той же time_filter,
       что использовалась Stage 2; даты с барами без детекций включаются;
       границы IS/Validation/OOS повторяются из config_snapshot Stage 2;
       пересечение IS/Validation/OOS невозможно по построению;
     * per_date исследуемой группы строится ПО ЭТОМУ КАЛЕНДАРЮ: дата с
       событиями группы — массив study_return; дата без событий группы —
       ПУСТОЙ массив; даты без событий группы не удаляются из
       последовательности — соседство дат в блоках отражает календарь дат с барами тикера, а не
       соседство дат событий конкретного
       event_type/direction;
     * блок — block_length_days последовательных ЭЛЕМЕНТОВ КАЛЕНДАРЯ
       (= block_length_days последовательных дат с барами); число блоков
       на репликацию b = ceil(n_calendar / L); старты блоков выбираются
       равномерно с возвращением из 0..n_calendar-L; выбранная
       последовательность дат обрезается до n_calendar (стандартный MBB);
     * ВСЕ события выбранной даты переносятся вместе; события одной даты
       не перемешиваются независимо;
     * среднее репликации — по фактически выбранным событиям группы:
       пустые даты не входят ни в числитель, ни в знаменатель;
     * если репликация не содержит ни одного события группы (все её даты
       пусты), она НЕ даёт оценки: такая репликация исключается из
       CI/p-value и учитывается явно в столбцах replicates_empty /
       replicates_used bootstrap_results.csv — скрытых NaN нет; если все
       репликации пусты, CI и p-value = NaN и причина фиксируется;
     * bootstrap выполняется отдельно по каждому тикеру и группе и только
       внутри сегмента группы;
     * IID-bootstrap по строкам не используется.
     Ограничение: дни без баров в исходных CSV не восстанавливаются по
     внешнему биржевому календарю (фиксируется в warnings.md).
5. CI 95%: перцентильный метод по репликациям
   [Q_0.025(r), Q_0.975(r)] (без поправки на смещение — ограничение).
6. p-value: из центрированного bootstrap-распределения.
   r_b — средние репликаций (b = 1..B), r_hat — наблюдаемое среднее группы,
   z_b = r_b - mean_b(r) — центрированное распределение (шум вокруг нуля
   при H0: средний эффект = 0). Двусторонний p — дважды МЕНЬШИЙ хвост
   центрированного распределения за наблюдаемым значением:
     при r_hat > 0: p = min(1, 2 * (1 + #{z_b >=  r_hat}) / (B_used + 1))
     при r_hat < 0: p = min(1, 2 * (1 + #{z_b <=  r_hat}) / (B_used + 1))
     при r_hat == 0: p = 1 (нулевой эффект не отвергается).
   Поправка на конечное число репликаций — схема «+1» (add-one,
   Davison & Hinkley): для каждой группы минимум p = 2/(B_used+1), где B_used —
   число непустых репликаций (не более B); при B_used=2000 — 0.000999.
7. Множественные проверки: Benjamini-Hochberg FDR по семейству всех
   ДОПУСТИМЫХ (достаточных) первичных OOS-групп на H10;
   q_i = min_{j>=i} ( m * p_(j) / j ) по возрастанию p, обрезается до 1.
   Недостаточные группы в семейство не включаются (причина — в warnings).
   Гарантия BH FDR (контроль ожидаемой доли ложных открытий) действует
   при стандартных предположениях независимости гипотез или их
   положительной зависимости (PRDS, Benjamini-Yekutieli). Зависимость
   между событиями (перекрывающиеся даты/горизонты) и отрицательная
   зависимость могут эти предположения нарушать; при произвольной
   зависимости FDR не гарантируется — используется лишь как приближённая
   поправка (ограничение фиксируется в отчёте и warnings).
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

from research import data_loader, data_validation, session_policy, statistics as stats_module

STAGE3_VERSION = "stage3-1.2.0"
LAB_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_INPUT_FILES = ["outcomes.csv", "config_snapshot.json",
                        "run_metadata.json", "input_hashes.json"]
SEGMENTS = ("is", "val", "oos")
PRIMARY_SEGMENT = "oos"
DIRECTIONAL = ("up", "down")
ALL_DIRECTIONS = ("up", "down", "neutral")
# Подписи методов для bootstrap_results.csv (фиксируются в отчёте).
MBB_METHOD = "moving_block_bootstrap_source_bar_dates"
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
    bad_ts = events["trade_date"].isna()
    if int(bad_ts.sum()):
        horizon_notes.append(
            f"строк с нечитаемым timestamp отброшено: {int(bad_ts.sum())}")
        events = events[~bad_ts]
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

    quality_path = report_dir / "data_quality.json"
    if quality_path.is_file():
        try:
            quality = json.loads(quality_path.read_text(encoding="utf-8"))
            meta["stage2_included_tickers"] = sorted(
                (quality.get("session_filter") or {}).get("tickers", {}).keys())
            meta["stage2_quality_sha256"] = sha256_file(quality_path)
        except (json.JSONDecodeError, AttributeError) as exc:
            raise RobustnessError(
                f"{quality_path}: не удалось прочитать сведения о тикерах Stage 2: {exc}") from exc
    else:
        meta["stage2_included_tickers"] = []

    try:
        input_hash_doc = json.loads(
            (report_dir / "input_hashes.json").read_text(encoding="utf-8"))
        meta["stage2_source_file_hashes"] = input_hash_doc.get("files", {})
    except (json.JSONDecodeError, AttributeError) as exc:
        raise RobustnessError(
            f"{report_dir / 'input_hashes.json'}: не удалось прочитать SHA256 исходных файлов: {exc}") from exc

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


# --------------------------------------- полный торговый календарь тикера

def build_segment_calendars(events: pd.DataFrame) -> Tuple[Dict[Tuple[str, str], List[Any]], List[str]]:
    """Полный хронологический торговый календарь для каждого ticker x segment.

    Календарь строится ИЗ ВСЕХ строк outcomes.csv тикера и сегмента (любые
    event_type/direction, включая события с неполным окном) — а не только
    из дат конкретной исследуемой группы. Даты без событий группы остаются
    в календаре пустыми элементами. Календарь отдельный для каждого
    сегмента — пересечение IS/Validation/OOS при bootstrap невозможно.

    Ограничение (фиксируется в warnings.md): outcomes.csv содержит только
    даты с детекциями; дни тикера без каких-либо событий не наблюдаются.
    """
    notes: List[str] = []
    calendars: Dict[Tuple[str, str], List[Any]] = {}
    for (ticker, segment), grp in events.groupby(["ticker", "segment"]):
        dates = sorted(grp["trade_date"].unique())
        calendars[(ticker, segment)] = dates
    return calendars, notes


def build_source_segment_calendars(
    calendar_dir: Path, events: pd.DataFrame, settings: Dict[str, Any],
    ticker_list: Optional[List[str]] = None,
    expected_file_hashes: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[Tuple[str, str], List[Any]], Dict[str, Any], List[str]]:
    """Build ticker x segment calendars from original real 5m bar CSVs.

    Dates with bars but no event detections are retained. The Stage 2 time
    filter and global chronological split boundaries are applied unchanged.
    Source files are read-only; demo files are rejected.
    """
    raw_dir = Path(calendar_dir)
    if not raw_dir.is_dir():
        raise RobustnessError(f"каталог исходных CSV не найден: {raw_dir}")
    tf_cfg = settings.get("time_filter") or {}
    if not tf_cfg.get("enabled"):
        raise RobustnessError(
            "в config_snapshot Stage 2 отсутствует активная time_filter; "
            "нельзя гарантировать совпадение календарной политики")

    event_tickers = set(events["ticker"].dropna().astype(str).str.upper())
    tickers = sorted(set(ticker_list or event_tickers))
    missing_event_tickers = sorted(event_tickers - set(tickers))
    if missing_event_tickers:
        raise RobustnessError(
            "тикеры событий отсутствуют в списке анализируемых Stage 2: "
            + ", ".join(missing_event_tickers))
    instruments = [{"ticker": ticker} for ticker in tickers]
    frames, load_log = data_loader.load_all_raw(raw_dir, instruments, tz_policy=tf_cfg)
    loaded = {}
    notes: List[str] = []
    for ticker in tickers:
        if ticker not in frames:
            details = "; ".join(
                str(x.get("message", "")) for x in load_log
                if x.get("ticker") in (None, ticker) and x.get("level") == "error")
            raise RobustnessError(
                f"нет пригодного исходного CSV для {ticker} в {raw_dir}. {details}")
        frame = frames[ticker].copy()
        source_file = frame.attrs.get("source_file", "")
        origin = frame.attrs.get("data_origin", "")
        if origin != "real":
            raise RobustnessError(
                f"для {ticker} выбран источник data_origin={origin!r}; "
                "Stage 3.2 принимает только реальные CSV, демо запрещены")

        # Повторяем очистку Stage 2 до временной фильтрации, чтобы даты и
        # глобальные границы сегментов совпадали с исходным анализом.
        analysis_cfg = settings.get("analysis", {})
        exact, conflict = data_validation.check_duplicates(frame)
        if conflict.any() and analysis_cfg.get(
                "exclude_ticker_on_conflicting_duplicates", True):
            raise RobustnessError(
                f"{ticker}: исходный CSV содержит конфликтующие дубликаты; "
                "Stage 2 должен исключить такой тикер, календарь остановлен")
        if exact.any() and analysis_cfg.get("drop_exact_duplicates", True):
            frame = frame.loc[~exact].copy()
        if analysis_cfg.get("drop_error_rows", True):
            bad = frame["timestamp"].isna().to_numpy(dtype=bool, copy=True)
            for col in ("open", "high", "low", "close", "volume"):
                bad |= frame[col].isna().to_numpy(dtype=bool, copy=False)
            bad |= data_validation.check_ohlc(frame)
            nonpos, neg_vol, _ = data_validation.check_nonpositive(frame)
            bad |= nonpos | neg_vol
            frame = frame.loc[~bad].copy()

        frame = frame[frame["timestamp"].notna()].copy()
        frame = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        frame, filter_report = session_policy.apply_time_filter(frame, tf_cfg)
        frame.attrs["source_file"] = source_file
        frame.attrs["data_origin"] = origin
        if len(frame) < 3:
            raise RobustnessError(
                f"{ticker}: после очистки/time_filter осталось меньше 3 баров; "
                "исходный файл не соответствует Stage 2")
        if frame.empty:
            raise RobustnessError(
                f"после time_filter в исходном CSV для {ticker} не осталось баров")
        loaded[ticker] = frame
        source_file = frame.attrs.get("source_file", "")
        notes.append(
            f"{ticker}: исходный файл {source_file}; строк после time_filter: "
            f"{len(frame)}; дат с барами: {frame['timestamp'].dt.date.nunique()}; "
            f"исключено политикой: "
            f"{filter_report['rows_before'] - filter_report['rows_after']}")

    all_ts = pd.concat([frame["timestamp"] for frame in loaded.values()],
                       ignore_index=True)
    ts_start, ts_end = all_ts.min(), all_ts.max()
    bounds = stats_module.segment_boundaries(
        ts_start, ts_end, settings.get("segments", {}))
    calendars: Dict[Tuple[str, str], List[Any]] = {}
    for ticker, frame in loaded.items():
        ts = frame["timestamp"]
        if bounds is None:
            labels = pd.Series("is", index=frame.index)
        else:
            is_end, val_end = bounds
            labels = pd.Series(
                np.where(ts < is_end, "is",
                         np.where(ts < val_end, "val", "oos")),
                index=frame.index)
        dates = ts.dt.date
        for segment in SEGMENTS:
            segment_dates = sorted(dates[labels == segment].unique())
            if segment_dates:
                calendars[(ticker, segment)] = segment_dates

    for ticker, segment, trade_date in events[
            ["ticker", "segment", "trade_date"]].drop_duplicates().itertuples(
                index=False, name=None):
        key = (str(ticker).upper(), str(segment).lower())
        if key not in calendars or trade_date not in calendars[key]:
            raise RobustnessError(
                f"дата события {ticker}/{segment}/{trade_date} отсутствует "
                "в календаре исходных баров; Stage 2 и исходные CSV не совпадают")

    selected_files = {
        ticker: loaded[ticker].attrs.get("source_file", "") for ticker in tickers
    }
    file_hashes = {}
    expected_file_hashes = expected_file_hashes or {}
    for ticker, filename in selected_files.items():
        path = raw_dir / filename
        if not path.is_file():
            raise RobustnessError(f"не удалось проверить исходный файл календаря: {path}")
        actual_hash = sha256_file(path)
        matches = {
            str(digest) for source_path, digest in expected_file_hashes.items()
            if Path(str(source_path)).name.lower() == str(filename).lower()
        }
        if len(matches) != 1:
            raise RobustnessError(
                f"{ticker}: в input_hashes.json Stage 2 нет однозначной записи "
                f"для исходного файла {filename}; нельзя подтвердить идентичность данных")
        expected_hash = next(iter(matches))
        if actual_hash.lower() != expected_hash.lower():
            raise RobustnessError(
                f"{ticker}: SHA256 исходного файла {filename} не совпадает "
                "с input_hashes.json Stage 2; используется не тот или изменённый CSV")
        file_hashes[ticker] = actual_hash

    calendar_meta = {
        "source": "real_5m_csv_after_stage2_time_filter",
        "source_dir": str(raw_dir.resolve()),
        "source_files": selected_files,
        "source_sha256": file_hashes,
        "rows_after_time_filter": {
            ticker: int(len(frame)) for ticker, frame in loaded.items()
        },
        "calendar_dates_by_ticker_segment": {
            f"{ticker}:{segment}": len(dates)
            for (ticker, segment), dates in sorted(calendars.items())
        },
        "global_period_start": str(ts_start),
        "global_period_end": str(ts_end),
        "segment_boundaries": (
            {"is_end": str(bounds[0]), "val_end": str(bounds[1])}
            if bounds is not None else None
        ),
        "time_filter_policy": session_policy.summarize_policy(tf_cfg),
    }
    return calendars, calendar_meta, notes


def per_date_for_group(calendar: List[Any], group_sub: pd.DataFrame) -> Dict[Any, np.ndarray]:
    """per_date группы на полном календаре тикера x сегмента.

    Возвращает {дата: массив study_return} в хронологическом порядке
    календаря; дата без событий группы — пустой массив (np.empty(0)).
    Все события даты остаются в одном массиве (единица ресэмплинга — дата).
    """
    per_date = {d: np.empty(0, dtype=float) for d in calendar}
    for d, g in group_sub.groupby("trade_date", sort=True):
        if d not in per_date:
            raise RobustnessError(
                f"дата {d} событий группы отсутствует в календаре "
                f"тикера/сегмента — нарушен инвариант построения календаря")
        per_date[d] = g["study_return"].to_numpy(dtype=float)
    return per_date


# ------------------------------------------------- Moving Block Bootstrap

def mbb_bootstrap_means(per_date: Dict[Any, np.ndarray], block_length: int,
                        n_replicates: int, rng: np.random.Generator,
                        return_indices: bool = False):
    """MBB по ПОЛНОМУ торговому календарю: средние репликаций.

    per_date — {дата календаря: массив study_return событий даты} в
    хронологическом порядке; даты без событий группы — ПУСТОЙ массив и
    НЕ удаляются из последовательности. Блок — block_length подряд идущих
    элементов календаря (= block_length последовательных торговых дат);
    выборка блоков с возвращением; выбранная последовательность обрезается
    до n элементов календаря. Все события даты переносятся вместе
    (единица ресэмплинга — дата, не строка).

    Среднее репликации считается только по фактически выбранным событиям:
    пустые даты не входят ни в числитель, ни в знаменатель. Репликация без
    единого события группы даёт NaN (обнаруживается вызывающим кодом через
    np.isfinite и учитывается явно как replicates_empty — скрытых ошибок
    нет; NaN-значения в middle-распределении не участвуют в CI/p-value).
    """
    dates = list(per_date.keys())
    n = len(dates)
    if n < block_length:
        raise RobustnessError(
            f"MBB невозможен: дат календаря ({n}) меньше длины блока "
            f"({block_length})")
    counts = np.array([len(v) for v in per_date.values()], dtype=np.int64)
    values = np.concatenate([np.asarray(v, dtype=float)
                             for v in per_date.values()])
    offsets = np.concatenate(([0], np.cumsum(counts)))
    n_blocks = int(math.ceil(n / block_length))
    starts = rng.integers(0, n - block_length + 1, size=(n_replicates, n_blocks))
    arange_block = np.arange(block_length)
    means = np.empty(n_replicates, dtype=float)
    picked_all: List[np.ndarray] = []
    for i in range(n_replicates):
        # индексы дат репликации: блоки из n_blocks последовательных
        # элементов ПОЛНОГО календаря, обрезка до n (стандартный MBB)
        idx = (starts[i][:, None] + arange_block[None, :]).ravel()[:n]
        lens = counts[idx]
        total = int(lens.sum())
        if total == 0:
            # репликация не содержит ни одного события группы:
            # явная пометка NaN, исключается из CI/p-value вызывающим кодом
            means[i] = float("nan")
        else:
            bases = np.repeat(offsets[idx] - np.concatenate(
                ([0], np.cumsum(lens)[:-1])), lens)
            vals = values[bases + np.arange(total)]
            means[i] = float(vals.mean())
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
    """Полный bootstrap одной группы: детерминированный seed [seed, ordinal].

    per_date — по полному календарю тикера x сегмента (пустые даты —
    np.empty(0)). Репликации без событий группы исключаются из CI/p-value
    и учитываются явно: replicates_used / replicates_empty (скрытых NaN
    нет). Если все репликации пусты — ci/p = NaN (случай фиксируется).
    """
    rng = np.random.default_rng([cfg["random_seed"], group_ordinal])
    reps = mbb_bootstrap_means(per_date, cfg["block_length_days"],
                               cfg["bootstrap_replicates"], rng)
    finite = np.isfinite(reps)
    reps_used = reps[finite]
    n_empty = int((~finite).sum())
    if len(reps_used):
        ci_low, ci_high = percentile_ci(reps_used, cfg["confidence_level"])
        p_value = bootstrap_pvalue(reps_used, observed_mean)
    else:
        ci_low = ci_high = p_value = float("nan")
    return {
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "replicates": int(cfg["bootstrap_replicates"]),
        "replicates_used": int(len(reps_used)),
        "replicates_empty": n_empty,
        "calendar_dates": int(len(per_date)),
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
                   lab_root: Optional[Path] = None,
                   calendar_dir: Optional[Path] = None) -> Dict[str, Any]:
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
    # полный торговый календарь ticker x segment — из ВСЕХ строк outcomes.csv
    # (любые event_type/direction, включая неполные окна); даты без событий
    # группы остаются в календаре пустыми элементами
    if calendar_dir is not None:
        if not meta.get("stage2_included_tickers"):
            raise RobustnessError(
                "Stage 3.2 требует data_quality.json Stage 2 с непустым "
                "session_filter.tickers; без него нельзя точно восстановить "
                "набор тикеров, определявший границы IS/Validation/OOS")
        calendars, calendar_meta, calendar_notes = build_source_segment_calendars(
            calendar_dir, events, meta["config_snapshot"].get("settings", {}),
            ticker_list=meta.get("stage2_included_tickers") or None,
            expected_file_hashes=meta.get("stage2_source_file_hashes", {}))
        meta["calendar_source"] = calendar_meta
        warnings_lines.extend(calendar_notes)
    else:
        # Backward-compatible API path for synthetic unit tests only.
        calendars, calendar_notes = build_segment_calendars(events)
        meta["calendar_source"] = {
            "source": "outcomes_csv_fallback_not_for_stage3_2_cli"
        }
        warnings_lines.extend(calendar_notes)
    oos = by_event[by_event["segment"] == PRIMARY_SEGMENT].copy()
    oos = oos.sort_values(["ticker", "event_type", "direction"]).reset_index(drop=True)
    bootstrap_rows: List[Dict[str, Any]] = []
    for ordinal, row in oos.iterrows():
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
                "replicates": 0, "replicates_used": 0, "replicates_empty": 0,
                "calendar_dates": 0,
                "block_length_days": cfg["block_length_days"],
                "random_seed": cfg["random_seed"],
                "sufficiency_status": "INSUFFICIENT_DATA", "exclusion_reason": row["exclusion_reason"],
            })
            continue
        per_date = per_date_for_group(
            calendars[(row["ticker"], PRIMARY_SEGMENT)], sub)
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
            "replicates_used": bs["replicates_used"],
            "replicates_empty": bs["replicates_empty"],
            "calendar_dates": bs["calendar_dates"],
            "block_length_days": bs["block_length_days"],
            "random_seed": bs["random_seed"],
            "sufficiency_status": "OK", "exclusion_reason": "",
        })

    bootstrap_df = pd.DataFrame(bootstrap_rows, columns=[
        "ticker", "event_type", "direction", "segment", "n_events", "n_dates",
        "mean_study_return", "ci_low", "ci_high", "confidence_level",
        "p_value", "replicates", "replicates_used", "replicates_empty",
        "calendar_dates", "block_length_days", "random_seed",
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
        "calendar_source": meta.get("calendar_source", {}),
        "stage2_quality_sha256": meta.get("stage2_quality_sha256"),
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
    n_empty_total = int(pd.to_numeric(bootstrap_df["replicates_empty"],
                                      errors="coerce").fillna(0).sum())
    warnings_md += [
        "## Ограничения метода",
        "",
        f"- Календарь MBB построен по датам реальных исходных 5m CSV после "
        f"той же time_filter, что использовалась Stage 2; даты с барами без "
        f"детекций включены. Блок — {cfg['block_length_days']} подряд идущих "
        f"дат с барами; события одной даты переносятся вместе; IS/Validation/OOS "
        f"разделены теми же глобальными временными границами Stage 2. Дни без "
        f"баров в исходных CSV не восстанавливаются по внешнему биржевому календарю.",
        f"- Репликации без событий группы (все выбранные даты пусты) не дают "
        f"оценки: исключаются из CI/p-value и учитываются явно в "
        f"replicates_empty / replicates_used bootstrap_results.csv "
        f"(всего пустых репликаций: {n_empty_total}); если все репликации "
        f"группы пусты, её CI и p-value = NaN.",
        f"- CI — перцентильный (без поправки на смещение и ускорение); "
        f"уровень {cfg['confidence_level']}.",
        f"- p-value из центрированного bootstrap-распределения, схема add-one: "
        f"для каждой группы минимум p = 2/(replicates_used+1); при "
        f"replicates_used=B={cfg['bootstrap_replicates']} это "
        f"{2.0 / (cfg['bootstrap_replicates'] + 1):.6f}; p не бывает нулевым.",
        f"- Достаточность: >= {cfg['min_events_for_stats']} полных событий и "
        f">= {cfg['min_unique_dates_for_bootstrap']} уникальных дат событий "
        f"группы (>= 3 длин блока); иначе INSUFFICIENT_DATA без IID-замены.",
        "- BH FDR по всем допустимым первичным OOS-группам; IS/Validation "
        "не используются для сокращения семейства.",
        "- Оговорка о FDR: контроль Benjamini-Hochberg (ожидаемая доля "
        "ложных открытий) действует при стандартных предположениях "
        "независимости гипотез или их положительной зависимости (PRDS). "
        "Зависимость между событиями и пересекающиеся горизонты могут "
        "нарушать эти предположения; при произвольной зависимости FDR НЕ "
        "гарантируется — q-values следует рассматривать как приближённую "
        "поправку, а не гарантированный контроль.",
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
        "Метод: MBB по календарю дат реальных исходных 5m CSV после "
        "Stage 2 time_filter (даты с барами без детекций включены; "
        "внешний биржевой календарь не используется); блок "
        f"{cfg['block_length_days']} последовательных дат с барами; все "
        "события даты вместе; сегменты размечены по тем же временным границам "
        "Stage 2; среднее репликации — "
        "только по выбранным событиям (пустые даты не входят в числитель и "
        "знаменатель; репликации без событий исключаются и учитываются в "
        f"replicates_empty/replicates_used, всего пустых: {n_empty_total}); "
        "CI — перцентильный; p — из центрированного bootstrap-распределения "
        "с add-one поправкой (минимальный p = "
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
        f"- MBB по полному календарю тикера x сегмента предполагает слабую "
        f"зависимость за пределами блока {cfg['block_length_days']} торговых "
        f"дат; дни без каких-либо детекций не наблюдаются из outcomes.csv "
        f"и не входят в календарь.",
        "- Оговорка о FDR: Benjamini-Hochberg контролирует ожидаемую долю "
        "ложных открытий при стандартных предположениях независимости "
        "гипотез или их положительной зависимости (PRDS). Зависимость "
        "между событиями и пересекающиеся горизонты могут нарушать эти "
        "предположения; при произвольной зависимости FDR НЕ гарантирован — "
        "q-values являются приближённой поправкой, а не гарантией.",
        "- IS/Validation использованы только описательно; пороги и детекторы "
        "Stage 2 не изменялись.",
        "",
        "## 5. Файлы отчёта",
        "",
        "- robustness_by_event.csv — все группы (все сегменты) с описательными "
        "метриками, bootstrap-полями (OOS) и статусами;",
        "- bootstrap_results.csv — CI, p-value, репликации (включая "
        "replicates_used/replicates_empty и calendar_dates), параметры;",
        "- fdr_results.csv — raw p и BH q (включая исключённые группы);",
        "- cross_instrument_stability.csv, temporal_stability.csv;",
        "- robustness_metadata.json — версии, параметры, seed, SHA256 входов;",
        "- warnings.md — ограничения и недостаточные выборки.",
        "",
    ]
    (target / "robustness_report.md").write_text(
        "\n".join(parts), encoding="utf-8")
