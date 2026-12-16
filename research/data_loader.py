"""Загрузка исходных CSV-данных (READ ONLY).

Правила:
  * исходные файлы открываются только на чтение и никогда не изменяются;
  * порядок строк внутри файла сохраняется (сортировкой занимается анализ,
    а нарушения порядка фиксирует модуль валидации);
  * проблемы парсинга не "молча" исправляются: все ошибки и допущения
    возвращаются в load_log для отчёта качества данных.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from research import session_policy

REQUIRED_COLUMNS = ["timestamp", "ticker", "open", "high", "low", "close", "volume"]
OPTIONAL_COLUMNS = ["instrument_id", "timeframe", "trading_session"]
NUMERIC_COLUMNS = ["open", "high", "low", "close", "volume"]


class DataLoadError(Exception):
    """Невозможно прочитать файл (например, отсутствуют обязательные поля)."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_csv_files(raw_dir: Path) -> List[Path]:
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return []
    return sorted(p for p in raw_dir.iterdir()
                  if p.is_file() and p.suffix.lower() == ".csv")


def _map_ticker_from_filename(stem: str, tickers: List[str]) -> Optional[str]:
    """Ищет тикер из конфигурации в имени файла ('SBER_synthetic_demo_5m' -> SBER)."""
    lowered = stem.lower()
    for ticker in sorted(tickers, key=len, reverse=True):
        if ticker.lower() in lowered:
            return ticker
    return None


def load_csv(path: Path, known_tickers: List[str],
             ticker_override: Optional[str] = None,
             tz_policy: Optional[Dict[str, Any]] = None):
    """Читает один CSV. Возвращает (dataframe_в_исходном_порядке_строк, load_info).

    DataFrame содержит нормализованные колонки: timestamp (datetime64, NaT при
    ошибке парсинга), open/high/low/close/volume (float64, NaN при ошибке),
    ticker (строка) и все найденные опциональные колонки как есть.

    tz_policy — явная политика обработки временных зон (research/session_policy):
    None = поведение без изменений (метки времени не трогаются); словарь с
    ключами tz / naive_tz_policy / aware_tz_policy приводит метки к одной зоне
    (naive локализуются только при явно установленной 'assume_moscow'; aware
    конвертируются; смешение naive и aware в одном файле — понятная ошибка).
    """
    path = Path(path)
    known = [t["ticker"] if isinstance(t, dict) else str(t).upper()
             for t in (known_tickers or [])]
    try:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.ParserError as exc:
        raise DataLoadError(f"{path.name}: файл не разбирается как CSV: {exc}") from exc
    raw.columns = [str(c).strip().lower() for c in raw.columns]

    # 'ticker' может отсутствовать в файле, если тикер берётся из имени файла
    missing = [c for c in REQUIRED_COLUMNS if c != "ticker" and c not in raw.columns]
    if missing:
        raise DataLoadError(f"{path.name}: отсутствуют обязательные поля: {', '.join(missing)}")

    info: Dict[str, Any] = {
        "file": path.name,
        "rows": int(len(raw)),
        "columns_found": list(raw.columns),
        "ticker_source": None,
        "unparsable_timestamps": 0,
        "tz_aware_timestamps": 0,
        "tz_normalized": None,
        "unparsable_numeric": {},
    }

    if ticker_override:
        ticker = str(ticker_override).upper()
        info["ticker_source"] = "override"
    elif "ticker" in raw.columns and raw["ticker"].str.strip().ne("").any():
        ticker = None  # мульти-инструментальный файл: тикер в каждой строке
        info["ticker_source"] = "column"
    else:
        ticker = _map_ticker_from_filename(path.stem, known)
        if ticker is None:
            raise DataLoadError(
                f"{path.name}: нет колонки 'ticker' и тикер не определяется по имени файла")
        info["ticker_source"] = "filename"

    ts_strings = raw["timestamp"].str.strip()
    non_empty = ts_strings[ts_strings.ne("")]
    if len(non_empty):
        has_offset = non_empty.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True)
        aware_n = int(has_offset.sum())
        naive_n = int((~has_offset).sum())
        if aware_n and naive_n:
            raise DataLoadError(
                f"{path.name}: смешение naive и aware меток времени в одном файле "
                f"(aware строк: {aware_n}, naive строк: {naive_n}); приведите данные "
                f"к одной форме (см. research/session_policy)")
        if aware_n:
            info["tz_aware_timestamps"] = aware_n
    try:
        ts = pd.to_datetime(non_empty, errors="coerce", format="mixed", dayfirst=False)
    except ValueError as exc:
        raise DataLoadError(
            f"{path.name}: не удалось разобрать timestamp единым образом: {exc}") from exc
    # восстанавливаем NaT на месте пустых/битых строк исходного порядка
    ts = ts.reindex(raw.index)
    info["unparsable_timestamps"] = int(ts.isna().sum())
    if getattr(ts.dtype, "tz", None) is None:
        info["tz_aware_timestamps"] = 0

    if tz_policy:
        source_form = "aware" if getattr(ts.dtype, "tz", None) is not None else "naive"
        try:
            ts = session_policy.normalize_timestamps(ts, tz_policy)
        except ValueError as exc:
            raise DataLoadError(f"{path.name}: {exc}") from exc
        info["tz_normalized"] = f"{source_form} -> {tz_policy.get('tz', 'Europe/Moscow')}"

    out = pd.DataFrame(index=range(len(raw)))
    out["timestamp"] = ts
    for col in NUMERIC_COLUMNS:
        parsed = pd.to_numeric(raw[col], errors="coerce")
        bad = int(parsed.isna().sum())
        if bad:
            info["unparsable_numeric"][col] = bad
        out[col] = parsed.astype(float)
    out["ticker"] = (raw["ticker"].str.strip().str.upper() if ticker is None
                     else ticker)
    for col in OPTIONAL_COLUMNS:
        if col in raw.columns:
            out[col] = raw[col].str.strip()
    out.attrs["load_info"] = info
    return out, info


def load_all_raw(raw_dir: Path, instruments: List[Dict[str, Any]],
                 tz_policy: Optional[Dict[str, Any]] = None):
    """Загружает все CSV из data/raw. Возвращает (frames, logs).

    frames: {ticker: DataFrame в исходном порядке строк}
    logs:   список записей о загрузке (файл, тикер, проблемы, решения).
    tz_policy — явная политика обработки временных зон (см. load_csv); None
    означает прежнее поведение без преобразования зон.
    """
    known = [inst["ticker"] for inst in instruments]
    frames: Dict[str, pd.DataFrame] = {}
    logs: List[Dict[str, Any]] = []
    files = discover_csv_files(raw_dir)

    if not files:
        logs.append({"level": "error", "file": None, "ticker": None,
                     "message": f"В {raw_dir} не найдено ни одного CSV-файла"})
        return frames, logs

    for path in files:
        try:
            df, info = load_csv(path, known, tz_policy=tz_policy)
        except DataLoadError as exc:
            logs.append({"level": "error", "file": path.name, "ticker": None,
                         "message": str(exc)})
            continue

        # Тикеры, отсутствующие в конфигурации, не анализируются (громко).
        unknown = sorted(set(df["ticker"]) - set(known))
        if unknown:
            df = df[df["ticker"].isin(known)]
            logs.append({"level": "warning", "file": path.name, "ticker": ",".join(unknown),
                         "message": f"тики {', '.join(unknown)} отсутствуют в instruments.json — пропущены"})

        for ticker, sub in df.groupby("ticker", sort=True):
            if ticker in frames:
                logs.append({"level": "warning", "file": path.name, "ticker": ticker,
                             "message": f"данные {ticker} уже загружены из другого файла; "
                                        f"файл {path.name} для этого тикера проигнорирован"})
                continue
            sub = sub.copy()
            sub.attrs["source_file"] = path.name
            frames[ticker] = sub.reset_index(drop=True)
            tz_note = f"; зона: {info['tz_normalized']}" if info.get("tz_normalized") else ""
            logs.append({"level": "info", "file": path.name, "ticker": ticker,
                         "message": f"загружено {len(sub)} строк (источник тикера: "
                                    f"{info['ticker_source']}){tz_note}"})

        if info["unparsable_timestamps"] or info["unparsable_numeric"]:
            logs.append({"level": "warning", "file": path.name, "ticker": None,
                         "message": f"проблемы парсинга: NaT={info['unparsable_timestamps']}, "
                                    f"не-числа={info['unparsable_numeric']}"})
    return frames, logs
