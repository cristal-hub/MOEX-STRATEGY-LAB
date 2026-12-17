"""Исследовательская временная политика (REGULAR_SESSION_ONLY).

Отделяет ИССЛЕДОВАТЕЛЬСКУЮ политику пользователя от фактического торгового
календаря биржи:

  * исследовательский набор: понедельник–пятница, 10:00 включительно …
    23:00 исключительно, обычные календарные рабочие дни; официальные
    государственные праздники исключаются, даже если биржа проводит в эти
    даты специальные дополнительные сессии;
  * выходные исключаются всегда, включая дополнительные сессии биржи;
  * дата НЕ считается неторговой на MOEX только потому, что это государственный
    праздник: в отчётах праздник и фактическая сессия биржи различаются явно
    (праздники, в данных которых есть строки, фиксируются отдельно);
  * основная и вечерняя сессии получают разные continuity_id (граница —
    evening_start, константа политики, по умолчанию 19:00);
  * реальные пропуски данных ВНУТРИ сессии (gap > real_gap_threshold_minutes)
    тоже разрезают continuity_id и считаются отдельно от плановых перерывов;
  * временные метки: naive интерпретируются как Europe/Moscow ТОЛЬКО при
    явно установленной политике (assume_moscow); aware переводятся в
    Europe/Moscow; смешение форм приводит к понятной ошибке, а не к
    молчаливому преобразованию. Допущение «naive = MSK» — документированное
    предположение (см. REGULAR_SESSION_ONLY_ARCHITECTURE_AUDIT.md), а не
    подтверждение поставщика данных.

Исходные CSV никогда не изменяются: фильтрация выполняется в памяти после
загрузки. RESEARCH ONLY.
"""
from __future__ import annotations

from datetime import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

TARGET_TZ = "Europe/Moscow"
WEEKEND_DAYS = (5, 6)  # суббота, воскресенье (dayofweek: 0=пн … 6=вс)


def _parse_hm(value: str) -> time:
    parts = str(value).split(":")
    if len(parts) != 2:
        raise ValueError(f"ожидаюсь время в формате HH:MM, получено {value!r}")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"недопустимое время: {value!r}")
    return time(hour, minute)


def calendar_from_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Версионированный календарь из конфигурации: {version, source, holidays:set}."""
    cal = cfg.get("calendar") or {}
    dates = set()
    for d in cal.get("holidays", []):
        dates.add(pd.Timestamp(str(d)).date())
    return {"name": str(cal.get("name", "unspecified")),
            "version": str(cal.get("version", "unspecified")),
            "source": str(cal.get("source", "")),
            "holidays": dates}


def summarize_policy(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Сериализуемая сводка политики для метаданных отчётов."""
    cal = calendar_from_cfg(cfg)
    return {
        "enabled": bool(cfg.get("enabled")),
        "tz": str(cfg.get("tz", TARGET_TZ)),
        "naive_tz_policy": str(cfg.get("naive_tz_policy", "assume_moscow")),
        "aware_tz_policy": str(cfg.get("aware_tz_policy", "convert")),
        "start_inclusive": str(cfg.get("start_inclusive", "10:00")),
        "end_exclusive": str(cfg.get("end_exclusive", "23:00")),
        "evening_start": str(cfg.get("evening_start", "19:00")),
        "real_gap_threshold_minutes": float(cfg.get("real_gap_threshold_minutes", 15)),
        "calendar_name": cal["name"],
        "calendar_version": cal["version"],
        "calendar_source": cal["source"],
        "calendar_holiday_count": len(cal["holidays"]),
    }


def normalize_timestamps(ts: pd.Series, tz_cfg: Dict[str, Any]) -> pd.Series:
    """Приведение меток времени к Europe/Moscow по явной политике.

    naive → локализация Europe/Moscow (при naive_tz_policy='assume_moscow';
    при 'error' — ошибка: зона должна быть известна, а не угадана);
    aware → конвертация в Europe/Moscow (при aware_tz_policy='convert';
    при 'error' — ошибка). Смешение внутри серии pandas не может представить
    одним dtype — оно обнаруживается при парсинге (см. data_loader.load_csv).
    """
    target = str(tz_cfg.get("tz", TARGET_TZ))
    tz = getattr(ts.dtype, "tz", None)
    if tz is None:
        naive_policy = str(tz_cfg.get("naive_tz_policy", "assume_moscow"))
        if naive_policy == "error":
            raise ValueError(
                "наивная (без зоны) метка времени при naive_tz_policy='error': "
                "зона данных должна быть указана в самих метках (aware) или "
                "политика должна быть задана явно как 'assume_moscow'")
        return ts.dt.tz_localize(target)
    aware_policy = str(tz_cfg.get("aware_tz_policy", "convert"))
    if aware_policy == "error":
        raise ValueError(
            "aware-метка времени при aware_tz_policy='error': приведите данные "
            "к единой политике обработки зон")
    return ts.dt.tz_convert(target)


def apply_time_filter(df: pd.DataFrame, cfg: Dict[str, Any]
                      ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Фильтр исследовательского набора: пн–пт, не праздник, 10:00≤t<23:00.

    Причины исключения взаимно исключаются (каждая строка считается один раз,
    приоритет: выходная → праздник → вне окна). Возвращает (отфильтрованный
    DataFrame, отчёт-словарь). Исходный df не изменяется.
    """
    ts = df["timestamp"]
    start = _parse_hm(cfg.get("start_inclusive", "10:00"))
    end = _parse_hm(cfg.get("end_exclusive", "23:00"))
    holidays = calendar_from_cfg(cfg)["holidays"]

    dow = ts.dt.day_of_week.to_numpy()
    times = ts.dt.time.to_numpy()
    dates = ts.dt.date.to_numpy()
    is_weekend = np.isin(dow, WEEKEND_DAYS)
    is_holiday = np.array([d in holidays for d in dates])
    in_window = np.array([(t >= start) and (t < end) for t in times])

    excluded_weekend = is_weekend
    excluded_holiday = is_holiday & ~excluded_weekend
    excluded_window = ~excluded_weekend & ~excluded_holiday & ~in_window
    keep = ~(excluded_weekend | excluded_holiday | excluded_window)

    holiday_rows: Dict[str, int] = {}
    for d, exc in zip(dates[excluded_holiday], times[excluded_holiday]):
        holiday_rows.setdefault(str(d), 0)
        holiday_rows[str(d)] += 1
    weekend_dates = sorted({str(d) for d in dates[excluded_weekend]})

    report = {
        "rows_before": int(len(df)),
        "rows_after": int(keep.sum()),
        "excluded_weekend_rows": int(excluded_weekend.sum()),
        "excluded_holiday_rows": int(excluded_holiday.sum()),
        "excluded_out_of_window_rows": int(excluded_window.sum()),
        "weekend_dates_with_rows": weekend_dates,
        # Государственные праздники, в исходных данных которых есть строки:
        # это фактические (в т.ч. дополнительные) сессии биржи в праздник,
        # исключённые ИССЛЕДОВАТЕЛЬСКОЙ политикой, а не «нет торгов на бирже».
        "holiday_dates_with_rows": {d: int(n) for d, n in sorted(holiday_rows.items())},
    }
    return df.loc[keep].reset_index(drop=True), report


def assign_continuity(df: pd.DataFrame, ticker: str, cfg: Dict[str, Any]
                      ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Назначает continuity_id непрерывным сегментам одного тикера.

    Сегмент разрывается: сменой календарной даты, сменой сессии (main/evening
    по границе evening_start), реальным внутрисессионным пропуском
    (gap > real_gap_threshold_minutes). Плановые перерывы (ночь, исключённые
    часы/дни, граница основной↔вечерняя) разрезают сегменты, но не считаются
    повреждением данных. Добавляет колонку continuity_id, исходный df не
    изменяется.
    """
    ts = df["timestamp"]
    evening = _parse_hm(cfg.get("evening_start", "19:00"))
    thr = pd.Timedelta(minutes=float(cfg.get("real_gap_threshold_minutes", 15)))

    dates = ts.dt.strftime("%Y-%m-%d")
    sessions = pd.Series(np.where(ts.dt.time.to_numpy() >= evening, "evening", "main"),
                         index=df.index)
    gap = ts.diff()
    same_day = dates == dates.shift(1)
    same_session = sessions == sessions.shift(1)
    real_gap = same_day.fillna(False) & same_session.fillna(False) & (gap > thr)
    new_segment = (~same_day.fillna(True)) | (~same_session.fillna(True)) | real_gap
    # счётчик непрерывных запусков ВНУТРИ пары (дата, сессия)
    run_in_day = new_segment.groupby([dates, sessions]).cumsum()
    continuity_id = [f"{ticker}_{d}_{s}_{int(r):03d}" for d, s, r in
                     zip(dates, sessions, run_in_day)]

    out = df.copy()
    out["continuity_id"] = continuity_id
    n = len(df)
    sd = same_day.to_numpy()
    ss = same_session.to_numpy()
    day_transitions = int((~sd[1:]).sum()) if n > 1 else 0
    session_transitions = int((sd[1:] & ~ss[1:]).sum()) if n > 1 else 0
    gaps_detail = [
        {"from": str(ts.iloc[i - 1]), "to": str(ts.iloc[i]),
         "minutes": round(gap.iloc[i].total_seconds() / 60, 1)}
        for i in np.nonzero(real_gap.to_numpy())[0] if i > 0
    ][:20]
    report = {
        "segments_count": int(len(set(continuity_id))),
        "overnight_day_transitions": day_transitions,
        "main_evening_transitions": session_transitions,
        "real_intra_session_gaps": int(real_gap.sum()),
        "real_gap_details": gaps_detail,
    }
    return out, report


def aggregate_reports(per_ticker: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Суммарные счётчики по всем тикерам (для верхнеуровневого отчёта)."""
    keys_int = ["rows_before", "rows_after", "excluded_weekend_rows",
                "excluded_holiday_rows", "excluded_out_of_window_rows",
                "segments_count", "overnight_day_transitions",
                "main_evening_transitions", "real_intra_session_gaps"]
    totals = {k: int(sum(r.get(k, 0) for r in per_ticker.values())) for k in keys_int}
    totals["tickers"] = sorted(per_ticker)
    return totals
