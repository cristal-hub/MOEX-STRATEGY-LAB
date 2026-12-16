"""Проверка качества данных.

Принципы:
  * ничего не исправляется молча — каждая проблема попадает в отчёт;
  * исходный порядок строк не меняется (нарушения порядка фиксируются здесь);
  * ошибки парсинга и нарушения OHLC не удаляются автоматически — решение о
    том, как их учитывать при анализе, принимает конвейер (pipeline), громко
    и с указанием количества и примеров.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

FATAL_CODES = {"PARSE_TIMESTAMP", "PARSE_NUMERIC", "OHLC_VIOLATION",
               "NONPOSITIVE_PRICE", "NEGATIVE_VOLUME", "DUPLICATE_CONFLICT", "EMPTY"}


def _examples(indices, detail_fn, max_examples: int) -> List[Dict[str, Any]]:
    out = []
    for i in list(indices)[:max_examples]:
        out.append({"file_row": int(i) + 2, "detail": str(detail_fn(i))})
    return out


def check_ohlc(df: pd.DataFrame):
    """high >= max(open, close), low <= min(open, close), high >= low; NaN пропускаются."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    bad = ((h < np.maximum(o, c) - 1e-9) | (l > np.minimum(o, c) + 1e-9) | (h < l - 1e-9))
    bad &= ~(np.isnan(o) | np.isnan(h) | np.isnan(l) | np.isnan(c))
    return bad


def check_nonpositive(df: pd.DataFrame):
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = df["volume"].to_numpy(float)
    nonpos_price = (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)
    nonpos_price &= ~(np.isnan(o) | np.isnan(h) | np.isnan(l) | np.isnan(c))
    neg_volume = (v < 0) & ~np.isnan(v)
    zero_volume = (v == 0) & ~np.isnan(v)
    return nonpos_price, neg_volume, zero_volume


def check_duplicates(df: pd.DataFrame):
    """Точные дубликаты строк и конфликты (один timestamp — разные значения)."""
    key_cols = ["timestamp"] + [c for c in ("open", "high", "low", "close", "volume")
                                if c in df.columns]
    exact = df.duplicated(subset=key_cols, keep="first")
    ts_counts = df["timestamp"].value_counts(dropna=False)
    conflicted_ts = set(ts_counts[ts_counts > 1].index)
    conflict_rows = df["timestamp"].isin(conflicted_ts) & ~exact
    # оставляем только группы, где значения действительно различаются
    conflict_groups = df[conflict_rows].groupby("timestamp")
    real_conflict_ts = {ts for ts, g in conflict_groups
                        if g[key_cols[1:]].drop_duplicates().shape[0] > 1}
    conflict = df["timestamp"].isin(real_conflict_ts) & ~exact
    return exact.to_numpy(), conflict.to_numpy()


def check_order(df: pd.DataFrame):
    ts = df["timestamp"]
    violations = []
    for i in range(1, len(ts)):
        a, b = ts.iloc[i - 1], ts.iloc[i]
        if pd.notna(a) and pd.notna(b) and b < a:
            violations.append(i)
    return violations


def check_intervals(df: pd.DataFrame, settings: Dict[str, Any]):
    """Медианный интервал и список аномальных пропусков."""
    ts = df["timestamp"].dropna()
    if len(ts) < 3:
        return None, []
    diffs = ts.diff().dropna()
    median = diffs.median()
    gaps = []
    if median is not None and median > pd.Timedelta(0):
        factor = settings["validation"]["max_gap_factor"]
        min_gap = pd.Timedelta(minutes=settings["validation"]["min_gap_minutes"])
        for i, d in diffs.items():
            if d > factor * median and d >= min_gap:
                gaps.append({"file_row": int(i) + 2,
                             "gap_minutes": round(d.total_seconds() / 60, 1),
                             "median_interval_minutes": round(median.total_seconds() / 60, 1)})
    return median, gaps


def analyze_tz_alignment(frames: Dict[str, pd.DataFrame], settings: Dict[str, Any]):
    """Эвристика ошибок временной зоны: насколько хорошо совпадают метки времени
    между инструментами при сдвиге на целые часы."""
    naive = {t: sorted(set(d["timestamp"].dropna())) for t, d in frames.items()
             if getattr(d["timestamp"].dtype, "tz", None) is None}
    if len(naive) < 2:
        return None
    ref_ticker = max(naive, key=lambda t: len(naive[t]))
    ref = naive[ref_ticker]
    ref_set = set(ref)
    result = {"reference_ticker": ref_ticker, "tickers": {}}
    for ticker, stamps in naive.items():
        if ticker == ref_ticker:
            continue
        other = set(stamps)
        if not other or not ref_set:
            continue
        match0 = len(ref_set & other) / max(len(ref_set), 1)
        best_shift, best_match = 0, match0
        for shift in range(-12, 13):
            if shift == 0:
                continue
            shifted = {s + pd.Timedelta(hours=shift) for s in other}
            m = len(ref_set & shifted) / max(len(ref_set), 1)
            if m > best_match:
                best_shift, best_match = shift, m
        result["tickers"][ticker] = {
            "match_at_zero": round(match0, 4),
            "best_shift_hours": best_shift,
            "best_match": round(best_match, 4),
        }
    return result


def validate_ticker(ticker: str, df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    max_ex = settings["validation"]["max_examples"]
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    def add(items, code, message, count, examples=None, fatal_code=False):
        entry = {"code": code, "message": message, "count": int(count)}
        if examples:
            entry["examples"] = examples
        items.append(entry)
        return fatal_code

    if len(df) == 0:
        errors.append({"code": "EMPTY", "message": "нет строк данных", "count": 0})
        return {"ticker": ticker, "rows": 0, "errors": errors, "warnings": warnings,
                "stats": {}, "status": "errors"}

    info = df.attrs.get("load_info", {})
    if info.get("unparsable_timestamps"):
        nat_idx = df["timestamp"].isna().to_numpy().nonzero()[0]
        add(errors, "PARSE_TIMESTAMP",
            "не удалось разобрать timestamp (значение отмечено как NaT)",
            len(nat_idx), _examples(nat_idx, lambda i: "timestamp не парсится", max_ex), True)
    for col, n in (info.get("unparsable_numeric") or {}).items():
        bad_idx = df[col].isna().to_numpy().nonzero()[0]
        add(errors, "PARSE_NUMERIC", f"не-числовые значения в колонке '{col}'",
            n, _examples(bad_idx, lambda i, col=col: f"{col} не является числом", max_ex), True)

    if getattr(df["timestamp"].dtype, "tz", None) is not None:
        tf_cfg = settings.get("time_filter") or {}
        if tf_cfg.get("enabled"):
            add(warnings, "TZ_AWARE_POLICY",
                "timestamp содержат часовую зону согласно активной политике "
                f"time_filter (приведены к {tf_cfg.get('tz', 'Europe/Moscow')}); "
                "это ожидаемое поведение, а не проблема данных", len(df))
        else:
            add(warnings, "TZ_AWARE",
                "timestamp содержит часовую зону; приведите данные к наивному времени (MSK), "
                "чтобы сравнение инструментов было корректным", len(df))

    ohlc_bad = check_ohlc(df)
    if ohlc_bad.any():
        idx = np.nonzero(ohlc_bad)[0]
        add(errors, "OHLC_VIOLATION",
            "нарушение OHLC: high < max(open, close) или low > min(open, close) или high < low",
            ohlc_bad.sum(), _examples(idx, lambda i: _ohlc_detail(df, i), max_ex), True)

    nonpos_price, neg_volume, zero_volume = check_nonpositive(df)
    if nonpos_price.any():
        idx = np.nonzero(nonpos_price)[0]
        add(errors, "NONPOSITIVE_PRICE", "цена <= 0", nonpos_price.sum(),
            _examples(idx, lambda i: _ohlc_detail(df, i), max_ex), True)
    if neg_volume.any():
        idx = np.nonzero(neg_volume)[0]
        add(errors, "NEGATIVE_VOLUME", "объём < 0", neg_volume.sum(),
            _examples(idx, lambda i: f"volume={df['volume'].iloc[i]}", max_ex), True)
    if zero_volume.any():
        add(warnings, "ZERO_VOLUME",
            "свечи с нулевым объёмом (возможны неликвидные минуты; не являются ошибкой)",
            zero_volume.sum())

    exact_dup, conflict_dup = check_duplicates(df)
    if exact_dup.any():
        add(warnings, "DUPLICATE_EXACT",
            "полные дубликаты строк (при анализе будут удалены с пометкой в отчёте)",
            exact_dup.sum(),
            _examples(np.nonzero(exact_dup)[0], lambda i: f"строка {i + 2}", max_ex))
    if conflict_dup.any():
        add(errors, "DUPLICATE_CONFLICT",
            "конфликтующие дубликаты: один timestamp с разными OHLCV; выбор 'правильной' "
            "строки автоматически невозможен — тикер будет исключён из анализа",
            conflict_dup.sum(),
            _examples(np.nonzero(conflict_dup)[0],
                      lambda i: f"timestamp={df['timestamp'].iloc[i]}", max_ex), True)

    order_viol = check_order(df)
    if order_viol:
        add(warnings, "ORDER_VIOLATION",
            "нарушение временного порядка (строки идут не по времени; при анализе данные "
            "будут отсортированы, ошибка останется в отчёте)", len(order_viol),
            _examples(order_viol, lambda i: f"timestamp={df['timestamp'].iloc[i]}", max_ex))

    median, gaps = check_intervals(df, settings)
    if gaps:
        add(warnings, "GAPS",
            "аномальные интервалы между свечами (могут быть пропусками данных или "
            "плановыми перерывами торговой сессии)", len(gaps), gaps[:max_ex])

    # Период исходных данных заполняется ВСЕГДА (naive и aware): раньше поля
    # обнулялись для aware-фреймов, хотя после применения tz-политики загрузчика
    # все фреймы aware (naive интерпретируются как Europe/Moscow по
    # naive_tz_policy) — дефект "first_timestamp/last_timestamp = null".
    # Значения — стены часов ИСХОДНЫХ загруженных данных (до исследовательской
    # временной фильтрации); отфильтрованный период pipeline добавляет
    # отдельным полем filtered_period.
    ts_tz = getattr(df["timestamp"].dtype, "tz", None)
    tf_cfg = settings.get("time_filter") or {}
    if len(df):
        first_ts = str(df["timestamp"].min())
        last_ts = str(df["timestamp"].max())
    else:
        first_ts = last_ts = None
    if ts_tz is not None:
        ts_tz_note = (f"timestamp aware ({ts_tz}); приведение к одной зоне выполнено "
                      f"загрузчиком по aware_tz_policy="
                      f"{tf_cfg.get('aware_tz_policy', 'convert')}")
    else:
        ts_tz_note = (f"timestamp naive — интерпретируются как "
                      f"{tf_cfg.get('tz', 'Europe/Moscow')} по "
                      f"naive_tz_policy={tf_cfg.get('naive_tz_policy', 'assume_moscow')} "
                      f"(не UTC)")

    stats = {
        "rows": int(len(df)),
        "first_timestamp": first_ts,
        "last_timestamp": last_ts,
        "period_scope": "raw_loaded_data (исходные загруженные данные, "
                        "ДО исследовательской временной фильтрации)",
        "timestamp_tz": ts_tz_note,
        "median_interval_minutes": (round(median.total_seconds() / 60, 1)
                                    if median is not None and pd.notna(median) else None),
        "gaps_found": len(gaps),
        "exact_duplicates": int(exact_dup.sum()),
        "conflicting_duplicates": int(conflict_dup.sum()),
        "order_violations": len(order_viol),
        "ohlc_violations": int(ohlc_bad.sum()),
    }
    status = "errors" if errors else ("warnings" if warnings else "ok")
    return {"ticker": ticker, "rows": stats["rows"], "errors": errors,
            "warnings": warnings, "stats": stats, "status": status}


def _ohlc_detail(df: pd.DataFrame, i: int) -> str:
    r = df.iloc[i]
    return (f"ts={r['timestamp']} O={r['open']} H={r['high']} "
            f"L={r['low']} C={r['close']}")


def validate_all(frames: Dict[str, pd.DataFrame], settings: Dict[str, Any]):
    reports = {t: validate_ticker(t, d, settings) for t, d in sorted(frames.items())}
    alignment = analyze_tz_alignment(frames, settings)
    if alignment:
        for ticker, res in alignment.get("tickers", {}).items():
            if ticker not in reports:
                continue
            imp = settings["validation"]["tz_improvement_threshold"]
            if (res["best_shift_hours"] != 0
                    and res["best_match"] - res["match_at_zero"] >= imp):
                reports[ticker]["warnings"].append({
                    "code": "TZ_SHIFT_SUSPECT",
                    "message": (f"метки времени {ticker} лучше совпадают с {alignment['reference_ticker']} "
                                f"при сдвиге {res['best_shift_hours']} ч "
                                f"(совпадение {res['best_match']:.0%} против {res['match_at_zero']:.0%} без сдвига) — "
                                f"возможная ошибка временной зоны"),
                    "count": 1})
                reports[ticker]["status"] = "warnings" if reports[ticker]["status"] == "ok" \
                    else reports[ticker]["status"]
    summary = {
        "tickers_total": len(reports),
        "status_ok": sum(1 for r in reports.values() if r["status"] == "ok"),
        "status_warnings": sum(1 for r in reports.values() if r["status"] == "warnings"),
        "status_errors": sum(1 for r in reports.values() if r["status"] == "errors"),
        "tz_alignment": alignment,
    }
    return reports, summary


def quality_markdown(reports: Dict[str, Dict], summary: Dict[str, Any]) -> str:
    lines = ["# Отчёт качества данных", ""]
    lines.append(f"Инструментов: {summary['tickers_total']}; "
                 f"ok: {summary['status_ok']}, предупреждения: {summary['status_warnings']}, "
                 f"ошибки: {summary['status_errors']}.")
    lines.append("")
    for ticker, rep in reports.items():
        lines.append(f"## {ticker} — статус: **{rep['status']}** ({rep['rows']} строк)")
        st = rep["stats"]
        lines.append(f"- период исходных данных (до исследовательской фильтрации): "
                     f"{st.get('first_timestamp')} … {st.get('last_timestamp')}"
                     + (f"; {st['timestamp_tz']}" if st.get("timestamp_tz") else "")
                     + f"; медианный интервал: {st.get('median_interval_minutes')} мин")
        fp = rep.get("filtered_period")
        if fp:
            if fp.get("rows"):
                lines.append(f"- период анализа (после исследовательской фильтрации): "
                             f"{fp.get('first_timestamp')} … {fp.get('last_timestamp')} "
                             f"({fp.get('rows')} строк)")
            else:
                lines.append("- период анализа: тикер исключён из анализа "
                             "(после фильтрации не осталось строк)")
        for kind, label in (("errors", "Ошибки"), ("warnings", "Предупреждения")):
            for item in rep[kind]:
                lines.append(f"- {label}: [{item['code']}] {item['message']} "
                             f"(count={item['count']})")
        if not rep["errors"] and not rep["warnings"]:
            lines.append("- проблем не обнаружено")
        lines.append("")
    al = summary.get("tz_alignment")
    if al:
        lines.append("## Проверка совпадения меток времени между инструментами")
        lines.append(f"Эталон: {al['reference_ticker']}.")
        for ticker, res in al.get("tickers", {}).items():
            lines.append(f"- {ticker}: совпадение без сдвига {res['match_at_zero']:.0%}, "
                         f"лучший сдвиг {res['best_shift_hours']} ч "
                         f"(совпадение {res['best_match']:.0%})")
        lines.append("")
    return "\n".join(lines)
