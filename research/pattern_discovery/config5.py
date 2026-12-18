"""Stage 5 — Discovery of Recurring Market Patterns: замороженная методика.

RESEARCH ONLY. Все параметры исследования зафиксированы ДО просмотра
результатов (pre-registration). Хэш канонического JSON этого словаря
(FREEZE_SHA) печатается в отчётах и снимке запуска; изменение любого
поля после прогона делает результаты неповторимыми и это видно.

Целевая переменная и признаки определены в STAGE5_METHODOLOGY.md и
здесь продублированы ровно в том же виде. Пороги и горизонты не
подбирались по результатам — они зафиксированы этим файлом.
"""
from __future__ import annotations

import copy
import hashlib
import json

STAGE5_VERSION = "stage5-1.0.0"

# ---------------------------------------------------------------- цели
HORIZONS = [3, 6, 12, 24, 48]
THRESHOLDS_ATR = [1.5, 2.0, 2.5]
ATR_PERIOD = 14  # Wilder, как в Stage 1/2 (config features.atr_period)

# --------------------------------------------------- статистика (заморожено)
STATS = {
    # семейства гипотез; BH/FDR внутри каждого семейства отдельно
    "families": ["univariate", "tercile", "sequence"],
    "fdr_q": 0.10,
    "tercile_source": "is_pooled",          # точки разбиения — только IS, все тикеры вместе
    "bootstrap": {
        "method": "date_block",             # единица ресэмплинга — торговая дата тикера
        "block_dates": 5,                   # блок = 5 подряд идущих дат календаря (ticker, date)
        "n_replicates": 2000,
        "seed_base": 20261117,              # сид детерминирован снимком, не случайный
    },
    "z_alpha": 1.959963985,                 # двусторонний 95%
    "control_definition": "наблюдение без сильного движения при том же пороге: "
                          "up=False И dn=False (|r_atr| < thr)",
    "min_group_n_event": 50,                # ниже — категория «Недостаточно данных»
    "min_group_n_control": 200,
    "min_abs_delta": 0.05,                  # Cliff's delta: минимальный размер эффекта кандидата
    "min_lift_ci_lower": 1.10,              # отбор на IS/VAL (точечно и по CI)
    "confirm_lift_point": 1.25,             # порог экономического размера эффекта
    "min_tickers_agree": 4,                 # из 5 — для категории «Подтверждённая»
    "val_criteria": "fdr_q_pass_and_lift_ci_lower_gt_1_and_same_sign",
    "oos_criteria": {
        "confirmed": ["val_pass", "oos_lift_point_ge_1.25",
                      "oos_wilson_lower_gt_1", "oos_same_sign",
                      "tickers_agree_ge_4_of_5"],
        "promising": ["is_and_val_lift_point_gt_1.25_but_missing_strict_conditions"],
        "unstable": ["effect_on_lt_4_tickers_or_sign_flip_between_periods"],
        "not_confirmed": ["insufficient_statistical_grounds"],
        "insufficient_data": ["n_event_lt_50_or_n_control_lt_200"],
    },
    # перекрытие горизонтов: наблюдения одного движения коррелированы,
    # поэтому p/CI считаются с ресэмплингом по датам; независимость
    # соседних баров НЕ предполагается нигде.
}

# --------------------------------------------------------------- признаки
# base — колонки Stage 1 add_features (переиспользуемые без изменения кода);
# s5 — собственные признаки Stage 5; binary — свечные/объёмные шаблоны.
FEATURES_BASE = [
    "ret_1", "ret_3", "ret_6", "ret_12", "ret_24",
    "rel_volume", "vol_vs_max_prev", "vol_change_pct",
    "atr_frac", "atr_pct_change", "atr_pct_rank_in_window",
    "hv_per_bar_pct",
    "body_to_range", "close_position",
    "dist_to_local_max", "dist_to_local_min",
    "drawdown_from_peak", "bars_since_peak", "bars_since_trough",
]
FEATURES_S5 = {
    # цена и структура свечей
    "range_over_atr": "range[t] / atr[t] — диапазон свечи в единицах ATR",
    "range_change_3": "range[t] / range[t-3] - 1 — изменение диапазона",
    "upper_shadow_ratio": "upper_shadow[t] / range[t] (0 если range=0)",
    "lower_shadow_ratio": "lower_shadow[t] / range[t] (0 если range=0)",
    "signed_body_ratio": "(close[t]-open[t]) / range[t] — направленное тело",
    "streak_signed": "число подряд идущих свечей того же направления, знак = направление (+вверх/-вниз)",
    "alternation_6": "доля смен направления close за последние 6 переходов (бары t-6..t)",
    "price_compression_24": "max(close,t-23..t)/min(close,t-23..t) - 1 — сжатие цены",
    "range_rel_mean_24": "range[t] / mean(range,t-23..t-1) — текущая свеча против средней",
    "accel_ret_3": "ret_3[t] - ret_3[t-3] — ускорение/замедление",
    # объём (окна только из ПРОШЛЫХ баров: сдвиг на 1 перед rolling)
    "vol_z_24": "(v[t]-mean(v,t-24..t-1)) / std(v,t-24..t-1)",
    "vol_burst_3": "v[t] / mean(v,t-3..t-1) — всплеск объёма",
    "vol_decay_6_12": "mean(v,t-6..t-1) / mean(v,t-12..t-1) — затухание объёма",
    "vol_trend_6_24": "mean(v,t-6..t-1) / mean(v,t-24..t-1)",
    "signed_rel_volume": "sign(close[t]-open[t]) * rel_volume[t] — объём с направлением",
    # волатильность
    "atr_change_6": "atr[t] / atr[t-6] - 1",
    "atr_ratio_50": "atr[t] / mean(atr,t-49..t) — текущий ATR к историческому уровню",
    "hv_ratio_50": "hv_per_bar_pct[t] / mean(hv_per_bar_pct,t-49..t)",
    # составные (логически обоснованные комбинации, не перебор)
    "comp_price_vol": "sign(ret_6[t]) * vol_z_24[t] — направленное движение с объёмом",
    "comp_range_vol": "range_over_atr[t] * rel_volume[t] — расширение диапазона с объёмом",
    "comp_squeeze": "atr_pct_rank_in_window[t] * price_compression_24[t] — двойное сжатие",
    "comp_body_vol": "body_to_range[t] * rel_volume[t] — сильная свеча с объёмом",
    "comp_vol_atr": "rel_volume[t] * atr_ratio_50[t] — объём против режима волатильности",
}
FEATURES_BINARY = {
    "seq3_up": "3 подряд растущих close (bar_direction последних 3 баров == +1)",
    "seq3_dn": "3 подряд падающих close",
    "narrow3": "max(range,t-2..t) < 0.6 * mean(range,t-24..t-1) — сжатие диапазона",
    "volspike_up": "rel_volume >= 2.0 и растущая свеча",
    "volspike_dn": "rel_volume >= 2.0 и падающая свеча",
    "inside_bar": "high[t]<high[t-1] и low[t]>low[t-1]",
    "outside_bar": "high[t]>high[t-1] и low[t]<low[t-1]",
}
BASE_EXTRA_RET_HORIZONS = [24]  # ret_24 добавляется через параметр add_features

FEATURE_NAMES_BASE = list(FEATURES_BASE)
FEATURE_NAMES_S5 = list(FEATURES_S5)
FEATURE_NAMES_BINARY = list(FEATURES_BINARY)

# Число проверяемых гипотез (для отчёта о множественности):
#   univariate: |непрерывные признаки| × |H| × |THR| × 2 направления
#   tercile:    те же признаки × H × THR × 2 направления × 2 стороны (low/high vs mid)
#   sequence:   |бинарные шаблоны| × H × THR × 2 направления
N_FEATURES_CONTINUOUS = len(FEATURE_NAMES_BASE) + len(FEATURE_NAMES_S5)
_GRID = len(HORIZONS) * len(THRESHOLDS_ATR) * 2
N_HYPOTHESES = {
    "univariate": N_FEATURES_CONTINUOUS * _GRID,
    "tercile": N_FEATURES_CONTINUOUS * _GRID * 2,
    "sequence": len(FEATURE_NAMES_BINARY) * _GRID,
}

# ------------------------------------------------------------------- потоки
SELECTION_FLOW = [
    "1. IS (0.6 периода, хронологически первый): разведка — все семейства, "
    "BH/FDR внутри семейства; кандидаты = q<0.10 И lift точечно>1 "
    "И нижняя граница lift-CI>1.10 И n_event>=50.",
    "2. VAL (следующие 0.2): кандидаты IS переоцениваются с ТЕМИ ЖЕ точками "
    "разбиения (IS terciles); выживают совпадающие по знаку с q<0.10.",
    "3. OOS (последние 0.2): финальная оценка выживших, БЕЗ какого-либо "
    "пересмотра признаков/порогов/правил; результат фиксируется как есть.",
]

LOOKAHEAD_POLICY = (
    "Признаки на баре t используют только бары <= t (включая t). Целевая "
    "переменная использует только бары t+1..t+h и только внутри блока "
    "(continuity_id, segment): окно, пересекающее границу блока или "
    "IS/VAL/OOS, исключается (по аналогии с event_study Stage 2). ATR(t) — "
    "Wilder на закрытых барах <= t. Нормализация признаков объёма/волатильности "
    "— скользящие окна из прошлых баров (сдвиг на 1 перед rolling). Будущие "
    "High/Low используются ТОЛЬКО как отдельные диагностические метрики "
    "MFE/MAE (max favorable/adverse excursion), никогда как признаки."
)


def snapshot() -> dict:
    """Канонический снимок методики (детерминированный порядок ключей)."""
    return {
        "stage5_version": STAGE5_VERSION,
        "horizons": list(HORIZONS),
        "thresholds_atr": list(THRESHOLDS_ATR),
        "atr_period": ATR_PERIOD,
        "segments": {"is": 0.6, "val": 0.2, "oos": 0.2},
        "features_base": FEATURE_NAMES_BASE,
        "features_s5": dict(FEATURES_S5),
        "features_binary": dict(FEATURES_BINARY),
        "base_extra_ret_horizons": list(BASE_EXTRA_RET_HORIZONS),
        "n_hypotheses": dict(N_HYPOTHESES),
        "stats": STATS,
        "selection_flow": SELECTION_FLOW,
        "lookahead_policy": LOOKAHEAD_POLICY,
    }


def freeze_sha() -> str:
    """SHA256 канонического JSON снимка (детерминированный)."""
    blob = json.dumps(snapshot(), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def frozen_copy() -> dict:
    return copy.deepcopy(snapshot())
