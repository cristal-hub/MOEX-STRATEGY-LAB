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

STAGE5_VERSION = "stage5-correction07-1.0.0"

# ---------------------------------------------------------------- цели
HORIZONS = [3, 6, 12, 24, 48]
THRESHOLDS_ATR = [1.5, 2.0, 2.5]
ATR_PERIOD = 14  # Wilder, как в Stage 1/2 (config features.atr_period)

# --------------------------------------------------- статистика (заморожено)
STATS = {
    # семейства гипотез; BH/FDR внутри каждого семейства отдельно
    "families": ["univariate", "tercile", "sequence"],
    "fdr_q": 0.10,                          # синоним alpha_screen (IS/VAL)
    # --- Correction 06: пороги разведены (ТЗ §1.3–1.6) -------------------
    # alpha_screen=0.10 — порог IS/VAL screening (BH); он НИКОГДА не
    # смешивается с порогом подтверждения OOS alpha_oos_confirmation=0.05
    # (основной FDR — BY). В вердиктах это отдельные колонки alpha (=0.05)
    # и alpha_screen (=0.10).
    "alpha_screen": 0.10,
    "alpha_oos_confirmation": 0.05,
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
        "min_prop_diff": 0.01,  # практическая значимость prop_diff (Correction 03)
    "min_lift_ci_lower": 1.10,              # отбор на IS/VAL (точечно и по CI)
    "confirm_lift_point": 1.25,             # порог экономического размера эффекта
    "min_tickers_agree": 4,                 # из 5 — для категории «Подтверждённая»
    # --- Correction 01: явная система семейств гипотез -------------------
    # Каждая строка итога несёт: family, m_hypotheses, raw p, adjusted q,
    # correction_method, alpha. IS/VAL/OOS никогда не смешиваются в одном
    # семействе: отбор на IS/VAL — это селекция, OOS-семейство состоит из
    # ВСЕХ кандидатов, реально оценённых на OOS (прошедших VAL).
    "hypothesis_families": {
        "U_IS": "univariate IS screen: признак(42) x горизонт(5) x порог(3) x направление(2), m=1260, BH q<0.10",
        "T_IS": "tercile IS screen: признак(42) x горизонт(5) x порог(3) x направление(2) x сторона(2), m=2520, BH q<0.10",
        "S_IS": "sequence IS screen: шаблон(7) x 5 x 3 x 2, m=210, BH q<0.10",
        "VAL_C": "VAL confirmation: все IS-кандидаты (селекция), m=n_candidates, BH q<0.10",
        "OOS_C": "OOS final: все VAL-выжившие (селекция), m=n_survivors, "
                 "BY q<0.05 — основной метод в verdict (Correction 06); "
                 "BH q<0.05 по тем же p — сравнительный, в решении не "
                 "участвует",
    },
    "correction_method": "BY/FDR (stats_tools.benjamini_yekutieli: "
                         "panel_permutation_pvalue_within_date), "
                         "alpha_oos_confirmation=0.05; сравнительный: BH "
                         "(stats_tools.bh_strict); screening IS/VAL: BH "
                         "alpha_screen=0.10",
    # --- Correction 06: семейства, лишённые права подтверждения ----------
    # MC-калибровка 171 ячейки (Wilson upper > допуска при n>=500 на
    # alpha=0.05): univariate (unequal_vol fp=0.0600 upper=0.0765)
    # -> METHOD_NOT_VALIDATED. tercile: CALIBRATED@0.05.
    # Correction 07: sequence CALIBRATED@0.05 после поправки №5
    # (MC-симулятор применяет production-прореживание; overlapping
    # sequence fp 0.0940 -> 0.0030, upper 0.0088 <= 0.075 — прежний
    # FAIL был артефактом отсутствия прореживания в MC-сценарии).
    # univariate остаётся запрещённым: unequal_vol fp=0.0600
    # (upper 0.0765 > 0.075) не устранён (поправка №4 отклонена).
    "families_confirmation_banned": ["univariate"],
    # --- Correction 01: доверительный интервал как часть решения ---------
    "ci_policy": {
        "required_for_confirmation": True,   # без фактически рассчитанного CI подтверждение невозможно
        "method": "date_block_bootstrap",
        "unit": "(ticker, trading_date) — все бары даты перемещаются вместе",
        "block_dates": 5,
        "block_justification": "максимальное окно признаков 50 баров ~ 1 торговый день; "
                               "режимы объёма/волатильности сохраняются между соседними днями; "
                               "блок из 5 торговых дней покрывает эту память; "
                               "чувствительность к {2, 5, 10} — обязательна (ci_sensitivity)",
        "n_replicates": 2000,
        "seed": "SHA256(freeze|ключ кандидата|тикер|метод|размер блока) — полностью "
                "детерминирован, без встроенного Python hash()",
        "statistic": "univariate: Cliff's delta (null=0); tercile/sequence: lift (null=1)",
        "min_distinct_dates": 30,
        "min_calendar_dates": 30,
        "min_event_dates": 10,
        "min_control_dates": 10,
        "min_permutation_units": 2,   # Correction 06: гейт единиц перестановки
        # Correction 06: порог подтверждения = alpha_oos_confirmation
        # (основной FDR — BY при произвольной зависимости p; MC-калибровка
        # 171 ячейки mc_inference_validation.py: tercile/sequence
        # CALIBRATED@0.05, univariate METHOD_NOT_VALIDATED@0.05 —
        # подтверждения univariate запрещены на рабочем пороге).
        "calibration_factor": 1.0,
        "alpha_confirmed": 0.05,
        # --- Correction 06: OOS p-value — точная условная перестановка ---
        "p_method": "panel_permutation_pvalue_within_date",
        "p_null_hypothesis": "H0: согласована с estimand гипотезы "
                             "(univariate: Cliff's delta = 0; tercile: "
                             "p_group - p_mid = 0; sequence: p_pattern - "
                             "p_not_pattern = 0). P-value = точный "
                             "условный перестановочный тест: метки "
                             "event/contrast перемешиваются ВНУТРИ каждой "
                             "активной синхронной календарной даты при "
                             "фиксированных размерах групп; временная "
                             "структура признака и синхронность тикеров "
                             "не разрушаются; p = (1 + #{|T*| >= "
                             "|T_obs|})/(B+1), T* — тот же estimand",
        "p_implementation": "Correction 06: "
                            "stats_tools.panel_permutation_pvalue "
                            "(полная перестановка меток внутри дат: delta "
                            "через z^T S z - z^T A по s-матрице g_rows, "
                            "prop_diff через EG*/EM* по target-векторам "
                            "дат); активные даты (есть обе группы) — "
                            "перестановочные единицы; < 2 единиц -> NaN "
                            "(insufficient_permutation_units, fail-closed); "
                            "B=2000; seed = SHA256(freeze|кандидат|"
                            "oos_panel_wild)",
        "p_calibration": "MC-калибровка производственного симулятора "
                         "mc_inference_validation.py (171 ячейка: 19 "
                         "сценариев x 3 семейства x 3 alpha, пилот 250/"
                         "extended 700/confirm 1500|1000, Wilson 90% CI): "
                         "tercile/sequence PASS@0.05 -> CALIBRATED; "
                         "univariate методологический FAIL@0.05 на 5 "
                         "сценариях (FP 0.057..0.068, Wilson upper "
                         "0.076..0.087 > 0.075) -> METHOD_NOT_VALIDATED, "
                         "подтверждения univariate запрещены (см. "
                         "STAGE5_CORRECTION_06_MONTE_CARLO_REPORT.md)",
        "p_limits": "перестановочный тест точен только при условной "
                    "обменяемости меток внутри дат; при её нарушении "
                    "(кластеризация меток) валидность обеспечивается "
                    "ЭМПИРИЧЕСКИ (MC по §3 METHOD_SPEC); гейты: >= 30 "
                    "календарных дат, >= 10 событийных дат, >= 10 "
                    "контрольных дат, >= 2 перестановочных единицы; "
                    "ноль подтверждений допустим",
        "ci_method": "panel_sync_date_block_bootstrap_sufficient_stats",
        "ci_null_hypothesis": "CI относится к тому же estimand, что и "
                              "p-value и effect (delta / prop_diff), null=0",
        "null_exclusion": "подтверждение запрещено, если CI накрывает null",
        "sensitivity_block_dates": [2, 5, 10],
    },
    "missing_stat_policy": "любая отсутствующая/нечисловая статистика (oos q, CI, эффект) "
                           "запрещает подтверждение -> категория Недостаточно данных",
    "ticker_scope": "universal_5of5 | multi_4of5 | single_ticker — подпись повторяемости (§6)",
    "economic_thresholds_frozen": "min_abs_delta=0.05 (delta), confirm_lift_point=1.25 (lift) — "
                                  "зафиксированы в Stage 5 до OOS и не меняются Correction 01",
    # --- вердикты (строгий порядок проверки) ----------------------------
    "verdict_rules_v5": [
        "1. Недостаточно данных: oos n_event<50 ИЛИ n_control<200 ИЛИ любая "
        "обязательная статистика отсутствует/не числовая (oos q, CI, эффект); "
        "причина каждого гейта пишется в data_sufficiency_diagnostics.csv "
        "(Correction 06).",
        "2. Подтверждённая (Correction 06): val_pass И oos_q<0.05, где q "
        "рассчитан BY (benjamini_yekutieli, fail-closed пересчёт из "
        "panel_permutation_pvalue_within_date при p_status=ok, >= 30 "
        "календарных дат, >= 2 перестановочных единицы) семейства OOS_C, И "
        "точечный эффект >= порога И знак эффекта совпадает IS->VAL->OOS И "
        "date-block bootstrap CI (B=2000, блок 5 дат) НЕ накрывает null И "
        "согласие знака >= 4 из 5 тикеров; подтверждение univariate "
        "гипотез ЗАПРЕЩЕНО (METHOD_NOT_VALIDATED@0.05 по MC-калибровке).",
        "3. Нестабильная: согласие < 4 тикеров или смена знака между VAL и OOS.",
        "4. Перспективная: val_pass и точечный эффект >= порога на IS и VAL, "
        "но OOS-условия (q/CI) не выполнены.",
        "5. Не подтверждено: остальные.",
    ],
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
    """Канонический снимок методики (детерминированный порядок ключей).

    Correction 06: снимок включает method_spec ЦЕЛИКОМ — любое изменение
    привязки идентификатора метода к фактической функции меняет FREEZE_SHA
    и делает результаты неповторимыми (это видно).
    """
    from . import method_spec  # лениво: без циклического импорта
    return {
        "stage5_version": STAGE5_VERSION,
        "method_spec": method_spec.method_spec_dict(),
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
