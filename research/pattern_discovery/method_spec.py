"""Stage 5 Correction 06: центральная спецификация метода (ТЗ §1).

Correction 07 — протокол экспериментов (все до просмотра итоговых
вердиктов пересимуляции, фиксированные сиды C06):
* Поправка №4 (ОТКЛОНЕНА): стратификация единиц перестановки по
  (тикер, дата) для Cliff's delta — fp ar1_03 pilot@0.05 0.056 -> 0.096
  (перестановка не ресэмплирует межтикерные пары, тест анти-консервативен
  на чистых сценариях). Per-ticker стандартизация признака —
  fp unequal_vol 0.0600 -> 0.0650 (не устраняет причину).
* Поправка №5 (ПРИНЯТА): MC-симулятор применяет production-прореживание
  stride=horizon per (тикер, блок) во ВСЕХ путях (identical _thin_mask).
  Причина: MC-сценарий overlapping строил перекрывающиеся события
  (stride=1) и подавал их в p-машину без production-прореживания —
  проверялся путь, которого нет в production. Результат (n=1000/с
  ячейка, alpha=0.05): overlapping univariate fp 0.0710 -> 0.0450
  (upper 0.0597 <= 0.075 PASS); overlapping sequence fp 0.0940 -> 0.0030
  (upper 0.0088 PASS); идемпотентность для неперекрывающихся сценариев
  byte-проверена (iid tercile pilot@0.05 n=250 rej=9 fp=0.036 == C06).
* Ограничение (не устранено): unequal_vol univariate fp=0.0600
  (upper 0.0765 > 0.075) — запрет подтверждений univariate сохраняется.

Единственный источник имён методов. Каждый идентификатор привязан к
фактической функции через атрибут ``_method_id`` (stats_tools.py);
``validate_method_config()`` завершает запуск ошибкой при любом
расхождении конфигурации с фактом (fail-closed). Вызывается из
``run_stage5.main()`` ДО расчётов и из ``panel_inference()`` перед
каждым панельным выводом.

Слои метода (Correction 06):
* p-value OOS          — panel_permutation_pvalue_within_date;
* CI                   — panel_sync_date_block_bootstrap_sufficient_stats;
* диагностический p    — wild_cluster_rademacher_by_date_diag (в решениях
                         не участвует);
* FDR IS/VAL screening — BH, alpha_screen = 0.10;
* FDR OOS основной     — BY, alpha_oos_confirmation = 0.05;
* FDR OOS сравнительный— BH (только для отчётности, в решении не
                         участвует).
Screening-порог 0.10 никогда не смешивается с порогом подтверждения 0.05:
в вердиктах это отдельные колонки alpha (=0.05, порог OOS_C) и
alpha_screen (=0.10).
"""
from __future__ import annotations

from typing import Dict

from .frame import Stage5Error
from . import stats_tools

__all__ = ["METHOD_SPEC", "method_spec_dict", "validate_method_config",
           "alpha_screen_value", "alpha_oos_confirmation_value"]

STAGE5_METHOD_VERSION = "stage5-correction07-1.0.0"

ALPHA_SCREEN = 0.10                 # порог IS/VAL screening (BH)
ALPHA_OOS_CONFIRMATION = 0.05      # порог OOS confirmation (BY — основной)

METHOD_SPEC: Dict[str, Dict[str, str]] = {
    "p_value_oos": {
        "id": "panel_permutation_pvalue_within_date",
        "implementation": "research.pattern_discovery.stats_tools."
                          "panel_permutation_pvalue",
        "description": "точный условный перестановочный тест: метки "
                       "event/contrast перемешиваются ВНУТРИ каждой "
                       "активной синхронной календарной даты при "
                       "фиксированных размерах групп; статистика — тот же "
                       "estimand, что у point estimate; двусторонний "
                       "p = (1+#{|T*|>=|T_obs|})/(B+1); минимум 2 "
                       "перестановочные единицы, иначе NaN (fail-closed). "
                       "Correction 07: p-машина не изменялась; изменение — "
                       "в MC-симуляторе (поправка №5: production-"
                       "прореживание stride=horizon во всех путях MC); "
                       "эксперименты Correction 07 — стратификация единиц "
                       "по (тикер, дата) и per-ticker стандартизация "
                       "признака — ОТКЛОНЕНЫ (см. METHOD_SPEC header)",
    },
    "confidence_interval": {
        "id": "panel_sync_date_block_bootstrap_sufficient_stats",
        "implementation": "research.pattern_discovery.stats_tools."
                          "panel_block_bootstrap_contrast",
        "description": "панельный date-block bootstrap достаточных "
                       "статистик: блоки календарных дат из реальных "
                       "continuity-разрезов, частоты дат, все пары "
                       "реплики (включая межблочные) с кратностями; тот "
                       "же estimand, что у p-value и эффекта",
    },
    "p_value_diagnostic": {
        "id": "wild_cluster_rademacher_by_date_diag",
        "implementation": "research.pattern_discovery.stats_tools."
                          "wild_cluster_pvalue",
        "description": "wild cluster bootstrap Радемахера по календарным "
                       "датам — ТОЛЬКО диагностический метод, в решения "
                       "не входит",
    },
    "fdr_screening": {
        "id": "BH",
        "implementation": "research.pattern_discovery.stats_tools."
                          "bh_strict (NaN-исключающая реализация Correction 03); "
                          "Stage 3 research.robustness.benjamini_hochberg "
                          "остаётся без изменений",
        "description": "Benjamini-Hochberg внутри семейства U_IS/T_IS/"
                       "S_IS и VAL_C при alpha_screen=0.10",
    },
    "fdr_oos_primary": {
        "id": "BY",
        "implementation": "research.pattern_discovery.stats_tools."
                          "benjamini_yekutieli",
        "description": "Benjamini-Yekutieli при произвольной зависимости "
                       "p (общие события, пересекающиеся горизонты, "
                       "up/down пары, коррелирующие признаки); основной "
                       "метод OOS_C при alpha_oos_confirmation=0.05",
    },
    "fdr_oos_comparative": {
        "id": "BH",
        "implementation": "research.pattern_discovery.stats_tools.bh_strict",
        "description": "BH по тем же OOS p — сравнительный метод для "
                       "отчётности; подтверждение определяется ТОЛЬКО BY",
    },
}


def method_spec_dict() -> dict:
    """Словарь спецификации для артефактов (pipeline_reports.json ключ
    ``method_spec``, snapshot.json ``method_spec`` в freeze,
    run_manifest.json ``provenance.algorithms``)."""
    return {
        "stage5_method_version": STAGE5_METHOD_VERSION,
        "alpha_screen": ALPHA_SCREEN,
        "alpha_oos_confirmation": ALPHA_OOS_CONFIRMATION,
        "methods": {k: dict(v) for k, v in METHOD_SPEC.items()},
        "estimands": {
            "univariate": "Cliff's delta = 0 (P(X_ev>X_ct)=P(X_ev<X_ct))",
            "tercile": "prop_diff_vs_mid = 0 (p_group - p_mid)",
            "sequence": "prop_diff_vs_not_pattern = 0",
        },
        "null_rule": "point estimate, CI, p-value и verdict относятся к "
                     "одному estimand и одной маске наблюдений",
        "min_data_requirements": {
            "min_calendar_dates": 30,
            "min_event_dates": 10,
            "min_control_dates": 10,
            "min_n_event": 50,
            "min_n_control": 200,
            "min_permutation_units": 2,
        },
    }


def alpha_screen_value() -> float:
    return ALPHA_SCREEN


def alpha_oos_confirmation_value() -> float:
    return ALPHA_OOS_CONFIRMATION


def _bound_fn_id(fn) -> str:
    return str(getattr(fn, "_method_id", None) or "")


def validate_method_config(stats: dict) -> None:
    """Fail-closed сверка конфигурации с фактом (ТЗ §1.10).

    Любое расхождение конфигурационного словаря stats с фактическими
    реализациями (атрибуты _method_id фактических функций) или с
    зафиксированными порогами завершает запуск Stage5Error ДО расчётов.
    """
    problems = []
    ci = stats.get("ci_policy", {})

    # 1. p-value OOS
    pid = _bound_fn_id(stats_tools.panel_permutation_pvalue)
    if pid != METHOD_SPEC["p_value_oos"]["id"]:
        problems.append(f"p_value_oos: фактическая функция привязана к "
                        f"'{pid}', ожидался "
                        f"'{METHOD_SPEC['p_value_oos']['id']}'")
    if ci.get("p_method") != pid:
        problems.append(f"ci_policy.p_method={ci.get('p_method')!r} != "
                        f"фактический _method_id={pid!r}")

    # 2. CI
    cid = _bound_fn_id(stats_tools.panel_block_bootstrap_contrast)
    if cid != METHOD_SPEC["confidence_interval"]["id"]:
        problems.append(f"confidence_interval: фактическая функция "
                        f"привязана к '{cid}', ожидался "
                        f"'{METHOD_SPEC['confidence_interval']['id']}'")
    if ci.get("ci_method") != cid:
        problems.append(f"ci_policy.ci_method={ci.get('ci_method')!r} != "
                        f"фактический _method_id={cid!r}")

    # 3. диагностический wild (в решениях не участвует)
    wid = _bound_fn_id(stats_tools.wild_cluster_pvalue)
    if wid != METHOD_SPEC["p_value_diagnostic"]["id"]:
        problems.append("p_value_diagnostic: расхождение _method_id")

    # 4. FDR: основной OOS — BY; screening и сравнительный — BH
    by_id = _bound_fn_id(stats_tools.benjamini_yekutieli)
    bh_id = _bound_fn_id(stats_tools.bh_strict)
    if by_id != METHOD_SPEC["fdr_oos_primary"]["id"]:
        problems.append("fdr_oos_primary: расхождение _method_id BY")
    if bh_id != METHOD_SPEC["fdr_screening"]["id"] \
            or bh_id != METHOD_SPEC["fdr_oos_comparative"]["id"]:
        problems.append("fdr_screening/comparative: расхождение _method_id BH")
    cm = str(stats.get("correction_method", ""))
    if "BY" not in cm or by_id not in cm:
        problems.append(f"correction_method={cm!r} не называет основной "
                        f"метод BY ({by_id!r})")

    # 5. пороги: screening 0.10 и confirmation 0.05 разведены
    if float(stats.get("alpha_screen", -1.0)) != ALPHA_SCREEN:
        problems.append(f"stats.alpha_screen={stats.get('alpha_screen')!r} "
                        f"!= {ALPHA_SCREEN}")
    if float(stats.get("alpha_oos_confirmation", -1.0)) \
            != ALPHA_OOS_CONFIRMATION:
        problems.append(
            f"stats.alpha_oos_confirmation="
            f"{stats.get('alpha_oos_confirmation')!r} != "
            f"{ALPHA_OOS_CONFIRMATION}")
    if float(ci.get("alpha_confirmed", -1.0)) != ALPHA_OOS_CONFIRMATION:
        problems.append(
            f"ci_policy.alpha_confirmed={ci.get('alpha_confirmed')!r} != "
            f"{ALPHA_OOS_CONFIRMATION}")

    # 6. минимальные требования к данным — не ослабляются (ТЗ §6)
    req = method_spec_dict()["min_data_requirements"]
    for key in ("min_calendar_dates", "min_event_dates", "min_control_dates"):
        if int(ci.get(key, -1)) != req[key]:
            problems.append(f"ci_policy.{key}={ci.get(key)!r} != {req[key]}")
    for key in ("min_group_n_event", "min_group_n_control"):
        if int(stats.get(key, -1)) != req[{"min_group_n_event":
                                           "min_n_event",
                                           "min_group_n_control":
                                           "min_n_control"}[key]]:
            problems.append(f"stats.{key}={stats.get(key)!r} ослаблен")
    if int(ci.get("min_permutation_units", -1)) != \
            req["min_permutation_units"]:
        problems.append("ci_policy.min_permutation_units != 2")

    if problems:
        raise Stage5Error("validate_method_config (fail-closed, ТЗ §1.10): "
                          + "; ".join(problems))
