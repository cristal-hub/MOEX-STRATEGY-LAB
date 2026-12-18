# STAGE5_CORRECTION_03_REPORT

Дата: 2026-12-18 · База: фактический HEAD `1f8c6a1` (Correction 02) ·
Версия: `stage5-correction03-1.0.0` · Прогон: `reports/stage5/S5_c731d8008e19/`.

## 1. Найденные дефекты и исправления

| № | Дефект | Исправление |
|---|---|---|
| 1 | Кластеры = (ticker, date, block_id): 5 тикеров одной даты получали 5 независимых весов/ресэмплов; число «независимых дат» подменялось числом ticker/date комбинаций (90 вместо 9 реальных дат) | Единица синхронизации — общая календарная дата (union дат панели); все тикеры даты ресэмплируются вместе (один блок/пересчёт знаменателей); гейты считают УНИКАЛЬНЫЕ даты |
| 2 | Несогласованность estimands: univariate effect/CI = Cliff's delta, p = разность средних (разные H0); tercile effect/CI = prop_diff vs mid, p = prop_diff vs base | Единый estimand на гипотезу: delta (univariate), prop_diff_vs_mid (tercile), prop_diff_vs_not_pattern (sequence); вклады → point → CI → p на одной структуре; assert sum(contrib)==point |
| 3 | Tercile вклады при NaN признака: базовая доля вычиталась и на строках с отсутствующим значением, знаменатели масок рассогласованы | Единая valid-маска (finite(feature)) в числителе, знаменателе, вкладах и оценке; fail-closed проверка суммы вкладов; 10 тест-кейсов пропусков |
| 4 | (найден при перепроверке) wild cluster bootstrap WCU антиконсервативен на синхронно кластеризованных метках: FP@0.10 = 0.38–0.44 | Метод заменён на панельный block-pairs bootstrap (FP@0.10 = 0.134–0.174; FP@0.05 = 0.084–0.103) + порог alpha_confirmed = 0.05 + гейты ≥10 событийных/контрольных дат; выбор измерен на 5 стресс-сценариях × 3 alpha |
| 5 | BH (Stage 3 `benjamini_hochberg`, защищён) «заражал» q соседей через NaN | Строгая обёртка `bh_strict` в Stage 5: NaN исключаются из семейства (q=NaN), m_valid |

## 2. Затронутые файлы

`research/pattern_discovery/stats_tools.py` (cliff_delta_contributions,
prop_diff_contributions, panel_blocks_from_cuts, panel_pairs_pvalue,
percentile_ci, bh_strict), `analysis.py` (panel_structure,
calendar_diagnostics, candidate_panel_stats, panel_inference, v7
verdicts), `config5.py` (версия, p_method, гейты, alpha_confirmed),
`run_stage5.py` (calendar_diagnostics.csv, hypothesis_specification.csv,
bh_strict), `tests/test_correction01/02/pattern_discovery` (адаптация),
новые: `tests/test_correction03.py` (30 тестов),
`verify_stage5_correction03.py`, 4 отчёта, SHA256-снимки,
`reports/stage5/S5_c731d8008e19/`.

## 3. Главное открытие

В OOS-сегменте двухмесячного набора всего **9 уникальных календарных
дат** (плюс 8 дат с event-строками). Correction 01/02 считали «90
единиц» = 9 дат × 5 тикеров × 2 — межтикерная зависимость
размножала объём информации в 10 раз. Гейты Correction 03 честно
отказывают во всех 95 гипотезах: insufficient_calendar_dates.
Это не потеря результатов, а устранение ложной уверенности.

## 4. Подтверждение политики

RESEARCH ONLY / READ ONLY / CSV ONLY / NO NETWORK / NO BROKER API /
NO LIVE ORDERS / NO REAL MONEY — сохранены; двухлетний прогон не
запускался; Stage 1–4 не изменялись (SHA256); исторические отчёты
сохранены.
