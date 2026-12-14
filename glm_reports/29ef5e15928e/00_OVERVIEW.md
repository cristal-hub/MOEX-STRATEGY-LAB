# GLM-пакет MOEX-STRATEGY-LAB (RESEARCH ONLY)

- experiment_id: **29ef5e15928e** (детерминированный, рассчитан из SHA256 данных, настроек и кода)
- период данных: 2025-06-02 10:00:00 … 2025-06-27 18:40:00
- таймфреймы (по медианному интервалу): GAZP: 5m, SBER: 5m
- горизонт анализа (primary): 20 баров; все горизонты: [1, 2, 3, 5, 10, 20, 40]
- данные: OHLCV, загруженные владельцем проекта из файлов (автоматическая загрузка из интернета отсутствует)

## 1. Краткое описание датасета

| ticker | строк | начало | конец | интервал (медиана, мин) | таймфрейм | файл |
|---|---|---|---|---|---|---|
| GAZP | 2100 | 2025-06-02 10:00:00 | 2025-06-27 18:40:00 | 5.0 | 5m | GAZP_synthetic_demo_5m.csv |
| SBER | 2100 | 2025-06-02 10:00:00 | 2025-06-27 18:40:00 | 5.0 | 5m | SBER_synthetic_demo_5m.csv |

## 2. Состав инструментов

- **SBER** — Сбербанк; ожидаемый таймфрейм: 5m; данные в этом запуске: есть
- **GAZP** — Газпром; ожидаемый таймфрейм: 5m; данные в этом запуске: есть
- **LKOH** — Лукойл; ожидаемый таймфрейм: 5m; данные в этом запуске: ОТСУТСТВУЮТ
- **VTBR** — ВТБ; ожидаемый таймфрейм: 5m; данные в этом запуске: ОТСУТСТВУЮТ
- **ROSN** — Роснефть; ожидаемый таймфрейм: 5m; данные в этом запуске: ОТСУТСТВУЮТ

## 3. Качество данных (кратко)

- ok: 0, предупреждения: 2, ошибки: 1 (полный отчёт: data_quality.json)
- LKOH: исключён из анализа — конфликтующие дубликаты (timestamp с разными OHLCV); требуется ручная проверка данных

## 4. Найденные события

| ticker | event_type | direction | segment | n |
|---|---|---|---|---|
| GAZP | breakout_local_high | up | is | 32 |
| GAZP | breakout_local_high | up | oos | 21 |
| GAZP | breakout_local_high | up | val | 18 |
| GAZP | breakout_local_low | down | is | 40 |
| GAZP | breakout_local_low | down | oos | 15 |
| GAZP | breakout_local_low | down | val | 11 |
| GAZP | directional_sequence | down | is | 21 |
| GAZP | directional_sequence | down | oos | 9 |
| GAZP | directional_sequence | down | val | 4 |
| GAZP | directional_sequence | up | is | 15 |
| GAZP | directional_sequence | up | oos | 9 |
| GAZP | directional_sequence | up | val | 3 |
| GAZP | high_relative_volume | neutral | is | 18 |
| GAZP | high_relative_volume | neutral | oos | 8 |
| GAZP | high_relative_volume | neutral | val | 7 |
| GAZP | impulse_down | down | is | 17 |
| GAZP | impulse_down | down | oos | 2 |
| GAZP | impulse_down | down | val | 2 |
| GAZP | impulse_up | up | is | 18 |
| GAZP | impulse_up | up | oos | 13 |
| GAZP | impulse_up | up | val | 6 |
| GAZP | pullback_after_down_impulse | up | is | 18 |
| GAZP | pullback_after_down_impulse | up | oos | 4 |
| GAZP | pullback_after_down_impulse | up | val | 6 |
| GAZP | pullback_after_up_impulse | down | is | 21 |
| GAZP | pullback_after_up_impulse | down | oos | 15 |
| GAZP | pullback_after_up_impulse | down | val | 9 |
| GAZP | return_to_local_range_from_above | down | is | 32 |
| GAZP | return_to_local_range_from_above | down | oos | 20 |
| GAZP | return_to_local_range_from_above | down | val | 18 |
| GAZP | return_to_local_range_from_below | up | is | 40 |
| GAZP | return_to_local_range_from_below | up | oos | 16 |
| GAZP | return_to_local_range_from_below | up | val | 10 |
| GAZP | volatility_expansion | neutral | is | 41 |
| GAZP | volatility_expansion | neutral | oos | 18 |
| GAZP | volatility_expansion | neutral | val | 14 |
| GAZP | volatility_squeeze | neutral | is | 44 |
| GAZP | volatility_squeeze | neutral | oos | 17 |
| GAZP | volatility_squeeze | neutral | val | 10 |
| SBER | breakout_local_high | up | is | 27 |
| SBER | breakout_local_high | up | oos | 5 |
| SBER | breakout_local_high | up | val | 13 |
| SBER | breakout_local_low | down | is | 43 |
| SBER | breakout_local_low | down | oos | 29 |
| SBER | breakout_local_low | down | val | 17 |
| SBER | directional_sequence | down | is | 24 |
| SBER | directional_sequence | down | oos | 12 |
| SBER | directional_sequence | down | val | 5 |
| SBER | directional_sequence | up | is | 23 |
| SBER | directional_sequence | up | oos | 5 |
| SBER | directional_sequence | up | val | 6 |
| SBER | high_relative_volume | neutral | is | 8 |
| SBER | high_relative_volume | neutral | oos | 5 |
| SBER | high_relative_volume | neutral | val | 4 |
| SBER | impulse_down | down | is | 32 |
| SBER | impulse_down | down | oos | 11 |
| SBER | impulse_down | down | val | 10 |
| SBER | impulse_up | up | is | 30 |
| SBER | impulse_up | up | oos | 2 |
| SBER | impulse_up | up | val | 6 |
_показаны первые 60 из 78 строк (полная таблица в CSV)_

## 5. Ключевая статистика (segment=ALL, primary horizon)

| ticker | event_type | direction | n_complete | n_partial_excluded | mfe_median | mae_median | mfe_mae_ratio_of_medians | time_to_mfe_median | insufficient_sample |
|---|---|---|---|---|---|---|---|---|---|
| GAZP | breakout_local_high | up | 70 | 1 | 0.003256 | 0.004220 | 0.779746 | 8.900000 | False |
| GAZP | breakout_local_low | down | 65 | 1 | 0.003148 | 0.004693 | 0.712472 | 9.276923 | False |
| GAZP | directional_sequence | down | 34 | 0 | 0.003751 | 0.003886 | 0.987941 | 10.852941 | False |
| GAZP | directional_sequence | up | 27 | 0 | 0.003097 | 0.004026 | 0.779580 | 10.666667 | True |
| GAZP | high_relative_volume | neutral | 0 | 33 | NaN | NaN | NaN | NaN | True |
| GAZP | impulse_down | down | 21 | 0 | 0.004950 | 0.004501 | 1.153707 | 8.857143 | True |
| GAZP | impulse_up | up | 36 | 1 | 0.003960 | 0.003909 | 1.063049 | 8.833333 | False |
| GAZP | pullback_after_down_impulse | up | 28 | 0 | 0.004967 | 0.003310 | 2.023431 | 9.214286 | True |
| GAZP | pullback_after_up_impulse | down | 45 | 0 | 0.003151 | 0.005221 | 0.670513 | 8.400000 | False |
| GAZP | return_to_local_range_from_above | down | 70 | 0 | 0.004211 | 0.003362 | 1.262169 | 11.528571 | False |
| GAZP | return_to_local_range_from_below | up | 65 | 1 | 0.004612 | 0.003259 | 1.683885 | 13.076923 | False |
| GAZP | volatility_expansion | neutral | 0 | 73 | NaN | NaN | NaN | NaN | True |
| GAZP | volatility_squeeze | neutral | 0 | 71 | NaN | NaN | NaN | NaN | True |
| SBER | breakout_local_high | up | 44 | 1 | 0.002815 | 0.004479 | 0.668180 | 8.454545 | False |
| SBER | breakout_local_low | down | 89 | 0 | 0.004791 | 0.003094 | 1.808439 | 13.044944 | False |
| SBER | directional_sequence | down | 41 | 0 | 0.004306 | 0.003014 | 1.588820 | 13.000000 | False |
| SBER | directional_sequence | up | 33 | 1 | 0.002760 | 0.004759 | 0.681010 | 10.393939 | False |
| SBER | high_relative_volume | neutral | 0 | 17 | NaN | NaN | NaN | NaN | True |
| SBER | impulse_down | down | 53 | 0 | 0.004240 | 0.003363 | 1.512018 | 10.773585 | False |
| SBER | impulse_up | up | 38 | 0 | 0.002688 | 0.006820 | 0.400799 | 5.052632 | False |
| SBER | pullback_after_down_impulse | up | 58 | 0 | 0.003159 | 0.005404 | 0.680171 | 9.034483 | False |
| SBER | pullback_after_up_impulse | down | 58 | 0 | 0.005122 | 0.002710 | 2.046290 | 11.051724 | False |
| SBER | return_to_local_range_from_above | down | 44 | 1 | 0.005002 | 0.002552 | 2.184322 | 13.750000 | False |
| SBER | return_to_local_range_from_below | up | 89 | 0 | 0.003138 | 0.005301 | 0.722392 | 7.662921 | False |
| SBER | volatility_expansion | neutral | 0 | 75 | NaN | NaN | NaN | NaN | True |
| SBER | volatility_squeeze | neutral | 0 | 73 | NaN | NaN | NaN | NaN | True |

## 6. Файлы пакета

- `instruments.csv/json` — состав инструментов
- `data_quality.json` — полный отчёт качества данных
- `features_summary.csv` — сводки рассчитанных признаков по инструментам (сырые свечи и полные массивы признаков в пакет НЕ включены)
- `events.csv` — все события с контекстом; `event_counts.csv` — количество
- `stats_by_horizon.csv` — форвард-статистика по горизонтам
- `excursion_stats.csv` — MFE/MAE, время до экстремумов, просадки
- `instrument_comparison.csv` — сравнение инструментов (каждый — отдельная строка)
- `segment_comparison.csv` — результаты по IS / Validation / OOS
- `limitations_and_warnings.md` — ограничения и предупреждения

## 7. Как работать с пакетом

Следуйте шаблону GLM_RESEARCH_PROMPT_TEMPLATE.md в корне проекта. Ключевые правила: не выдумывать отсутствующие результаты; не делать выводов при недостаточной выборке (колонка insufficient_sample, n); отличать корреляцию от причинности; сравнивать инструменты; не объявлять стратегию прибыльной — это исследовательские измерения.