# Отчёт исследования MOEX-STRATEGY-LAB

- experiment_id: **71f5342fd875**
- команда: `python run_lab.py analyze`
- примечание: демо-прогон на синтетических данных Task 01
- статус: ok
- период данных: 2025-06-02 10:00:00 … 2025-06-27 18:40:00

## 1. Инструменты и данные

| ticker | rows | first | last | median_interval_minutes | timeframe | source_file |
|---|---|---|---|---|---|---|
| GAZP | 2100 | 2025-06-02 10:00:00 | 2025-06-27 18:40:00 | 5.0000 | 5m | GAZP_synthetic_demo_5m.csv |
| SBER | 2100 | 2025-06-02 10:00:00 | 2025-06-27 18:40:00 | 5.0000 | 5m | SBER_synthetic_demo_5m.csv |

## 2. Качество данных

Инструментов с ошибками данных: 1; с предупреждениями: 2; чистых: 0. Подробности: data_quality.md / data_quality.json.

- политика анализа: LKOH: исключён из анализа — конфликтующие дубликаты (timestamp с разными OHLCV); требуется ручная проверка данных

## 3. Найденные события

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
| GAZP | high_relative_volume | neutral | is | 43 |
| GAZP | high_relative_volume | neutral | oos | 22 |
| GAZP | high_relative_volume | neutral | val | 14 |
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
| GAZP | volatility_expansion | neutral | is | 77 |
| GAZP | volatility_expansion | neutral | oos | 34 |
| GAZP | volatility_expansion | neutral | val | 20 |
| GAZP | volatility_squeeze | neutral | is | 78 |
| GAZP | volatility_squeeze | neutral | oos | 33 |
| GAZP | volatility_squeeze | neutral | val | 21 |
| SBER | breakout_local_high | up | is | 27 |
_показаны первые 40 строк из 78 (полная таблица в CSV)_

## 4. Статистика MFE/MAE (segment=ALL, primary horizon)

| ticker | event_type | direction | n_complete | mfe_median | mae_median | mfe_mae_ratio_of_medians | time_to_mfe_median | insufficient_sample |
|---|---|---|---|---|---|---|---|---|
| GAZP | breakout_local_high | up | 70 | 0.0025 | 0.0028 | 0.8963 | 5.9857 | False |
| GAZP | breakout_local_low | down | 66 | 0.0026 | 0.0021 | 1.3317 | 4.5909 | False |
| GAZP | directional_sequence | down | 34 | 0.0026 | 0.0028 | 0.9559 | 5.2353 | False |
| GAZP | directional_sequence | up | 27 | 0.0028 | 0.0022 | 1.3655 | 6.2222 | True |
| GAZP | high_relative_volume | neutral | 0 | NaN | NaN | NaN | NaN | True |
| GAZP | impulse_down | down | 21 | 0.0042 | 0.0025 | 2.1307 | 7.9048 | True |
| GAZP | impulse_up | up | 36 | 0.0030 | 0.0019 | 1.6025 | 6.7500 | False |
| GAZP | pullback_after_down_impulse | up | 28 | 0.0036 | 0.0024 | 2.1609 | 6.6429 | True |
| GAZP | pullback_after_up_impulse | down | 45 | 0.0023 | 0.0037 | 0.7335 | 4.6000 | False |
| GAZP | return_to_local_range_from_above | down | 70 | 0.0022 | 0.0028 | 0.8149 | 4.5571 | False |
| GAZP | return_to_local_range_from_below | up | 66 | 0.0026 | 0.0024 | 1.2251 | 6.1212 | False |
| GAZP | volatility_expansion | neutral | 0 | NaN | NaN | NaN | NaN | True |
| GAZP | volatility_squeeze | neutral | 0 | NaN | NaN | NaN | NaN | True |
| SBER | breakout_local_high | up | 45 | 0.0026 | 0.0034 | 0.8041 | 4.5333 | False |
| SBER | breakout_local_low | down | 89 | 0.0032 | 0.0023 | 1.5600 | 6.4607 | False |
| SBER | directional_sequence | down | 41 | 0.0027 | 0.0026 | 1.0757 | 5.2439 | False |
| SBER | directional_sequence | up | 33 | 0.0023 | 0.0030 | 0.8180 | 4.0909 | False |
| SBER | high_relative_volume | neutral | 0 | NaN | NaN | NaN | NaN | True |
| SBER | impulse_down | down | 53 | 0.0032 | 0.0022 | 1.5489 | 6.1132 | False |
| SBER | impulse_up | up | 38 | 0.0025 | 0.0051 | 0.5001 | 4.2632 | False |
| SBER | pullback_after_down_impulse | up | 58 | 0.0023 | 0.0032 | 0.7229 | 5.2586 | False |
| SBER | pullback_after_up_impulse | down | 58 | 0.0037 | 0.0020 | 1.9235 | 6.5172 | False |
| SBER | return_to_local_range_from_above | down | 45 | 0.0029 | 0.0018 | 1.7430 | 7.4889 | False |
| SBER | return_to_local_range_from_below | up | 89 | 0.0023 | 0.0033 | 0.7671 | 2.9663 | False |
| SBER | volatility_expansion | neutral | 0 | NaN | NaN | NaN | NaN | True |
| SBER | volatility_squeeze | neutral | 0 | NaN | NaN | NaN | NaN | True |

## 5. Сравнение инструментов

| ticker | event_type | direction | n | pct_continuation | pct_positive | insufficient_sample | mfe_median | mae_median | mfe_mae_ratio_of_medians | time_to_mfe_median | horizon | segment |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GAZP | breakout_local_high | up | 70 | 0.4857 | 0.4857 | False | 0.0025 | 0.0028 | 0.8963 | 5.9857 | 10 | ALL |
| GAZP | breakout_local_low | down | 66 | 0.4394 | 0.5606 | False | 0.0026 | 0.0021 | 1.3317 | 4.5909 | 10 | ALL |
| GAZP | directional_sequence | down | 34 | 0.5000 | 0.5000 | False | 0.0026 | 0.0028 | 0.9559 | 5.2353 | 10 | ALL |
| GAZP | directional_sequence | up | 27 | 0.5556 | 0.5556 | True | 0.0028 | 0.0022 | 1.3655 | 6.2222 | 10 | ALL |
| GAZP | high_relative_volume | neutral | 79 | 0.0000 | 0.5190 | False | NaN | NaN | NaN | NaN | 10 | ALL |
| GAZP | impulse_down | down | 21 | 0.5714 | 0.4286 | True | 0.0042 | 0.0025 | 2.1307 | 7.9048 | 10 | ALL |
| GAZP | impulse_up | up | 36 | 0.5278 | 0.5278 | False | 0.0030 | 0.0019 | 1.6025 | 6.7500 | 10 | ALL |
| GAZP | pullback_after_down_impulse | up | 28 | 0.6071 | 0.6071 | True | 0.0036 | 0.0024 | 2.1609 | 6.6429 | 10 | ALL |
| GAZP | pullback_after_up_impulse | down | 45 | 0.4000 | 0.6000 | False | 0.0023 | 0.0037 | 0.7335 | 4.6000 | 10 | ALL |
| GAZP | return_to_local_range_from_above | down | 70 | 0.4571 | 0.5143 | False | 0.0022 | 0.0028 | 0.8149 | 4.5571 | 10 | ALL |
| GAZP | return_to_local_range_from_below | up | 66 | 0.5758 | 0.5758 | False | 0.0026 | 0.0024 | 1.2251 | 6.1212 | 10 | ALL |
| GAZP | volatility_expansion | neutral | 129 | 0.0000 | 0.4806 | False | NaN | NaN | NaN | NaN | 10 | ALL |
| GAZP | volatility_squeeze | neutral | 132 | 0.0000 | 0.4848 | False | NaN | NaN | NaN | NaN | 10 | ALL |
| SBER | breakout_local_high | up | 45 | 0.3778 | 0.3778 | False | 0.0026 | 0.0034 | 0.8041 | 4.5333 | 10 | ALL |
| SBER | breakout_local_low | down | 89 | 0.5955 | 0.4045 | False | 0.0032 | 0.0023 | 1.5600 | 6.4607 | 10 | ALL |
| SBER | directional_sequence | down | 41 | 0.5610 | 0.4390 | False | 0.0027 | 0.0026 | 1.0757 | 5.2439 | 10 | ALL |
| SBER | directional_sequence | up | 33 | 0.4545 | 0.4545 | False | 0.0023 | 0.0030 | 0.8180 | 4.0909 | 10 | ALL |
| SBER | high_relative_volume | neutral | 73 | 0.0000 | 0.4521 | False | NaN | NaN | NaN | NaN | 10 | ALL |
| SBER | impulse_down | down | 53 | 0.5283 | 0.4717 | False | 0.0032 | 0.0022 | 1.5489 | 6.1132 | 10 | ALL |
| SBER | impulse_up | up | 38 | 0.2105 | 0.2105 | False | 0.0025 | 0.0051 | 0.5001 | 4.2632 | 10 | ALL |
| SBER | pullback_after_down_impulse | up | 58 | 0.4655 | 0.4655 | False | 0.0023 | 0.0032 | 0.7229 | 5.2586 | 10 | ALL |
| SBER | pullback_after_up_impulse | down | 58 | 0.5690 | 0.4138 | False | 0.0037 | 0.0020 | 1.9235 | 6.5172 | 10 | ALL |
| SBER | return_to_local_range_from_above | down | 45 | 0.5556 | 0.4444 | False | 0.0029 | 0.0018 | 1.7430 | 7.4889 | 10 | ALL |
| SBER | return_to_local_range_from_below | up | 89 | 0.4157 | 0.4157 | False | 0.0023 | 0.0033 | 0.7671 | 2.9663 | 10 | ALL |
| SBER | volatility_expansion | neutral | 136 | 0.0000 | 0.4853 | False | NaN | NaN | NaN | NaN | 10 | ALL |
| SBER | volatility_squeeze | neutral | 126 | 0.0000 | 0.3651 | False | NaN | NaN | NaN | NaN | 10 | ALL |

## 6. Временные сегменты (IS / Validation / OOS)

| ticker | event_type | direction | segment | n | pct_continuation | pct_positive | insufficient_sample | mfe_median | mae_median | mfe_mae_ratio_of_medians | horizon |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GAZP | breakout_local_high | up | is | 32 | 0.4688 | 0.4688 | False | 0.0022 | 0.0030 | 0.7334 | 10 |
| GAZP | breakout_local_high | up | oos | 20 | 0.5000 | 0.5000 | True | 0.0030 | 0.0028 | 1.0474 | 10 |
| GAZP | breakout_local_high | up | val | 18 | 0.5000 | 0.5000 | True | 0.0025 | 0.0025 | 1.0179 | 10 |
| GAZP | breakout_local_low | down | is | 40 | 0.5000 | 0.5000 | False | 0.0030 | 0.0018 | 1.6712 | 10 |
| GAZP | breakout_local_low | down | oos | 15 | 0.3333 | 0.6667 | True | 0.0017 | 0.0033 | 0.5169 | 10 |
| GAZP | breakout_local_low | down | val | 11 | 0.3636 | 0.6364 | True | 0.0023 | 0.0019 | 1.2083 | 10 |
| GAZP | directional_sequence | down | is | 21 | 0.5238 | 0.4762 | True | 0.0026 | 0.0028 | 0.9316 | 10 |
| GAZP | directional_sequence | down | oos | 9 | 0.4444 | 0.5556 | True | 0.0028 | 0.0029 | 0.9646 | 10 |
| GAZP | directional_sequence | down | val | 4 | 0.5000 | 0.5000 | True | 0.0026 | 0.0024 | 1.0640 | 10 |
| GAZP | directional_sequence | up | is | 15 | 0.6000 | 0.6000 | True | 0.0029 | 0.0026 | 1.1038 | 10 |
| GAZP | directional_sequence | up | oos | 9 | 0.4444 | 0.4444 | True | 0.0027 | 0.0017 | 1.5901 | 10 |
| GAZP | directional_sequence | up | val | 3 | 0.6667 | 0.6667 | True | 0.0025 | 0.0012 | 2.0000 | 10 |
| GAZP | high_relative_volume | neutral | is | 43 | 0.0000 | 0.5116 | False | NaN | NaN | NaN | 10 |
| GAZP | high_relative_volume | neutral | oos | 22 | 0.0000 | 0.5000 | True | NaN | NaN | NaN | 10 |
| GAZP | high_relative_volume | neutral | val | 14 | 0.0000 | 0.5714 | True | NaN | NaN | NaN | 10 |
| GAZP | impulse_down | down | is | 17 | 0.5882 | 0.4118 | True | 0.0049 | 0.0019 | 2.5617 | 10 |
| GAZP | impulse_down | down | oos | 2 | 1.0000 | 0.0000 | True | 0.0018 | 0.0040 | 0.4431 | 10 |
| GAZP | impulse_down | down | val | 2 | 0.0000 | 1.0000 | True | 0.0009 | 0.0056 | 0.1547 | 10 |
| GAZP | impulse_up | up | is | 18 | 0.5556 | 0.5556 | True | 0.0031 | 0.0022 | 1.4154 | 10 |
| GAZP | impulse_up | up | oos | 12 | 0.5833 | 0.5833 | True | 0.0034 | 0.0016 | 2.2051 | 10 |
| GAZP | impulse_up | up | val | 6 | 0.3333 | 0.3333 | True | 0.0018 | 0.0019 | 0.9587 | 10 |
| GAZP | pullback_after_down_impulse | up | is | 18 | 0.7778 | 0.7778 | True | 0.0042 | 0.0015 | 2.8483 | 10 |
| GAZP | pullback_after_down_impulse | up | oos | 4 | 0.0000 | 0.0000 | True | 0.0012 | 0.0064 | 0.1889 | 10 |
| GAZP | pullback_after_down_impulse | up | val | 6 | 0.5000 | 0.5000 | True | 0.0032 | 0.0023 | 1.4131 | 10 |
| GAZP | pullback_after_up_impulse | down | is | 21 | 0.4286 | 0.5714 | True | 0.0026 | 0.0030 | 0.8797 | 10 |
| GAZP | pullback_after_up_impulse | down | oos | 15 | 0.3333 | 0.6667 | True | 0.0014 | 0.0053 | 0.2667 | 10 |
| GAZP | pullback_after_up_impulse | down | val | 9 | 0.4444 | 0.5556 | True | 0.0032 | 0.0027 | 1.1702 | 10 |
| GAZP | return_to_local_range_from_above | down | is | 32 | 0.4688 | 0.4688 | False | 0.0025 | 0.0026 | 0.9755 | 10 |
| GAZP | return_to_local_range_from_above | down | oos | 20 | 0.5000 | 0.5000 | True | 0.0023 | 0.0031 | 0.7301 | 10 |
| GAZP | return_to_local_range_from_above | down | val | 18 | 0.3889 | 0.6111 | True | 0.0017 | 0.0027 | 0.6237 | 10 |
| GAZP | return_to_local_range_from_below | up | is | 40 | 0.5250 | 0.5250 | False | 0.0022 | 0.0026 | 0.8605 | 10 |
| GAZP | return_to_local_range_from_below | up | oos | 16 | 0.8125 | 0.8125 | True | 0.0038 | 0.0016 | 2.3981 | 10 |
| GAZP | return_to_local_range_from_below | up | val | 10 | 0.4000 | 0.4000 | True | 0.0024 | 0.0030 | 0.8067 | 10 |
| GAZP | volatility_expansion | neutral | is | 77 | 0.0000 | 0.4545 | False | NaN | NaN | NaN | 10 |
| GAZP | volatility_expansion | neutral | oos | 32 | 0.0000 | 0.5000 | False | NaN | NaN | NaN | 10 |
| GAZP | volatility_expansion | neutral | val | 20 | 0.0000 | 0.5500 | True | NaN | NaN | NaN | 10 |
| GAZP | volatility_squeeze | neutral | is | 78 | 0.0000 | 0.4359 | False | NaN | NaN | NaN | 10 |
| GAZP | volatility_squeeze | neutral | oos | 33 | 0.0000 | 0.5455 | False | NaN | NaN | NaN | 10 |
| GAZP | volatility_squeeze | neutral | val | 21 | 0.0000 | 0.5714 | True | NaN | NaN | NaN | 10 |
| SBER | breakout_local_high | up | is | 27 | 0.3704 | 0.3704 | True | 0.0026 | 0.0029 | 0.8770 | 10 |
_показаны первые 40 строк из 78 (полная таблица в CSV)_

## 7. Предупреждения

- [data_loader] LKOH_dirty_demo_5m.csv: проблемы парсинга: NaT=0, не-числа={'close': 1}
- [data_loader] для тикеров нет данных: ROSN, VTBR
- [validation] GAZP: [GAPS] аномальные интервалы между свечами (могут быть пропусками данных или плановыми перерывами торговой сессии)
- [validation] LKOH: [PARSE_NUMERIC] не-числовые значения в колонке 'close'
- [validation] LKOH: [OHLC_VIOLATION] нарушение OHLC: high < max(open, close) или low > min(open, close) или high < low
- [validation] LKOH: [NEGATIVE_VOLUME] объём < 0
- [validation] LKOH: [DUPLICATE_CONFLICT] конфликтующие дубликаты: один timestamp с разными OHLCV; выбор 'правильной' строки автоматически невозможен — тикер будет исключён из анализа
- [validation] LKOH: [DUPLICATE_EXACT] полные дубликаты строк (при анализе будут удалены с пометкой в отчёте)
- [validation] LKOH: [ORDER_VIOLATION] нарушение временного порядка (строки идут не по времени; при анализе данные будут отсортированы, ошибка останется в отчёте)
- [validation] LKOH: [GAPS] аномальные интервалы между свечами (могут быть пропусками данных или плановыми перерывами торговой сессии)
- [validation] SBER: [GAPS] аномальные интервалы между свечами (могут быть пропусками данных или плановыми перерывами торговой сессии)
- [analysis_policy] LKOH: исключён из анализа — конфликтующие дубликаты (timestamp с разными OHLCV); требуется ручная проверка данных
- [statistics] 354 групп(а) с недостаточной выборкой (n < 30) — выводы по ним недопустимы

## 8. Воспроизводимость

- experiment_id рассчитан из SHA256 данных, настроек и кода; повторный запуск с теми же входами даёт тот же id и идентичные таблицы
- хеши: input_hashes.json; конфигурация: config_snapshot.json
- хеши входных файлов: см. input_hashes.json (алгоритм SHA256)

Это исследовательский отчёт. Он не содержит торговых сигналов и не является инвестиционной рекомендацией.