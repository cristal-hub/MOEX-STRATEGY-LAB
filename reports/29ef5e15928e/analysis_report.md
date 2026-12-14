# Отчёт исследования MOEX-STRATEGY-LAB

- experiment_id: **29ef5e15928e**
- команда: `python run_lab.py export-glm`
- примечание: GLM-пакет: фокус на волатильности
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
_показаны первые 40 строк из 78 (полная таблица в CSV)_

## 4. Статистика MFE/MAE (segment=ALL, primary horizon)

| ticker | event_type | direction | n_complete | mfe_median | mae_median | mfe_mae_ratio_of_medians | time_to_mfe_median | insufficient_sample |
|---|---|---|---|---|---|---|---|---|
| GAZP | breakout_local_high | up | 70 | 0.0033 | 0.0042 | 0.7797 | 8.9000 | False |
| GAZP | breakout_local_low | down | 65 | 0.0031 | 0.0047 | 0.7125 | 9.2769 | False |
| GAZP | directional_sequence | down | 34 | 0.0038 | 0.0039 | 0.9879 | 10.8529 | False |
| GAZP | directional_sequence | up | 27 | 0.0031 | 0.0040 | 0.7796 | 10.6667 | True |
| GAZP | high_relative_volume | neutral | 0 | NaN | NaN | NaN | NaN | True |
| GAZP | impulse_down | down | 21 | 0.0049 | 0.0045 | 1.1537 | 8.8571 | True |
| GAZP | impulse_up | up | 36 | 0.0040 | 0.0039 | 1.0630 | 8.8333 | False |
| GAZP | pullback_after_down_impulse | up | 28 | 0.0050 | 0.0033 | 2.0234 | 9.2143 | True |
| GAZP | pullback_after_up_impulse | down | 45 | 0.0032 | 0.0052 | 0.6705 | 8.4000 | False |
| GAZP | return_to_local_range_from_above | down | 70 | 0.0042 | 0.0034 | 1.2622 | 11.5286 | False |
| GAZP | return_to_local_range_from_below | up | 65 | 0.0046 | 0.0033 | 1.6839 | 13.0769 | False |
| GAZP | volatility_expansion | neutral | 0 | NaN | NaN | NaN | NaN | True |
| GAZP | volatility_squeeze | neutral | 0 | NaN | NaN | NaN | NaN | True |
| SBER | breakout_local_high | up | 44 | 0.0028 | 0.0045 | 0.6682 | 8.4545 | False |
| SBER | breakout_local_low | down | 89 | 0.0048 | 0.0031 | 1.8084 | 13.0449 | False |
| SBER | directional_sequence | down | 41 | 0.0043 | 0.0030 | 1.5888 | 13.0000 | False |
| SBER | directional_sequence | up | 33 | 0.0028 | 0.0048 | 0.6810 | 10.3939 | False |
| SBER | high_relative_volume | neutral | 0 | NaN | NaN | NaN | NaN | True |
| SBER | impulse_down | down | 53 | 0.0042 | 0.0034 | 1.5120 | 10.7736 | False |
| SBER | impulse_up | up | 38 | 0.0027 | 0.0068 | 0.4008 | 5.0526 | False |
| SBER | pullback_after_down_impulse | up | 58 | 0.0032 | 0.0054 | 0.6802 | 9.0345 | False |
| SBER | pullback_after_up_impulse | down | 58 | 0.0051 | 0.0027 | 2.0463 | 11.0517 | False |
| SBER | return_to_local_range_from_above | down | 44 | 0.0050 | 0.0026 | 2.1843 | 13.7500 | False |
| SBER | return_to_local_range_from_below | up | 89 | 0.0031 | 0.0053 | 0.7224 | 7.6629 | False |
| SBER | volatility_expansion | neutral | 0 | NaN | NaN | NaN | NaN | True |
| SBER | volatility_squeeze | neutral | 0 | NaN | NaN | NaN | NaN | True |

## 5. Сравнение инструментов

| ticker | event_type | direction | n | pct_continuation | pct_positive | insufficient_sample | mfe_median | mae_median | mfe_mae_ratio_of_medians | time_to_mfe_median | horizon | segment |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GAZP | breakout_local_high | up | 70 | 0.4429 | 0.4429 | False | 0.0033 | 0.0042 | 0.7797 | 8.9000 | 20 | ALL |
| GAZP | breakout_local_low | down | 65 | 0.4000 | 0.5846 | False | 0.0031 | 0.0047 | 0.7125 | 9.2769 | 20 | ALL |
| GAZP | directional_sequence | down | 34 | 0.4412 | 0.5588 | False | 0.0038 | 0.0039 | 0.9879 | 10.8529 | 20 | ALL |
| GAZP | directional_sequence | up | 27 | 0.4444 | 0.4444 | True | 0.0031 | 0.0040 | 0.7796 | 10.6667 | 20 | ALL |
| GAZP | high_relative_volume | neutral | 33 | 0.0000 | 0.5152 | False | NaN | NaN | NaN | NaN | 20 | ALL |
| GAZP | impulse_down | down | 21 | 0.5238 | 0.4286 | True | 0.0049 | 0.0045 | 1.1537 | 8.8571 | 20 | ALL |
| GAZP | impulse_up | up | 36 | 0.5556 | 0.5556 | False | 0.0040 | 0.0039 | 1.0630 | 8.8333 | 20 | ALL |
| GAZP | pullback_after_down_impulse | up | 28 | 0.6071 | 0.6071 | True | 0.0050 | 0.0033 | 2.0234 | 9.2143 | 20 | ALL |
| GAZP | pullback_after_up_impulse | down | 45 | 0.4222 | 0.5778 | False | 0.0032 | 0.0052 | 0.6705 | 8.4000 | 20 | ALL |
| GAZP | return_to_local_range_from_above | down | 70 | 0.5857 | 0.4000 | False | 0.0042 | 0.0034 | 1.2622 | 11.5286 | 20 | ALL |
| GAZP | return_to_local_range_from_below | up | 65 | 0.6000 | 0.6000 | False | 0.0046 | 0.0033 | 1.6839 | 13.0769 | 20 | ALL |
| GAZP | volatility_expansion | neutral | 71 | 0.0000 | 0.5352 | False | NaN | NaN | NaN | NaN | 20 | ALL |
| GAZP | volatility_squeeze | neutral | 71 | 0.0000 | 0.5070 | False | NaN | NaN | NaN | NaN | 20 | ALL |
| SBER | breakout_local_high | up | 44 | 0.3636 | 0.3636 | False | 0.0028 | 0.0045 | 0.6682 | 8.4545 | 20 | ALL |
| SBER | breakout_local_low | down | 89 | 0.6067 | 0.3933 | False | 0.0048 | 0.0031 | 1.8084 | 13.0449 | 20 | ALL |
| SBER | directional_sequence | down | 41 | 0.6829 | 0.3171 | False | 0.0043 | 0.0030 | 1.5888 | 13.0000 | 20 | ALL |
| SBER | directional_sequence | up | 33 | 0.3939 | 0.3939 | False | 0.0028 | 0.0048 | 0.6810 | 10.3939 | 20 | ALL |
| SBER | high_relative_volume | neutral | 16 | 0.0000 | 0.5000 | True | NaN | NaN | NaN | NaN | 20 | ALL |
| SBER | impulse_down | down | 53 | 0.5849 | 0.4151 | False | 0.0042 | 0.0034 | 1.5120 | 10.7736 | 20 | ALL |
| SBER | impulse_up | up | 38 | 0.2105 | 0.2105 | False | 0.0027 | 0.0068 | 0.4008 | 5.0526 | 20 | ALL |
| SBER | pullback_after_down_impulse | up | 58 | 0.3621 | 0.3621 | False | 0.0032 | 0.0054 | 0.6802 | 9.0345 | 20 | ALL |
| SBER | pullback_after_up_impulse | down | 58 | 0.6552 | 0.3448 | False | 0.0051 | 0.0027 | 2.0463 | 11.0517 | 20 | ALL |
| SBER | return_to_local_range_from_above | down | 44 | 0.7273 | 0.2727 | False | 0.0050 | 0.0026 | 2.1843 | 13.7500 | 20 | ALL |
| SBER | return_to_local_range_from_below | up | 89 | 0.3820 | 0.3820 | False | 0.0031 | 0.0053 | 0.7224 | 7.6629 | 20 | ALL |
| SBER | volatility_expansion | neutral | 74 | 0.0000 | 0.3784 | False | NaN | NaN | NaN | NaN | 20 | ALL |
| SBER | volatility_squeeze | neutral | 73 | 0.0000 | 0.4110 | False | NaN | NaN | NaN | NaN | 20 | ALL |

## 6. Временные сегменты (IS / Validation / OOS)

| ticker | event_type | direction | segment | n | pct_continuation | pct_positive | insufficient_sample | mfe_median | mae_median | mfe_mae_ratio_of_medians | horizon |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GAZP | breakout_local_high | up | is | 32 | 0.4688 | 0.4688 | False | 0.0029 | 0.0044 | 0.6533 | 20 |
| GAZP | breakout_local_high | up | oos | 20 | 0.4000 | 0.4000 | True | 0.0035 | 0.0037 | 0.9426 | 20 |
| GAZP | breakout_local_high | up | val | 18 | 0.4444 | 0.4444 | True | 0.0036 | 0.0044 | 0.8236 | 20 |
| GAZP | breakout_local_low | down | is | 40 | 0.4750 | 0.5000 | False | 0.0038 | 0.0043 | 0.8966 | 20 |
| GAZP | breakout_local_low | down | oos | 14 | 0.1429 | 0.8571 | True | 0.0018 | 0.0064 | 0.2866 | 20 |
| GAZP | breakout_local_low | down | val | 11 | 0.4545 | 0.5455 | True | 0.0024 | 0.0041 | 0.5849 | 20 |
| GAZP | directional_sequence | down | is | 21 | 0.4762 | 0.5238 | True | 0.0043 | 0.0039 | 1.0994 | 20 |
| GAZP | directional_sequence | down | oos | 9 | 0.3333 | 0.6667 | True | 0.0029 | 0.0045 | 0.6439 | 20 |
| GAZP | directional_sequence | down | val | 4 | 0.5000 | 0.5000 | True | 0.0028 | 0.0024 | 1.1770 | 20 |
| GAZP | directional_sequence | up | is | 15 | 0.4667 | 0.4667 | True | 0.0032 | 0.0045 | 0.7179 | 20 |
| GAZP | directional_sequence | up | oos | 9 | 0.4444 | 0.4444 | True | 0.0029 | 0.0035 | 0.8256 | 20 |
| GAZP | directional_sequence | up | val | 3 | 0.3333 | 0.3333 | True | 0.0030 | 0.0031 | 0.9500 | 20 |
| GAZP | high_relative_volume | neutral | is | 18 | 0.0000 | 0.4444 | True | NaN | NaN | NaN | 20 |
| GAZP | high_relative_volume | neutral | oos | 8 | 0.0000 | 0.6250 | True | NaN | NaN | NaN | 20 |
| GAZP | high_relative_volume | neutral | val | 7 | 0.0000 | 0.5714 | True | NaN | NaN | NaN | 20 |
| GAZP | impulse_down | down | is | 17 | 0.4706 | 0.4706 | True | 0.0054 | 0.0043 | 1.2660 | 20 |
| GAZP | impulse_down | down | oos | 2 | 1.0000 | 0.0000 | True | 0.0049 | 0.0040 | 1.2250 | 20 |
| GAZP | impulse_down | down | val | 2 | 0.5000 | 0.5000 | True | 0.0009 | 0.0068 | 0.1277 | 20 |
| GAZP | impulse_up | up | is | 18 | 0.5556 | 0.5556 | True | 0.0039 | 0.0039 | 1.0089 | 20 |
| GAZP | impulse_up | up | oos | 12 | 0.5833 | 0.5833 | True | 0.0047 | 0.0033 | 1.4142 | 20 |
| GAZP | impulse_up | up | val | 6 | 0.5000 | 0.5000 | True | 0.0028 | 0.0053 | 0.5230 | 20 |
| GAZP | pullback_after_down_impulse | up | is | 18 | 0.6667 | 0.6667 | True | 0.0062 | 0.0022 | 2.7568 | 20 |
| GAZP | pullback_after_down_impulse | up | oos | 4 | 0.0000 | 0.0000 | True | 0.0012 | 0.0077 | 0.1572 | 20 |
| GAZP | pullback_after_down_impulse | up | val | 6 | 0.8333 | 0.8333 | True | 0.0038 | 0.0036 | 1.0676 | 20 |
| GAZP | pullback_after_up_impulse | down | is | 21 | 0.3810 | 0.6190 | True | 0.0030 | 0.0052 | 0.5703 | 20 |
| GAZP | pullback_after_up_impulse | down | oos | 15 | 0.3333 | 0.6667 | True | 0.0028 | 0.0064 | 0.4340 | 20 |
| GAZP | pullback_after_up_impulse | down | val | 9 | 0.6667 | 0.3333 | True | 0.0042 | 0.0032 | 1.2984 | 20 |
| GAZP | return_to_local_range_from_above | down | is | 32 | 0.5625 | 0.4375 | False | 0.0047 | 0.0032 | 1.4831 | 20 |
| GAZP | return_to_local_range_from_above | down | oos | 20 | 0.5500 | 0.4000 | True | 0.0035 | 0.0035 | 0.9887 | 20 |
| GAZP | return_to_local_range_from_above | down | val | 18 | 0.6667 | 0.3333 | True | 0.0041 | 0.0035 | 1.1732 | 20 |
| GAZP | return_to_local_range_from_below | up | is | 40 | 0.5500 | 0.5500 | False | 0.0043 | 0.0037 | 1.1501 | 20 |
| GAZP | return_to_local_range_from_below | up | oos | 15 | 0.7333 | 0.7333 | True | 0.0057 | 0.0016 | 3.4921 | 20 |
| GAZP | return_to_local_range_from_below | up | val | 10 | 0.6000 | 0.6000 | True | 0.0042 | 0.0038 | 1.1065 | 20 |
| GAZP | volatility_expansion | neutral | is | 41 | 0.0000 | 0.5854 | False | NaN | NaN | NaN | 20 |
| GAZP | volatility_expansion | neutral | oos | 16 | 0.0000 | 0.5000 | True | NaN | NaN | NaN | 20 |
| GAZP | volatility_expansion | neutral | val | 14 | 0.0000 | 0.4286 | True | NaN | NaN | NaN | 20 |
| GAZP | volatility_squeeze | neutral | is | 44 | 0.0000 | 0.5000 | False | NaN | NaN | NaN | 20 |
| GAZP | volatility_squeeze | neutral | oos | 17 | 0.0000 | 0.5882 | True | NaN | NaN | NaN | 20 |
| GAZP | volatility_squeeze | neutral | val | 10 | 0.0000 | 0.4000 | True | NaN | NaN | NaN | 20 |
| SBER | breakout_local_high | up | is | 27 | 0.4074 | 0.4074 | True | 0.0029 | 0.0037 | 0.7884 | 20 |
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
- [statistics] 414 групп(а) с недостаточной выборкой (n < 30) — выводы по ним недопустимы

## 8. Воспроизводимость

- experiment_id рассчитан из SHA256 данных, настроек и кода; повторный запуск с теми же входами даёт тот же id и идентичные таблицы
- хеши: input_hashes.json; конфигурация: config_snapshot.json
- хеши входных файлов: см. input_hashes.json (алгоритм SHA256)

Это исследовательский отчёт. Он не содержит торговых сигналов и не является инвестиционной рекомендацией.