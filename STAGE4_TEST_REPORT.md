# STAGE 4 — Test Report (Trade Mechanics Research, v1.0.2 / CORRECTION 02)

**Дата:** 2026-12-17 · **База:** commit `679bad74b8effd1b703a1d9ecd38a33740c44218`
**Среда тестирования (фактическая):** Linux x86_64
(platform: `Linux-5.10.134-013.15.kangaroo.al8.x86_64-x86_64-with-glibc2.41`),
**Python 3.12.16**, numpy 2.1.3, pandas 2.2.3.

**ВНИМАНИЕ (честно):** целевая среда владельца **Windows 10 / Python 3.11 — НЕ
проверялись**. Фактическое тестирование выполнено на **Linux / Python 3.12**.
Результаты Linux/Python 3.12 НЕ выдаются за Windows-проверку. Проверена
платформонезависимость кода (pathlib, UTF-8, LF-концы строк CSV, отсутствие
платформозависимых вызовов); запуск на Windows выполняет владелец (команды —
в STAGE4_CORRECTION_01_REPORT.md, раздел 7).

## 1. Результаты автоматических тестов (точные числа)

| Показатель | Значение |
|---|---|
| Тестов Stage 1–3 (существующие, не изменялись) | **178** |
| Тестов Stage 4 (`tests/test_trade_mechanics.py`) | **81** |
| Новых тестов автономного верификатора (CORRECTION 03) | **6** |
| Всего после CORRECTION 03 | **265 ожидается** |
| Ошибок (failed) | **0** |
| Пропусков (skipped) | **0** |
| Ошибок сбора (collection errors) | **0** |
| Предупреждений FutureWarning | **0** (строгий режим применён) |

Точная команда запуска (полный набор):

```bash
python -m pytest -q -p no:cacheprovider
# → 259 passed (после CORRECTION 02; в CORRECTION 01 было 250 passed)

python -m pytest -q -p no:cacheprovider -W error::FutureWarning
# → 259 passed (строгий режим: любое FutureWarning = ошибка; предупреждений нет)
```

Разбивка собранных тестов по файлам (pytest `--collect-only -q`): 16 файлов
Stage 1–3 суммарно 178 тестов (test_config 8, test_data_loader 10,
test_data_quality_timestamps 5, test_data_validation 10, test_event_study 7,
test_event_study_continuity 7, test_features 11, test_loader_time_column 11,
test_market_events 13, test_pipeline_end_to_end 9, test_reporting_fixes 4,
test_robustness 28, test_segment_boundaries 13, test_session_policy 21,
test_statistics 10, test_statistics_pooled 11) + test_trade_mechanics 81. Отдельно добавлен `tests/test_verify_correction02.py` (6 тестов CORRECTION 03).
Существующие тесты Stage 1–3 не удалялись и не ослаблялись.

Примечание к версии v1.0.0: в предыдущем отчёте фигурировали числа 234 и 236 —
это промежуточные состояния набора тестов во время разработки поставки
(58 → 60 тестов Stage 4 при базе 3df84e85, до слияния Stage 3 v1.1 в набор).
CORRECTION 02 (база `415b98c`) добавил 9 регрессионных тестов
согласованности diagnostics + тест guard: 178 + 81 = 259. Числа сняты с
реального прогона, не подгонялись. CORRECTION 03 добавляет 6 тестов самого
автономного CSV-верификатора; их выполнение ожидает локальной проверки.

## 2. Соответствие обязательным проверкам ТЗ Stage 4 (раздел 13)

Имена тестов — `tests/test_trade_mechanics.py`.

### Данные
| Требование | Тест |
|---|---|
| некорректный OHLC / NaN / невалидные цены | `TestMarketDataValidation::test_error_rows_dropped_loudly` |
| дубликаты | `::test_exact_duplicates_dropped_loudly` |
| конфликтующие дубликаты | `::test_conflicting_duplicates_fail_closed` |
| неверный временной порядок | `::test_wrong_time_order_sorted` |
| отсутствие следующего бара | `TestEntry::test_entry_block_reasons` (`no_next_bar`) |
| смена continuity_id | `::test_entry_block_reasons` (`next_bar_other_continuity`) |
| граница IS/VAL/OOS | `::test_entry_block_reasons` (`next_bar_other_segment`), `TestIntegration::test_oos_trades_present_and_separated` |
| границы основной/вечерней сессий | `::test_entry_block_reasons` (вечерняя сессия — другой continuity_id), политика Stage 2 (`evening_start`) без изменений |
| подмена долей сегментов | `::test_tampered_segment_fractions_fail_closed` |
| метки segment сверены с границами | `::test_event_segments_verified` |

### Вход
| Требование | Тест |
|---|---|
| вход только на следующем баре | `TestEntry::test_entry_only_at_next_bar_open` |
| отсутствие lookahead | `::test_no_lookahead_entry_and_stop` |
| LONG / SHORT | `::test_long_short_directions` |
| запрет neutral | `::test_neutral_not_traded` |
| запрет второй позиции | `::test_second_position_skipped_until_exit` |

### Stop Loss
| Требование | Тест |
|---|---|
| расчёт LONG / SHORT | `TestStopLoss::test_sl_formulas_long_short`, `::test_stop_hit_fill_at_stop_level` |
| нет ATR при недостаточной истории | `::test_insufficient_atr_history_excluded` |
| запрет расширения риска | `::test_risk_never_expands_end_to_end` |

### Breakeven
| Требование | Тест |
|---|---|
| активация только после порога | `TestBreakeven::test_be_activates_only_after_threshold`, `::test_be_threshold_not_reached_no_activation` |
| невозможность обратного перемещения | `::test_be_never_moves_back` |
| комиссия отдельно | `::test_be_exit_with_costs_not_zero_pnl` |
| отсутствие lookahead | `::test_be_no_lookahead` |

### Trailing Stop
| Требование | Тест |
|---|---|
| обновление LONG / SHORT | `TestTrailing::test_trail_long_update_math`, `::test_trail_short_update_math` |
| только в сторону уменьшения риска | `::test_trail_monotonic_no_risk_expansion` |
| нет обновления по будущему High/Low | `::test_trail_no_future_extremes` |
| неоднозначность внутри бара | `::test_trail_ambiguous_same_bar_conservative` |
| корректное закрытие | `::test_trail_long_update_math` |
| ATR обновления — завершённый бар | `::test_trail_atr_prev_only_completed_bars` |

### Исполнение
| Требование | Тест |
|---|---|
| гэп через Stop Loss → Open | `TestExecution::test_gap_through_stop_fills_at_open` |
| пересечение внутри бара → стоп + проскальзывание | `::test_intrabar_cross_fills_at_stop_with_slippage` |
| несколько уровней на одном баре | `::test_conservative_order_same_bar_multiple_levels` |
| принудительное закрытие на конце блока | `::test_forced_close_at_block_end`, `::test_forced_close_at_end_of_data` |
| комиссии и проскальзывание | `::test_commission_accounting`, `::test_spread_scenario_mode` |

### Статистика
| Требование | Тест |
|---|---|
| корректность R | `TestMetrics::test_r_and_return_correctness` |
| LONG/SHORT доходность | `::test_long_short_return_direction` |
| PF / expectancy / drawdown / серия | `::test_pf_expectancy_drawdown_streak` |
| PF без убытков = NaN (не 0) | `::test_pf_nan_when_no_losses` |
| MAE / MFE | `::test_mae_mfe_hand_computed` |
| разделение IS/VAL/OOS | `::test_segment_separation_in_metrics`, `TestIntegration::test_oos_trades_present_and_separated` |

### CORRECTION 01 — защита исходных данных (12 новых тестов)
| Требование | Тест |
|---|---|
| SHA256: правильный CSV, совпадающий хеш — PASS | `TestSourceProtectionSHA256::test_matching_sha256_passes` |
| SHA256: изменённый CSV — отказ с ожидаемым/фактическим хешем | `::test_modified_csv_fails_with_hashes` |
| SHA256: отсутствующая запись manifest — отказ | `::test_file_missing_from_manifest_fails` |
| SHA256: неоднозначные записи manifest — отказ | `::test_ambiguous_manifest_entries_fail` |
| SHA256: отсутствующий manifest — отказ | `::test_missing_manifest_fails` |
| SHA256: нет каталога частичного отчёта при ошибке | `::test_no_partial_results_on_sha_fail` |
| origin: real — PASS | `TestSourceProtectionDataOrigin::test_origin_real_passes` |
| origin: demo — отказ | `::test_origin_demo_fails` |
| origin: synthetic — отказ | `::test_origin_synthetic_fails` |
| origin: отсутствующий — отказ | `::test_origin_missing_fails` |
| origin: неизвестный — отказ | `::test_origin_unknown_fails` |
| origin: неиспользуемый demo рядом с real не мешает | `::test_unused_demo_file_does_not_block` |

### CORRECTION 02 — согласованность execution diagnostics (9 + guard)
| Требование | Тест (`TestDiagnosticsConsistency`) |
|---|---|
| одна завершённая сделка → два заполнения | `test_single_trade_two_fills` |
| несколько сделок в одной комбинации/сегменте | `test_fills_two_times_trades_per_combo_segment` |
| несколько тикеров | `test_multi_ticker_aggregation_equals_sum` |
| несколько сегментов | `test_multiple_segments_isolated` |
| несколько комбинаций | `test_multiple_combos_consistent` |
| корректная агрегация | `test_multi_ticker_aggregation_equals_sum` (== сумме solo-прогонов) |
| diagnostics ↔ trade_results.csv | `test_diagnostics_csv_matches_trade_results_csv` |
| счётчики не перезаписываются между тикерами | `test_no_last_ticker_overwrite` |
| n_trades summary == строкам сделок | `test_summary_matches_trade_rows` |
| guard verify_diagnostics_consistency | `test_consistency_guard_fail_closed` |

Первопричина несоответствия `fills` и сравнение до/после — в
STAGE4_CORRECTION_02_REPORT.md: перезапись счётчиков последним тикером в
`run_experiment` (simulation.py), исправлено накоплением + fail-closed guard.

### Безопасность и интеграция
| Требование | Тест |
|---|---|
| нет сетевых/брокерских импортов | `TestSafety::test_no_network_or_broker_imports` |
| нет функций реальных ордеров | `::test_no_real_order_functions` |
| входные файлы не изменяются | `TestIntegration::test_inputs_not_modified_by_stage4` |
| защита от перезаписи | `::test_rerun_creates_new_dir_no_overwrite` |
| фиксированные сетки A/B/C/D | `TestExperimentsGrid::test_fixed_grids_match_spec` |
| fail closed конфигурации | `::test_config_validation`, `::test_invalid_experiment_fails_loud` |
| end-to-end через настоящий Stage 2 | `TestIntegration::test_end_to_end_experiments_ab` |
| CLI: validate / run / --all | `TestIntegration::test_cli_validate_and_invalid_experiment`, `::test_all_experiments_order_via_cli` |
| потеря тикера событий Stage 2 | `TestFailClosedRobustness::test_missing_ticker_events_fail_closed` |

## 3. Интеграционный прогон на реальных данных (песочница)

Source CSV: GAZP/LKOH/ROSN/SBER/VTBR (~2 месяца, 9087 строк на тикер,
происхождение real; в каталоге данных также присутствуют НЕиспользуемые
демо-файлы — проверка «unused demo не мешает» пройдена на реальных данных).
Stage 2-отчёт построен тем же конвейером; событий 17 891 (up 5 824, down 5 693,
neutral 6 374); границы IS/VAL/OOS сверены с метками outcomes.csv — расхождений нет.

Прогон v1.0.1 с новой защитой: `validate` — OK (5 выбранных CSV сверены
с manifest Stage 2, все data_origin='real'); `run --experiment A` — 5 288
сделок, идентично v1.0.0/v1.0.1 (исследовательская логика не изменена;
CORRECTION 02: trade_results/summary/comparisons байт-в-байт идентичны
dо/после, исправлены только diagnostics); metadata
содержит блок `source_protection` (verified_files c SHA256 каждого CSV).
Тампер-проверка на реальных данных: добавление байта в LKOH_5m.csv → отказ
с указанием тикера, файла, manifest-записи, ожидаемого и фактического SHA256;
восстановление файла → запуск снова возможен.

## 4. Защита Stage 1–3 (SHA256)

Защищённое множество — 43 существующих файла (весь код Stage 1–3, конфигурации,
тесты, документация; исключены выходные каталоги, данные и собственные файлы
Stage 4). Результат: **STAGE4_SHA256_BEFORE.json == STAGE4_SHA256_AFTER.json —
все 43 совпадают, различий 0** (ожидание ТЗ CORRECTION 01 подтверждено).
Изменённые файлы коррекции — только файлы Stage 4 (см.
STAGE4_CORRECTION_01_REPORT.md); diff защищённых этапов пуст.

## 5. Ограничения тестирования

1. Windows 10 / Python 3.11 не тестировались (среда — Linux, Python 3.12.16).
2. Реальные данные владельца (`reports/f34e52ec9562`) недоступны в песочнице;
   сверка SHA256 проверена на Stage 2-отчёте, построенном тем же конвейером
   из реальных 5m CSV той же структуры, и на синтетических fixtures с
   известными ожиданиями.
3. Метрики Stage 4 — описательные; статистическая значимость не оценивается;
   утверждений о прибыльности нет.
