# STAGE 4 — Test Report (Trade Mechanics Research, v1.0.0)

**Дата:** 2026-12-17 · **Среда тестирования:** Linux x86_64 (sandbox),
Python 3.12.16, numpy 2.1.3, pandas 2.2.3, pytest 8.x.
**ВНИМАНИЕ (честно):** Windows 10 / Python 3.11 — целевая среда владельца —
**не тестировались**. Проверена платформонезависимость кода (pathlib, UTF-8,
LF-концы строк CSV, отсутствие платформозависимых вызовов); запуск на Windows
выполняет владелец командами из раздела 6. Утверждений о Windows-PASS нет.

## 1. Автоматические тесты

```bash
python -m pytest -p no:cacheprovider                          # 234 passed
python -m pytest -q -p no:cacheprovider -W error::FutureWarning  # 234 passed, 0 warnings
```

**236 passed, 0 failed** = 176 существующих (Stage 1–3: 150 базовых + 26 Stage 3)
+ **60 новых Stage 4**. Существующие тесты Stage 1–3 не удалялись и не
ослаблялись. Строгий режим `-W error::FutureWarning` чист.

Соответствие обязательным проверкам ТЗ (раздел 13) — имена тестов
(`tests/test_trade_mechanics.py`):

### Данные
| Требование | Тест |
|---|---|
| некорректный OHLC / NaN / невалидные цены | `TestMarketDataValidation::test_error_rows_dropped_loudly` (строки с ошибками удаляются политикой Stage 2 громко; битые OHLC/цены ≤ 0 не попадают в бары) |
| дубликаты | `::test_exact_duplicates_dropped_loudly` |
| конфликтующие дубликаты | `::test_conflicting_duplicates_fail_closed` (fail closed) |
| неверный временной порядок | `::test_wrong_time_order_sorted` |
| отсутствие следующего бара | `TestEntry::test_entry_block_reasons` (`no_next_bar`) |
| смена continuity_id | `::test_entry_block_reasons` (`next_bar_other_continuity`) |
| граница IS/VAL/OOS | `::test_entry_block_reasons` (`next_bar_other_segment`), `TestIntegration::test_oos_trades_present_and_separated` |
| границы основной/вечерней сессий | `::test_entry_block_reasons` (вечерняя сессия — другой continuity_id: `next_bar_other_continuity`), политика Stage 2 (`evening_start`) применяется без изменений |
| подмена долей сегментов | `::test_tampered_segment_fractions_fail_closed` |
| шум проигнорированных демо-файлов не фатален | `TestFailClosedRobustness::test_ignored_demo_file_warnings_not_fatal` |
| потеря тикера событий Stage 2 (fail closed) | `::test_missing_ticker_events_fail_closed` |
| метки segment сверены с границами | `::test_event_segments_verified` |

### Вход
| Требование | Тест |
|---|---|
| вход только на следующем баре | `TestEntry::test_entry_only_at_next_bar_open` |
| отсутствие lookahead | `::test_no_lookahead_entry_and_stop` (будущие бары не влияют на вход/SL/ATR/выход) |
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
| комиссия учитывается отдельно | `::test_be_exit_with_costs_not_zero_pnl` (выход по входу ≠ нулевой результат) |
| отсутствие lookahead | `::test_be_no_lookahead` |

### Trailing Stop
| Требование | Тест |
|---|---|
| обновление LONG / SHORT | `TestTrailing::test_trail_long_update_math`, `::test_trail_short_update_math` |
| только в сторону уменьшения риска | `::test_trail_monotonic_no_risk_expansion` |
| нет обновления по будущему High/Low | `::test_trail_no_future_extremes` |
| неоднозначность внутри бара | `::test_trail_ambiguous_same_bar_conservative` (+ счётчик ambiguous в диагностике) |
| корректное закрытие | `::test_trail_long_update_math` (fill = уровень стопа) |
| ATR обновления — завершённый бар | `::test_trail_atr_prev_only_completed_bars` |

### Исполнение
| Требование | Тест |
|---|---|
| гэп через Stop Loss → Open | `TestExecution::test_gap_through_stop_fills_at_open` |
| пересечение внутри бара → стоп + проскальзывание | `::test_intrabar_cross_fills_at_stop_with_slippage` |
| несколько уровней на одном баре | `::test_conservative_order_same_bar_multiple_levels` (худший допустимый сценарий) |
| принудительное закрытие на конце блока | `::test_forced_close_at_block_end`, `::test_forced_close_at_end_of_data` (без переноса через continuity) |
| комиссии и проскальзывание | `::test_commission_accounting`, `::test_spread_scenario_mode` |

### Статистика
| Требование | Тест |
|---|---|
| корректность R | `TestMetrics::test_r_and_return_correctness` |
| LONG/SHORT доходность | `::test_long_short_return_direction` |
| PF / expectancy / drawdown / серия | `::test_pf_expectancy_drawdown_streak` |
| PF без убытков = NaN (не 0) | `::test_pf_nan_when_no_losses` |
| MAE / MFE | `::test_mae_mfe_hand_computed` + конвенции в gap-сценарии |
| разделение IS/VAL/OOS | `::test_segment_separation_in_metrics`, `TestIntegration::test_oos_trades_present_and_separated` |

### Безопасность и интеграция
| Требование | Тест |
|---|---|
| нет сетевых/брокерских импортов | `TestSafety::test_no_network_or_broker_imports` (статический скан) |
| нет функций реальных ордеров | `::test_no_real_order_functions` |
| входные файлы не изменяются | `TestIntegration::test_inputs_not_modified_by_stage4` (SHA256 до/после прогона) |
| защита от перезаписи | `::test_rerun_creates_new_dir_no_overwrite` |
| фиксированные сетки A/B/C/D | `TestExperimentsGrid::test_fixed_grids_match_spec` |
| fail closed конфигурации | `::test_config_validation`, `::test_invalid_experiment_fails_loud` |
| end-to-end через настоящий Stage 2 | `TestIntegration::test_end_to_end_experiments_ab` (синтетический CSV → run_pipeline → отчёт Stage 2 → Stage 4: 10 файлов, счётчики metadata) |
| CLI: validate / run / --all | `TestIntegration::test_cli_validate_and_invalid_experiment`, `::test_all_experiments_order_via_cli` (порядок A→B→C→D) |

## 2. Интеграционный прогон на реальных данных (песочница)

Источник: Stage 2-отчёт, построенный тем же конвейером из реальных 5m CSV
(GAZP/LKOH/ROSN/SBER/VTBR, ~2 месяца, 9087 строк на тикер; происхождение
`real` — origin подтверждён в validate). Событий: 17 891 (up 5 824, down 5 693,
neutral 6 374). Границы IS/VAL/OOS восстановлены и **сверены с метками
outcomes.csv — расхождений нет**. Команда: `run --all` (порядок A→B→C→D, exit 0).

| Эксперимент | Комбинаций | Сделок | Время | Пустых репликаций/ошибок |
|---|---:|---:|---:|---|
| A | 4 | 5 288 | 8.5 с | — |
| B | 12 | 32 810 | 30.6 с | — |
| C | 36 | 105 442 | 99.5 с | — |
| D | 108 | 390 543 | 318.0 с | — |

Диагностика исполнения (суммы по всем комбинациям, `execution_diagnostics.csv`):
B — 3 295 активаций BE; C — 7 351 активация и 12 513 обновлений trailing;
D — 32 533 случая неоднозначности «обновление+достижение в одном баре»,
разрешённых консервативно и **явно посчитанных** (не скрыты); гэп-выходы 87;
принудительные закрытия 5 851 (конец блока) + 71 (конец данных).

Пример (A, OOS-сегмент, нулевые издержки, описательные метрики — НЕ оценка
прибыльности): `A_sl1` — 346 сделок, win 18.5%, expectancy +0.22R; `A_sl2.5` —
193 сделки, win 30.1%, expectancy +0.10R. Сравнение конфигураций намеренно
остаётся описательным; выбор «лучшей» по OOS не проводился и запрещён.

## 3. Защита Stage 1–3 (SHA256)

Защищённое множество — 43 существующих файла (весь код Stage 1–3, конфигурации,
тесты, документация; выходные каталоги/данные excluded). Результат:
**STAGE4_SHA256_BEFORE.json == STAGE4_SHA256_AFTER.json — все 43 хеша
совпадают**. Ни один существующий файл не изменён; изменённых файлов — 0
(см. STAGE4_FILE_MANIFEST.json). Повторное чтение Stage 2/3.2 не затронуто:
Stage 4 не пишет ни в reports/, ни в robustness_reports/, ни в исходные CSV.

## 4. Ограничения тестирования

1. Windows 10 / Python 3.11 не тестировались (среда разработки — Linux,
   Python 3.12.16); запуски владельца — по командам раздела 6.
2. Реальные данные владельца (`reports/f34e52ec9562`) недоступны в песочнице;
   интеграция проверена на Stage 2-отчёте, построенном тем же конвейером из
   реальных 5m CSV той же структуры (происхождение real), и на синтетических
   данных с известными ожиданиями.
3. Метрики Stage 4 описательные; статистическая значимость не оценивается —
   утверждения о прибыльности отсутствуют.
