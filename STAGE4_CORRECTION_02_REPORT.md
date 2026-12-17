# STAGE 4 — CORRECTION 02 Report (v1.0.2): согласованность execution diagnostics

**Дата:** 2026-12-17 · **База:** commit `415b98cd91400cfecf00efdfecfa06befc097875`
(проверено: HEAD = база; Stage 4 в базе байт-в-байт совпадает с поставкой
CORRECTION 01 v1.0.1 — 11/11 файлов; посторонних изменений нет).

## 1. Первопричина (доказана)

### Путь диагностик

1. **Создание:** `research/trade_mechanics/models.py:156-175` — dataclass
   `Diagnostics` (fills, stop_hit_exits, stop_gap_open_exits,
   forced_segment_exits, forced_data_exits, ambiguous_same_bar_update_exits,
   be_activations, trail_activations, trail_updates, slippage_fills, издержки)
   + `to_row(combo_id, segment)` и `DIAG_COLUMNS`.
2. **Инкременты:** `research/trade_mechanics/simulation.py:43` (`fill_entry` →
   `diag.fills += 1`) и `simulation.py:54` (`fill_exit` → `diag.fills += 1`),
   `slippage_fills` — при проскальзывании; издержки суммируются в
   `simulation.py:102-104`. Выходы: `research/trade_mechanics/execution.py`
   — `run_trade_loop` (строки ~285-297): `stop_gap_open_exits` (гэп через
   стоп → Open) либо `stop_hit_exits` (все остальные выходы по стопу, включая
   BE/trailing/«обновили и достигли»); при конце блока —
   `forced_segment_exits`, при конце данных — `forced_data_exits`;
   `be_activations`/`trail_activations`/`trail_updates` —
   `execution.py:202/210/222`; `ambiguous_same_bar_update_exits` — маркер,
   `execution.py:230/250`.
3. **Передача:** `run_combo_on_ticker` (`simulation.py:135-197`) получает
   `diag` аргументом и мутирует ЕГО ЖЕ объект (in-place), возвращая кортеж
   `(trades, exclusions, diag)`.
4. **АГРЕГАЦИЯ — место ошибки:** `simulation.py:run_experiment` (до
   исправления, строки 227-240):

   ```python
   for combo in combos:
       for ticker in sorted(ctx.bars):        # 5 тикеров
           ...
           for seg in segments:
               diag = Diagnostics()           # ← НОВЫЙ объект на каждом тикере
               diagnostics[(combo.combo_id, seg)] = diag   # ← ПЕРЕЗАПИСЬ словаря
               ...
               t, e, _ = run_combo_on_ticker(..., diag)    # ← возвращённый diag
                                                           #    отбрасывается
   ```

   Для каждой пары (combo_id, segment) запись словаря **перезаписывалась
   свежим `Diagnostics()` на КАЖДОМ тикере**, а диагностические счётчики
   предыдущих тикеров терялись. В словаре выживали счётчики только
   последнего тикера в `sorted(ctx.bars)` — то есть **VTBR**.

5. **Сериализация:** `reporting.py:181-182` —
   `execution_diagnostics.csv` пишется напрямую из этого словаря
   (`d.to_row(cid, seg)`), без агрегации — некорректные значения попадали в
   файл как есть.

### Числовое подтверждение

Прогон в песочнице (реальные 5m CSV, тот же конвейер, эксперимент A,
combo A_sl1 / сегмент is): всего сделок 1048; **фактический fills = 416 = ровно
2 × числа сделок VTBR по is (208)** — счётчики последнего тикера. Ожидаемое
2 × 1048 = 2096 получено после исправления. То же для всех строк.

Прогон владельца на Windows (baseline `f34e52ec9562`, 204 032 событий,
59 748 сделок): A_sl1/IS fills = 4846 = 2 × 2423 — число сделок VTBR/IS в его
наборе данных. Механизм совпадает полностью.

### Ответы на вопросы Этапа 1

* `stop_hit_exits + forced_segment_exits + forced_data_exits ≠ n_trades` — по
  той же причине (выживал последний тикер) **плюс** методологически: в сумму
  не включалась категория `stop_gap_open_exits`. Полное тождество выходов:
  `stop_hit_exits + stop_gap_open_exits + forced_segment_exits +
  forced_data_exits == n_trades` (каждая сделка закрывается ровно один раз
  одной из четырёх категорий).
* `fills` — именно количество исполнений входа и выхода: +1 на открытии
  (`fill_entry`), +1 на закрытии (`fill_exit`), включая принудительные
  закрытия (это тоже исполнение). Незакрытых позиций в отчёт попасть не
  может: конец блока/данных закрывается принудительно; аварийное прерывание
  не создаёт отчёта (fail closed до создания каталога результатов).
* Дополнительные типы выходов, не отражённые отдельными счётчиками «выходов»:
  `ambiguous_same_bar_update_exits`, `be_activations`, `trail_activations`,
  `trail_updates` — это МАРКЕРЫ, пересекающиеся с категориями выходов (та же
  сделка может быть и `stop_hit`, и `ambiguous`), в тождество они не входят.
  Правила BE/trailing отражаются и в `exit_rule` сделок и в колонках
  `exit_breakeven_rule`/`exit_trailing_rule`/`exit_initial_sl_rule` сводки.
* Область подсчёта `trade_results.csv` — все тикеры × все комбинации × все
  сегменты; область счётчиков diagnostics из-за перезаписи — только последний
  тикер. Именно это расхождение областей и было ошибкой.

## 2. Исправление (в источнике, не в reporting)

`research/trade_mechanics/simulation.py`, функция `run_experiment`:

```python
# до:
diag = Diagnostics()
diagnostics[(combo.combo_id, seg)] = diag
# после:
diag = diagnostics.setdefault((combo.combo_id, seg), Diagnostics())
```

Одна запись на (combo, seg) создаётся один раз и НАКАПЛИВАЕТ счётчики всех
тиикеров (передача по ссылке + мутация in-place). Третий элемент возврата
`run_combo_on_ticker` по-прежнему не используется — объект тот же.

Дополнительно добавлена структурная проверка
`verify_diagnostics_consistency(trades, diagnostics)` — вызывается в конце
`run_experiment` и при любом нарушении тождеств завершает прогон fail closed
ДО создания каталога результатов:

* `fills == 2 * n_trades` для каждой (combo, segment);
* `stop_hit_exits + stop_gap_open_exits + forced_segment_exits +
  forced_data_exits == n_trades`.

Исключений из правила нет; счётчик не «подгоняется» в reporting — reporting
пишет то, что накопило моделирование.

**Не изменено:** цены входа/выхода, последовательность OHLC, SL, направления,
правила пропуска событий, ATR, границы IS/VAL/OOS, издержки, набор комбинаций,
сами сделки (подтверждено побайтовым сравлением — раздел 4).

Версия Stage 4: `stage4-1.0.1` → `stage4-1.0.2`.

## 3. Тесты (Этап 3) — 9 новых, все зелёные

`tests/test_trade_mechanics.py`, класс `TestDiagnosticsConsistency`:

| Требование | Тест |
|---|---|
| одна завершённая сделка → два заполнения | `test_single_trade_two_fills` |
| несколько сделок в одной комбинации/сегменте | `test_fills_two_times_trades_per_combo_segment` |
| несколько тикеров в одной комбинации/сегменте | `test_multi_ticker_aggregation_equals_sum` (AAA/BBB/CCC) |
| несколько сегментов | `test_multiple_segments_isolated` |
| несколько комбинаций | `test_multiple_combos_consistent` (A: 4, B: 12) |
| корректная агрегация diagnostics | `test_multi_ticker_aggregation_equals_sum` (по всем счётчикам == сумма solo-прогонов тем же `run_combo_on_ticker`) |
| согласованность diagnostics ↔ trade_results.csv | `test_diagnostics_csv_matches_trade_results_csv` (файлы на диске через `run_and_report`) |
| счётчики не теряются/не перезаписываются между тикерами | `test_no_last_ticker_overwrite` (регрессионный страж «последнего тикера») |
| n_trades summary == числу строк сделок | `test_summary_matches_trade_rows` (+ распределение exit_reason == колонкам exit_* сводки) |

Бонус: `test_consistency_guard_fail_closed` — сама защита
`verify_diagnostics_consistency` (корректно → без исключения; сломанный
fills / сумма выходов / отсутствующая запись → отказ с указанием combo/seg).
Все тесты вызывают РЕАЛЬНЫЕ функции проекта (`run_combo_on_ticker`,
`run_experiment`, `run_and_report`, `verify_diagnostics_consistency`),
а не искусственную функцию суммирования.

## 4. Защита результатов (Этап 4) — сравнение до/после

Вход: одни и те же реальные 5m CSV, один и тот же Stage 2-отчёт, одна и та же
конфигурация. Прогоны `--all` (A/B/C/D) до исправления (`/tmp/c5_before`) и
после (`/tmp/c5_after`). Скрипт сравнения — `scripts/stage4_corr02_compare.py`
(в ZIP не входит, лог — в разделе 4 отчёта CORRECTION 02, для Windows —
`verify_correction02.py`).

| Файл | Результат |
|---|---|
| `trade_results.csv` | **байт-в-байт идентичен**: A 5 288 / B 32 810 / C 105 442 / D 390 543 строк, 0 различий в строках |
| `experiment_summary.csv` | идентичен |
| `parameter_comparison.csv` | идентичен |
| `segment_comparison.csv` | идентичен |
| `exclusions.csv` | идентичен |
| `input_hashes.json` | идентичен |
| `config_snapshot.json` | отличается только `stage4_version` (1.0.1→1.0.2) и timestamp `resolved_at` |
| `trade_mechanics_metadata.json` | то же: версия + `run_utc`/`runtime_seconds` (артефакты времени) |
| `trade_mechanics_report.md` | отличается только блоком итогов diagnostics (`diag_totals`) |
| `execution_diagnostics.csv` | ИСПРАВЛЕН: все 480 строк (12+36+108+324) удовлетворяют обоим тождествам; пример A_sl1/is: fills 416 → **2096** (= 2×1048), stop_hit 170→827, forced_segment 38→220, stop_gap_open 1 |

Сделки, метрики, сравнения — не изменились; изменились только корректные
значения диагностики и связанные с ними файлы/тесты/документация.

**Ограничение (честно):** baseline владельца `reports/f34e52ec9562`
(204 032 события, 59 748 сделок) недоступен в песочнице — там сравнение
выполнено на собственном Stage 2-отчёте песочницы, построенном тем же
конвейером из реальных 5m CSV. Для локальной проверки на Windows подготовлен
`verify_correction02.py` (read-only, stdlib, без сети): прогнать после
установки Correction 02 и повторного `run --experiment A` — скрипт проверит
`fills == 2 × n_trades` и согласованность сводки на ВАШИХ данных; на
неисправленной версии (v1.0.1) он воспроизводит ровно аномалию из задания
(`fills=416 != 2*n_trades=2096` на песочнице; у владельца будет аналогичный
FAIL).

## 5. Проверки (Этап 5)

```bash
python -m pytest -q -p no:cacheprovider
# → 259 passed (178 Stage 1-3 + 81 Stage 4), 0 failed, 0 skipped
python -m pytest -q -p no:cacheprovider -W error::FutureWarning
# → 259 passed, предупреждений нет
```

Среда: **Linux / Python 3.12.16**. Windows 10 / Python 3.11 НЕ объявляются
проверенными — тесты в этой песочнице не запускались на Windows; для
локальной проверки — команды раздела 7.

Проверено отсутствие: сетевых запросов, брокерских API, торговых команд,
live-order функций (статические тесты `TestSafety` зелёные), изменений
Stage 1–3. SHA256 защищённых файлов Stage 1–3: **43 до / 43 после / 0
различий** (STAGE4_SHA256_BEFORE.json == STAGE4_SHA256_AFTER.json).

## 6. Изменённые файлы

| Файл | Изменение |
|---|---|
| `research/trade_mechanics/simulation.py` | накопление diagnostics по тикерам (`setdefault`), `verify_diagnostics_consistency`, вызов в `run_experiment` |
| `research/trade_mechanics/__init__.py` | версия → `stage4-1.0.2` |
| `tests/test_trade_mechanics.py` | +10 тестов (9 регрессионных + guard) |
| `STAGE4_TEST_REPORT.md` | обновлён (259 = 178+81; раздел CORRECTION 02) |
| `STAGE4_IMPLEMENTATION_REPORT.md` | краткое примечание о CORRECTION 02 |
| `STAGE4_FILE_MANIFEST.json` | обновлён (v1.0.2, блок correction_02) |
| `STAGE4_SHA256_BEFORE.json` / `AFTER.json` | пересняты на базе `415b98c` |
| `STAGE4_CORRECTION_02_REPORT.md` | новый (этот файл) |
| `verify_correction02.py` | новый, автономная проверка согласованности для владельца |

## 7. Установка и проверка на Windows (PowerShell)

```powershell
cd C:\path\to\MOEX-STRATEGY-LAB
Expand-Archive -Path MOEX-STRATEGY-LAB_STAGE4_CORRECTION_02.zip -DestinationPath . -Force
py -3.11 -m pytest -q
py -3.11 run_trade_mechanics.py run `
    --report-dir reports\f34e52ec9562 `
    --data-dir data\raw `
    --experiment A
py -3.11 verify_correction02.py trade_mechanics_reports\TM_A_f34e52ec9562
# ожидание: "fills == 2*n_trades; сумма выходов == n_trades" ✓ и "ИТОГ: PASS"
```

Примечание: каталог `trade_mechanics_reports` не перезаписывается — новый
прогон создаст каталог с суффиксом `-2`; проверять свежий каталог
(см. строку «отчёт: …» в выводе прогона).

## 8. Известные ограничения

1. Сверка на данных владельца выполняется его собственным запуском
   `verify_correction02.py` (baseline недоступен в песочнице).
2. `ambiguous_same_bar_update_exits`, `be_activations`, `trail_activations`,
   `trail_updates` — маркеры, НЕ входящие в тождество выходов (задокументировано
   в докстринге `verify_diagnostics_consistency`).
3. Windows / Python 3.11 не тестировались (Linux / Python 3.12.16).
4. Эксперименты B/C/D в рамках задания не менялись (параметры и логика без
   изменений; исправление затронуло только накопление диагностик).
