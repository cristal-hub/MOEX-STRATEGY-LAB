# Часть 7 — Stage 3.2: календарь MBB по реальным исходным барам

**Дата поставки:** 2026-12-17 · **База:** Stage 3.1.0, после исправлений
совместимости pandas/pytest. Полный прогон тестов для этой версии ещё не
выполнен; результаты не заявляются до проверки владельцем на Windows.

### Изменение методики

Stage 3.1 использовал все даты outcomes.csv. Это сохраняло даты без конкретной
группы событий, но всё ещё теряло торговые даты, в которые не было вообще ни
одной детекции. Stage 3.2:

1. Читает исходные реальные 5m CSV из явно указанного --calendar-dir.
2. Отклоняет demo CSV и отсутствие реального файла для любого тикера из
   outcomes.csv.
3. Применяет ту же time_filter из config_snapshot Stage 2.
4. Строит даты календаря по фактическим исходным барам, включая дни без
   детекций.
5. Пересчитывает общие границы IS/Validation/OOS по тем же временным меткам
   исходных баров после time_filter и использует эти границы для каждого
   тикера, как Stage 2.
6. Проверяет, что каждая дата события Stage 2 присутствует в соответствующем
   календаре исходных баров; иначе останавливается с ошибкой.
7. Записывает SHA256 исходных CSV, имена файлов, строки после time_filter,
   даты по тикеру/сегменту и границы сегментов в robustness_metadata.json.

Не изменены: Stage 2 pipeline, исходные CSV, детекторы, пороги, H10, B=2000,
seed=42, block_length_days=5, CI/p-value, BH/FDR и правила достаточности.
Stage 3.1 отчёт сохраняется; Stage 3.2 пишет новый каталог с суффиксом _r2.

### Новые тесты

- `test_source_calendar_includes_bar_dates_without_event_detections` —
  календарь включает все даты с реальными барами, включая даты без событий;
  проверяются SHA256 и source metadata.
- `test_source_calendar_rejects_demo_csv` — demo-источник не принимается.

### Запуск владельцем (Windows / Python 3.11)

```powershell
py -3.11 -m pytest -q -W error::FutureWarning

py -3.11 run_robustness.py `
  --report-dir reports/f34e52ec9562 `
  --calendar-dir "ПУТЬ_К_ПАПКЕ_С_ПЯТЬЮ_РЕАЛЬНЫМИ_5M_CSV"
```

Каталог должен непосредственно содержать реальные CSV для GAZP, LKOH, ROSN,
SBER и VTBR (например GAZP_5m.csv и т. п.). Исходные CSV не копируются и не
изменяются. До успешного pytest и прогона Stage 3.2 на отчёте владельца
результаты этой версии считаются непроверенными.

### Ограничение

Календарь отражает даты, представленные барами в исходных CSV после фильтра
Stage 2. Дни без баров в источнике нельзя восстановить без отдельного
официального биржевого календаря; Stage 3.2 не заявляет, что такой календарь
используется.

---

# Итоговый отчёт о тестировании

## Часть 6 — Stage 3 v1.1.0: исправление методологии MBB (актуальная поставка)

**Дата:** 2026-12-16 · **База:** commit `3df84e85d4e27733f822146073c1e247f7f6b0a2`
**Среда тестирования:** Linux x86_64, Python 3.12.16, numpy 2.1.3, pandas 2.2.3.
**ВНИМАНИЕ:** Windows 10 / Python 3.11 не тестировались (среда — Linux);
Windows-совместимость — утверждение о коде (pathlib, UTF-8, LF), не о факте теста.

### Суть исправления (только методология MBB)

Было: последовательность дат MBB строилась из дат событий конкретной группы —
соседство дат искажалось (понедельник/четверг становились соседями при наличии
торговых дней между ними). Стало:

1. Полный торговый календарь для каждого ticker x segment строится из ВСЕХ
   строк outcomes.csv (любые event_type/direction, включая неполные окна) —
   `build_segment_calendars`.
2. per_date группы — по этому календарю (`per_date_for_group`): дата с
   событиями группы — массив study_return; дата без событий — ПУСТОЙ массив;
   пустые даты не удаляются из последовательности.
3. Блок MBB — block_length_days последовательных элементов календаря
   (= последовательных торговых дат); события одной даты переносятся вместе.
4. Среднее репликации — только по фактически выбранным событиям группы
   (пустые даты не входят в числитель и знаменатель).
5. Репликация без событий — явная обработка: исключается из CI/p-value,
   учитывается в новых столбцах bootstrap_results.csv `replicates_used`,
   `replicates_empty`, `calendar_dates`; скрытых NaN нет; случай «все
   репликации пусты» даёт CI/p = NaN и зафиксирован.
6. Календарь отдельный по сегментам — пересечение IS/Validation/OOS невозможно.
7. Подпись метода обновлена: `moving_block_bootstrap_full_calendar_dates`.

Не изменены: Stage 2, детекторы/пороги, временная политика, primary horizon,
IS/Validation/OOS, остальные формулы и статусы Stage 3, команды и структура
файлов. Stage 2-файлы не тронуты (тест `test_stage2_files_unchanged`).

### Автоматические тесты

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider                          # 176 passed
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider -W error::FutureWarning  # 176 passed
```

**176 passed, 0 failed** = 150 существующих (Stage 1/2) + 26 Stage 3
(18 прежних не удалены и не ослаблены + 8 новых). Тесты — синтетические
данные во временных каталогах.

Соответствие требуемым проверкам ТЗ v1.1.0:

| Требование | Тест |
|---|---|
| пропущенные для группы торговые даты остаются в календаре | `test_calendar_built_from_all_rows_and_segments`, `test_per_date_keeps_dates_missing_for_group` |
| блок из 5 индексов = 5 последовательных дат полного календаря | `test_mbb_blocks_consecutive_on_full_calendar_with_empties` |
| пустые даты не теряются при формировании блоков | `test_mbb_blocks_consecutive_on_full_calendar_with_empties` (empty_picks > 0) |
| события одной даты не разделяются | `test_mbb_blocks_consecutive_and_dates_intact` (v1.0), реконструкция репликации в v1.1-тестах |
| среднее репликации только по выбранным событиям | `test_replicate_mean_over_selected_events_only`, независимый пересчёт в `test_mbb_blocks_consecutive_on_full_calendar_with_empties` |
| репликация без событий обрабатывается корректно | `test_empty_replicate_handled_explicitly`, `test_all_empty_replicates_no_silent_error` |
| детерминированность при одинаковом seed | `test_bootstrap_deterministic_full_calendar`, `test_bootstrap_deterministic_same_seed` (v1.0) |
| запрет пересечения IS/Val/OOS | `test_calendar_built_from_all_rows_and_segments` (сегменты), `test_bootstrap_does_not_cross_segment_boundaries` (v1.0) |
| сквозной прогон + версия + FDR-оговорка | `test_analyze_uses_full_calendar_end_to_end` |

### Оговорка о FDR в отчётах (дополнительное требование)

`robustness_report.md` (раздел «Ограничения») и `warnings.md` теперь явно
указывают: BH контролирует ожидаемую долю ложных открытий при независимости
или положительной зависимости гипотез (PRDS); зависимость между событиями и
пересекающиеся горизонты могут нарушать эти предположения; при произвольной
зависимости FDR НЕ гарантируется. Проверяется тестом
`test_analyze_uses_full_calendar_end_to_end`.

### Запуск и производительность (204 050 строк × 127 колонок — масштаб Stage 2)

| Метрика | v1.1.0 | v1.0.0 |
|---|---|---|
| Wall time (55 групп × 2000 репликаций) | **14.4 c** | 22.7 c |
| Пик RSS | ~197 МБ | ~194 МБ |
| calendar_dates >= n_dates во всех группах | да | — |
| Репликации без событий | 0 (плотные события) | — |
| Семейство FDR / прошло | 55 / 38 | 55 / 39 |

Сдвиг числа прошедших FDR (39 -> 38) — ожидаемое следствие новой блочной
структуры (блоки теперь содержат и даты без событий группы). Запуск на
отчёте Stage 2-формата за 2 месяца: все 65 OOS-групп по-прежнему законно
INSUFFICIENT_DATA (4–9 дат событий группы < 15), деградация корректная.

### Ограничения

- Windows/Python 3.11 не тестировались (см. шапку части 6).
- Календарь строится из строк outcomes.csv: дни тикера без каких-либо
  детекций не наблюдаются и в календарь не входят (зафиксировано в warnings.md).
- При replicates_empty > 0 CI/p условны на непустых репликациях (правило и
  счётчики задокументированы в bootstrap_results.csv и warnings.md).
- Двухлетний прогон владельца не запускался: запускается владельцем на
  reports/f34e52ec9562 после установки.

---


## Часть 5 — Stage 3: анализ устойчивости (поставка v1.0.0)

**Дата:** 2026-12-16 · **База:** commit `3df84e85d4e27733f822146073c1e247f7f6b0a2`
**Среда тестирования:** Linux x86_64, Python 3.12.16, numpy 2.1.3, pandas 2.2.3.
**ВНИМАНИЕ:** Windows 10 / Python 3.11 не тестировались (среда разработки —
Linux). Код написан с учётом Windows (только pathlib, явные
encoding="utf-8" и LF-терминаторы CSV, без Unix-специфичных API), но это
заявление о совместимости, а не о факте тестирования.

### Автоматические тесты

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider                          # 168 passed
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider -W error::FutureWarning  # 168 passed
```

**168 passed, 0 failed** — все 150 существующих тестов Stage 1/2 сохранены,
добавлено 18 в `tests/test_robustness.py`. Тесты — небольшие синтетические
данные во временных каталогах; двухлетние CSV и отчёты владельца не читаются.

Покрытие обязательных пунктов ТЗ (§12):
1. детерминированность bootstrap при одном seed — `test_bootstrap_deterministic_same_seed`;
2. корректность MBB на данных известной структуры — `test_mbb_blocks_consecutive_and_dates_intact`, `test_mbb_known_structure_constant_dates`;
3. события одной даты не перемешиваются — `test_mbb_blocks_consecutive_and_dates_intact` (построчная реконструкция репликации);
4. запрет пересечения IS/Validation/OOS — `test_bootstrap_does_not_cross_segment_boundaries`;
5. signed return up/down — `test_signed_returns_up_down_neutral`;
6. отдельный neutral (без continuation/reversal) — `test_neutral_separate_no_continuation_rates`;
7. BH FDR на известном наборе p-values — `test_bh_fdr_known_values` (классический набор, ручные случаи, монотонность, отсечка до 1);
8. исключение недостаточных групп — `test_insufficient_groups_excluded_from_family` (причина в warnings.md, без IID-замены);
9. корректность CI — `test_confidence_interval_properties` (вырожденный случай, покрытие уровня ~95%);
10. outcomes.csv не изменяется — `test_stage2_files_unchanged`;
11. файлы Stage 2 не изменяются — `test_stage2_files_unchanged` (SHA256 всех 4 входов до/после);
12. без сети/брокеров/торговых объектов — `test_no_network_broker_trading_objects` (скан запрещённых токенов, отсутствие импорта pipeline/загрузки OHLCV, чистый sys.modules);
13. повторный запуск не перезаписывает — `test_rerun_does_not_overwrite` (<id>_r2, _r3; первый каталог побайтно не тронут);
14. независимость тикеров — `test_per_ticker_independence`;
15. воспроизводимость отчёта — `test_report_reproducible` (7 файлов побайтно; metadata — без generated_utc/runtime_seconds/output_dir/notices).

Дополнительно: контракт конфигурации Stage 3, обязательный состав отчёта
(8 файлов), ошибка при отсутствии файлов Stage 2, регрессия p-value для
отрицательных эффектов.

### Найденная и исправленная ошибка в ходе разработки

Первая версия формулы двустороннего p-value считала оба хвоста относительно
r_hat со знаком — для заведомо значимых ОТРИЦАТЕЛЬНЫХ эффектов выдавала
p=1.0. Исправлено: меньший хвост центрированного распределения за
наблюдаемым значением, p = min(1, 2*(1+tail)/(B+1)); добавлен регрессионный
тест `test_pvalue_symmetric_for_negative_effects`.

### Запуск на отчёте Stage 2-формата (без двухлетнего анализа)

CLI `run_robustness.py --report-dir <отчёт>` выполнен на (а) локальном
отчёте Stage 2-формата на 2 месяцах данных: все 65 OOS-групп законно
INSUFFICIENT_DATA (OOS содержит 4–9 уникальных дат < 15) — деградация
корректная, IID-замены нет, причины в warnings.md; (б) синтетическом отчёте
масштаба двухлетнего Stage 2.

### Производительность (синтетика 204 050 строк × 127 колонок, масштаб Stage 2)

| Метрика | Значение |
|---|---|
| Чтение | один раз, только 7 необходимых колонок (usecols) |
| Wall time | 22.7 c (55 групп × 2000 MBB-репликаций, включая старт Python) |
| Пик RSS | ~194 МБ |
| Результат | 55 групп в семействе FDR, 39 прошли, 0 недостаточных |

### Проверки корректности на известной структуре эффектов

Синтетический отчёт с заложенными эффектами: significant positive →
OOS_EFFECT_POSITIVE; significant negative → OOS_EFFECT_NEGATIVE; эффект,
меняющий знак IS/Val → OOS: TEMPORAL_INSTABILITY; эффект разных знаков на
инструментах → CROSS_INSTRUMENT_INCONSISTENT (все 5 тикеров группы помечены);
слабый эффект → NOT_SIGNIFICANT. Направление/знаки воспроизведены
корректно; инструменты не объединялись.

### Ограничения

- Windows/Python 3.11 не тестировались (см. шапку части 5).
- Перцентильный CI без BCa-поправки; p гранулированы 2/(B+1) = 0.000999.
- MBB по датам с событиями: даты без событий не входят в последовательность.
- Двухлетний прогон владельца не запускался: Stage 3 запускается владельцем
  на reports/f34e52ec9562 после установки.

---


## Часть 4 — Stage 2: загрузка реальных MOEX CSV (актуальная поставка)

**Дата:** 2026-12-16 · **База:** commit `53903cdef166c5c2c1c1edcdd03ecd089b69f4b8`
**Среда:** Linux x86_64, Python 3.12.16, pandas 2.2.3, numpy 2.1.3

### Причина дефекта

`research/data_loader.py` проверял обязательную колонку `timestamp`. Реальные
выгрузки MOEX (заголовок `time,open,high,low,close,volume,is_complete`, метки
ISO 8601 UTC вида `2024-11-14T04:00:00+00:00`) отклонялись ошибкой
«GAZP_5m.csv: отсутствуют обязательные поля: timestamp» — и прогон молча
использовал демо-файлы (GAZP/LKOH/SBER по 2 100 строк, ROSN/VTBR отсутствовали).

### Автоматические тесты

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider                          # 150 passed
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider -W error::FutureWarning  # 150 passed
```

**150 passed, 0 failed** — все 139 предыдущих сохранены (включая существующие
тесты выбора демо-файлов и проверки грязных данных LKOH_dirty_demo), добавлено
11 в `tests/test_loader_time_column.py`. Все тесты — небольшие синтетические
CSV во временных каталогах; пользовательские реальные CSV не читаются.

### Верификация загрузчика на сценарии Stage 2 — ВЫПОЛНЕНА (без двухлетнего анализа)

Имитация data/raw владельца: пять реальных `TICKER_5m.csv` (time, ISO 8601 UTC)
+ три демо-файла. Только load_all_raw, генерация отчётов не запускалась.

| Проверка | Результат |
|---|---|
| Все 5 тикеров загружены независимо | GAZP, LKOH, ROSN, SBER, VTBR — по 380 строк, source_file = `<TICKER>_5m.csv` |
| Происхождение | data_origin='real' у всех пяти; демо-файлы проигнорированы с явной записью «приоритет реальных данных» |
| Колонка time | нормализована в timestamp; is_complete в load_info как лишняя колонка |
| UTC -> Europe/Moscow | `2024-11-14T07:00:00+00:00` -> `2024-11-14 10:00:00+03:00` (aware_tz_policy=convert) |
| SHA256 всех 8 CSV до/после | идентичны — данные не изменены |
| Невалидный реальный файл | тикер не загружается, error «реальный файл(ы) … не загружены; демо НЕ используются», демо не подставляется |

### A/B: исследовательская математика не изменилась — ПОДТВЕРЖДЕНО

Полный analyze на 45 435 строк (формат timestamp, те же staged CSV, что в
частях 2–3): outcomes.csv (17 891 × 127) идентичен событие-в-событие
(timestamp, fwd_ret_h10, mfe/mae_h10); stats_by_horizon / excursion_stats /
segment_comparison / instrument_comparison / event_counts / features_summary —
побайтно идентичны прогону до исправления. Разница отчётов — только
data_origin/source_file в data_summary (см. ниже) и журнал загрузки.

### Ограничения

- Колонка is_complete игнорируется (неполные свечи не фильтруются по ней) —
  при необходимости такой фильтр — отдельное решение, не входящее в Stage 2.
- Двухлетний анализ не запускался (по ТЗ) — его выполняет владелец после
  установки исправления.

---


## Часть 3 — Stage 1: период в отчёте качества данных (актуальная поставка)

**Дата:** 2026-12-16 · **База:** commit `2dd16084ab3dd5f9032e793e3684cc1ac972979a`
**Среда:** Linux x86_64, Python 3.12.16, pandas 2.2.3, numpy 2.1.3

### Причина дефекта

`research/data_validation.py` заполнял `stats.first/last_timestamp` только при
наивных метках (`tz_ok = dtype.tz is None`). После введения tz-политики
загрузчика все фреймы aware (naive → Europe/Moscow по `naive_tz_policy`) —
условие всегда ложно → поля `null` для всех пяти тикеров при 9 087 корректных
метках в каждом CSV.

### Автоматические тесты

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider                          # 139 passed
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -W error::FutureWarning  # 139 passed
```

**139 passed, 0 failed** — все 134 предыдущих сохранены, добавлено 5 в
`tests/test_data_quality_timestamps.py`: naive по `naive_tz_policy` (не UTC),
aware Europe/Moscow (+03:00), aware UTC (как есть), регрессия «корректные
временные метки не превращаются в null» (json + markdown), разделение
raw/filtered периодов в pipeline и `data_quality.json` + неизменность CSV.

### Полный pipeline на реальных staged CSV — ВЫПОЛНЕН

`run_lab.py analyze` + `run_lab.py export-glm`, experiment `b893e7f6e0c3`
(5 тикеров, 9 087 строк в каждом CSV).

| Проверка | Результат |
|---|---|
| SHA256 исходных CSV до/после | идентичны — файлы не изменены |
| `stats.first/last_timestamp` (все 5 тикеров) | `2026-09-14 07:00:00+03:00 … 2026-11-13 23:45:00+03:00` — null больше нет; значения совпадают с первой/последней строкой каждого CSV |
| `period_scope` / `timestamp_tz` | «raw_loaded_data … ДО исследовательской фильтрации» / «aware (Europe/Moscow); aware_tz_policy=convert» |
| `filtered_period` | `2026-09-14 10:00:00+03:00 … 2026-11-13 22:55:00+03:00`, 6 864 строки на тикер |
| data_quality.md | нет «None … None»; 5 строк «период исходных данных» + 5 строк «период анализа» |
| Исследовательские расчёты | outcomes.csv (17 891 × 127), events, fwd_ret, MFE — идентичны предыдущему прогону; stats_by_horizon / excursion_stats / segment_comparison — побайтно идентичны |
| GLM-пакет | data_quality.json с заполненными периодами и filtered_period |

### Ограничения

- `first/last_timestamp` теперь содержат смещение `+03:00` (aware-значения
  после приведения по политике) — потребители, сравнивающие строки со
  «сырыми» наивными метками, должны это учитывать.
- Отчёт качества по-прежнему строится по исходным (предфильтрованным) данным;
  отфильтрованный период добавлен отдельным полем.

---

## Часть 2 — границы IS / Validation / OOS

**Дата:** 2026-12-16 · **База:** commit `5a355357f9dbfee7a352d2179688c4db2724b14d`
**Среда:** Linux x86_64, Python 3.12.16, pandas 2.2.3, numpy 2.1.3

### Автоматические тесты

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider            # 134 passed
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -W error::FutureWarning  # 134 passed
```

**Результат: 134 passed, 0 failed, 0 errors** — все 121 старых тестов сохранены
и проходят, добавлено 13 новых в `tests/test_segment_boundaries.py`, покрывающих
все 10 сценариев ТЗ:

1. окно полностью внутри IS — валидно ✓; 2. IS→Validation — невалидно ✓;
3. окно внутри Validation — валидно ✓; 4. Validation→OOS — невалидно ✓;
5. окно внутри OOS — валидно ✓; 6. разный статус горизонтов одного события
(h1/h3/h5 валидны, h10 нет) ✓; 7. событие не удаляется из outcomes.csv ✓;
8. статистика не учитывает невалидные окна (сегмент и pooled ALL) ✓;
9. continuity_id работает независимо от IS/Val/OOS ✓ (обе стороны: пересечение
   только continuity / только сегмента);
10. повторный запуск воспроизводит результаты (outcomes.equals + одинаковый
    segment_window_report) ✓.

### Полный pipeline на реальных staged CSV — ВЫПОЛНЕН

Staged CSV присутствовали в рабочем окружении (5 тикеров, 45 435 строк каждый,
2026-09-14…2026-11-13). Команды: `run_lab.py analyze` + `run_lab.py export-glm`;
experiment_id `bdd0a94e0312`.

| Проверка | Результат |
|---|---|
| SHA256 исходных CSV до/после | идентичны — файлы не изменены |
| События в outcomes.csv | 17 891 — ни одно не удалено |
| События на границах сегментов (≥1 окно пересекло IS/Val/OOS) | 143 |
| Исключённые окна по горизонтам (причина crosses_segment_boundary) | h1: 4, h2: 8, h3: 21, h5: 46, h10: 84, h20: 143 |
| Распределение причин | partial_end_of_data / crosses_continuity / crosses_segment_boundary / наложение 'crosses_continuity+crosses_segment_boundary' — по каждому горизонту в разделе 6.1 analysis_report.md |
| Валидные окна | h1: 17 726 … h20: 13 734; валидные по сегментам и горизонтам — в разделе 6.1 |
| Разметка сегментов (по timestamp события) | не изменилась: is 10 604 / val 3 467 / oos 3 820 |
| n-согласованность (один результат не в двух сегментах) | у всех 65 групп ALL.n == сумма n по сегментам (h1/h5/h10/h20) |
| Статистика из валидных окон | pooled-медианы 65/65 групп точно воспроизведены из outcomes.csv |
| Воспроизводимость | outcomes.csv побайтно идентичен при повторном analyze --allow-overwrite |
| GLM-пакет | outcomes.csv присутствует (17 891 строк) |

### Ограничения

- Агрегаты групп возле границ сегментов отличаются от прошлых запусков — это
  цель исправления (ранее пересекавшие границу окна ошибочно считались
  валидными).
- Проверка выполнена в среде Linux/pandas 2.2.3; пользовательская среда
  (Windows) не воспроизводилась.
- Статистическая интерпретация (зависимость наблюдений, множественное
  тестирование) — вне области задачи (см. STAGE_2_1_STATISTICAL_FOUNDATION_AUDIT.md).

---

# Часть 1 — Stage E + Stage 2.1 fixes (предыдущая поставка)

**Дата:** 2026-12-16 · **База:** commit `b7d6972852811b17d471b667b0ad84f819abd75d`
**Среда проверки:** Linux x86_64, Python 3.12.16, pandas 2.2.3, numpy 2.1.3 (см. также `run_metadata.json` реального прогона)

## 1. Автоматические тесты

Команды (обе выполнены, обе зелёные):

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -W error::FutureWarning
```

**Результат: 121 passed, 0 failed, 0 skipped, 0 errors** (74 старых + 47 новых;
старые тесты не удалялись и не ослаблялись).

| Файл | Тестов | Статус |
|---|---|---|
| tests/test_config.py | 8 | pass (старые) |
| tests/test_data_loader.py | 10 | pass (старые) |
| tests/test_data_validation.py | 10 | pass (старые) |
| tests/test_event_study.py | 7 | pass (старые) |
| tests/test_features.py | 11 | pass (старые) |
| tests/test_market_events.py | 13 | pass (старые) |
| tests/test_statistics.py | 10 | pass (старые) |
| tests/test_pipeline_end_to_end.py | 9 | pass (5 старых + 4 новых) |
| tests/test_session_policy.py | 21 | новые |
| tests/test_event_study_continuity.py | 7 | новые |
| tests/test_statistics_pooled.py | 11 | новые |
| tests/test_reporting_fixes.py | 4 | новые |

Покрытие требований ТЗ §9: будни/выходные ✓; праздники и дополнительные
сессии биржи в праздник ✓ (2026-11-04: строки есть → исключены, отчёт различает
праздник и сессию биржи); дополнительная сессия в выходной ✓ (исключаются
всегда); границы 10:00/23:00 ✓; разделение основной/вечерней сессий ✓;
разные continuity_id ✓; запрет пересечения outcome windows ✓; сохранение
истории rolling-индикаторов ✓; naive/aware ✓; смешение зон ✓ (в файле —
ошибка; между файлами — обработка политикой); плановые перерывы против
реальных gaps ✓; pooled median/quantiles ✓; neutral events ✓; точность
экспорта ✓ (round-trip float64); воспроизводимость outcomes.csv ✓ (сквозной
тест перегенерирует агрегаты из outcomes.csv); отсутствие look-ahead ✓
(старые truncation-тесты сохранены); неизменность исходных CSV ✓
(SHA256 до/после в тестах и в реальном прогоне).

## 2. Полный pipeline на реальных данных

**Выполнен** (staged CSV присутствуют в рабочем окружении). Команды:
`python run_lab.py analyze` и `python run_lab.py export-glm` на копии проекта
с 5 реальными CSV (GAZP/LKOH/ROSN/SBER/VTBR, 9 087 строк каждый,
2026-09-14…2026-11-13). experiment_id: `b1f886dcaca3`.

| Проверка | Результат |
|---|---|
| SHA256 исходных CSV до/после | идентичны — файлы не изменены |
| Временная фильтрация | 45 435 → 34 320 строк (пн–пт, 10:00≤t<23:00) |
| Исключено на тикер | 2024 вне окна + 199 праздник (2026-11-04) + 0 выходных |
| continuity_id | 440 сегментов = 44 дня × (main + evening); переходов main↔evening 44, через сутки 43 |
| Реальные внутрисессионные gaps | 0 (дыра 2026-11-04 09:35→09:55 ушла вместе с праздником) |
| События / валидные окна h10 | 17 891 событие; 1 983 окна h10 отброшены (пересекли границу сегмента), 15 887 валидных полных |
| Полных окон h10 без fwd_ret | 0 (структурная проверка валидности) |
| D1 | pooled-медианы 65/65 групп воспроизведены из outcomes.csv точно |
| D2 | все neutral-строки pct_continuation/pct_reversal = NaN |
| IS/Val/OOS | is 10 604 / val 3 467 / oos 3 820 событий, границы по отфильтрованному диапазону |
| Отчёты | reports/ и glm_reports/ содержат outcomes.csv, раздел session_filter, метаданные политики |

Синтетические данные вместо реальных не создавались и не использовались для
этой проверки; demo-файлы проекта не тронуты.

## 3. Ограничения проверки

- Прогон выполнен в среде Linux/Python 3.12/pandas 2.2.3; пользовательская
  среда (Windows) не воспроизводилась — при первом запуске на Windows
  убедитесь, что pandas может разрешить Europe/Moscow (tzdata входит в
  зависимости pandas на Windows автоматически).
- Статистическая корректность агрегатов (зависимость наблюдений, множественное
  тестирование) — вне области этой задачи; см.
  STAGE_2_1_STATISTICAL_FOUNDATION_AUDIT.md, разделы 8, 11, 15.
- Интерпретация naive-меток как Europe/Moscow — документированное допущение
  политики, не подтверждение поставщика данных.
