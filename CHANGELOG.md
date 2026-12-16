# CHANGELOG

## 2026-12-16 — Stage 3 v1.1.0: исправление методологии Moving Block Bootstrap

Исправление ТОЛЬКО методологии bootstrap Stage 3 (`research/robustness.py`);
Stage 2, детекторы, пороги, временная политика, primary horizon, IS/Validation/OOS
и остальные формулы/статусы Stage 3 не изменены. Команды и структура файлов
сохранены. Базовый commit: `3df84e85d4e27733f822146073c1e247f7f6b0a2`.

### Проблема

Последовательность дат MBB строилась из дат, в которых произошло конкретное
исследуемое событие (event_type/direction группы). Соседство дат искажалось:
если событие было в понедельник, затем в четверг, эти даты становились соседними
элементами bootstrap-последовательности, хотя между ними были торговые дни.

### Исправление

- Для каждого ticker x segment строится ПОЛНЫЙ хронологический торговый
  календарь из ВСЕХ строк outcomes.csv (любые event_type/direction, включая
  события с неполным окном); функция `build_segment_calendars`.
- per_date группы строится по этому календарю (`per_date_for_group`): дата с
  событиями группы — массив study_return, дата без событий группы — пустой
  массив; даты без событий группы НЕ удаляются из последовательности.
- MBB выбирает блоки из полного календаря: блок — block_length_days
  последовательных торговых дат календаря; все события выбранной даты
  переносятся вместе; календарь отдельный по сегментам — пересечение
  IS/Validation/OOS невозможно по построению.
- Среднее репликации — только по фактически выбранным событиям: пустые даты
  не входят ни в числитель, ни в знаменатель.
- Репликация без единого события группы не даёт оценки: исключается из
  CI/p-value и учитывается явно (новые столбцы bootstrap_results.csv:
  `replicates_used`, `replicates_empty`, `calendar_dates`); скрытых NaN нет;
  если все репликации группы пусты, CI/p = NaN (фиксируется).
- Подпись метода: `moving_block_bootstrap_full_calendar_dates`.
- Ограничение зафиксировано в warnings.md: outcomes.csv содержит только даты
  с детекциями — дни тикера без каких-либо событий не наблюдаются.
- Внутренний цикл выбора блоков векторизован (производительность не ухудшилась).

### Дополнительное требование к отчётам (выполнено)

В `robustness_report.md` и `warnings.md` явно указано: Benjamini–Hochberg
контролирует ожидаемую долю ложных открытий при стандартных предположениях
независимости гипотез или их положительной зависимости (PRDS); зависимость
между событиями и пересекающиеся горизонты могут нарушать эти предположения;
при произвольной зависимости FDR НЕ гарантируется.

### Тесты (tests/test_robustness.py)

Добавлено 8 тестов; существующие 18 не удалены и не ослаблены. Всего
176 passed (150 существующих Stage 1/2 + 26 Stage 3), строгий режим
`-W error::FutureWarning` чист. Новые тесты: календарь из всех строк и по
сегментам; даты без событий группы остаются в per_date; блоки = последовательные
элементы полного календаря с пустыми датами; среднее только по выбранным
событиям (знаменатель без пустых дат); явная обработка репликации без событий;
все-пустой календарь без скрытых ошибок; детерминированность на календаре;
сквозной прогон (calendar_dates >= n_dates, replicates_used + replicates_empty
= B, версия stage3-1.1.0, оговорка FDR в отчёте и warnings).

---

## 2026-12-16 — Stage 3: анализ статистической устойчивости событий (robustness)

Базовый commit: `3df84e85d4e27733f822146073c1e247f7f6b0a2` (Stage 2 baseline
заморожен). Новый ИНДЕПЕНДЕНТНЫЙ модуль Stage 3; Stage 2 не изменяется:
детекторы, пороги, временная политика, IS/Validation/OOS, формулы событий и
MFE/MAE не затронуты; существующие команды validate/analyze/export-glm
сохранены; сетевой загрузки нет (CSV-only, RESEARCH ONLY, не торговые сигналы).

### Новые файлы

- `research/robustness.py` — модуль Stage 3: чтение готового отчёта Stage 2
  (outcomes.csv — только 7 необходимых колонок из 127, config_snapshot.json,
  run_metadata.json, input_hashes.json), study_return (up: +fwd, down: -fwd,
  neutral: fwd, neutral отдельно), описательные метрики групп
  ticker x event_type x direction x segment, Moving Block Bootstrap по
  торговым датам (единица — дата Europe/Moscow, все события даты вместе,
  блок 5 последовательных дат, выборка блоков с возвращением, обрезка до n
  дат; только внутри сегмента группы — пересечение IS/Validation/OOS
  невозможно по построению; IID-строчный bootstrap не используется),
  перцентильный 95% CI, двусторонний p-value из центрированного
  bootstrap-распределения (меньший хвост за наблюдаемым значением, add-one
  поправка: минимальный p = 2/(B+1)), Benjamini-Hochberg FDR (q_i =
  min_{j>=i} m*p_(j)/j), межинструментальная и временная устойчивость,
  исследовательские статусы (INSUFFICIENT_DATA, NOT_SIGNIFICANT,
  OOS_EFFECT_POSITIVE/NEGATIVE, CROSS_INSTRUMENT_INCONSISTENT,
  TEMPORAL_INSTABILITY — приоритет задокументирован в _group_status).
- `run_robustness.py` — CLI: `py -3.11 run_robustness.py --report-dir
  reports/<id>`; вывод в robustness_reports/<id>/, при повторном запуске —
  <id>_r2, _r3, ... (защита от перезаписи; явная --overwrite).
- `config/robustness_settings.json` — параметры Stage 3 (bootstrap_replicates
  2000, block_length_days 5, random_seed 42, confidence_level 0.95, fdr_level
  0.05, min_events_for_stats 10, min_unique_dates_for_bootstrap 15,
  primary_horizon 10).
- `tests/test_robustness.py` — 18 тестов (детерминированность, структура
  блоков MBB, целостность событий даты, запрет пересечения сегментов,
  signed return, отдельный neutral, BH на известном наборе, исключение
  недостаточных, свойства CI, симметрия p для отрицательных эффектов,
  неизменность Stage 2, отсутствие сети/брокеров/торговых объектов, защита
  от перезаписи, независимость тикеров, воспроизводимость отчёта).

### Выходные файлы Stage 3 (robustness_reports/<id>/)

robustness_report.md, robustness_by_event.csv, bootstrap_results.csv,
fdr_results.csv, cross_instrument_stability.csv, temporal_stability.csv,
robustness_metadata.json (версии кода/Python/numpy/pandas, seed, параметры,
SHA256 входных файлов), warnings.md (ограничения метода, недостаточные
группы с причинами).

### Проверка

168 passed (150 существующих + 18 новых), строгий режим без FutureWarning;
запуск на отчёте Stage 2-формата и на синтетике 204 050 строк (масштаб
двухлетнего отчёта): 22.7 c, пик RSS ~194 МБ — см. TEST_REPORT.md (часть 5).

---

# CHANGELOG

## 2026-12-16 — Stage 2: загрузка реальных MOEX CSV (колонка time, приоритет реальных файлов)

Базовый commit: `53903cdef166c5c2c1c1edcdd03ecd089b69f4b8` (Stage 1 включён).
Минимальное исправление загрузчика: временная политика, детекторы, формулы,
Event Study, MFE/MAE и сегментация IS/Validation/OOS не изменялись; исходные
CSV (реальные и демо) не изменялись; сетевой загрузки нет (CSV-only).

### Причина дефекта

`research/data_loader.py` требовал колонку `timestamp`. Реальные выгрузки MOEX
имеют заголовок `time,open,high,low,close,volume,is_complete` с ISO 8601 aware
UTC метками — файл отклонялся ошибкой «отсутствуют обязательные поля:
timestamp», и прогон молча падал на демо-файлы (GAZP/LKOH/SBER 2 100 строк,
ROSN/VTBR отсутствовали). В Colonial-терминах владельца: реальный файл
существовал, но не проходил проверку, а демо подменял его без явной пометки.

### Исправление (research/data_loader.py, research/pipeline.py)

- Колонка `time` нормализуется во внутреннее поле `timestamp` (алиасы
  TIME_COLUMN_ALIASES; при наличии обеих колонок приоритет у `timestamp`);
  проверка обязательных колонок выполняется после нормализации.
- Приоритет файлов: реальный файл (без маркера 'demo' в имени, например
  `TICKER_5m.csv`) выбирается вместо демо-файла того же тикера; прочие
  дубликаты тикера игнорируются с предупреждением (как раньше).
- Без тихой подмены: если реальный файл существует, но не загружается
  (DataLoadError), демо НЕ используется — тикер исключается из прогона с
  громкой ошибкой в load_log/warnings.md, остальные тикеры не затронуты.
- Происхождение данных явно: attrs data_origin ('real'|'demo') у каждого
  фрейма; в load_log каждая запись «загружено N строк из <файл> (источник
  данных: реальный CSV / ДЕМО-данные; …)»; демо-файлы, проигнорированные в
  пользу реальных, фиксируются отдельной записью.
- Прозрачность колонок: load_info фиксирует лишние колонки файла (например
  is_complete — игнорируется) и факт переименования time -> timestamp.
- pipeline: data_summary дополнен полем data_origin — раздел «Инструменты и
  данные» analysis_report.md показывает выбранный файл (source_file) и
  происхождение (real/demo) по каждому тикеру.
- Aware ISO 8601 UTC обрабатывается существующей политикой
  aware_tz_policy=convert (Europe/Moscow) без изменений.

### Тесты

tests/test_loader_time_column.py — 11 регрессионных тестов на синтетических
CSV во временных каталогах (реальные пользовательские CSV не читаются):
загрузка time-формата; совместимость timestamp-формата; ошибка при отсутствии
обеих колонок; UTC -> Europe/Moscow (+03:00); приоритет реального файла над
демо; невалидный реальный файл не подменяется демо; все пять реальных имён
распознаются; отсутствие тикера не ломает остальных; только демо — явная
пометка; data_origin доходит до data_summary pipeline; неизменность исходных
CSV (real и demo).

### Проверка

150 passed (139 предыдущих + 11 новых), полный pipeline A/B на 45 435 строк:
outcomes и все агрегаты побайтно идентичны прогону до исправления — см.
TEST_REPORT.md (часть 4).

---

# CHANGELOG

## 2026-12-16 — Stage 1: период в отчёте качества данных (first/last_timestamp = null)

Базовый commit: `2dd16084ab3dd5f9032e793e3684cc1ac972979a`. Минимальное
исправление: временная политика, фильтры, детекторы, формулы, Event Study,
MFE/MAE и границы IS/Val/OOS не изменялись; исходные CSV не изменялись.

### Причина дефекта

`research/data_validation.py` вычислял `tz_ok = (dtype.tz is None)` и заполнял
`stats.first_timestamp`/`last_timestamp` только для НАИВНЫХ меток. После
введения tz-политики загрузчика (naive → Europe/Moscow по `naive_tz_policy`,
aware → `aware_tz_policy=convert`) все фреймы стали aware, поэтому для всех
тикетеров поля обнулялись — при 9 087 корректных метках в каждом CSV.

### Исправление

- `research/data_validation.py`: `first/last_timestamp` заполняются ВСЕГДА
  (naive и aware; при пустом фрейме — null, как раньше). Добавлены поля:
  `timestamp_tz` — пояснение зоны (aware: фактическая зона и
  `aware_tz_policy`; naive: интерпретация `{tz}` по `naive_tz_policy`, «не UTC»)
  и `period_scope` — явная пометка, что период относится к ИСХОДНЫМ
  загруженным данным до исследовательской фильтрации. `quality_markdown`:
  строка «период исходных данных (до исследовательской фильтрации)».
- `research/pipeline.py`: после исследовательской фильтрации каждый отчёт
  качества дополняется `filtered_period` (rows, first/last_timestamp
  анализируемого фрейма; тикер, исключённый из анализа — rows=0). В
  `data_quality.md` — строка «период анализа (после исследовательской
  фильтрации)». Исходный и отфильтрованный периоды теперь разделены явно
  (req.7 ТЗ).
- Тесты: `tests/test_data_quality_timestamps.py` (5 тестов) — naive (по
  политике, не UTC), aware Europe/Moscow (+03:00), aware UTC (+00:00 как есть),
  регрессия «корректные метки не превращаются в null» (json + md),
  разделение raw/filtered периодов в pipeline и data_quality.json + неизменность
  исходных CSV.
- README: раздел «Отчёты» дополнен описанием period_scope/timestamp_tz/filtered_period.

### Проверка

139 passed (134 + 5 новых); полный pipeline на реальных staged CSV —
см. TEST_REPORT.md (часть 3).

---

## 2026-12-16 — Границы IS / Validation / OOS для окон результатов

Базовый commit: `5a355357f9dbfee7a352d2179688c4db2724b14d`. Минимальное
исправление: временная политика, календарь, continuity_id, rolling-индикаторы,
детекторы, пороги, формулы MFE/MAE, настройки и D1–D4 не изменялись.

### Проблема

Событие получало сегмент по timestamp возникновения, но его полное окно
результата могло пересекать границу следующего сегмента: результат события
из IS учитывался в статистике IS, хотя часть его окна лежит в Validation.

### Исправление

- `research/statistics.py`: новая функция `segment_boundaries(ts_start, ts_end,
  seg_cfg)` — единый источник хронологических границ IS/Val/OOS; `assign_segments`
  использует её (разметка событий по timestamp не изменилась, правила 1–3 ТЗ).
- `research/event_study.py`: параметр `segment_bounds=(is_end, val_end)`. Для
  КАЖДОГО горизонта отдельно: если `is_end`/`val_end` лежит строго между
  timestamp события и последним баром окна, результат горизонта признаётся
  невалидным (`window_complete=false`, `fwd_ret=NaN`, `outcome_class=NaN`).
  Разные горизонты одного события могут иметь разный статус (h3 валиден, h10
  нет). Новые колонки: `window_start_ts_h*` / `window_end_ts_h*` (границы окна
  в времени), `window_crosses_segment_h*`, `exclusion_reason_h*`
  ('partial_end_of_data' / 'crosses_continuity' / 'crosses_segment_boundary',
  при наложении — 'crosses_continuity+crosses_segment_boundary'). Событие не
  удаляется и остаётся в outcomes.csv с причиной.
- `research/pipeline.py`: границы считаются до event study из того же периода,
  что и `assign_segments` (единые границы); новый `segment_window_report` —
  события на границах сегментов, исключённые окна по каждому горизонту,
  распределение причин исключения, оставшиеся валидные результаты по сегментам
  и горизонтам.
- `research/reporting.py`: раздел 6.1 `analysis_report.md` со сводкой по
  границам сегментов.
- Исключение из статистики: пересёкшее границу окно исключается и из строк
  сегмента события, и из pooled-строк `segment=ALL` — сумма n по сегментам
  группы всегда равна n строки `ALL` этой группы (один результат не попадает
  в два сегмента).
- Тесты: `tests/test_segment_boundaries.py` (13 тестов) — все 10 сценариев ТЗ.
- README: разделы Event study / Статистика / Отчёты дополнены.

### Совместимость

- Без `segment_bounds` поведение `run_event_study` прежнее (старые тесты не
  менялись и проходят).
- Разметка сегментов (по timestamp события) не изменилась; изменилась
  ВАЛИДНОСТЬ окон на границах — агрегаты групп возле границ могут отличаться
  от прошлых запусков (это и есть цель исправления).

### Проверка

134 passed (121 старых + 13 новых); полный pipeline на реальных staged CSV —
см. TEST_REPORT.md.

---

## 2026-12-16 — Stage E: REGULAR_SESSION_ONLY + исправления Stage 2.1 (D1–D4)

Базовый commit: `b7d6972852811b17d471b667b0ad84f819abd75d`. Политика проекта
не изменена: RESEARCH ONLY / CSV ONLY / NO LIVE DATA DOWNLOADS / NO ORDERS /
NO REAL MONEY. Исходные CSV не изменяются (проверено тестами и SHA256 на
реальном прогоне).

### Добавлено

- `research/session_policy.py` — исследовательская временная политика:
  фильтр (пн–пт, 10:00 включительно … 23:00 исключительно, обычные календарные
  рабочие дни), версионированный календарь государственных праздников,
  назначение `continuity_id` (граница основная↔вечерняя сессия
  `evening_start=19:00`; реальные внутрисессионные пропуски тоже разрезают
  сегмент), приведение временных зон по явной политике (naive →
  Europe/Moscow только при `assume_moscow`; aware → конвертация; смешение —
  понятная ошибка).
- `outcomes.csv` в `reports/<id>/` и `glm_reports/<id>/` — полный набор
  индивидуальных результатов событий (инструмент, тип, направление, timestamp,
  `continuity_id`, сегмент IS/Val/OOS, все горизонты MFE/MAE/fwd_ret,
  `outcome_class_h*` (continuation/reversal/flat), `window_complete_h*`,
  `window_crosses_continuity_h*`). Агрегированные таблицы воспроизводятся из
  этого файла без повторного запуска конвейера (D3).
- Раздел «session_filter» в `data_quality.json/md` и `analysis_report.md`,
  поля `time_filter`/`time_filter_enabled` в `run_metadata.json`: счётчики
  строк до/после фильтра, исключённых выходных/праздников/вне-окна, число
  сегментов, переходов через сутки, границ main↔evening, реальных
  внутрисессионных пропусков; праздники, в данных которых есть строки
  (фактические/дополнительные сессии биржи), фиксируются отдельно.
- Колонки результатов event study: `outcome_class_h*`,
  `window_crosses_continuity_h*`.
- Тесты: `tests/test_session_policy.py` (20), `tests/test_event_study_continuity.py`
  (7), `tests/test_statistics_pooled.py` (11), `tests/test_reporting_fixes.py`
  (4), новые сквозные тесты в `tests/test_pipeline_end_to_end.py` (5).
- `README.md`: разделы о временной политике, continuity_id, D1–D4, outcomes.csv,
  ограничения.

### Изменено

- `research/data_loader.py`: опциональная политика зон (`tz_policy`) в
  `load_csv`/`load_all_raw`; явная детекция и запрет смешения naive/aware
  меток в одном файле (до pandas-парсинга, без FutureWarning). Без политики —
  прежнее поведение.
- `research/pipeline.py`: шаг временной фильтрации и назначения continuity_id
  после очистки и до признаков; границы IS/Val/OOS считаются по
  отфильтрованному диапазону; `session_filter_report` в результатах; при
  активной политике загрузка приводит метки к Europe/Moscow.
- `research/event_study.py`: окно горизонта валидно только внутри одного
  `continuity_id`; пересёк границу → `window_complete=false` +
  `window_crosses_continuity=true`; `outcome_class_h*`; поведение без
  continuity_id не изменилось.
- `research/market_events.py`: события несут `continuity_id`.
- `research/statistics.py`: **D1** — строки `segment=ALL` считаются по
  объединённым исходным наблюдениям (pooled-медианы/квантили/std/mean/отношения
  медиан), а не взвешиванием сегментных значений; **D2** — neutral-события
  выводят NaN для pct_continuation/pct_reversal вместо 0.0.
- `research/reporting.py`: **D4** — `float_format='%.17g'` (полная точность
  float64); запись `outcomes.csv`; сессионный раздел отчётов; метаданные
  политики.
- `research/glm_export.py`: `outcomes.csv` в пакете; ограничения дополнены
  политикой и допущением naive=MSK.
- `research/data_validation.py`: при активной политике aware-метки помечаются
  `TZ_AWARE_POLICY` (ожидаемое поведение) вместо предупреждающего `TZ_AWARE`.
- `research/config.py`: дефолты `time_filter` (выключен) и валидация
  (запрещено включение без явных version/source/списка праздников, границы
  HH:MM, start < evening_start < end).
- `config/research_settings.json`: блок `time_filter` (включён) с календарём
  `rf_statutory_v1` (нерабочие праздничные дни РФ 2025–2026, ст. 112 ТК РФ,
  без переносов выходных; 2026-11-04 в списке).
- `tests/test_pipeline_end_to_end.py`: в списки ожидаемых файлов добавлен
  `outcomes.csv`; 5 новых сквозных тестов (старые не ослаблены).

### Исправлено (Stage 2.1, дефекты D1–D4)

- **D1**: pooled-медианы и квантили в `segment=ALL` и `instrument_comparison`.
- **D2**: neutral-события — NaN вместо фиктивных 0.0.
- **D3**: per-event `outcomes.csv` для независимого воспроизведения.
- **D4**: точность CSV `%.17g` (round-trip float64).

### Прочее

- Детекторы, пороги, формулы MFE/MAE, доли сегментов 0.6/0.2/0.2,
  `min_sample_size`, rolling-математика признаков — НЕ изменялись.
  Rolling-история через границы сессий сохраняется осознанно (по политике
  «не сбрасывать без необходимости»), окна результатов при этом жёстко
  ограничены сегментом.
- Новых зависимостей нет (только stdlib + pandas/numpy, как раньше).
