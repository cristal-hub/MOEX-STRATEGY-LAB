# CHANGELOG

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
