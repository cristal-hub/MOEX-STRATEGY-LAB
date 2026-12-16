# MOEX-STRATEGY-LAB — Task 01: Foundation & Market Research Core

> **RESEARCH ONLY.** Это исследовательская лаборатория для анализа исторических
> данных акций Московской биржи. Она НЕ торгует, НЕ подключается к брокеру,
> НЕ размещает ордера, НЕ использует реальные деньги и НЕ выдаёт торговые сигналы.
> Детекторы отмечают рыночные ситуации только для статистического исследования.
> Всё описанное здесь — измерения, а не инвестиционные рекомендации.

## 1. Что это и что это НЕ

**Это:** небольшая локальная Python-лаборатория, которая принимает OHLCV-файлы,
проверяет их качество, считает признаки, находит повторяющиеся рыночные ситуации,
изучает последующее поведение цены (event study, MFE/MAE) и формирует отчёты и
компактный GLM-пакет.

**Это НЕ:** торговый бот, стратегия, плагин к Samsung-V4-CORE, сервис с базой
данных, веб-панель или источник данных из интернета. Данные загружает вручную
владелец проекта.

Жёсткие ограничения (проверяются тестами и архитектурой):

1. READ ONLY — исходные файлы никогда не изменяются (тест сравнивает SHA256 до и после запуска).
2. Нет загрузки данных из интернета.
3. Нет брокерских API, ордеров, исполнения.
4. Нет машинного обучения, автоматического подбора порогов и оптимизации по прибыли.
5. Все расчёты детерминированы и воспроизводимы (experiment_id из SHA256 данных, настроек и кода).

## 2. Требования и установка

- Python 3.9+ (разработка велась на 3.12), Windows/Linux/macOS.
- Зависимости: `pandas`, `numpy` (и `pytest` для тестов). Ничего тяжелее.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

Консоль Windows: для корректного вывода русских букв используйте
`chcp 65001` или Windows Terminal.

## 3. Быстрый старт (синтетический пример)

```bash
python tools/generate_synthetic_data.py --days 20 --seed 42 --dirty
python run_lab.py validate
python run_lab.py analyze
python run_lab.py export-glm
```

Генератор создаёт **искусственные** файлы `SBER_synthetic_demo_5m.csv`,
`GAZP_synthetic_demo_5m.csv` и `LKOH_dirty_demo_5m.csv` в `data/raw/`. Файл
LKOH намеренно содержит известные проблемы (нарушение OHLC, отрицательный
объём, точный дубликат, конфликтующий дубликат, не-числовое значение,
нарушение порядка) — на нём видно, как работает отчёт качества и политика
"громких" исправлений (LKOH будет исключён из анализа из-за конфликтующих
дубликатов, остальное будет посчитано по двум чистым тикерам).

Результаты: `reports/<experiment_id>/` (отчёты запуска) и
`glm_reports/<experiment_id>/` (GLM-пакет). Реальные данные (~2 года, 5 минут)
владелец кладёт в `data/raw/` по формату ниже — код менять не нужно.

## 4. Формат входных данных

CSV с обязательными колонками: `timestamp, ticker, open, high, low, close, volume`.
Временная колонка может называться и `time` (формат реальных MOEX-выгрузок
`time, open, high, low, close, volume, is_complete` с ISO 8601 aware UTC
метками, например `2024-11-14T04:00:00+00:00`) — она нормализуется во
внутреннее поле `timestamp`; UTC конвертируется в Europe/Moscow по
`aware_tz_policy=convert`. Опциональные: `instrument_id, timeframe,
trading_session`; прочие колонки (например `is_complete`) игнорируются с
пометкой в журнале загрузки.

- Один CSV на инструмент (тикер берётся из колонки `ticker` или из имени файла,
  содержащего тикер из `config/instruments.json`, например `SBER_5m.csv`).
- Или общий CSV на несколько инструментов (тикер — колонка).
- Тикеры, отсутствующие в `config/instruments.json`, пропускаются с предупреждением.
- Timestamp: наивное локальное время торговой сессии (например, MSK) или
  ISO 8601 с зоной; в одном файле смешивать naive и aware нельзя.
- Выбор файла для тикера: реальный файл (без маркера `demo` в имени, например
  `TICKER_5m.csv`) имеет приоритет над демо-файлом (`*demo*`). Если реальный
  файл существует, но не загружается, демо-файл НЕ подставляется тихо — тикер
  исключается из прогона с громкой ошибкой в warnings.md. Происхождение данных
  каждого тикера видно в отчётах (`source_file` и `data_origin` real/demo в
  разделе «Инструменты и данные» analysis_report.md и в журнале загрузки).

## 5. Структура проекта

```
MOEX-STRATEGY-LAB/
├── README.md, requirements.txt, pyproject.toml, run_lab.py
├── config/
│   ├── instruments.json          # список инструментов (тики НЕ зашиты в код)
│   └── research_settings.json    # все окна/пороги/сегменты/порог выборки
├── data/raw/                     # сюда владелец кладёт CSV (READ ONLY для лаборатории)
├── data/processed/               # (зарезервировано; этап 1 не пишет сюда)
├── research/
│   ├── config.py                 # загрузка/валидация настроек
│   ├── data_loader.py            # чтение CSV, только чтение файлов
│   ├── data_validation.py        # качество данных, отчёт
│   ├── features.py               # волатильность, свечи, объём, динамика цены
│   ├── market_events.py          # детекторы рыночных ситуаций (не сигналы!)
│   ├── event_study.py            # MFE/MAE, форвард-окна, полнота окон
│   ├── statistics.py             # статистика, IS/Val/OOS, сравнение инструментов
│   ├── pipeline.py               # конвейер анализа
│   ├── reporting.py              # отчёты запуска в reports/
│   └── glm_export.py             # детерминированный GLM-пакет
├── experiments/                  # именованные конфигурации запусков (--experiment)
├── reports/<experiment_id>/      # отчёты запусков
├── glm_reports/<experiment_id>/  # пакеты для GLM
├── GLM_RESEARCH_PROMPT_TEMPLATE.md
├── tools/generate_synthetic_data.py
└── tests/                        # pytest, синтетические сценарии с ручными ответами
```

## 6. CLI

| Команда | Что делает | Код выхода |
|---|---|---|
| `python run_lab.py validate` | загрузка + отчёт качества данных (`reports/<id>/data_quality.*`) | 0 — ок; 1 — есть тикеры с ошибками |
| `python run_lab.py analyze` | полный конвейер: признаки → события → event study → статистика → отчёты | 0 |
| `python run_lab.py export-glm` | то же + детерминированный GLM-пакет в `glm_reports/<id>/` | 0 |

Флаги: `--config-dir` (по умолчанию `config`), `--data-dir` (переопределить каталог
данных), `--experiment NAME` (применить `experiments/NAME.json`), `--note "текст"`,
`--allow-overwrite` (разрешить замену отчётов с тем же experiment_id; **без этого
флага старые отчёты не заменяются** — создаётся суффикс `-2`, `-3`, ...).

Примеры:

```bash
python run_lab.py analyze --note "первый прогон на демо-данных"
python run_lab.py export-glm --experiment example_volatility_focus
python run_lab.py validate --data-dir D:\data\moex_5m
```

### Stage 3: анализ устойчивости существующего отчёта (RESEARCH ONLY)

```bash
py -3.11 run_robustness.py --report-dir reports/f34e52ec9562
```

Читает готовый отчёт Stage 2 (`outcomes.csv`, `config_snapshot.json`,
`run_metadata.json`, `input_hashes.json`) и оценивает устойчивость уже найденных
событий: Moving Block Bootstrap по ПОЛНОМУ торговому календарю тикера и сегмента
(все даты строк outcomes.csv; даты без событий группы остаются в последовательности
пустыми элементами; блок 5 последовательных торговых дат, 2000 репликаций, seed 42;
репликации без событий группы исключаются и учитываются в replicates_used/
replicates_empty), перцентильный 95% CI, двусторонний p-value из центрированного
bootstrap-распределения, Benjamini–Hochberg FDR (0.05) по первичным OOS-группам
на `primary_horizon`, межинструментальная и временная (IS/Validation/OOS)
устойчивость. Ограничение FDR: контроль BH действует при независимости или
положительной зависимости гипотез (PRDS); зависимость событий и пересекающиеся
горизонты могут её нарушать — при произвольной зависимости FDR не гарантируется. Pipeline повторно не запускается, исходные OHLCV не читаются,
Stage 2 не изменяется. Результаты — в `robustness_reports/<experiment_id>/`
(повторный запуск создаёт `<experiment_id>_r2`, `_r3`, …; явная перезапись —
`--overwrite`). Параметры Stage 3 — в `config/robustness_settings.json`.
Статусы (INSUFFICIENT_DATA / NOT_SIGNIFICANT / OOS_EFFECT_POSITIVE /
OOS_EFFECT_NEGATIVE / CROSS_INSTRUMENT_INCONSISTENT / TEMPORAL_INSTABILITY) —
исследовательские метки, НЕ торговые сигналы. Флаги: `--config`, `--output-root`,
`--overwrite`.

## 7. Конфигурация

### config/instruments.json

Список записей: `ticker` (обязательно), `name`, `expected_timeframe`,
`data_file_hint`, `notes`. Количество инструментов любое; лаборатория
обрабатывает только перечисленные тикеры и не предполагает одинакового
качества/свойств истории у разных бумаг.

### config/research_settings.json (ключевые группы)

| Группа | Ключи (значения по умолчанию) |
|---|---|
| `data` | `raw_dir`, `reports_dir`, `glm_reports_dir` |
| `validation` | `max_gap_factor=3.0`, `min_gap_minutes=15`, `max_examples=20`, `tz_match_threshold=0.9`, `tz_improvement_threshold=0.15` |
| `features` | `atr_period=14`, `atr_method=wilder|sma`, `atr_change_lag=14`, `hv_window=50`, `vol_ma_window=20`, `vol_max_window=20`, `atr_rank_window=50`, `ret_horizons=[1,3,6,12]`, `local_extreme_window=20`, `peak_window=20`, `bars_per_day=105`, `annualization_days=252` |
| `detectors` | `impulse{lookback=3, atr_mult=2.0}`, `pullback{impulse_lookback=3, impulse_atr_mult=2.0, recent_bars=10, depth_atr_mult=0.5}`, `breakout{window=20}`, `volatility_squeeze{window=50, percentile=0.2}`, `volatility_expansion{window=50, percentile=0.8}`, `high_volume{window=20, mult=2.0}`, `directional_sequence{count=5}`, `return_to_range{window=20}`; у части детекторов `cooldown_bars` |
| `event_study` | `horizons=[1,2,3,5,10,20]`, `primary_horizon=10` |
| `segments` | `is=0.6, val=0.2, oos=0.2` (сумма = 1; хронологически, без перемешивания) |
| `statistics` | `min_sample_size=30`, `quantiles=[0.05,0.25,0.5,0.75,0.95]` |
| `analysis` | `drop_exact_duplicates=true`, `drop_error_rows=true`, `exclude_ticker_on_conflicting_duplicates=true` |
| `time_filter` | `enabled`, `tz=Europe/Moscow`, `naive_tz_policy=assume_moscow|error`, `aware_tz_policy=convert|error`, `start_inclusive=10:00`, `end_exclusive=23:00`, `evening_start=19:00`, `real_gap_threshold_minutes=15`, `calendar{name, version, source, holidays[]}` |
| `export` | `float_digits=6` |

Политика `analysis`: исходные файлы не трогаются; при анализе (громко, с числами
в отчёте) удаляются полные дубликаты строк и строки с ошибками (NaT/NaN,
нарушение OHLC, цена<=0, объём<0); тикер с конфликтующими дубликатами (один
timestamp — разные OHLCV) исключается из анализа целиком — автоматически выбрать
"правильную" строку невозможно.

Политика `time_filter` (REGULAR_SESSION_ONLY, по умолчанию выключена; в
`config/research_settings.json` включена): исследовательский набор — только
пн–пт, 10:00 включительно … 23:00 исключительно, обычные календарные рабочие
дни; официальные государственные праздники исключаются всегда, даже если биржа
проводит в эти даты дополнительные торговые сессии. Исследовательская политика
НЕ равна торговому календарю биржи: строки в праздничные даты означают
фактические сессии биржи и фиксируются в отчёте отдельно. Календарь праздников
задаётся явно (version + source + список дат) — молчаливое применение
неизвестного календаря запрещено. Naive-метки времени интерпретируются как
московское время ТОЛЬКО по явной политике `assume_moscow` (документированное
допущение, не подтверждение поставщика данных); aware конвертируются в
Europe/Moscow; смешение naive и aware — понятная ошибка.

## 8. Методики расчётов

### Волатильность
- **TR** = max(high−low, |high−prev_close|, |low−prev_close|); для первого бара high−low.
- **ATR** — Уайлдер: ATR₁ = SMA(TR, period); ATR_t = (ATR_{t-1}·(period−1) + TR_t)/period; опция `atr_method="sma"`.
- **atr_pct / atr_frac** — ATR в % и в долях цены (atr/close).
- **hv_per_bar_pct** — std лог-доходностей за `hv_window` (полное окно), ×100; **hv_annualized_pct** — с годизацией √(bars_per_day·annualization_days) (приближение, зависит от таймфрейма).
- **atr_pct_change** — разность с atr_pct `atr_change_lag` баров назад.
- **atr_pct_rank_in_window** — доля значений atr_pct за предыдущие `atr_rank_window` баров, строго меньших текущего (только прошлое, текущий не входит).
- **rel_vol_xsec** — atr_pct / медиана atr_pct всех инструментов на той же метке времени.

### Свечная структура
body = close−open; body_abs; range = high−low; upper_shadow = high−max(open,close);
lower_shadow = min(open,close)−low; close_position = (close−low)/range (range=0 → 0.5);
body_to_range = |body|/range (range=0 → 0); bar_direction = sign(body).

### Объём
vol_ma_prev — средний объём **предыдущих** `vol_ma_window` баров (текущий не входит);
rel_volume = volume/vol_ma_prev (нулевая база → NaN); vol_change, vol_change_pct;
vol_vs_max_prev = volume/max(volume предыдущих `vol_max_window` баров).

### Динамика цены
ret_n = close/close_{t−n} − 1 для `ret_horizons` (+ lookback детекторов);
local_max_prev / local_min_prev — max(high)/min(low) **предыдущих**
`local_extreme_window` баров (текущий исключён); dist_to_local_max/min =
close/local_extreme − 1; drawdown_from_peak = close/max(close за `peak_window`
баров, вкл. текущий) − 1; bars_since_peak / bars_since_trough — сколько баров
назад в окне находился экстремум (0 = текущий).

Все окна требуют полного наполнения (min_periods = window): на разогреве NaN,
а не "частичное" значение. Признак в момент t использует только данные ≤ t —
это контролируется тестом усечения (truncation) (сравнение расчёта на усечённой и полной
выборке).

### Временная политика и непрерывные сегменты (continuity_id)

При активной `time_filter` конвейер после загрузки и очистки (в памяти —
исходные CSV не изменяются):

1. отбрасывает строки вне исследовательского окна (счётчики по причинам:
   выходные / праздник / вне окна — в `data_quality.md`, раздел
   «session_filter»);
2. назначает каждому бару `continuity_id` — идентификатор непрерывного
   сегмента. Сегмент разрывается: сменой календарной даты, границей
   основная↔вечерняя сессия (`evening_start=19:00` — константа политики) и
   реальным внутрисессионным пропуском данных (gap >
   `real_gap_threshold_minutes`). Плановые перерывы (ночь, исключённые часы,
   граница сессий) разрезают сегменты, но НЕ считаются повреждением данных;
3. rolling-признаки при этом НЕ сбрасываются на границах сегментов: окна
   продолжают использовать предыдущую историю в соответствии с исходной
   математикой (разогрев один раз на весь ряд, look-ahead отсутствует).

### Детекторы рыночных ситуаций (НЕ сигналы)

| # | event_type | Условие (все пороги в конфиге) | direction |
|---|---|---|---|
| 1 | impulse_up | ret_lookback ≥ atr_mult·atr_frac | up |
| 2 | impulse_down | ret_lookback ≤ −atr_mult·atr_frac | down |
| 3 | pullback_after_up_impulse / _down_ | в последних recent_bars был импульс (соотв. направления) и текущая свеча идёт против него глубиной ≥ depth_atr_mult·atr_frac | против импульса |
| 4 | breakout_local_high | close пробил max(high) предыдущих window баров, предыдущий close не был выше своего локального максимума (пересечение) | up |
| 5 | breakout_local_low | зеркально | down |
| 6 | volatility_squeeze | atr_pct_rank_in_window ≤ percentile | neutral |
| 7 | volatility_expansion | atr_pct_rank_in_window ≥ percentile | neutral |
| 8 | high_relative_volume | rel_volume ≥ mult | neutral |
| 9 | directional_sequence | последние count свечей одного знака, а бар перед серией — другого (событие в момент завершения серии, без повторов) | up/down |
| 10 | return_to_local_range_from_above/below | предыдущий бар был вне локального диапазона (выше max/ниже min), текущий вернулся внутрь | down/up |

`cooldown_bars` (если задан) подавляет события чаще, чем раз в N баров, для
устойчивости статистики. Пороги заданы конфигурацией и НЕ оптимизируются по
исторической прибыли. Детекторы не превращены в стратегию.

### Event study

Окно наблюдения события в баре t — бары t+1..t+h (текущая свеча не используется
как будущая информация). Единицы: доли цены события и множители ATR.

- `max_up_move_h` = max(high_{t+1..t+h})/close_t − 1; `max_down_move_h` = 1 − min(low)/close_t (могут быть < 0 — информативно).
- `fwd_ret_h` = close_{t+h}/close_t − 1 (только полные окна).
- `mfe_h/mae_h` — благоприятное/неблагоприятное движение относительно direction события; для neutral — NaN (обе стороны видны в max_up/max_down).
- `mfe_atr_h/mae_atr_h` — в множителях ATR события.
- `time_to_mfe_h/time_to_mae_h` — номер бара (1-базно) экстремума в окне.
- `max_drawdown_h` = min(low)/close_t − 1 — просадка ниже цены события.
- `max_continuation_h` — максимальное продолжение по close в направлении события.
- `window_complete_h` — окно полное; **частичные окна в конце выборки исключаются
  из распределений** (в статистике видны как n_partial_excluded) и не считаются
  полноценными.
- Если у тикера есть `continuity_id`, окно валидно только ВНУТРИ одного
  непрерывного сегмента: окно, пересекающее границу сессии/суток или реальный
  пропуск данных, помечается `window_complete=false` и
  `window_crosses_continuity=true` (причина исключения) и не попадает в
  распределения. `outcome_class_h` — 'continuation'/'reversal'/'flat' (fwd=0)
  для полных окон up/down; NaN для neutral и неполных окон (отсутствие
  наблюдения ≠ нулевое значение).
- Границы IS/Validation/OOS: сегмент события определяется по timestamp
  возникновения (хронологически, без перемешивания), но окно каждого горизонта
  обязано целиком лежать в том же сегменте. Проверка выполняется ОТДЕЛЬНО для
  каждого горизонта: у одного события h=3 может быть валиден, а h=10 — нет;
  событие при этом не удаляется. Окно, пересёкшее `is_end`/`val_end` (граница
  лежит строго между событием и последним баром окна), помечается
  `window_complete=false`, `window_crosses_segment=true`,
  `exclusion_reason='crosses_segment_boundary'` и исключается из статистики
  сегмента события И из pooled-строк `segment=ALL` (один результат не может
  попасть в два сегмента). В outcomes.csv дополнительно пишутся
  `window_start_ts_h` / `window_end_ts_h` (границы окна в времени) и
  `exclusion_reason_h` ('partial_end_of_data' / 'crosses_continuity' /
  'crosses_segment_boundary', при наложении — объединение через '+'); сводка
  по границам — раздел 6.1 `analysis_report.md`.

### Статистика и сегменты

- Строки статистики: (ticker, event_type, direction, segment, horizon). Размер
  выборки n/n_complete у каждого результата; группы с n < min_sample_size
  помечены `insufficient_sample=true`.
- Сегменты IS/Val/OOS — хронологически по метке времени события (доли из
  конфигурации, границы считаются по отфильтрованному диапазону), никакого
  перемешивания; `segment=ALL` — объединение сегментов одного тикера,
  помечено явно. Инструменты никогда не объединяются в общий котёл: сравнение
  — отдельная таблица, каждый инструмент отдельная строка.
- Валидные окна на границах сегментов: окно, пересёкшее границу IS/Val/OOS
  сегмента события, исключено и из сегментных строк, и из `segment=ALL` —
  поэтому сумма n по сегментам группы всегда равна n строки `ALL` этой группы
  (ни один результат не учитывается дважды).
- **D1:** значения `segment=ALL` (медианы, квантили, std, mean, отношения
  медиан) считаются по ОБЪЕДИНЁННЫМ исходным наблюдениям всех сегментов
  инструмента (pooled), а не усреднением/взвешиванием сегментных значений —
  медиана объединённой выборки математически не равна взвешенному среднему
  медиан.
- **D2:** для `direction=neutral` продолжение/разворот не определены и
  выводятся как пустые значения (NaN/пустая ячейка), а не 0.0; измеримые
  величины (mean, pct_positive и т.д.) остаются измеримыми.
- `mfe_mae_ratio_median_events` — медиана по-событийных MFE/MAE (MAE>0);
  `mfe_mae_ratio_of_medians` — отношение медиан.

## 9. Отчёты и GLM-пакет

`reports/<experiment_id>/`: `run_metadata.json` (время запуска, команда, версии,
параметры time_filter), `input_hashes.json` (SHA256 данных и кода),
`config_snapshot.json`, `data_quality.json/md` (+ раздел session_filter;
`stats.first/last_timestamp` — период ИСХОДНЫХ загруженных данных, заполняется
всегда с пояснением зоны `timestamp_tz` и областью `period_scope`;
`filtered_period` — период после исследовательской фильтрации; naive
timestamp интерпретируются по `naive_tz_policy`, не как UTC),
`features_summary.csv`, `events.csv`, `outcomes.csv` — полный набор
индивидуальных результатов каждого события (сегмент, continuity_id, все
горизонты, MFE/MAE, fwd_ret, границы окна window_start_ts/window_end_ts,
флаги полноты окна и причин исключения exclusion_reason; агрегаты
воспроизводятся из этого файла без повторного запуска конвейера),
`event_counts.csv`,
`stats_by_horizon.csv`, `excursion_stats.csv`, `instrument_comparison.csv`,
`segment_comparison.csv`, `warnings.md`, `analysis_report.md` (раздел 6.1 —
валидность окон на границах IS/Validation/OOS: события на границах,
исключённые окна по горизонтам, распределение причин, валидные результаты по
сегментам и горизонтам). Числа в CSV
пишутся с полной точностью float64 (`%.17g`) — независимый пересчёт не зависит
от округления.

`glm_reports/<experiment_id>/`: тот же набор без времени запуска + `00_OVERVIEW.md`
и `limitations_and_warnings.md`. Пакет детерминирован: одинаковые данные и
настройки → побайтно одинаковые файлы (проверяется тестом). Сырые свечи в пакет
не включаются. Порядок работы с GLM: см. `GLM_RESEARCH_PROMPT_TEMPLATE.md`.

## 10. Тесты

```bash
python -m pytest -v
```

Тесты проверяют на синтетических сценариях с ручными ответами: импорт CSV
(одиночный и общий), некорректные данные, дубликаты, порядок, OHLC, отсутствие
скрытых исправлений, TR/ATR (ручной расчёт Уайлдера), свечные/объёмные признаки,
отсутствие look-ahead (truncation-тест), границы окон, MFE/MAE и время до
экстремумов (ручной сценарий), неполные окна, сегменты, детерминированность
расчётов и экспорта, воспроизводимость experiment_id, неизменность исходных
файлов, отсутствие перезаписи отчётов. Дополнительно (Stage E / Stage 2.1):
временная политика (будни/выходные/праздники, границы 10:00 и 23:00,
дополнительные сессии биржи в праздничные даты), разделение основной и
вечерней сессий (continuity_id), запрет пересечения outcome windows между
сегментами, сохранение истории rolling-индикаторов, naive/aware/смешанные
временные зоны, плановые перерывы против реальных пропусков, pooled-медианы
и квантили segment=ALL, neutral-события, точность CSV (round-trip float64),
воспроизводимость агрегатов из outcomes.csv, границы IS/Validation/OOS
(окно внутри/пересекающее сегмент по каждому горизонту, разный статус
горизонтов одного события, сохранение события в outcomes.csv, независимость
continuity_id от сегментных границ, воспроизводимость повторного запуска).
Ожидаемые значения в тестах —
вычисленные вручную числа на искусственных данных, НЕ реальные рыночные.

## 11. Известные ограничения этапа 1

- Данные — только из файлов владельца; формат CSV ограничен описанным выше.
- События одного детектора могут перекрываться по времени → наблюдения не независимы.
- MFE/MAE — движения цены, не доходности сделок: комиссий, проскальзывания и
  цены исполнения нет и не должно быть на этом этапе.
- Годизация HV — приближение через bars_per_day·annualization_days.
  `bars_per_day` — константа конфигурации и может отличаться от фактической
  длины торгового дня набора (проверяйте по data_summary).
- Интерпретация naive-меток времени как Europe/Moscow — явное допущение
  политики (`assume_moscow`), не подтверждение поставщика данных.
- Граница основной/вечерней сессии (`evening_start=19:00`) — константа
  исследовательской политики, а не проверка фактического расписания биржи.
- Календарь праздников — официальные нерабочие праздничные дни (ст. 112 ТК РФ)
  без переносов выходных производственного календаря; переносы относятся к
  выходным, а не к праздникам, и в список сознательно не включены.
- Статистическая интерпретация: зависимые наблюдения (перекрывающиеся окна)
  и множественное тестирование не скорректированы — см.
  STAGE_2_1_STATISTICAL_FOUNDATION_AUDIT.md, разделы 8 и 11.
- Walk-forward оптимизатор не входит в этап 1, но архитектура (сегменты + конфиг)
  не мешает его добавить позже.
- Вечерняя сессия и календарь MOEX не моделируются детектором пропусков: пропуски
  показываются в отчёте как аномальные интервалы (информативно).
