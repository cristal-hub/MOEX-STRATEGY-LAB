# STAGE 4 — Implementation Report (Trade Mechanics Research, v1.0.0)

**Дата:** 2026-12-17 · **База поставки:** 3df84e85 + Stage 3 v1.1.0 · **База CORRECTION 01:** commit `679bad74b8effd1b703a1d9ecd38a33740c44218` (HEAD = база; посторонних изменений нет)
(Stage 2 commit `3df84e85d4e27733f822146073c1e247f7f6b0a2` + поставка
`MOEX-STRATEGY-LAB_STAGE3_ROBUSTNESS_V1_1.zip`).

## 1. Что реализовано

Самостоятельный исследовательский модуль Stage 4 «механика сделки»: события
Stage 2 (заранее определённые триггеры) → вход Next Bar Open → ATR(14) Stop
Loss → Breakeven → Trailing → консервативное OHLC-исполнение → метрики по
IS/VAL/OOS. Четыре эксперимента с фиксированными сетками (A: 4, B: 12,
C: 36, D: 108 комбинаций), без оптимизации и без подбора по OOS.

Ключевые методологические решения (полностью — STAGE4_METHODLOGY.md):

1. **Реиспользование Stage 2 без изменений.** Подготовка баров повторяет
   Stage 2 по шагам, вызывая те же модули (data_loader, data_validation,
   pipeline.prepare_analysis_frame, session_policy, features) в режиме
   «только чтение». Настройки (временная политика, доли сегментов, ATR)
   берутся из `config_snapshot.json` отчёта Stage 2 — Stage 4 не имеет
   собственной копии политики.
2. **Границы IS/VAL/OOS** восстанавливаются тем же алгоритмом
   `statistics.segment_boundaries` из того же периода данных и сверяются
   с метками `segment` в outcomes.csv Stage 2: расхождение → fail closed.
3. **Домен сделки** — блок одинаковых (continuity_id, segment): смена
   сессии, дня, реального пропуска или сегмента прекращает сделку
   принудительным закрытием с отдельной причиной.
4. **Консервативное исполнение**: гэп через стоп — по Open; порядок
   «обновление стопа / достижение» внутри бара — худший допустимый сценарий
   (выход), счётчик `ambiguous_same_bar_update_exits`; ATR обновления
   трейлинга — ATR последнего завершённого бара.
5. **Издержки** — сценарные параметры (комиссия/проскальзывание/спред в bps
   заполнения), по умолчанию нулевые (изолированное сравнение механик);
   данные не содержат bid/ask — спред не выдаётся за фактический.
6. **pnl_net** считается по фактическим заполнениям минус комиссия;
   разложение gross → net проверяется тестами.

## 2. Добавленные файлы (полный список)

| Файл | Назначение |
|---|---|
| `research/trade_mechanics/__init__.py` | версия `stage4-1.0.0`, назначение модуля |
| `research/trade_mechanics/models.py` | константы (коды выхода/исключений), Combo, TradeRecord, ExclusionRecord, Diagnostics, TradeMechanicsError |
| `research/trade_mechanics/market_data.py` | чтение отчёта Stage 2, подготовка баров политикой Stage 2, блоки (continuity_id × segment), сверка границ (fail closed) |
| `research/trade_mechanics/entry.py` | модель входа Next Bar Open + явные причины отказа |
| `research/trade_mechanics/risk.py` | начальный SL, Breakeven, Trailing — чистые каузальные функции с монотонным ужесточением |
| `research/trade_mechanics/execution.py` | консервативная обработка бара, принудительные закрытия, CostModel |
| `research/trade_mechanics/simulation.py` | жизненный цикл сделки, MAE/MFE, прогон комбинации, оркестратор эксперимента |
| `research/trade_mechanics/experiments.py` | фиксированные сетки A/B/C/D + самопроверка соответствия ТЗ |
| `research/trade_mechanics/metrics.py` | все метрики раздела 10 ТЗ (до/после издержек) |
| `research/trade_mechanics/validation.py` | настройки Stage 4 по умолчанию, fail-closed валидация конфигурации и данных (`validate`) |
| `research/trade_mechanics/reporting.py` | запись 10 файлов отчёта, агрегация исключений, защита от перезаписи |
| `run_trade_mechanics.py` | CLI: `validate` / `run --experiment A|B|C|D` / `run --all` |
| `config/trade_mechanics_settings.json` | сценарные параметры Stage 4 (издержки, политика входа) |
| `tests/test_trade_mechanics.py` | 60 тестов (модульные + интеграционные + CLI + безопасность) |
| `tests/trade_mechanics_fixtures.py` | синтетические фикстуры с известными ожиданиями; генератор Stage 2-отчёта на синтетических CSV |
| `STAGE4_METHODLOGY.md` | методология (этот раздел — см. файл) |
| `STAGE4_IMPLEMENTATION_REPORT.md` | этот отчёт |
| `STAGE4_FILE_MANIFEST.json` | машиночитаемый манифест файлов |
| `STAGE4_SHA256_BEFORE.json` / `STAGE4_SHA256_AFTER.json` | SHA256 защищённых файлов Stage 1–3 до/после работы |
| `STAGE4_TEST_REPORT.md` | отчёт о тестировании |

**Изменённых существующих файлов НЕТ.** Stage 1–3 (код, конфигурации, тесты,
отчёты), исходные CSV и настройки не модифицировались — подтверждение SHA256
(до/после совпадают, 43 файла). Интеграция не потребовала изменения ни одного
существующего файла Stage 1–3.

## 3. Архитектура и поток данных

```
Stage 2 отчёт (--report-dir)          исходные 5m CSV (--data-dir)
  outcomes.csv | config_snapshot.json      data/raw/*_5m.csv
        |                                       |
        +--------------> market_data.py <-------+
          (политика Stage 2, blocks, ATR, границы IS/VAL/OOS + сверка)
                          |
        events (триггеры) + bars (блоки)
                          |
        experiments.py (фиксированные сетки A/B/C/D)
                          |
        simulation.py (позиции: один проход по событиям тикера/сегмента;
                       entry -> risk -> execution -> trade record)
                          |
        metrics.py (метрики до/после издержек)
                          |
        reporting.py (10 файлов в trade_mechanics_reports/TM_{X}_{stage2_id})
```

## 4. Совместимость и ограничения

* Python 3.11 / Windows 10 — целевая среда; код использует pathlib, UTF-8,
  LF-концы строк CSV, без платформозависимых вызовов. Фактическое
  тестирование выполнено на Linux / Python 3.12.16 (честно указано в
  STAGE4_TEST_REPORT.md).
* Ограничения методологии — раздел 11 STAGE4_METHODLOGY.md (OHLC-исполнение,
  сценарные издержки, отсутствие моделирования ликвидности и т.д.).
* Размер `trade_results.csv` для эксперимента D на больших выборках событий
  может быть значительным (полная запись всех сделок по 108 комбинациям) —
  это плата за полную воспроизводимость.

## 5. CORRECTION 01 (v1.0.1): защита исходных данных

Добавлена обязательная защита источников (детали — STAGE4_CORRECTION_01_REPORT.md):

1. **Сверка SHA256 с manifest Stage 2**: каждый фактически выбранный CSV обязан
   иметь однозначную запись в `input_hashes.json` Stage 2 и совпадать по SHA256;
   отсутствие записи, неоднозначность (несколько записей с одним basename),
   повреждённый хеш и несовпадение — fail closed ДО экспериментов и до создания
   каталога результатов; отсутствующий хеш не заменяется вычисленным.
2. **Запрет demo-данных**: `data_origin` фактического источника обязан быть
   строго `real`; demo/synthetic/отсутствующий/неизвестный — отказ. Неиспользуемый
   demo-файл рядом с real ошибкой не является.
3. Блок `source_protection` в metadata прогона и в сводке `validate`; версия
   Stage 4 → `stage4-1.0.1`; +12 тестов; отчёт о тестировании переписан с
   точными числами (178 Stage 1–3 + 72 Stage 4 = 250).

## 6. CORRECTION 02 (v1.0.2): согласованность execution diagnostics

Исправлено накопление счётчиков Diagnostics в `run_experiment`
(research/trade_mechanics/simulation.py): ранее счётчики пересоздавались и
перезаписывали словарь на каждом тикере — в execution_diagnostics.csv
попадали значения только последнего тикера (fills = 2*n_trades последнего
тикера вместо суммы). Теперь одна запись на (combo, segment) накапливает
все тикеры; добавлена fail-closed проверка `verify_diagnostics_consistency`
(fills == 2*n_trades; сумма четырёх категорий выходов == n_trades).
Сделки/метрики не изменены (байт-в-байт сравнение до/после — см.
STAGE4_CORRECTION_02_REPORT.md, раздел 4). Детали, тесты и ограничения —
в STAGE4_CORRECTION_02_REPORT.md.
