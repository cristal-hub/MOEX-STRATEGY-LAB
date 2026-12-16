# Итоговый отчёт о тестировании — Stage E + Stage 2.1 fixes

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
