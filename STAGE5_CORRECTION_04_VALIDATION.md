# STAGE5_CORRECTION_04_VALIDATION

Окружение: Linux x86_64, **Python 3.12.16**, numpy 2.1.3, pandas 2.2.3.
Windows/Python 3.11 НЕ проверялись (§5 — команды владельца).

## 1. Тесты (точные команды и результаты)

```
python -m pytest -p no:cacheprovider --tb=line              → 423 passed (~41 c)
python -m pytest -p no:cacheprovider --tb=line -W error::FutureWarning → 423 passed (~39 c)
python verify_stage5_correction04.py                        → все PASS (~4 мин)
python verify_stage5_correction03.py --n-sims 400           → все PASS (регрессия)
python verify_correction01.py --run-dir reports/stage5/S5_349c6ba2e7c1 → 15/15 PASS
```
Новые тесты `tests/test_correction04.py` (28): производственные функции
проверены напрямую — p-value соблюдает continuity и не дублирует
последнюю дату; fail-closed на короткой последовательности; p и CI на
одних блоках; IS/VAL/OOS не смешиваются (guard panel_structure);
межблочные пары (ручные реплики с кратностями); производственные
реплики == прямой pairwise расчёт (20 реплик, поэлементно);
point == независимый pairwise; ties/NaN/пустые группы; event/control/
excluded маски; up/down общий нейтральный контроль; point/CI/p на
одних масках; четыре типа дат + тождество счётчиков; NaN не control;
event у одного тикера и control у другого на одной дате; синхронность;
воспроизводимость двух процессов; стабильность seed.
Legacy-тесты Correction 01–03 сохранены без снижения строгости.

## 2. Независимые проверки (verify_stage5_correction04.py)

Verifier не использует производственные функции для эталонов:

| Проверка | Результат |
|---|---|
| point estimate == прямой pairwise Cliff's delta | PASS |
| ожидаемые блоки (ручные границы): последовательны, без разрезов, каждая дата ровно в одном блоке | PASS |
| 30 производственных реплик == прямой pairwise расчёт по мульти-множеству дат (межблочные пары + кратности) | PASS |
| производственный p == ручной пересчёт на тех же блоках | PASS (0.4291 vs 0.4291) |
| 1 блок → INSUFFICIENT (NaN) | PASS |
| тождество n_ev+n_ct−n_both+n_neither == D; NaN-дата не control; дата без строк — neither | PASS |
| control = ~up & ~dn; противоположное движение не в контроле; event∩control = ∅ | PASS |
| производственный путь: sum(contrib)==point; p ok; CI конечен; счётчики тождественны | PASS |
| синхронность 5 тикеров (общий шок — один кластер на дату) | PASS |
| два независимых процесса → идентичный p | PASS |
| Type-I error (N=200×3 стресс-сценария, гейты): FP@0.05 = 0.049–0.130 | PASS |

## 3. Прогон Correction 04

`reports/stage5/S5_349c6ba2e7c1/` — 12.9 с. Календарь OOS: 9 дат,
5/5 тикеров на всех, 1 последовательность длины 9. Вердикты: 95 ×
«Недостаточно данных» (гейт: 9 дат < 30; ev_dates=9, ct_dates=9,
both=9, neither=0). Сравнение с Correction 03 (`verdicts_comparison_
vs_history.csv`): 0 из 95 статусов изменились — изменились
обоснования/метрики (нейтральный контроль, both/neither, единые блоки,
спецификация). Strict JSON: OK (allow_nan=false, NaN→null).

## 4. SHA256

* База `44c287e`: BEFORE-снимок 234 файла — совпадений 234/234,
  отличий 0.
* Stage 1–4 (защищённые): 0 изменений (сверка с базой).
* Исходные CSV: SHA256 совпадают с манифестами всех пяти прогонов
  (S5_4cf5a230a2d5, S5_b3558f7fbd1b, C02, S5_c731d8008e19, S5_349c6ba2e7c1).
* Stage 2 experiment `f34e52ec9562` не изменён; исторические каталоги
  не перезаписывались; AFTER-снимок: STAGE5_CORRECTION_04_SHA256_AFTER.json.
* Временные файлы/`__pycache__`/секреты в архиве отсутствуют; исходные
  CSV в архив не включены.

## 5. Windows / Python 3.11 (владелец выполняет сам)

```powershell
cd C:\path\to\MOEX-STRATEGY-LAB
py -3.11 -m pytest -q
py -3.11 -m pytest -q -W error::FutureWarning
py -3.11 verify_stage5_correction04.py
py -3.11 verify_correction01.py --run-dir reports\stage5\S5_349c6ba2e7c1
Get-FileHash -Algorithm SHA256 data\raw\GAZP_5m.csv
```
Windows-проверка не заявляется выполненной до получения вывода.

## 6. Время этапов
frames+targets ~9 c; IS ~2 c; VAL ~1 c; панельный OOS (CI+p, 95
кандидатов, B=2000) ~1 c; per-ticker ~0.5 c; сравнение ~0.2 c; итого
**12.9 c**.
