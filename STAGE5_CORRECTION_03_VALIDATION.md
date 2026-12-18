# STAGE5_CORRECTION_03_VALIDATION

Окружение: Linux x86_64, **Python 3.12.16**, numpy 2.1.3, pandas 2.2.3.
Windows/Python 3.11 НЕ проверялись (§4 — команды для владельца).

## 1. Тесты

```
python -m pytest -p no:cacheprovider                → 395 passed (~40 c)
python -m pytest -p no:cacheprovider -W error::FutureWarning → 395 passed
python verify_stage5_correction03.py --n-sims 400   → все PASS (~6 мин)
python verify_correction01.py --run-dir reports/stage5/S5_c731d8008e19 → 15/15 PASS
```

Новых тестов Correction 03: 30 (tests/test_correction03.py):
* панельная синхронность: один вес на календарную дату (5 тикеров не
  5 кластеров); отсутствующий тикер — отсутствие данных, не ноль;
* блоки не пересекают разрыв-возврат; неполные даты; все тикеры даты
  вместе; estimand-согласованность (sum(contrib)==point для delta и
  prop_diff; percentile CI накрывает point);
* пропуски — 10 кейсов §5.2 (0/1/20/50%, концентрация у тикера/дат,
  вырожденные группы, один тикер, MNAR, NaN-устойчивость, инвариант
  к порядку строк);
* короткие ряды 5/10/20/29/30 дат — гейт считает УНИКАЛЬНЫЕ даты;
* BH: обычный, одинаковые p, нулевые, около alpha, NaN (не превращаются
  в нули и не портят соседей), family size;
* воспроизводимость: seed SHA256 (тикеры/методы/блоки — разные),
  два независимых процесса с PYTHONHASHSEED=random, AST-запрет hash().

Legacy-тесты Correction 01/02 адаптированы к новому контракту
(p_method=panel_block_pairs_bootstrap_two_sided, null=0, поля гейтов,
порог q<alpha_confirmed=0.05) — документировано в REPORT §2.

## 2. Независимые математические проверки (verify_stage5_correction03.py)

| Проверка | Результат |
|---|---|
| sum(contrib)==point при пропусках 0/1/20/50% (delta и prop_diff) | PASS |
| iid SE занижает неопределённость: 0.176 vs block 0.404 vs panel 0.404 | PASS |
| FP при общем факторе: iid 82/150 vs panel 60/150 | PASS |
| Даты блоков последовательны; блок без пропусков присутствующих тикеров; 584 строк == единиц | PASS |
| Ряды 5/10/20/29 дат → отказ; 30 → разрешён (p=0.834, не гарантирует значимость) | PASS |
| Ручной BH == bh_strict на 7 наборах p | PASS |
| Порядок строк не меняет point (2.6e-5); seed → идентичный p; два процесса (PYTHONHASHSEED=random) → идентичный p | PASS |
| **Type-I error block-pairs p-value (N=400×5 сценариев, B=1000)**: FP@0.01=0.026–0.053, FP@0.05=0.084–0.116, FP@0.10=0.134–0.174; с гейтами и порогом alpha_confirmed=0.05 → FP@α_conf ≤ 0.116 ≈ номинал | PASS |

Type-I таблица (доказательство калибровки, не один seed: 2000 панелей):
```
iid           : α=.01 .053 | α=.05 .116 | α=.10 .153
AR(0.3)       : α=.01 .026 | α=.05 .092 | α=.10 .161
AR(0.9)       : α=.01 .032 | α=.05 .103 | α=.10 .174
фактор 1.5    : α=.01 .042 | α=.05 .097 | α=.10 .134
AR0.9+фактор  : α=.01 .026 | α=.05 .084 | α=.10 .161
```
При α=0.01 метод антиконсервативен — подтверждения на этом пороге
не производятся (ограничение задокументировано в METHOD_SPEC §6).

## 3. SHA256 и защита проекта

* База: HEAD `1f8c6a1` → снимок `STAGE5_CORRECTION_03_SHA256_BEFORE.json`
  (206 файлов); после — `_AFTER.json`.
* Защищённые файлы Stage 1–4: **0 изменений** (проверено против
  обоих снимков: 4f648fb и 1f8c6a1).
* Исходные CSV: SHA256 совпадают с манифестами ВСЕХ четырёх прогонов
  (S5_4cf5a230a2d5, S5_b3558f7fbd1b, S5_c84c2fa191d9, S5_c731d8008e19).
* Stage 2 experiment `f34e52ec9562` не изменён; исторические каталоги
  не перезаписывались; история Git не переписывалась.

## 4. Windows/Python 3.11 (для владельца)

```powershell
cd C:\path\to\MOEX-STRATEGY-LAB
py -3.11 -m pytest -q
py -3.11 -m pytest -q -W error::FutureWarning
py -3.11 verify_stage5_correction03.py --n-sims 400
py -3.11 verify_correction01.py --run-dir reports\stage5\S5_c731d8008e19
# время выполнения полного верификатора ~10 мин (type-I симуляции)
Get-FileHash -Algorithm SHA256 data\raw\GAZP_5m.csv   # сверить со snapshot.json
```
Windows-проверка НЕ заявляется выполненной до получения вывода владельца.

## 5. Время основных этапов прогона

frames+targets ~9 c; IS screening ~2 c; VAL ~1 c; OOS панельная машина
(CI+p, 95 кандидатов, B=2000) ~1 c; per-ticker ~0.5 c; итого **13.0 c**
( Correction 02: 587.7 c — панельная машина через достаточные статистики
быстрее без изменения смысла).
