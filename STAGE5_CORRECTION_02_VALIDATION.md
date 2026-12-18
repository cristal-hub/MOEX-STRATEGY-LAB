# STAGE5_CORRECTION_02_VALIDATION

Дата: 2026-12-18 · Linux x86_64, **Python 3.12.16**, numpy 2.1.3, pandas 2.2.3.
Windows/Python 3.11 не проверялись (см. §5 — точные команды для владельца).

## 1. Тесты

```
python -m pytest -p no:cacheprovider
→ 365 passed in 36.6 s   (297 базовых + 38 Correction 01 + 30 Correction 02)
python -m pytest -p no:cacheprovider -W error::FutureWarning
→ 365 passed in 36.6 s
```

tests/test_correction02.py (30 тестов, ТЗ §6):
* block-based OOS p-value: null → p не мал (40 симуляций), сильный сдвиг →
  p≤0.01, +1-коррекция (минимум 1/(B+1)), log-устойчивость к NaN/нулям,
  NaN → nan;
* нулевая гипотеза: wild-p под H0 — 40 симуляций, все p>0.005;
* временная зависимость: AR(1) — блоковый p консервативнее наивного z;
* семейство OOS_C: BH по block p монотонно; ручной пример BH;
  classify требует `p_status=ok` (insufficient_blocks → Недостаточно данных)
  и наличия oos_p_value_block;
* continuity_id: одна дата в двух сегментах → 2 единицы; блоки никогда не
  смешивают continuity (AST-инвариант в build_date_blocks + тесты {2,5,10});
* segment: `c1|is` vs `c1|val` → разные единицы (IS/VAL/OOS не сливаются);
* последовательность дат: единицы блока идут подряд без пропусков;
* бары даты неделимы: все 7 баров даты в одном блоке;
* короткие последовательности: цепочка из 2 дат → блоки [2, 2] без склейки;
* недостаточное число блоков: 10 дат < min_distinct_dates=30 →
  insufficient_blocks (подтверждение запрещено, покрыто и classify-тестом);
* детерминизм SHA256-seed: одинаковые входы → одинаковый seed; 5 тикеров →
  5 разных seed; разные кандидаты/методы/блоки → разные seed;
* независимые Python-процессы: subprocess ×2 с `PYTHONHASHSEED=random` →
  идентичный seed;
* отсутствие встроенного hash(): AST-скан исходников Stage 5 — 0 вызовов.

## 2. Независимые математические проверки (verify_stage5_correction02.py)

| Проверка | Результат |
|---|---|
| AR(1) ρ=0.9: block-CI шире iid-CI | 0.756 vs 0.294 (2.6×) |
| block-CI накрывает фактическое среднее | −0.304 ∈ [−0.656, 0.100] |
| **H0-калибровка** (150 симуляций, α=0.10) | **wild 0.120** vs percentile 0.187 vs naive z 0.467 |
| Блоки {2,5,10}: один continuity + последовательные даты | PASS |
| Короткая цепочка → укороченный блок | 1 блок, без склейки |
| Недостаток дат → insufficient_blocks | PASS |
| BH на ручном примере [0.01,0.02,0.03,0.98] | q=[0.04,0.04,0.04,0.98] |
| Повторный запуск: тот же сид → те же репликации и p | p=0.0778 идентичен |
| SHA256-seed между процессами (PYTHONHASHSEED=random) | seed=845423669480245462 одинаков |

`verify_correction01.py --run-dir reports/stage5/S5_c84c2fa191d9`: все PASS —
gating держится на новом прогоне (0 подтверждений с q≥α, 0 с CI∋null,
терцильные группы 1260/1260 чистые, строгий JSON 5/5 файлов, csv=json=95).

## 3. SHA256 и Git

* База для сверки — `5a72c75` (BEFORE-снимок Correction 01): **Stage 1–4
  изменённых файлов: 0**. Изменённые 6 файлов — все в Stage 5 scope
  (analysis/config5/reporting5/stats_tools/run_stage5/test_pattern_discovery).
* `STAGE5_CORRECTION_02_SHA256_BEFORE.json` / `_AFTER.json` — полные
  снимки отслеживаемых файлов.
* Исходные CSV: SHA256 совпадают с манифестами ВСЕХ ТРЁХ прогонов
  (S5_4cf5a230a2d5, S5_b3558f7fbd1b, S5_c84c2fa191d9) — данные не менялись.
* Исторические каталоги не перезаписывались/не удалялись; история Git не
  переписывалась; `__pycache__` не включён.

## 4. Воспроизводимость прогона

Все CSV/JSON нового прогона принадлежат одному snapshot
(`S5_c84c2fa191d9`, freeze `c6ee65c9…`); сиды всех bootstrap/p-value —
SHA256-производные (не зависят от PYTHONHASHSEED); повторный запуск
команды даёт идентичные артефакты (детерминированность покрыта тестами
TestDeterminism и TestSeedDeterminism).

## 5. Точные команды для проверки владельцем на Windows (Python 3.11)

```powershell
# репозиторий
cd C:\path\to\MOEX-STRATEGY-LAB

# тесты
py -3.11 -m pytest -q
py -3.11 -m pytest -q -W error::FutureWarning

# независимые проверки
py -3.11 verify_stage5_correction02.py
py -3.11 verify_correction01.py --run-dir reports\stage5\S5_c84c2fa191d9

# сверка SHA256 исходных CSV с манифестом (пример для одного файла)
Get-FileHash -Algorithm SHA256 data\raw\GAZP_5m.csv
# ожидается: D8E408365F29... (полное значение в reports\stage5\S5_c84c2fa191d9\snapshot.json)

# сверка защищённых файлов Stage 1-4 с STAGE5_CORRECTION_02_SHA256_AFTER.json
Get-FileHash -Algorithm SHA256 research\data_loader.py
```

Особенности Windows, которые проверит владелец: кодировки UTF-8 в CSV/JSON
(файлы записаны в UTF-8 без BOM), пути (в коде используется pathlib),
разделитель строк `\n` в CSV (pandas/Excel совместимы).

## 6. Ограничения окружения

* Linux-тесты не выдаются за Windows-проверку: pytest/verify выполнены
  только в Linux (Python 3.12.16).
* Полный двухлетний расчёт — запрещён до отдельной приёмки Correction 02.
* Сетевые запросы, брокерские API и торговые операции отсутствуют
  (RESEARCH ONLY / READ ONLY / CSV ONLY).
