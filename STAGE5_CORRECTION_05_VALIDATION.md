# STAGE5_CORRECTION_05_VALIDATION

Окружение: Linux x86_64, **Python 3.12.16**, numpy 2.1.3, pandas 2.2.3.
Windows/Python 3.11 НЕ проверялись (см. §5 — команды владельца).

## 1. Тесты (точные команды, результаты)

```
python -m pytest -p no:cacheprovider --tb=line                       → 456 passed (~42 c)
python -m pytest -p no:cacheprovider --tb=line -W error::FutureWarning → 456 passed (~41 c)
python verify_stage5_correction05.py --run-dir reports/stage5/S5_c747ecdff674  → см. §2
python verify_stage5_correction04.py                                 → PASS (регрессия)
python verify_stage5_correction03.py --n-sims 400                    → PASS (регрессия)
python verify_correction01.py --run-dir reports/stage5/S5_c747ecdff674 → 15/15 PASS
```
456 = 423 (Correction 01–04) + 33 новых (`tests/test_correction05.py`,
ТЗ §11): continuity — 10 сценариев через production `panel_structure`;
перестановочный p (полный перебор оракул, сетка дискретности,
минимальный p>0, fail-closed одной активной даты, production
pipeline); маски (up&dn→event, тождество 6 категорий, prop_diff
оракул); FDR (BY/BH ручные примеры, BY≥BH); fail-closed данных
(дубликаты, несортировка, NaN close, отрицательный объём, bad OHLC,
malformed block_id, разрыв внутри сегмента, zero-volume диагностика,
пустой сегмент, короткая серия); cross-process; межтикерная
классификация (panel_only для «1 против 4», universal для 5/5);
mini-калибровка H0. Legacy-тесты C01–C04 сохранены без снижения
строгости.

## 2. Независимый verifier (17 пунктов ТЗ §10)

| Пункт | Метод | Результат |
|---|---|---|
| 1 Continuity boundaries | 10 сценариев C1–C10 против ручных ожиданий | PASS |
| 2 Допустимость блоков | manual_blocks оракул, каждая дата ровно в одном блоке | PASS |
| 3 Временной порядок | блоки последовательны, без пересечений разрезов | PASS |
| 4 Смешивание выборок | IS/OOS mix → Stage5Error; единый сегмент ок | PASS |
| 5 Полнота масок | 6 категорий покрывают n_total, excluded>0, NaN изолированы | PASS |
| 6 Delta brute-force oracle | попарный прямой пересчёт == point | PASS |
| 7 prop_diff oracle | ручная доля == point == sum(contrib) | PASS |
| 8 Event/control/excluded семантика | asserts непересечений в production | PASS |
| 9 Счётчики дат | ручные Ev/Ct/both/neither + тождество == D | PASS |
| 10 Bootstrap CI | sum(contrib)==point; CI конечен на production пути | PASS |
| 11 p-value toy | полный перебор (exact 0.0833) == MC в 4σ; сетка 1/(B+1) | PASS |
| 12 BH/BY | ручные формулы; BY≥BH; c(m) фактор | PASS |
| 13 Monte Carlo calibration | двухэтапная, Wilson CI, допуск pre-registered | см. §3 |
| 14 Cross-process | два процесса, PYTHONHASHSEED=random → идентичный p | PASS |
| 15 Strict JSON | verdicts.json, run_manifest.json без NaN/Inf | PASS |
| 16 Согласованность отчётов | verdicts==spec (95), ключи уникальны, manifest полон | PASS |
| 17 SHA256 | защищённые файлы Stage 1–4 vs C04 AFTER: 0 отличий | PASS |

## 3. Monte Carlo calibration (ИТОГ, трёхэтапная схема завершена)

Допуск (зафиксирован до запуска): upper90 Wilson CI ≤ 1.5×α
(≤ 0.02 для α=0.01). Схема: пилот N=250 (B=400) → расширенный N=700
(B=600) → подтверждательный N=1500 (B=1000) для ячеек с
upper90CI > 0.8×допуска; вердикт — по последнему этапу ячейки.
Полные данные: `calibration_correction05.csv` (24 ячейки, 12 из них
прошли подтверждательный этап; суммарно >17 000 симуляций confirm).

**Рабочий порог подтверждения α=0.05: 8/8 сценариев PASS**
(FP = 0.024–0.056, upper90CI ≤ 0.066 ≤ 0.075):
iid 0.044 · ar0.3 0.052 · ar0.9 0.024 · factor 0.045 ·
factor_vol 0.030 · factor_gaps 0.044 · rare 0.040 · imbalance 0.056.

α=0.10: 8/8 PASS (FP 0.048–0.103, upper ≤ 0.117 ≤ 0.150).

**α=0.01: 7/8 PASS, 1 FAIL** — `factor` (общий рыночный шок):
FP = 0.015 (22/1500), upper90CI = 0.021 > допуск 0.020 (превышение
допуска на 0.001). FAIL зафиксирован, не скрыт: по политике ТЗ §1.2
результаты на α=0.01 для факторных сценариев считаются
NOT_CALIBRATED. Практического влияния нет: α=0.01 НЕ является порогом
подтверждения Stage 5 (alpha_confirmed = 0.05, гейт p≤0.05 И q<0.05).
Первая версия permutation (фиксированные междатные пары,
FP@0.05≈0.10) была отклонена калибровкой и исправлена — см. REPORT §2.

## 4. Power analysis
`power_analysis_correction05.csv`: 5 сценариев × 4 эффекта
(0/0.1/0.3/0.6) × 3 длины панели (20/40/80 дат). Монотонный рост
мощности по эффекту — PASS. MDE (iid, 40 дат, power≥0.8): delta≈0.3.
При 20 датах даже delta=0.6 не обнаруживается надёжно — это
обосновывает гейт min_calendar_dates=30 и статус INSUFFICIENT_DATA
текущего прогона как «недостаточно данных», а не «нет закономерности».

## 5. Windows / Python 3.11 (владелец)

```powershell
cd C:\path\to\MOEX-STRATEGY-LAB
py -3.11 -m pytest -q
py -3.11 -m pytest -q -W error::FutureWarning
py -3.11 verify_stage5_correction05.py --run-dir reports\stage5\S5_c747ecdff674
py -3.11 verify_stage5_correction04.py
py -3.11 verify_correction01.py --run-dir reports\stage5\S5_c747ecdff674
Get-FileHash -Algorithm SHA256 data\raw\GAZP_5m.csv
```

## 6. Прогон Correction 05
`reports/stage5/S5_c747ecdff674/` — 14.8 с: calendar 9 дат/5 тикеров;
95 гипотез, все INSUFFICIENT_DATA (9 < 30 дат); data_quality_report.csv
(75 строк диагностики, ошибок 0); strict JSON ok; сравнение с
Correction 04 (S5_349c6ba2e7c1): 0 из 95 вердиктов изменились.

## 7. SHA256
База fc4e320: BEFORE = C04 AFTER (262/262). После изменений:
AFTER-снимок STAGE5_CORRECTION_05_SHA256_AFTER.json; защищённые
Stage 1–4 и CSV: 0 изменений; исторические прогоны не тронуты.
