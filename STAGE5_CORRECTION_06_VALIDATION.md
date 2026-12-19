# STAGE 5 — CORRECTION 06: VALIDATION (приёмка поставки)

RESEARCH ONLY · без сети. Дата: 2026-12-19. Статус: **ПРОЙДЕНА**.

## 1. Математика (независимая верификация, не production-функции как эталон)

| Проверка | Результат |
|---|---|
| Полный перебор перестановок, delta (3 панели) vs MC p | PASS (4σ) |
| Полный перебор перестановок, prop_diff (3 панели) vs MC p | PASS (4σ) |
| Включение наблюдаемого узла в хвост (дискретная статистика) | PASS (после фикса 3e-17-проблемы) |
| CI-оракул: частотная машина vs наивный ресэмплинг строк дат | PASS |
| Continuity: непрерывная пара / gap / no_common_ticker / segment_mismatch / DAY_BOUNDARY | PASS |
| Маски/счётчики: 6 классов univariate, ∅-пересечения, sum(contrib)==point | PASS |
| BH: NaN-исключение (m_valid), пустое семейство, m=1, связи | PASS |
| BY: ручная формула c(m), p=0→q=0, связи | PASS |
| Fail-closed негативы: подмена p_method/ci_method/correction_method/alpha_screen/alpha_oos/min_dates/min_perm_units/min_n_event → Stage5Error | PASS (8 кейсов) |
| Нечисловая q-колонка не роняет пересчёт BY/BH, попадает в q_recalc_mismatch | PASS (фикс 06.1) |

`verify_stage5_correction06.py`: **69/69 проверок PASS** (группы A–K,
включая артефакты прогона `S5_e80362dd2c03`).

## 2. Тесты pytest

* `tests/test_correction06.py`: 41 собираемых теста PASS (pytest
  --collect-only; метод_spec привязки,
  fail-closed негативы, вердикты v6, q fail-closed пересчёт, BH/BY,
  точная перестановка, MC-механика, Wilson 0/250=0.015133,
  объём-независимость, детерминизм между процессами);
* `tests/test_correction05.py`: 33 теста PASS (регрессия);
* полный набор лаборатории: **497 собрано / 497 passed / 0 failed /
  0 skipped**, 52.5 с; повторно с `-W error::FutureWarning` —
  **497/497, exit 0** (Linux, Python 3.12.16, pytest 9.0.2);
* воспроизводимость между процессами: перестановочный p и MC-ячейка —
  идентичны в отдельных процессах (`python -I`, случайный PYTHONHASHSEED).

## 3. MC-расчёты (все с чекпоинтами и resume)

| Расчёт | Объём | Результат |
|---|---|---|
| Калибровка | 171 ячейка (pilot/extended/confirm) | 149 PASS / 22 FAIL; univariate+sequence METHOD_NOT_VALIDATED@0.05, tercile CALIBRATED@0.05 |
| FDR family | 7 конфигов × 1500 | 7/7 PASS (BY upper ≤ 0.0148) |
| perm_study | 6 сценариев × 300 | FP perm 0.043–0.073; runs_z overlapping −5.48 |
| power/MDE | 90 ячеек × 400 | MDE: univariate 0.1–0.2, tercile 0.2 (D≥60), sequence 0.5 |

Воспроизведение прошлого прогона: ar1_09 byte-совпадение со старым
чекпоинтом (sequence 0/1/2, tercile 3/11/21, extended 5/33);
bar_clustering пересчитан после фикса симулятора (зануление объёма).

## 4. Производственный прогон

`S5_e80362dd2c03` (реальные данные архива MOEX-STRATEGY-LAB, 5 тикеров):
494 IS-кандидата → 84 VAL-выживших → 84 «Недостаточно данных»
(единственная причина: calendar_dates=10<30 в oos_p_gate_reasons каждой
строки diagnostics). Вердикты: alpha=0.05, alpha_screen=0.10,
p_method=panel_permutation_pvalue_within_date, correction_method=BY;
подтверждений запрещённых семейств — 0 (проверено verifier).

## 5. SHA-проверки (read-only данные)

Входные CSV (`/tmp/moex_data/MOEX-STRATEGY-LAB/data/raw/*.csv`) и код
поставки открыты только на чтение; SHA256 зафиксированы в
`STAGE5_CORRECTION_06_SHA256_BEFORE.json` / `_AFTER.json` (значения
совпадают: прогоны не модифицируют входы; детерминизм двойного прогона
подтверждён cross-process тестами). SHA256 самого ZIP печатается при
сборке и дублируется в финальном ответе.

## 6. Чек-лист требований ТЗ Correction 06

1. Метод-спека + fail-closed валидация — method_spec.py, PASS.
2. Точный перестановочный тест (внутри дат) — stats_tools, верифицирован
   полным перебором, PASS.
3. MC-калибровка 171 ячейки — выполнена (пересимуляция), PASS.
4. Family-level FDR MC — 7/7, PASS.
5. Верификатор — 69 проверок, PASS.
6. Разведение порогов (screen 0.10 / confirmation 0.05) — config5+вердикты,
   PASS.
7. BY основной OOS FDR, BH сравнительный — PASS.
8. Запрет подтверждений запрещённых семейств — config
   families_confirmation_banned, PASS.
9. Diagnostics CSV — data_sufficiency_diagnostics.csv с явными причинами,
   PASS.
10. Прогон S5 на реальных данных + маркировка — S5_e80362dd2c03, PASS.
11. Отчёты — REPORT/METHOD_SPEC/RESEARCH/MC/FDR/POWER/PROVENANCE обновлены,
    PASS.
12. Поставка ZIP + SHA256 — см. финальный ответ.
