# STAGE 5 — CORRECTION 06.1: VALIDATION (приёмка поставки)

Дата: 2026-12-19. Статус: **ПРОЙДЕНА** (с зафиксированными ограничениями
по provenance и непроверенным Windows/3.11 — см. «Ограничения»).

## 1. Тесты (фактический pytest, не счёт функций)

| Прогон | Результат |
|---|---|
| `pytest --collect-only -q` (полный набор) | 497 собираемых тестов (из них test_correction06.py — 41, test_correction05.py — 33) |
| `pytest` (полный набор) | **497 passed / 0 failed / 0 errors / 0 skipped**, 52.5 с, exit 0 |
| `pytest -W error::FutureWarning` (полный набор) | **497 passed**, exit 0 |
| C05+C06 отдельно с FutureWarning | 74/74, exit 0 |
| Версии | Linux 5.10.134, Python 3.12.16, pytest 9.0.2, numpy 2.1.3, pandas 2.2.3 |

До 06.1 полный набор имел 21 failure (старые тесты C01/C02/pattern против
интерфейса C06: отсутствующая колонка q_value_fdr_bh в фикстурах, старый
p_method, отсутствующий p_n_permutation_units, запрет univariate).
Исправлены только фикстуры/ожидания; код статистики не менялся, кроме
to_numeric-прочности q-пересчёта (см. REPORT_06_1 §3.2).

## 2. Независимый верификатор

| Прогон | Результат |
|---|---|
| `verify_stage5_correction06.py --run-dir reports/stage5/S5_e80362dd2c03 --fdr-csv … --power-dir …` | **69 PASS / 0 FAIL**, exit 0 |
| `verify_stage5_correction06.py --no-mc-csv` (чистая среда, -I) | 41 PASS / 0 FAIL, exit 0 |

## 3. Provenance (ТЗ 06.1 §2)

* Оригинальный run_manifest.json прогона S5_e80362dd2c03 **не изменялся**;
  рядом создан run_manifest_provenance_addendum.json (реконструкция с
  SHA256 модулей Stage 5, конфигурации, входных CSV; environment,
  seed policy, алгоритмы, snapshot ID, время/длительность).
* commit 5ddd8a1: реальный HEAD утраченного corr06-репозитория на момент
  прогона (записан самим кодом манифеста); подмены нет.
* Входные данные: **8/8 CSV byte-совпадают** с upload-архивом.
* НЕ доказано: точные blob-SHA dirty-исходников момента прогона
  (репозиторий утрачен) — зафиксировано прямо в addendum.

## 4. SHA256-защита (ТЗ 06.1 §7)

| Снимок | Результат |
|---|---|
| Stage 1–4 + config + input_csv + stage2_reports + stage5_history + historical_md (corr01-корень, 186 файлов) | до/после: **0 различий** |
| Реальные CSV прогона (GAZP/LKOH/ROSN/SBER/VTBR_5m.csv + demo) | 8/8 совпадают с input_hashes манифеста |
| download/STAGE5_CORRECTION_06_SHA256_BEFORE/AFTER.json (17 файлов: входные CSV + код C06) | сохранены, не перезаписывались |

## 5. Комплектность (ТЗ 06.1 §6)

* Импорты 10 модулей OK; `run_stage5.py --help`, `mc_inference_validation
  .py --help`, `verify_stage5_correction06.py --help` — exit 0.
* ZIP 06.1 не содержит: venv, __pycache__, .pyc, .git, секретов,
  обёрточной папки, исходных входных CSV (data/raw), дубликатов.
* Все ссылки отчётов на файлы разрешимы внутри поставки: отчёты,
  calibration/fdr/perm/power CSV, артефакты прогона S5_e80362dd2c03
  (в т.ч. addendum), тесты, verify.

## 6. Согласованность документов (ТЗ 06.1 §5)

Сверены: snapshot ID (S5_e80362dd2c03); 84 гипотезы, все
INSUFFICIENT_DATA, calendar_dates=10<30 (10 при минимуме 30); MC
171 ячейка 149 PASS/22 FAIL; univariate+sequence METHOD_NOT_VALIDATED,
подтверждения запрещены; tercile CALIBRATED@0.05 (в рамках проверенных
сценариев); FDR BY 7/7 upper ≤ 0.0148, BH сравнительный; p-метод
panel_permutation_pvalue_within_date; CI date_block_bootstrap B=2000;
пороги 0.05/0.10; тесты 41 C06 / 497 полный; verifier 69. INSUFFICIENT_DATA
нигде не трактуется как «отсутствие закономерности» — только как
недостаточная панель. Исторические упоминания промежуточного прогона
S5_C06_corr06_full и чисел 142/29 помечены примечаниями (RESUME_C06,
PROVENANCE_REPORT) — тексты не переписывались.

## 7. Ограничения (честно)

1. Точная версия dirty-исходников момента прогона S5_e80362dd2c03 не
   доказана (репозиторий утрачен); доказаны входные данные,
   консистентность артефактов и детерминизм методов.
2. Windows / Python 3.11 не проверялись (среда недоступна) — все
   проверки выполнены на Linux / Python 3.12.16.
3. Ограничение метода: point_ok для tercile/sequence не sign-aware —
   down-гипотезы не проходят точечный критерий (не проявляется в текущем
   прогоне; требуется отдельное задание).
4. Атомарная запись CSV/JSON через os.replace не реализована (запись —
   последний шаг, отказ от перезаписи каталогов снижает риск) —
   рекомендуется отдельной минимальной коррекцией.
5. Двухлетний прогон не запускался — только оценка в
   SCALING_READINESS.
