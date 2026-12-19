# RESUME C06 — ФИНАЛ (2026-12-19): поставка завершена

Все 13 пунктов ТЗ Correction 06 выполнены и проверены (VALIDATION 69/69,
тесты 24+33, verifier 69/69). Поставка: MOEX-STRATEGY-LAB_STAGE5_CORRECTION_06.zip
(SHA256 в финальном ответе). Ключевые артефакты:
- stage_s2/corr06: код (method_spec.py, stats_tools с наблюдаемым узлом,
  analysis вердикты v6 + families_confirmation_banned, mc_inference_validation.py,
  verify_stage5_correction06.py, tests/test_correction06.py);
- scripts/c06_calib/calibration_correction06_final.csv (171 ячейка,
  149 PASS/22 FAIL; tercile CALIBRATED@0.05; univariate+sequence
  METHOD_NOT_VALIDATED@0.05), c06_splitA/B, c06_fdr (7/7), c06_perm,
  c06_power (MDE);
- reports/stage5/S5_e80362dd2c03 (реальные данные: 84 гипотезы, все
  Недостаточно данных — calendar_dates=10<30);
- отчёты download/*.md обновлены под пересимуляцию.

Следующий этап (вне C06): коррекция перекрывающихся горизонтов для
univariate/sequence + повторная калибровка на длинных панелях; двухлетний
прогон — после принятия метода.

---
# История восстановления (архив)

> ПРИМЕЧАНИЕ 06.1: в «Истории» ниже фигурируют числа ПРОМЕЖУТОЧНОЙ
> версии (142 PASS/29 FAIL, прогон S5_C06_corr06_full на 95 гипотез).
> Финальные числа поставки: 149 PASS/22 FAIL, прогон S5_e80362dd2c03
> (84 гипотезы, все INSUFFICIENT_DATA: calendar_dates=10<30) —
> см. REPORT / VALIDATION / PROVENANCE_ADDENDUM. Промежуточный прогон
> был заменён прогоном на данных архива; исторический текст сохранён
> как есть (не переписывается).

## Состояние
Всё восстановлено после отката песочницы (был потерян WIP-коммит и код C06):
база C05 выкачана из origin (f3c2d92, все 8 CSV byte-идентичны прогону C05),
весь код C06 воссоздан и проверен: **pytest 482 passed**, verifier --math PASS.

## Готово (репо /home/z/my-project/stage_s2/corr01, WIP-коммит)
- §1 единая спецификация: method_spec.py + правки config5/analysis/run_stage5/reporting5; fail-closed; BY — основной OOS FDR α=0.05, BH — сравнительный; alpha_screen=0.10 разведён с alpha_oos_confirmation=0.05; q-колонки пересчитываются fail-closed.
- §5/§8: verify_stage5_correction06.py (полный перебор перестановок delta+prop_diff, CI-оракул, continuity C1–C10, маски, счётчики дат, BH/BY формулы, негативные fail-closed сценарии).
- §11: tests/test_correction06.py — 26 тестов (полный pipeline ×2 отдельных процесса байт-идентично).
- §12: прогон reports/stage5/S5_C06_corr06_full (95 INSUFFICIENT_DATA, 0/95 вердиктов изменились; data_sufficiency_diagnostics.csv: блокирует только «9<30 календарных дат», n_event 52–215 достаточны); c05_vs_c06_rowwise_comparison.csv (95 строк: p_method/correction_method/alpha обновлены у всех).
- §4 FDR MC 7/7 PASS (BY upper ≤ 0.0156 ≤ 0.05; BH 0.0527 > 0.05 на блоках — ожидаемо) + FDR_REPORT.md.
- §2 perm_study ГОТОВО: permutation_study_correction06.csv — FP perm 0.037–0.060 @0.05 при кластеризации меток runs_z −8.7…+13.4; числа в MONTE_CARLO_REPORT §4.
- §9 PROVENANCE_REPORT (fc4e320 = dirty-дерево при запуске C05; 3bcaf390 = локальный commit, не пушившийся; владелец перезалил файлы как f3c2d92 — содержимое идентично).
- METHOD_SPEC: пре-регистрация + поправки №2 (нулевой дизайн: объём строго независим от доходностей; ранний вариант давал артефактный FP до 0.35 в heterosked_dates — исправлено ДО confirm-вердиктов, 3 сценария пересчитываются) и №3 (интерпретация FAIL: методологический FAIL@n_valid≥500 → подтверждения семейства запрещаются; INSUFFICIENT_SIMULATIONS@n_valid<500 → право подтверждений на таких условиях НЕ выдаётся; INSUFFICIENT ≠ PASS).
- Прогон S5_C06_corr06_full с provenance (dirty state, хеши 27 файлов, algorithms).

## В процессе
- power перезапускался с фиксом гейта sequence (см. ниже); процесс умрёт при обрыве — перезапустить заново (см. команды).
- Калибровка ЗАВЕРШЕНА: calibration_correction06_final.csv (171 ячейка, 142 PASS/29 FAIL) в корне репо и download/.

## ФИКС POWER (внесён в mc_inference_validation.py): гейт n_ct>=30 только для univariate
Причина nan sequence-power: инъекция эффекта покрывает все наблюдения
группой/контрастом (vp binary покрывает 100% строк) → control=0 → старый
гейт n_ct>=30 отсекал всё. Контроль не входит в estimand tercile/sequence.
run_sim_once используется только в power (калибровка гейтится production_gates) —
фикс не влияет на калибровку. Терцайл не ломался (нижняя треть x<=q1 остаётся
вне групп). univariate/tercile результаты из старого лога совпали с перезапуском.

## Продолжение (точные команды)
```
cd /home/z/my-project/stage_s2/corr01
# 1) resume калибровки (два процесса параллельно; resume скипает готовые сценарии):
PYTHONDONTWRITEBYTECODE=1 nohup python mc_inference_validation.py calibrate --split 0:2 --out-dir /home/z/my-project/scripts/c06_splitA >> /home/z/my-project/scripts/mc_A.log 2>&1 &
PYTHONDONTWRITEBYTECODE=1 nohup python mc_inference_validation.py calibrate --split 1:2 --out-dir /home/z/my-project/scripts/c06_splitB >> /home/z/my-project/scripts/mc_B.log 2>&1 &
# 2) power (обязательно перезапустить; ~50 мин; результаты — scripts/c06_power/power_analysis_correction06.csv + power_mde_correction06.csv):
PYTHONDONTWRITEBYTECODE=1 nohup python mc_inference_validation.py power --out-dir /home/z/my-project/scripts/c06_power > /home/z/my-project/scripts/mc_power.log 2>&1 &
#    промежуточные результаты можно восстановить из mc_power.log (строки POW/MDE)
```
Затем:
1. Объединить сплиты → calibration_correction06_final.csv в корень репо; скопировать power и permutation_study CSV в корень.
2. METHOD_SPEC §5 и MONTE_CARLO_REPORT §3 и REPORT.md УЖЕ заполнены (верность: univariate METHOD_NOT_VALIDATED@0.05 — подтверждения запрещены; tercile/sequence CALIBRATED@0.05; α=0.01 NOT_CALIBRATED). Осталось: POWER_ANALYSIS.md + SCALING_READINESS.md по числам power CSV (MDE: минимальный эффект сетки с power>=0.8) и VALIDATION.md.
3. `PYTHONDONTWRITEBYTECODE=1 python verify_stage5_correction06.py --run-dir reports/stage5/S5_C06_corr06_full` (без --math; проверки CSV калибровки/FDR/power + артефакты прогона).
4. `python /home/z/my-project/scripts/c06_sha_snapshot.py after`; сверка с BEFORE.
5. Финальный git commit; `bash /home/z/my-project/scripts/build_c06_zip.sh` → ZIP + SHA256.
6. Финальный ответ по 17 пунктам ТЗ §16.
Важно: двухлетний запуск не выполнялся и не должен выполняться.
