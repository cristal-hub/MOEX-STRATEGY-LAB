# STAGE 5 — CORRECTION 07: RUNBOOK (инструкция запуска на Windows)

Среда: Windows, PowerShell, Python 3.11 (`py -3.11`). Проект:
`C:\Users\Cristal\Desktop\MOEX-STRATEGY-LAB-STAGE2`. Все команды
соответствуют фактическому CLI проекта (run_stage5.py,
mc_inference_validation.py, verify_stage5_correction06.py).
RESEARCH ONLY — без реальных заявок и денег, без сети.

## Этап 0. Развёртывание архива Correction 07

Распаковать архив поставки в корень проекта (пути внутри архива —
относительно корня репозитория; обёрточной папки нет):

```powershell
cd C:\Users\Cristal\Desktop\MOEX-STRATEGY-LAB-STAGE2
# архив содержит: mc_inference_validation.py, research\pattern_discovery\*,
# verify_stage5_correction06.py, tests\*, calibration_correction07_final.csv
Expand-Archive -Path MOEX-STRATEGY-LAB_STAGE5_CORRECTION_07.zip -DestinationPath . -Force
git checkout fix/c07-valid-baseline   # если ветка существует в вашем клоне
```

## Этап 1. Проверка тестов

```powershell
py -3.11 -m pytest -q
```

Ожидание: все тесты PASS (в среде GLM на Linux/Python 3.12.16: 506 passed /
0 failed / 0 skipped). Если Python 3.11 выдаёт расхождение — остановиться и
проверить версии (numpy 2.x, pandas 2.2.x) до продолжения.

## Этап 2. (обязательно при ПЕРВОМ двухлетнем запуске) MC-калибровка под длину панелей

Калибровка Correction 07 выполнена для панели 40 дат × 24 бара
(конфигурация C06). Двухлетние панели длиннее — методология ТЗ требует
перегенерации калибровки под фактическую длину. Константы симулятора —
в шапке `mc_inference_validation.py` (`N_DATES`, `N_TICKERS`,
`BARS_PER_DAY`, `HORIZON=6`, `STRIDE=6`): выставить `N_DATES` = фактическое
число торговых дат OOS-окна двухлетнего прогона (или стандартное
усечённое окно подтверждения, зафиксированное в METHOD_SPEC), затем:

```powershell
py -3.11 mc_inference_validation.py calibrate --split 0:2 --out-dir mc_runs\c07_long --checkpoint calibration_correction07_long_A.csv
py -3.11 mc_inference_validation.py calibrate --split 1:2 --out-dir mc_runs\c07_long --checkpoint calibration_correction07_long_B.csv
py -3.11 mc_inference_validation.py power  --out-dir mc_runs\c07_long
py -3.11 mc_inference_validation.py fdr    --out-dir mc_runs\c07_long
py -3.11 mc_inference_validation.py perm   --out-dir mc_runs\c07_long
```

Resume после прерывания: повторный запуск той же команды продолжает с
чекпоинта. Критерий PASS — Wilson upper доли отказов ≤ 1.5·alpha
(0.075 для 0.05); время: часы на обычном ноутбуке (см. SCALING_READINESS),
запускать на ночь. Если univariate fail на long-панелях — запрет
подтверждений этого семейства сохраняется автоматически
(families_confirmation_banned), tercile/sequence — по фактам.

## Этап 3. Двухлетний производственный прогон (реальные 5-минутные CSV)

```powershell
py -3.11 run_stage5.py --data-dir data\raw --out-root reports\stage5 `
    --note "two-year baseline, Correction 07"
```

* Используются все тикеры из config (GAZP, LKOH, ROSN, SBER, VTBR) и
  весь доступный период из `data\raw\*_5m.csv` (реальные, не synthetic/demo).
* Разделение IS/VAL/OOS и пороги зафиксированы в config5/method_spec;
  оптимизация по OOS исключена (отбор только IS).
* Результат: `reports\stage5\<snapshot_id>\` — отчёты, карточки, манифест
  с SHA256 входных CSV. Прогон не перезаписывает существующие каталоги.
* Ориентир времени: минуты на двухмесячных данных (32.5 с на 45 дат),
  до ~20 мин на двухлетних (оценка, SCALING_READINESS §4).

Проверка результата (независимый верификатор):

```powershell
py -3.11 verify_stage5_correction06.py --run-dir reports\stage5\<snapshot_id> `
    --cal-csv mc_runs\c07_long\calibration_correction07_long_A.csv `
    --fdr-csv mc_runs\c07_long\fdr_family_correction06.csv `
    --power-dir mc_runs\c07_long
```

(файлы FDR/power подставить фактические имена из этапа 2; для калибровки
стандартной конфигурации 171 ячейки — `--cal-csv calibration_correction07_final.csv`).

## Этап 4. Фиксация

1. `reports\stage5\<snapshot_id>\run_manifest.json` — проверить
   `git_commit` (должен быть коммит ветки fix/c07-valid-baseline с
   изменениями этапа 0–2) и `input_hashes` (SHA256 входных CSV).
2. SHA-снимки до/после прогона:
   `python -m scripts`-утилиты не требуются — run_manifest фиксирует всё.
3. Не удалять исторические прогоны и отчёты.

## Чего делать нельзя

* Не менять пороги/допуски под результат (Wilson upper ≤ 1.5·alpha).
* Не использовать synthetic/demo CSV в производственном прогоне.
* Не запускать Stage 5 с запрещённым семейством univariate в подтверждениях —
  гейт fail-closed сработает сам (Stage5Error).
* Не переходить к следующей коррекции до завершения двухлетнего прогона.
