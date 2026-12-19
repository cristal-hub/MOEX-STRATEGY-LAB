# STAGE 5 — CORRECTION 06: PROVENANCE REPORT (происхождение запусков)

RESEARCH ONLY · READ-ONLY DATA · без сети.

## 1. Расследование двух фактов из ТЗ §9

### 1.1 Прогон S5_c747ecdff674 указывает commit fc4e320 при наличии изменений C05

**Факт.** `run_manifest.json` прогона Correction 05 содержит
`git_commit = fc4e320915cf5ec69fb1bfb0a4a8f9fd00adeffe`, при этом код
Correction 05 на момент запуска уже присутствовал в рабочей копии.

**Причина (установлена).** Прогон выполнялся при чекауте базового commit
`fc4e320`; изменения Correction 05 находились в рабочем дереве
НЕЗАКОММИТИРОВАННЫМИ. Функция `run_manifest()` записывала только
`git rev-parse HEAD` (то есть базовый commit) и НЕ фиксировала dirty
state — поэтому manifest указывал на версию исходников, которой
фактически не соответствовал код. Это дефикс C05, а не подделка: сам
код прогона совпадает с содержимым ZIP Correction 05 байт-в-байт
(проверено SHA256-сверкой 294 файлов при восстановлении после
пересоздания песочницы).

**Исправление в C06.** `method_spec.collect_provenance()` теперь
записывает в каждый новый manifest:
* `git_commit`, `git_branch`, `git_state` = `clean|dirty`;
* при dirty — `git_dirty_files_sha256`: полный список изменённых файлов
  с SHA256 каждого (точная версия исходников определяется хешами, а не
  базовым commit);
* `stage5_module_hashes_sha256` — SHA256 всех модулей Stage 5 и
  run_stage5.py;
* `freeze_sha256`, `algorithms` (p/CI/FDR — из method_spec),
  `seed_policy`, `run_id`, версию Python.

Новый прогон `S5_C06_corr06_full` создан при dirty-дереве и честно
зафиксировал: `git_state=dirty`, 24 изменённых файла с хешами,
`git_commit = f3c2d92...` (база). Старые манифесты НЕ переписываются
задним числом (этот отчёт — документация причины).

### 1.2 SHA-манифест C05 ссылается на commit 3bcaf39021…, отсутствующий в GitHub

**Причина (установлена).** `3bcaf390…` — ЛОКАЛЬНЫЙ commit реализации
Correction 05 в песочнице агента. Пуш в GitHub не выполнялся (у агента
нет учётных данных на запись). Владелец перенёс файлы Correction 05 в
репозиторий через веб-загрузку («Add files via upload»), которая создаёт
НОВЫЙ commit с другим хешем: `f3c2d9226703efe756ad4c299cfd0a5521d65055`.
Проверено: содержимое локального `031022b47…`/`3bcaf390…` и
GitHub-коммита `f3c2d92…` идентично по файлам (diff пуст, кроме
метаданных commit), т.е. расхождение — только в хешах commit-объектов,
не в исходниках. Вывод: ссылаться на хеш локального commit как на
«точную версию исходников» ненадёжно, если дерево dirty — именно это
теперь компенсируется хешами файлов (§1.1).

## 2. Поле provenance нового прогона (фактические значения)

Прогон `S5_C06_corr06_full` (двухмесячные данные, те же CSV):

| Поле | Значение |
|---|---|
| git_commit | f3c2d9226703efe756ad4c299cfd0a5521d65055 (база) |
| git_branch | main |
| git_state | dirty (реализуется Correction 06) |
| git_dirty_files_sha256 | 24 файла (код C06) — в manifest |
| algorithms | p_value = panel_permutation_pvalue_within_date; ci = panel_sync_date_block_bootstrap_sufficient_stats; fdr_is_val = BH; fdr_oos_primary = BY; fdr_oos_comparative = BH |
| freeze_sha256 | в manifest (включает method_spec целиком) |
| seed_policy | SHA256(freeze\|candidate\|method\|block_dates[,ticker]) |
| run_id | S5_C06_corr06_full |

## 3. Защищённые артефакты (ТЗ §13)

SHA256-снимки: `STAGE5_CORRECTION_06_SHA256_BEFORE.json` (217 файлов ДО
изменений C06) и `STAGE5_CORRECTION_06_SHA256_AFTER.json`. Категории:
Stage 1–4 код (research/*.py, trade_mechanics, run_lab.py,
run_robustness.py, verify_correction01/02, verify_stage5_correction02–04),
config/, исходные CSV (data/raw, включая реальные GAZP/LKOH/ROSN/SBER/
VTBR_5m.csv — byte-идентичны прогону C05, сверено с input_hashes его
манифеста), исторические отчёты stage2 и stage5, исторические MD.

Примечание об experiment f34e52ec9562 (ТЗ §13): каталог
`reports/f34e52ec9562` (отчёт Stage 2 для robustness-этапа) отсутствует
в чекауте base f3c2d92 и в снапшоте песочницы — он существует на
машине владельца и в git не хранится. Stage 5 от него НЕ зависит:
build_frames повторно исполняет конвейер Stage 1/2 напрямую по сырым
CSV. Модификация невозможна и не производилась; в снимках он отражён
категорией stage2_reports (все присутствующие артефакты stage2).
