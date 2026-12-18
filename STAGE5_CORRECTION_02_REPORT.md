# STAGE5_CORRECTION_02_REPORT

Дата: 2026-12-18 · База: `5a72c75` · Correction 01: `4f648fb` ·
Версия: `stage5-correction02-1.0.0` · Новый прогон:
`reports/stage5/S5_c84c2fa191d9/` (оба исторических каталога сохранены).

## 1. Первопричины и исправления

| № | Дефект | Исправление |
|---|---|---|
| 1 | OOS p-values (MW / two-prop z) игнорировали временную зависимость; BH/FDR применялся к некалиброванным p | OOS_C пересчитан на wild cluster bootstrap p-values (см. §2); BH по этим p; классификация требует `p_status=ok` |
| 2 | `date_units`/`date_block_bootstrap` группировали по (тикер, дата) без учёта continuity — блок мог пересечь разрыв непрерывности | единица = (тикер, дата, block_id=continuity\|segment); `build_date_blocks` с assert-инвариантами: блок никогда не смешивает тикеры и continuity, даты последовательны, бары даты неделимы; короткие цепочки дают укороченный блок без склейки |
| 3 | `per_ticker_bootstrap_ci` использовал `hash(ticker) % 100000` — сид нестабилен между процессами | `bootstrap_seed()` = SHA256(freeze\|ключ кандидата\|тикер\|метод\|размер блока); встроенный `hash()` удалён из всех исходников (AST-тест), воспроизводимость доказана независимыми процессами с `PYTHONHASHSEED=random` |

## 2. Метод OOS p-value: wild cluster bootstrap (WCU, Радемахер)

**Нулевая гипотеза** H0: сдвига распределения признака между событием и
контролем нет. Тестовая статистика линейна:
* univariate: разность средних `mean(x|event) − mean(x|control)`;
* tercile/sequence: `p_group − p_base` (эквивалент H0 lift = 1).

**Схема**: вклад наблюдения `c_i` (его слагаемое в статистике) суммируется
по кластерам — целым торговым датам одного тикера в одном continuity-сегменте:
`C_d = Σ_{i∈d} c_i`. Wild bootstrap: `Δ*_w = Σ_d w_d·C_d`, веса Радемахера
`w_d ∈ {−1, +1}`; при H0 статистика рецентрируется: `|Δ*_w − mean(Δ*)| ≥ |Δ_obs|`;
`p = (1 + #{...}) / (B + 1)` — двусторонний, +1-коррекция дискретности.
B = 2000, сид = SHA256(freeze|кандидат|oos_wild|block).

**Почему wild, а не percentile date-block bootstrap**: калибровка на
синтетике под H0 (AR(1) ρ=0.9, кластеризованные события, 150 симуляций,
α=0.10): наивный z-test 0.467, recentered percentile 0.187, recentered
bootstrap-t 0.233, **wild cluster 0.120** — единственный метод с приемлемой
ложноположительной частотой (Cameron, Gelbach & Miller 2008 рекомендуют
wild bootstrap именно при малом числе эффективных кластеров; в данных
~14–90 дат на кандидата).

**Почему метод корректен**: (а) единица ресэмплинга — целая дата: внутри- и
меж-дневная зависимость сохраняется, разрывается только связь
«признак ↔ событие», что и есть H0; (б) вклады линейны → дисперсия
`Var(Δ*) = Σ_d C_d²` — это кластерно-робастная (sandwich) оценка дисперсии
статистики; (в) рецентрирование устраняет смещение bootstrap-распределения;
(г) тест не смешивает тикеры, IS/VAL/OOS и continuity-сегменты — вклады
считаются внутри одного сегмента и одного block_id.

**Ограничения** (честно): метод приближённый, валиден асимптотически по
числу кластеров; при < 30 дат → `insufficient_blocks` и подтверждение
запрещено; wild bootstrap НЕ гарантирует точную калибровку при сильной
гетероскедастичности кластеров; тестировался на α=0.10, поведение при
α<0.01 может отличаться. H0 «равенство средних» — не тождественно
«Cliff's delta = 0»; расхождение возможно только при равных средних при
разной форме распределений (на практике неразличимо, задокументировано).

**CI** (Correction 01) остаются date-block bootstrap по 5 датам — они
оценивают неопределённость эффекта, wild p-value — значимость против H0;
методы дополняют друг друга (ТЗ §2 «метод должен соответствовать
оцениваемому эффекту»).

## 3. Изменённые файлы

| Файл | Изменение |
|---|---|
| `research/pattern_discovery/stats_tools.py` | `date_units(+continuity)`, `build_date_blocks` (инварианты), `date_block_bootstrap(+continuity)`, `wild_cluster_pvalue` |
| `research/pattern_discovery/analysis.py` | `bootstrap_seed` (SHA256), `wild_test_contributions`, p_value_block в `bootstrap_oos_candidates`, стабильный per-ticker сид |
| `research/pattern_discovery/config5.py` | версия correction02, p_method/p_null_hypothesis/p_calibration/p_limits, min_distinct_dates=30 |
| `run_stage5.py` | BH по block p-values в OOS_C, q_naive сохраняется, per-ticker comparison |
| `tests/test_pattern_discovery.py`, `tests/test_correction01.py` | адаптация к новой сигнатуре |
| **Новые**: `tests/test_correction02.py` (30 тестов), `verify_stage5_correction02.py`, `STAGE5_CORRECTION_02_*.md`, `STAGE5_CORRECTION_02_SHA256_*.json`, `reports/stage5/S5_c84c2fa191d9/` | — |

`verify_correction02.py` (Stage 4) не затронут — имя нового верификатора
`verify_stage5_correction02.py`.

## 4. Результат Correction 02

Подтверждённых: **1** (было 51). Причины понижений — см.
RESEARCH_REPORT §3. Методика не подгонялась под результат: порог α=0.10,
B=2000, min_distinct_dates=30 зафиксированы в config5 до пересчёта; все
три конкурирующих метода p-value оценены на одной и той же синтетике,
выбран лучший по калибровке.

## 5. Подтверждение отсутствия сети и торговли

Все новые/изменённые скрипты не содержат сетевых вызовов (только
локальные CSV, numpy/pandas); режим RESEARCH ONLY / NO BROKER API /
NO LIVE ORDERS / NO REAL MONEY сохранён. Тесты не зависят от сети
(subprocess-тесты запускают локальный Python).
