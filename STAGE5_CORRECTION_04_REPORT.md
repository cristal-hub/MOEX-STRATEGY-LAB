# STAGE5_CORRECTION_04_REPORT

База: `44c287e915de2902c0036b82ad704bdb85c971bb` (Correction 03) ·
Версия: `stage5-correction04-1.0.0` · Прогон: `reports/stage5/S5_349c6ba2e7c1/`.

## 1. Дефекты и первопричины

### Дефект 1 — производственный p-value игнорировал continuity
`panel_pairs_pvalue()` в Correction 03 строил блоки делением шкалы на
равные отрезки (`nb = ceil(D/block_len)`) и дополнял неполный хвост
повтором последней даты через `np.minimum(chosen*block_len + off, D-1)`.
Разрезы `cut_before` из `panel_structure()` в p-value не передавались —
p-value и CI использовали разную временную структуру.
**Исправление**: единая машина `panel_replicate_freq(blocks, ...)` —
p-value и `panel_block_bootstrap_contrast` принимают ТЕ ЖЕ допустимые
блоки (`panel_blocks_from_cuts(cut_before, block_len)`); реплика кодируется
частотами дат (без искусственного заполнения; хвостовой блок короче —
честный остаток); <2 блоков → NaN (fail-closed). Дополнительно
исправлен баг Correction 03 в `panel_blocks_from_cuts`: последняя дата
шкалы терялась (граница цикла `len(cut_before)`, а не `len+1`).

### Дефект 2 — bootstrap Cliff's delta без межблочных пар
Счётчик блока в `panel_block_bootstrap_contrast` был
`S[np.ix_(b, b)].sum()` — только внутриблочные пары; `picks @ counters`
суммировал их без пар между датами разных блоков. Bootstrap оценивал
не ту величину.
**Исправление**: `_panel_replica_contrast` — реплика = вектор частот
дат `v`; `delta* = vᵀSv / (n1*·n2*)` — квадратичная форма включает
внутри-датные, внутри-блочные и межблочные пары с кратностями
повторного выбора блока (v_d·v_d′). Это точная формула Cliff's delta
на мульти-множестве дат реплики. Независимая проверка: 30
производственных реплик пересчитаны прямым pairwise-перебором —
полное совпадение; p-value совпадает с ручным пересчётом на тех же
блоках (0.4291 vs 0.4291).

### Дефект 3 — неправильная контрольная группа univariate
`candidate_panel_stats` передавал `cliff_delta_contributions(x, event,
~event, ...)`: контроль включал противоположное сильное движение,
хотя исходное определение Stage 5 (`_event_masks`) — контроль =
отсутствие сильного движения ни вверх, ни вниз (`~up & ~dn`).
Screening IS/VAL использовал правильный контроль → IS/OOS эффекты
считались на разных группах.
**Исправление**: `st = cliff_delta_contributions(x, event, control,
date_idx)`; excluded_mask = противоположное движение, документирован
в `hypothesis_specification.csv` (control_definition /
excluded_definition); up и down сравниваются с одним нейтральным
контролем.

### Дефект 4 — счётчики event/control дат
`n_control_dates = D − n_event_dates` считал дату с обеими группами
как event-only.
**Исправление**: независимые счётчики `Ev_d`/`Ct_d` (валидные
наблюдения; NaN — не control) в обеих contribution-функциях;
в `panel_inference()`: n_event_dates, n_control_dates, n_both_dates,
n_neither_dates + assert тождества
`n_ev + n_ct − n_both + n_neither == D`. На прогоне: dates=9,
both=9, neither=0 (обе группы на каждой дате) — против C03, где
control-дат «не существовало» по формуле.

## 2. Изменённые функции/файлы
* `research/pattern_discovery/stats_tools.py`: panel_replicate_freq,
  _panel_replica_contrast, panel_pairs_pvalue (новая сигнатура с
  blocks), panel_block_bootstrap_contrast, panel_blocks_from_cuts
  (последняя дата), cliff_delta_contributions/prop_diff_contributions
  (+Ev_d/Ct_d).
* `research/pattern_discovery/analysis.py`: candidate_panel_stats
  (контроль, excluded), panel_inference (счётчики, blocks в p),
  bootstrap_oos_candidates (p_n_both/neither в артефакты),
  panel_structure (guard: смешанные сегменты → Stage5Error).
* `run_stage5.py`: p_cols, hypothesis_specification.csv (+ticker,
  event/control/excluded_definition, block_definition), метка.
* `research/pattern_discovery/config5.py`: версия, p_implementation.
* Новое: `tests/test_correction04.py` (28 тестов),
  `verify_stage5_correction04.py`, отчёты ×4.

## 3. Сравнение Correction 03 → Correction 04 (95 гипотез)
Статусы вердиктов не изменились: все 95 «Недостаточно данных»
(9 календарных дат OOS < 30, обе группы присутствуют на всех датах,
both=9/neither=0). Изменились обоснования и метрики:
* контрольная группа univariate: противоположное движение → нейтральные
  (estimand и вклады пересчитаны на нейтральных парах);
* p-value и CI — на одной машине с реальными continuity-разрезами
  (в C03 p использовал самодельные блоки с дублем последней даты);
* счётчики дат: ev=9/ct=9/both=9/neither=0 против ev=8/ct=0-формулы C03;
* hypothesis_specification.csv дополнен event/control/excluded/
  block definitions, ticker — согласованы с производственным кодом.
Причины изменения каждой гипотезы —
`verdicts_comparison_vs_history.csv`. vol_burst_3 не сохранялась
специально.

## 4. Политика
RESEARCH ONLY / READ ONLY / CSV ONLY / NO NETWORK / NO BROKER API /
NO LIVE ORDERS / NO REAL MONEY — без изменений; двухлетний прогон
не запускался; Stage 1–4, CSV, experiment f34e52ec9562, исторические
отчёты (S5_4cf5a230a2d5, S5_b3558f7fbd1b, C02, S5_c731d8008e19)
не тронуты.
