# STAGE5_CORRECTION_04_METHOD_SPEC

Версия: `stage5-correction04-1.0.0` · snapshot `S5_349c6ba2e7c1`.

## 1. Единая машина блочной репликации (CI = p-value)

```
blocks = panel_blocks_from_cuts(cut_before, block_len=5)
# cut_before[k] = разрез перед датой k (continuity gap любого тикера
# или возврат тикера после пропуска); len(cut_before) == D; последний
# блок может быть короче block_len — честный остаток, без дублей.
picks[r, j] ~ Uniform{0..nb-1}, nb = len(blocks)
V[r, d] = Σ_j M[picks[r, j], d]     # M — матрица принадлежности блоков
# V[r] — ЧАСТОТЫ дат реплики r (целые ≥ 0; повтор блока даёт кратности)
```

Реплика статистики: `_panel_replica_contrast(V, st)`

* **Cliff's delta**: `delta* = (vᵀSv) / (n1*·n2*)`, где
  `S[d,d'] = Σ_{i∈ev∩d, j∈ct∩d'} sign(x_i − x_j)`,
  `n1* = v·n1_d`, `n2* = v·n2_d`. Квадратичная форма включает ВСЕ пары
  реплики: внутри-датные (диагональ), внутри-блочные и межблочные,
  с кратностями v_d·v_d′. Это ровно определение
  `delta = P(X_ev>X_ct) − P(X_ev<X_ct)` на мульти-множестве дат.
* **prop_diff** (tercile vs mid / sequence vs not_pattern): линейные
  счётчики `EG*/G* − EM*/C*` (аддитивны, кратности учитываются).

Point estimate = та же формула при `v = 1` на всех датах. CI (2.5/97.5
перцентили) и p-value (`p = (1 + #{|T*_b − mean(T*)| ≥ |estimand|}) /
(B+1)`, B=2000) используют ОДНУ машину и ОДНИ блоки.

## 2. Контрольная группа (исходное определение Stage 5)

* `event` = сильное движение направления гипотезы (порог по ATR,
  h).
* `control` = `~up & ~dn` — нейтральные наблюдения; валидность
  признака (`finite`) применяется одинаково к обеим группам.
* `excluded` = противоположное сильное движение — не входит ни в
  event, ни в control; не участвует в парах delta.
* up и down — два отдельных сравнения с ОДНИМ нейтральным контролем.
* tercile: контраст {high|low} vs mid (непересекающиеся терцили по
  IS-порогам); sequence: pattern vs not_pattern. NaN не control.
* Все стадии (screening, point estimate, CI, p-value, verdict) — один
  estimand, одни маски; `sum(contrib) == point` (assert, fail-closed).

## 3. Счётчики дат (независимые)

```
Ev_d = 1{на дате d есть ≥1 валидное event-наблюдение}
Ct_d = 1{на дате d есть ≥1 валидное control-наблюдение}
n_event_dates = Σ Ev_d;  n_control_dates = Σ Ct_d
n_both = Σ(Ev_d·Ct_d);  n_neither = D − n_ev − n_ct + n_both
assert n_ev + n_ct − n_both + n_neither == D
```
Гейты подтверждения (зафиксированы): D ≥ 30, n_ev ≥ 10, n_ct ≥ 10;
иначе p_status = insufficient_blocks.

## 4. p-value / FDR / пороги

* p-value: двусторонний, block-pairs, seed = SHA256(freeze|кандидат|
  oos_panel_wild|block); измеренная калибровка (verifier, N=200×3
  стресс-сценария): FP@0.05 = 0.049–0.130 → порог подтверждения
  alpha_confirmed = 0.05 (calibration_factor 2.0, зафиксирован).
* BH по `bh_strict`: NaN исключены из семейства; q строго < 0.05 для
  «Подтверждённая»; семейство OOS_C предопределено.

## 5. Ограничения
Приближённый условный bootstrap; при малом числе событийных кластеров
антиконсервативен (гейты компенсируют); при α=0.01 не используется;
синхронность дат — общие даты не размножаются на 5 тикеров
(panel_structure, guard на смешанные сегменты).
