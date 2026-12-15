# STAGE 2.1 — STATISTICAL FOUNDATION AUDIT
## MOEX-STRATEGY-LAB — Event-Study Statistical Core

- **Audit date:** 2026-12-15
- **Auditor mode:** READ-ONLY. No repository file was modified, created, or deleted. No configuration, data, thresholds, or tests were changed. All computations ran in an isolated clone outside the user workspace; all audit scripts live outside the repository.
- **Final status:** see Section 16 (**PASS**, with explicitly listed NOT-VERIFIED items).

---

## 1. Repository identity and audited commit

| Item | Value |
|---|---|
| Repository URL | https://github.com/cristal-hub/MOEX-STRATEGY-LAB (clone verified working) |
| Default branch | `main` (remote HEAD → origin/main) |
| Audited commit | **`b97c07800d405ee8cd5ce97d78ce1384223de700`** — "Add files via upload", 2026-12-14 23:07:12 +0300 |
| History | 3 commits, all "Add files via upload": `33a5d3c` (12:15), `c7b5545` (23:06), `b97c078` (23:07) |
| Working tree (clone) | clean; after running the test suite with cache-writing disabled the tree remained clean (0 modified files) |
| `reports/d56379db37a0` | **ABSENT from the repository.** `reports/` contains only `29ef5e15928e` and `71f5342fd875` (Task-01 synthetic examples). `grep -r d56379db37a0` over the whole tree: no match. |
| Staged dataset (5 MOEX instruments, 2026-09-14…2026-11-13, 45,435 rows) | **ABSENT.** `data/raw/` contains only the 3 synthetic demo CSVs. |
| Environment used for executed checks | Linux x86_64, Python 3.12.16, pandas 2.2.3, numpy 2.1.3, pytest 9.0.2. (The user's workspace is Windows per the task text; those versions were NOT verified.) |

**Diff between first upload and HEAD** touches exactly two files, neither changing metric semantics:
- `research/glm_export.py` — f-string nesting rewritten with `.format()` (syntax portability; same output);
- `research/pipeline.py` (`prepare_analysis_frame`) — boolean error-mask now built from explicitly copied NumPy arrays (`to_numpy(dtype=bool, copy=True)` / `copy=False`). Same logical masks, same rows removed; fixes a pandas read-only-view failure mode on some builds.

**Consequence for this audit:** the report `d56379db37a0` and its numbers (13 event types, 210 insufficient-sample groups, OOS continuation ≈50.7–61.4 %, ratio > 1 on 4/5 instruments) could **not** be inspected or recomputed, because the artifacts are not in the repository. Everything report-specific below is marked **NOT VERIFIED**. The code, tests, and the two shipped example reports WERE audited directly.

---

## 2. Source files inspected

All at commit `b97c078`:

| File | Role |
|---|---|
| `research/data_loader.py` | CSV ingest, ticker resolution (column or filename), raw row order preserved, parse problems counted |
| `research/data_validation.py` | OHLC/nonpositive/negative-volume, exact vs conflicting duplicates, order violations, gap detection, tz heuristics |
| `research/features.py` | TR/ATR (Wilder), hv, candle, volume, price-dynamics features; `rolling_pctile_rank`, `bars_since_extreme`, cross-sectional rel-vol |
| `research/market_events.py` | 10 detectors, cooldowns, direction tagging |
| `research/event_study.py` | forward windows, MFE/MAE, fwd returns, time-to-extreme, completeness flags |
| `research/statistics.py` | grouping, pct metrics, quantiles, insufficient flags, ALL-segment rows, instrument/segment comparison |
| `research/pipeline.py` | orchestration, analysis policy, global segment boundaries |
| `research/reporting.py`, `research/glm_export.py` | report/CSV writing |
| `config/research_settings.json`, `config/instruments.json` | horizons `[1,2,3,5,10,20]`, primary 10, segments 0.6/0.2/0.2, `min_sample_size=30`, detector windows/cooldowns |
| `tests/` (8 files, 74 tests) | see Section 12 |
| `reports/71f5342fd875/*`, `reports/29ef5e15928e/*` | shipped example artifacts used for arithmetic cross-checks |

Function map (line numbers at HEAD): event detection `market_events.detect_events` (L48); entry price and forward outcomes `event_study.run_event_study` (L30); aggregation `statistics.horizon_stats` (L83), `excursion_stats` (L129), `assign_segments` (L22), `_append_all_segments` (L48), `instrument_comparison` (L193), `segment_comparison` (L214).

---

## 3. Exact metric formulas (as implemented)

Notation: event at bar `t` of instrument `X`; `c_t` = close of bar `t` (= reported `price` / `event_close`); window for horizon `h` = bars `t+1 … t+h` inclusive (`end = i+h`, `complete = end ≤ n-1`, `last = min(end, n-1)`; `event_study.py:57-60`).

| Metric | Formula (implementation) | Location | Notes |
|---|---|---|---|
| `max_up_move_h` | `max(high[t+1..t+h]) / c_t − 1` | `event_study.py:70,81` | uses candle **high**; can be negative (informative) |
| `max_down_move_h` | `1 − min(low[t+1..t+h]) / c_t` | `event_study.py:71,82` | uses candle **low**; can be negative |
| `fwd_ret_h` | `close[t+h] / c_t − 1`, only if `complete` | `event_study.py:75-76` | NaN otherwise |
| `mfe_h` / `mae_h` | direction `up`: (max_up, max_dn); direction `down`: (max_dn, max_up); `neutral`: NaN | `event_study.py:84-89` | direction-aware swap; signed fractions of price, not absolute values |
| `mfe_atr_h` / `mae_atr_h` | `mfe / atr_frac_t`, guarded `atr_frac > 0` else NaN | `event_study.py:91-92` | ATR includes the event bar's TR (available at event close) |
| `time_to_mfe_h` | `argmax(seg_h == max) + 1` over `t+1..` → **first** bar reaching the max, 1-based; for down events the swap maps it to time of max adverse-side... (see 6.5) | `event_study.py:72-73,85-87` | NaN for neutral; excluded event candle |
| `max_drawdown_h` | `min(low[t+1..t+h]) / c_t − 1` | `event_study.py:74` | not direction-adjusted |
| `max_continuation_h` | up: `max(close[t+1..t+h])/c_t − 1`; down: `1 − min(close)/c_t`; neutral: NaN | `event_study.py:77-80` | close-based |
| `pct_positive` | `mean(fwd > 0)` over complete, non-NaN fwd | `statistics.py:113` | **raw** price return, NOT direction-adjusted |
| `pct_negative` | `mean(fwd < 0)` | `statistics.py:114` | |
| `pct_continuation` | up: `mean(fwd > 0)`; down: `mean(fwd < 0)`; neutral: `0` (numerator empty) | `statistics.py:115-121` | strict inequalities; exact-zero returns counted in neither cont nor rev |
| `pct_reversal` | up: `mean(fwd < 0)`; down: `mean(fwd > 0)`; neutral: `0` | `statistics.py:115-122` | |
| `n` | count of events with `window_complete_h == True` **and** `fwd_ret_h` non-NaN | `statistics.py:100-107` | denominator shown = denominator used |
| `mfe_mae_ratio_median_events` | median of per-event `MFE/MAE` over events with `mae > 0` and finite values | `statistics.py:167-168,177` | events with MAE ≤ 0 silently excluded (selection bias, documented below) |
| `mfe_mae_ratio_of_medians` | `median(MFE) / median(MAE)` if `median(MAE) ≠ 0`, else NaN | `statistics.py:178-179` | ratio of medians — **not** median of ratios, **not** expectancy/profit factor |
| `time_to_mfe_median` | median over full-window events with finite value | `statistics.py:180-186` | in **bars** (1-based within window), not minutes |
| `insufficient_sample` | `n < 30` (`min_sample_size`), per (ticker, event_type, direction, segment, horizon) group, computed **after** grouping | `statistics.py:123,187`; config `statistics.min_sample_size` | n = complete windows only |

Missing values: features/detectors require fully filled windows (NaN during warm-up, `min_periods = window`); NaN masks never compare true; group statistics drop NaN outcomes (`statistics.py:100`, `157`, `184-186`). Incomplete horizons: outcome columns computed over the available tail but flagged `window_complete_h = False`; **`fwd_ret` is NaN for partial windows and all aggregated distributions exclude partial windows** (`statistics.py:100, 157`), with the excluded count visible as `n_partial_excluded` (`statistics.py:162`).

Per-event vs aggregated: all the above are computed **per event** in `event_study.py`, then aggregated **per instrument** — every statistics row carries a `ticker`; the only cross-instrument table (`instrument_comparison`) keeps one row per instrument (outer merge, `statistics.py:193-212`). There is no pooled cross-instrument statistic anywhere.

---

## 4. Direction-handling audit

**CONFIRMED PASS.** Direction is an explicit event attribute (`direction ∈ {up, down, neutral}`, `market_events.py:52`) and is incorporated at two points:

1. MFE/MAE/time-to-extreme swap (`event_study.py:84-89`). A downward event's MFE is the **downside** excursion `1 − min(low)/c_t`; its MAE is the upside excursion. Upward events mirror. Verified by unit tests with hand-computed windows (`tests/test_event_study.py::test_down_direction_swaps_mfe_mae`, `test_mfe_mae_and_returns_up`) and re-verified in this audit (Section 12/13).
2. Continuation/reversal (`statistics.py:115-121`): upward events continue when `fwd > 0`, downward events continue when `fwd < 0`. **A downward event is NOT evaluated with the upward-only condition** — the branch is explicit and tested (`test_statistics.py::test_horizon_stats_manual_values` uses an `up` group with mixed signs; `pct_reversal` is its exact complement logic).

Residual nuances (documented, no code change in this stage):
- `pct_positive` is the raw-return share (NOT direction-adjusted). For a **down** event, `pct_positive` = share of moves *against* the event direction, i.e. it equals `pct_reversal` when there are no exact-zero returns. `pct_positive` and `pct_continuation` are therefore different metrics and must not be conflated; on down rows they can even be complements of each other.
- For `neutral` events the code emits `pct_continuation = 0.0` and `pct_reversal = 0.0` (empty numerator over denominator n) rather than "not applicable" — **CONFIRMED DEFECT D2 (display semantics, low severity)**: a reader can misread 0 % as a measured property. Verified on shipped artifacts: 108 neutral rows with n > 0, all exactly 0.0.
- Exact-zero forward returns (`fwd == 0`) belong to neither continuation nor reversal (strict `>` / `<`). Verified on shipped artifacts: some down groups show `pct_continuation + pct_reversal = 0.9375` (6.25 % exact zeros). Definitional choice; document it (Nuance N1, negligible severity).

---

## 5. MFE/MAE and horizon audit

**CONFIRMED PASS on the mechanics.** Answers to the checklist of §6.3:

- **Entry/reference price:** `c_t` = close of the event candle (`event_study.py:50,55`), also exported as `price`/`event_close`. No intrabar assumption (no "entry at next open").
- **High/low vs close:** MFE/MAE use candle **high/low** of future bars (`event_study.py:67-71`); continuation and forward returns use **close**.
- **Direction:** yes — explicit swap (Section 4).
- **Event candle included?** No. All future windows start at `t+1` (`event_study.py:67-69`). Verified independently by perturbation (Section 12, check B3): inflating the event bar's high/low by ±10 changes **zero** future-outcome columns.
- **Next observation starts at `t+1`** and the horizon includes **exactly h future candles** when complete (`t+1..t+h`, `end = i+h`). Verified by perturbation: changing a bar outside `t+1..t+h` leaves h-outcomes unchanged, changing a bar inside changes them (check B4).
- **Incomplete horizons:** computed over the available tail but flagged `window_complete_h = False`; `fwd_ret` NaN; excluded from all aggregated distributions and counted in `n_partial_excluded` (Section 3). Events at/near the end of data therefore cannot contaminate distributions, but they DO silently shrink n (see 9).
- **Units:** MFE/MAE are signed fractions of the reference price (×100 = %). `mfe_atr/mae_atr` are multiples of the event-bar ATR.
- **MAE = 0 or negative:** possible — an adverse excursion below (above) the reference that never happens yields MAE ≤ 0 (e.g. down event where price never rises above `c_t` in the window). The per-event ratio median excludes `mae ≤ 0` (`statistics.py:167`); the ratio-of-medians is NaN when `median(MAE) ≤ 0` (`statistics.py:179`). No division-by-zero occurs. **Nuance N2:** the per-event ratio is a conditional statistic (only events with a strictly positive adverse move) — it is not comparable to the ratio-of-medians and is biased toward high-adverse events.
- **Manual up/down check:** performed in the audit clone with a hand-constructed 10-bar window (up: MFE 0.04 = high 104/100−1 at offset 4; down: MFE 0.01 = 1−low 99/100 at offset 1, etc.) — matches implementation exactly (this reproduces `tests/test_event_study.py` expectations).

---

## 6. time_to_mfe audit (§6.5)

- **First maximum:** `np.argmax(seg == max)` returns the **first** index attaining the maximum → `time_to_mfe` is the earliest bar reaching the eventual maximum within the window (1-based offset from `t+1`). Ties → earliest. Confirmed in code (`event_study.py:72-73`) and by tests (`test_mfe_mae_and_returns_up`: high 104 at offset 4 among several later equal? no tie case in unit tests — tie behavior verified by code reading only; flag as minor gap).
- **Event candle excluded:** yes (window starts `t+1`).
- **Incomplete horizons:** `time_to_mfe` is computed over the available tail for partial windows but **excluded from the median** (`statistics.py:157,184-186` use full windows only), so no distortion of the reported median.
- **Units:** bars, 1-based (bar 1 = first candle after the event). **Not minutes**; converting to minutes requires the per-instrument median interval (5 min for the staged dataset — but that conversion is not performed anywhere).
- **Aggregation:** median over complete-window events with finite value (`statistics.py:186`). Mean is not reported. The n behind `time_to_mfe_median` is not shown separately (it is ≤ `n_complete`; NaN values can occur when… actually for direction ≠ neutral and complete windows, time is always finite; the finite-filter is a no-op safety). For `neutral` events `time_to_mfe_median` is NaN (counted in the finite filter) — consistent with MFE being undefined there.

---

## 7. Look-ahead and data-leakage audit (mandatory)

Data flow audited end-to-end: `data_loader → data_validation → (policy) → add_features → add_cross_sectional_relative_volatility → detect_events → run_event_study → assign_segments → horizon_stats/excursion_stats → comparison tables`.

### CONFIRMED PASS

| # | Check | Evidence |
|---|---|---|
| L1 | Event detection uses only information at or before the event bar. All detector inputs are rolling windows over past bars (`shift(1).rolling(...)`, `min_periods = window`), or the current bar's own OHLC (close/high/low of bar t, available at bar close). No `.shift(-k)`, no centered windows, no bfill/ffill anywhere in `research/` (repo-wide grep: single match is `fillna(False)` on boolean masks, `market_events.py:33`). | code + grep + check B1/B2 |
| L2 | No future candle establishes the event. E.g. breakout requires `close_t > local_max_prev` where `local_max_prev` = max of highs of the **previous** 20 bars (`features.py:156-159`); directional sequence fires at the completion bar using only bars ≤ t (`market_events.py:120-126`); `return_to_range` uses the previous bar's above/below state (`market_events.py:136-137`). | code + unit tests |
| L3 | Feature truncation property: features on a truncated series equal the prefix of features on the full series (30 columns, max abs diff 0.0) — no feature sees the future. | check B1 (this audit) + `tests/test_features.py::test_no_lookahead_truncation` |
| L4 | Detector truncation property: events on a truncated series are identical to the prefix of full-series events. | check B2 + `tests/test_market_events.py::test_no_lookahead_in_detectors` |
| L5 | Rolling alignment: pandas `rolling` default `center=False`; every past-only construction either uses `shift(1)` before rolling (volume, local extremes, impulse history) or an explicitly past-only custom loop (`rolling_pctile_rank` uses `v[i-window:i]` — strictly `[i−window, i−1]`, `features.py:35-53`; check B5). `bars_since_extreme` uses `sliding_window_view` including the current bar — current-bar inclusion is legitimate (available at bar close). | code + B5 |
| L6 | No global normalization leaks: the only cross-instrument statistic is `rel_vol_xsec` = `atr_pct / median(atr_pct of all instruments at the SAME timestamp)` (`features.py:173-190`) — contemporaneous, not forward. It is a context column only; **no detector or outcome metric consumes it** (`CONTEXT_COLUMNS`, `market_events.py:16-18`). | code |
| L7 | IS/Val/OOS boundaries are chronological and computed from the global data span once (`pipeline.py:202-205`), then applied by event timestamp (`statistics.py:29-44`); no shuffling anywhere (segment label depends only on timestamp — verified: reversed row order yields identical labels, `tests/test_statistics.py::test_assign_segments_deterministic_under_shuffle`). | code + tests |
| L8 | Forward-outcome computation never re-reads the segment label; segments are assigned AFTER outcomes, so no outcome depends on segment membership. | `pipeline.py:202-206` |
| L9 | Event bar perturbation does not change future outcomes; bar outside the horizon does not change them either (checks B3/B4). | this audit |
| L10 | Warm-up handling: features require fully filled windows; the first ~`max(window)` bars of the whole dataset are NaN and cannot produce events (detectors require finite context). Warm-up does not restart per segment because features are computed once on the full series in chronological order — no per-segment re-fitting exists that could leak. | code |
| L11 | End-of-data events: partial windows flagged and excluded from distributions (Section 3). | code + tests |

### POTENTIAL RISKS (possible, not confirmed as active leakage)

| # | Risk | Location | Explanation | Severity | Status |
|---|---|---|---|---|---|
| R1 | **Forward windows cross segment boundaries.** An event near the end of IS has its outcome window inside Val (and similarly Val→OOS). The event is labeled IS while part of its "future" lies in a later segment. This is not look-ahead (the future is still future), but it blurs segment independence. | `statistics.assign_segments` (labels by event ts only) vs `run_event_study` (windows by bar index) | Quantified on the shipped example report: **h=1: 0 events; h=2: 1; h=3: 1; h=5: 4; h=10: 7; h=20: 23 (1.4 % of all events) crossing IS→Val; 0 crossing Val→OOS**. Magnitude on the user's staged dataset: NOT VERIFIED. | Low–moderate | Confirmed mechanism, magnitude dataset-dependent |
| R2 | **Contemporaneous cross-sectional feature** `rel_vol_xsec` assumes all instruments' bars for timestamp t are simultaneously available. If any instrument's feed is delayed, its bar at t is still used for all instruments' context at t. Currently unused by detectors, so impact today is nil; would matter if used later. | `features.py:173-190` | | Low | Confirmed design fact |
| R3 | **Segment boundaries are defined on the global min/max timestamp across instruments** (`pipeline.py:202-203`), not per instrument. With equal periods this equals per-instrument boundaries; with different coverage per instrument, one instrument's events could dominate boundary placement. All instruments share calendar boundaries (task §10 asks: yes, common boundaries). | `pipeline.py:202-205` | | Low | Confirmed design fact |
| R4 | **`atr_frac` of the event bar is used to normalize MFE/MAE** (`event_study.py:91-92`). ATR includes the event bar's own TR — available at event close, so not look-ahead; but for extreme event bars ATR is inflated, deflating `mfe_atr`. Interpretation caveat only. | `event_study.py:91-92`, `features.compute_true_range` | | Low | Confirmed behavior |
| R5 | **Timezone handling is trust-based.** The pipeline does not normalize timestamps; a naive-MSK assumption is only *checked* (tz-aware warning, cross-instrument shift heuristic `data_validation.analyze_tz_alignment`). Mis-zoned input would shift all event times coherently (no intra-pipeline leakage, but segment boundaries would move). | `data_validation.py` | | Moderate if data mis-zoned; validator warns | Guard exists (warnings) |

**No confirmed look-ahead defect exists in the current implementation.** Section 7 of the task explicitly warns against declaring "no look-ahead" merely because the split is chronological — the PASS above rests on the truncation/perturbation checks (B1–B5) and the explicit past-only constructions, not on chronology alone.

---

## 8. Event dependence and overlapping observations

**CONFIRMED FACTS (from code + shipped artifacts):**

1. Multiple events on the same instrument can absolutely occur close together and share forward candles. Nothing de-duplicates events across detectors; two detectors can fire on the **same bar** (e.g. `impulse_up` and `high_relative_volume`), and one detector can fire on adjacent bars.
2. **Cooldowns exist per detector** (`market_events.apply_cooldown`, `market_events.py:21-29`), configured in `config/research_settings.json`: `breakout` 0, `volatility_squeeze`/`volatility_expansion`/`high_volume` 5 bars, `directional_sequence` 0, `return_to_range` **1 bar**, impulse/pullback 0 (cooldown applied with `0` for impulses means consecutive bars allowed). Cooldown is the ONLY dependence mitigation in the codebase. There is **no event clustering, no session-level de-duplication, no HAC/Newey-West correction, no block bootstrap, no effective-sample-size adjustment** anywhere in `research/statistics.py`.
3. Overlap quantification on the shipped example report (synthetic SBER+GAZP, 1,693 events): for `return_to_local_range_from_above`, 10.6 % of consecutive same-type event pairs are exactly 2 bars apart (the cooldown floor), median gap between consecutive events 145 min (29 bars) while the h=10 outcome window spans 50 min and the detector's lookback window spans 100 min — adjacent events therefore share forward bars and context windows; median 3 events per instrument-day, max 8.
4. Because windows `t+1..t+h` overlap whenever events are closer than `h` bars, event-level observations are **not independent**. The `n` in the report is the number of *events*, not the number of *independent episodes*. Standard errors and significance implied by n are overstated; continuation percentages near 50 % are especially unstable under clustering (variance inflation by the design effect of clustered Bernoulli outcomes).
5. Cross-instrument contemporaneity: events on different instruments at the same 5-minute bar share the market-wide shock (e.g. index move) — another dependence channel the statistics do not model.

**POTENTIAL RISK R6 (moderate, confirmed mechanism):** all group-level percentages and medians are computed as if events were i.i.d. This does not make the *point estimates* wrong, but any intuitive "significance" reading of e.g. 61 % continuation with n = 100 is unfounded. Stage 2.2 must introduce dependence-aware inference (block bootstrap by day, or episode-level aggregation) before any significance language is used.

---

## 9. Sample size and insufficient-sample logic

Implementation facts (all CONFIRMED by code + tests + artifact recomputation):

- Threshold: `min_sample_size = 30` (`config/research_settings.json → statistics`), applied **after grouping**, independently per (ticker, event_type, direction, segment, horizon) row (`statistics.py:123` for horizon stats; `statistics.py:187` with `n = n_complete` for excursion stats).
- Denominator: horizon stats use n = complete & non-NaN forward returns only (`statistics.py:100`); excursion stats use `n_complete` = full windows with finite MFE (`statistics.py:157-161`). Partial windows are counted separately as `n_partial_excluded` and never enter n. **The displayed n matches the actual denominator** (verified: `n` bounds-check against `event_counts` holds for all groups; `ALL.n == Σ segment n` for 156/156 groups; `ALL.n_complete == Σ n_complete` holds).
- Groups with `n == 0` are still emitted by `excursion_stats` (row with empty statistics) but are **not emitted at all** by `horizon_stats` (no complete observations → no group row). Asymmetry noted (Nuance N3, negligible).
- Insufficient groups are NOT excluded from the `ALL` row, but the `ALL` row's flag is **recomputed** from the summed n (`statistics.py:68-70`), so a group insufficient in every segment can legitimately become sufficient in ALL. Aggregates therefore can look reliable at ALL level while individual segments are insufficient — this is by design (flag recomputation) and is visible, not hidden.
- Cross-instrument aggregates: none exist (each row keeps its ticker), so no cross-instrument pooling can hide insufficient groups. `instrument_comparison` merges ALL-row statistics per instrument — see defect D1 below for the aggregation-order caveat.
- The task states the current analysis reported **210 insufficient-sample groups**. **NOT VERIFIED** — `reports/d56379db37a0` is absent from the repository. For scale reference, the shipped synthetic example (2 instruments, 13,300 rows total) already contains 348 insufficient horizon-stat rows and 300 insufficient excursion-stat rows out of 468 each (excluding ALL rows) — i.e. ~65–74 % of groups are below n = 30 even on 20 trading days. The user's number is plausible but unverifiable here.

---

## 10. IS / Validation / OOS audit

Configured split: `segments = {is: 0.6, val: 0.2, oos: 0.2}` (verified in config). Implementation (`statistics.assign_segments`, `pipeline.py:202-206`):

- **Splitting unit:** the event **timestamp** (event time), not trading day, not row number, not event order. Label: `t < is_end → is`, `t < val_end → val`, else `oos` (`statistics.py:37-42`).
- **Boundary calculation:** `is_end = global_start + 0.6 × (global_end − global_start)`; `val_end = is_end + 0.2 × total` — computed once from the global min/max timestamp across all instruments (`pipeline.py:202-203`). Boundaries are shared calendar boundaries for all instruments (NOT split per instrument).
- **Chronological and deterministic:** yes; no shuffle; label depends only on timestamp (unit-tested under row-order permutation).
- **Assignment by event timestamp or outcome window?** Event timestamp only. The outcome window may extend into the next segment — quantified in R1 (0–23 events, ≤ 1.4 % at h=20 on the shipped example; NOT VERIFIED on the user's data).
- **Events near boundaries:** retained, not excluded; no buffer/gap zone exists.
- **Warm-up:** features are computed on the full series before segmentation, so Val/OOS rows legitimately use detector/feature context from earlier periods — this is *past* information at the event time and is correct; there is no per-segment refitting that could leak discovery-stage choices into OOS **within this codebase**.
- **Is OOS genuinely later and untouched by discovery?** Within one run: yes — OOS is the last 20 % by time, and thresholds are read from the static config; nothing in the pipeline tunes parameters using any segment. Caveat: the config values themselves were chosen by the project author a priori (Task-01); if any future stage changes thresholds after looking at OOS, a fresh OOS period is required — this is a process constraint, not a code defect. Also note `experiments/example_volatility_focus.json` demonstrates the mechanism by which configuration variants (and thus their own experiment_ids) must be tracked.

**CONFIRMED PASS** on split mechanics, with R1 (boundary-crossing windows) and R3 (global boundary definition) as documented caveats.

---

## 11. Multiple testing and discovery bias

Counting for the shipped example (2 instruments × 13 type/direction combos present, 3 segments + ALL, 6 horizons):

- Hypothesis rows: **468** in `stats_by_horizon` + **468** in `excursion_stats` (segments is/val/oos only), i.e. **936 group-level measurement rows**, plus 156 ALL-row re-expressions. Distinct (ticker, event_type, direction, segment) cells: 78; × 6 horizons = 468 per table family.
- The user's staged dataset (5 instruments, 13 event types, ~2 months, 45,435 rows) will produce a larger grid — roughly **(5 instruments × ~16 type/direction combos × 3 segments + 5 × ~16 ALL) × 6 horizons ≈ 1,900+ rows per table family**, i.e. on the order of **2,000–4,000 simultaneous looks** at the same events (the two table families are not independent). NOT VERIFIED exactly; formula and shipped-report scale given above.

**Risk assessment:** with thousands of groups, extreme values are guaranteed by chance. Specifically: under the normal approximation, a two-sided ±2 SE threshold has a tail probability of about 4.55 %. Among 1,000 independent 50/50 proportions with n = 60, that is approximately **45–46 groups** beyond ±2 SE purely by noise (not ~20). This is an expectation under the stated independence/null assumptions, not a prediction for the correlated hypothesis grid in this project. MFE/MAE ratios > 1 on "four of five instruments" is weak evidence at typical n (median-ratio noise scales ≈ 1/√n per group) and is NOT a significance statement. Consequently, in this audit **no pattern is declared significant**; the candidate in §12 is treated as a hypothesis-generation observation only. No A/B/C/D classification is assigned (per task).

**Recommended correction strategy for Stage 2.2 (design only, not implemented):**

1. **Wilson 95 % score intervals** for every proportion (pct_continuation, pct_positive) — cheap, honest about small n; report alongside each group instead of bare percentages. Limitation: still i.i.d.-based; intervals must be widened under clustering (or interpreted as lower bounds on uncertainty).
2. **Moving-block or stationary-block bootstrap over consecutive trading days** — resample contiguous multi-day blocks, not isolated days, and recompute the event study/statistics for each replicate. Choose block length before inspecting the result, long enough to preserve the detector's clustering and the maximum 20-bar (100-minute) outcome-window dependence; report sensitivity to more than one defensible block length. For cross-instrument inference, sample the same calendar-day blocks jointly across all instruments so contemporaneous market shocks remain aligned. Handle artificial joins between sampled blocks explicitly (recompute features/events within each block and discard edge events/outcomes whose required lookback or forward window crosses a join, or use an equivalent validated boundary rule). The 1,000–10,000 figure is the number of bootstrap replicates, not the number of independent source blocks; ~43 trading days is a limited source sample and does not by itself guarantee reliable tail inference.
3. **Multiple-testing control** across the family of tested groups: Benjamini–Hochberg FDR at 10 % over all (ticker, type, direction, horizon) OOS hypotheses, or a stricter Holm/Bonferroni gate for any claim destined for stage summaries. Limitation: BH controls false discoveries among *tested* hypotheses only; dependence between tests (overlapping windows) makes nominal FDR approximate — pair with the day-bootstrap.
4. **Baseline comparison:** continuation share must be compared against the instrument's unconditional same-horizon continuation baseline (e.g. share of h-bar forward returns below zero among ALL bars, not just event bars) — a detector whose continuation ≈ baseline carries no information. This is the single most informative addition and costs almost nothing to compute.

---

## 12. Specific analysis: `return_to_local_range_from_above` / down

**Implementation audit (code at HEAD):**

- Trigger (`market_events.py:128-143`): `above_t := close_t > local_max_prev_t` (with `local_max_prev_t` = max of the previous 20 candle highs, current bar excluded, `features.py:156-157`). Event fires when `above_{t−1} ∧ ¬above_t ∧ finite(local_max_prev_t)` — i.e. the previous close was outside (above) the local 20-bar high and the current close returned inside. Direction tag: **"down"** — correct semantics (the return move is downward), and the event's future-window statistics are then evaluated with the down-direction swap (MFE = downside excursion). Direction handling confirmed consistent (Sections 4–5).
- No future information: only bars ≤ t. Truncation-safe (check B2 covers all detectors including this one).
- Cooldown: `return_to_range.cooldown_bars = 1` → events can occur every 2 bars during oscillation around the local maximum (`apply_cooldown` keeps events with gap > 1 bar). **This detector is therefore prone to dense clustering** — confirmed empirically (Section 8: 10.6 % of consecutive pairs exactly 2 bars apart on the synthetic example; median 3 events per instrument-day).
- Look-back window (20 bars) uses the *current* bar set recomputed each bar; the "local maximum" reference moves with the event — an event can fire while the reference level itself has drifted (rolling reference). Behavior is consistent and past-only, but interpret "return to range" relative to a *moving* 20-bar high, not a fixed level.

**Metric-level consistency (shipped example report, h = 10, synthetic data — NOT the user's dataset):**

| ticker | segment | n | pct_cont | pct_reversal | ratio_of_medians | insufficient |
|---|---|---|---|---|---|---|
| GAZP | is | 32 | 0.469 | 0.469 | 0.975 | False |
| GAZP | val | 18 | 0.389 | 0.611 | 0.624 | True |
| GAZP | oos | 20 | 0.500 | 0.500 | 0.730 | True |
| SBER | is | 27 | 0.519 | 0.481 | 1.376 | True |
| SBER | val | 13 | 0.538 | 0.462 | 1.637 | True |
| SBER | oos | 5 | 0.800 | 0.200 | 4.000 | True |

Even on synthetic random-walk data the same *qualitative* pattern the user reports appears: OOS continuation 50–80 %, ratio > 1 for one instrument and < 1 for the other, with **n = 5–20 in most OOS cells** (SBER OOS ratio 4.0 rests on **5** events). This is a direct demonstration that the observed pattern is reproducible by noise under this grid size.

**Assessment of the user's reported OOS observations (50.7–61.4 % continuation; ratio > 1 on 4/5 instruments):**

- Calculation correctness: the formulas producing these numbers are direction-aware and verified (Sections 3–6); segment assignment is chronological (Section 10). So IF the report shows those numbers, they are computed as designed. The numbers themselves: **NOT VERIFIED** (report absent from repository).
- Independence: n is event count with heavy 2-bar clustering expected for this detector; the effective number of independent episodes is materially smaller than n. With ~40+ trading days and OOS = last 20 % ≈ 8–9 trading days, per-instrument OOS n is likely tens of events → Wilson intervals will be wide (e.g. 55 % ± ~15–20 pp), and moving/stationary-block bootstrap CIs wider still.
- Multiple testing: this event/direction is one cell among ≈ hundreds of OOS hypotheses; selecting it *after* seeing results inflates optimism (winner's curse). A 50–61 % range straddles 50 % — consistent with "no information" once dependence and selection are considered.
- Noise/dependence/multiple-testing explanations: all three are sufficient to explain the observation; none can be excluded without the Stage 2.2 machinery (Wilson CIs, moving/stationary-block bootstrap, baseline comparison, FDR control).
- Per task instruction, the detector was NOT tuned and no parameter was changed.

---

## 13. Existing tests: commands, results, coverage

**Exact commands executed** (in the audit clone; cache writes disabled to keep the tree clean):

```
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider --tb=short
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -W error::FutureWarning
git status --porcelain   # after the runs
```

**Exact results:** `74 passed, 0 failed, 0 skipped, 0 errors` (both invocations; the second additionally promotes FutureWarnings to errors — clean). `git status` after the runs: empty (working tree untouched; no `.pytest_cache`, no `__pycache__`).

Per-file counts: config 8, data_loader 10, data_validation 10, event_study 7, features 11, market_events 13, pipeline_end_to_end 5, statistics 10.

**Coverage mapping to risk areas:**

| Risk area | Covered by |
|---|---|
| Event calculations & forward windows | `test_event_study.py` (7 tests, hand-computed MFE/MAE/fwd/time/drawdown/continuation, partial windows, current-bar exclusion) |
| Direction handling | `test_event_study.py::test_down_direction_swaps_mfe_mae`, `test_max_continuation…down`, `test_neutral_event_has_no_mfe_but_both_sides`; `test_statistics.py` continuation branches |
| Horizon completeness | `test_partial_windows_flagged_and_limited`, `test_event_counts_table` |
| Look-ahead prevention | `test_features.py::test_no_lookahead_truncation` (30 columns), `test_market_events.py::test_no_lookahead_in_detectors`, window-alignment unit tests |
| Split boundaries | `test_assign_segments_chronological`, `test_assign_segments_deterministic_under_shuffle` |
| Insufficient sample | `test_horizon_stats_manual_values`, `test_excursion_stats_excludes_partial`, `test_all_segment_insufficient_recomputed_not_averaged` |
| Aggregation | `test_all_segment_aggregates_n`, `test_instrument_isolation_no_pooling`, `test_instrument_comparison_primary_horizon_only` |
| Source immutability | `test_source_files_not_modified` (SHA256 before/after), pipeline e2e tree-hash test |

**Missing test cases (for Stage 2.2 to add — not added in this stage):**

1. Ties in time_to_mfe (two bars attaining the same max) — currently only code-read, not tested.
2. MAE ≤ 0 / zero-MAE groups: `mfe_mae_ratio_median_events` selection behavior and `ratio_of_medians → NaN` guard — untested edge.
3. Exact-zero forward returns' effect on pct_continuation/pct_reversal (strict-inequality semantics).
4. Neutral-event rows: pct_continuation == 0 display semantics (would have caught D2).
5. ALL-row aggregation-order semantics (weighted average of segment medians ≠ pooled median) — would have caught D1.
6. Forward windows crossing IS/Val/OOS boundaries (boundary-buffer behavior untested; currently no exclusion exists — a test would at least pin current behavior).
7. Dependence: no test or instrumentation for overlapping outcome windows (e.g. share of events with an earlier event's window still open).
8. `time_to_mfe` units and 1-based indexing documentation test (trivial but pins the contract).
9. End-to-end reproducibility test that re-derives aggregate CSVs from a persisted per-event outcome table (impossible today — see D3).

---

## 14. Confirmed defects (documented, NOT fixed in this stage)

| ID | Severity | Where | What |
|---|---|---|---|
| **D1** | **Moderate (interpretation)** | `statistics._append_all_segments` (`statistics.py:48-80`), consumed by `instrument_comparison` | In `segment=ALL` rows, median-like columns (`mfe_median`, `mae_median`, `time_to_mfe_median`, quantiles, medians) and `mfe_mae_ratio_of_medians` are **weighted averages of the per-segment values**, not statistics of the pooled event set. Verified numerically on 156/156 shipped rows. Consequently: (a) `ALL.mfe_median` is not the median over all events of the instrument; (b) `ALL.ratio_of_medians` is a weighted average of per-segment ratios, which is neither ratio-of-pooled-medians nor median-of-ratios. `instrument_comparison.csv` is built from ALL rows and inherits this. Count columns and the insufficient flag are correct (summed / recomputed). |
| **D2** | Low (display) | `statistics.horizon_stats:115-121` | `neutral` events report `pct_continuation = 0.0` / `pct_reversal = 0.0` instead of NaN/"not applicable" — 0 % looks like a measured result. |
| **D3** | Moderate (auditability) | `pipeline.run_pipeline` / `reporting.write_reports` | The per-event outcome table (`results["outcomes"]` with all `mfe_h*`, `mae_h*`, `fwd_ret_h*`, `window_complete_*`, segment labels) is **not persisted** to `reports/`. Aggregates cannot be fully re-derived or independently audited from shipped artifacts; `events.csv` contains detection-time context only. Recomputation currently requires re-running the pipeline on the original (user-held) data. |
| **D4** | Low (precision) | `reporting.write_csv` (`float_format='%.6f'`) | CSV rounding to 6 decimals limits independent recomputation: ratio-of-medians recomputed from rounded medians deviates up to ≈1.4e-3 relative (measured). Persist outcomes at full precision or raise float precision in Stage 2.2. |

Nuances (not defects): N1 exact-zero forward returns counted in neither continuation nor reversal; N2 per-event MFE/MAE ratio is conditional on MAE > 0; N3 `horizon_stats` omits empty groups while `excursion_stats` emits them; N4 `time_to_mfe` is in bars (1-based), not minutes; N5 ATR normalization uses the event bar's own TR (inflated ATR on violent bars deflates `mfe_atr`).

## 15. Potential risks requiring further verification

| ID | Risk | Verification needed |
|---|---|---|
| R1 | Forward windows crossing segment boundaries (mechanism confirmed; ≤1.4 % of events at h=20 on the shipped example) | Recompute on `d56379db37a0` once available; decide on a boundary buffer policy in Stage 2.2 |
| R2 | `reports/d56379db37a0` absent from the repository; all user-report numbers (13 event types, 210 insufficient groups, OOS 50.7–61.4 %, ratio > 1 on 4/5) NOT VERIFIED | Add the report (or its CSVs) to the repo, or re-run `export-glm` on the staged dataset |
| R3 | Event clustering/overlap (cooldown-only mitigation; no i.i.d. correction) | Moving/stationary block bootstrap over consecutive trading days, plus effective-sample-size diagnostics; preserve synchronized day blocks across instruments when estimating cross-instrument effects. |
| R4 | Multiple testing across ≈ thousands of group-level looks | FDR gate + Wilson CIs + unconditional baseline comparison in Stage 2.2 |
| R5 | Timezone trust (naive-MSK assumption; validator warns but does not normalize) | Confirm staged dataset is naive MSK; keep tz warnings in review checklist |
| R6 | Trading-calendar gaps (validator reports GAPS but does not model MOEX sessions) | Calendar-aware gap classification before interpreting GAPS as data loss |
| R7 | User environment (Windows, Python/pandas versions) differs from the audit environment | Re-run `pytest` in the user workspace; record versions in `run_metadata` (already auto-captured) |
| R8 | Cross-instrument contemporaneity (same-minute market shocks shared by events of different instruments) | Joint day-blocks or market-factor conditioning if cross-instrument claims are made |

## 16. Files changed by the original audit execution

**The original audit execution changed no source, configuration, test, or data files.** Its isolated clone was clean before and after the test runs; tests were executed with cache writing disabled. All audit scripts and logs from that execution reside outside the repository: `/home/z/my-project/scripts/stage21_*.py`, `/home/z/my-project/stage21/`.

**Editorial correction after publication:** this Markdown audit document was subsequently updated to correct the multiple-testing approximation and make the Stage 2.2 bootstrap design dependence-aware. No Python source, configuration, tests, thresholds, strategy logic, or market data were changed by that correction.

---

## Consolidated classification

**CONFIRMED PASS**
- Metric formulas match their documented definitions (Section 3); every reported aggregate carries its true denominator.
- Direction handling is explicit and correct for up/down (MFE/MAE swap, continuation branch); neutral rows currently emit 0.0 for continuation/reversal instead of an N/A value (D2).
- No look-ahead: truncation and perturbation checks pass (B1–B5); all constructions are past-only; no centered windows / backfilling / negative shifts.
- IS/Val/OOS split is chronological, deterministic, shared across instruments, assigned by event timestamp, no shuffling.
- Insufficient-sample logic: per-group, post-grouping, denominator-consistent, ALL-row flag recomputed from totals.
- Test suite: 74/74 pass in the isolated audit clone; the original audit runs left its working tree clean.

**CONFIRMED DEFECT**
- D1 ALL-row medians/ratios are weighted averages of segment values (interpretation hazard in `instrument_comparison`).
- D2 neutral pct_continuation displayed as 0.0.
- D3 per-event outcomes not exported → aggregates not independently re-derivable from reports.
- D4 CSV 6-decimal precision limits external recomputation (≤ ~1.4e-3 relative).

**POTENTIAL RISK**
- R1 boundary-crossing forward windows; R3 event dependence (no clustering correction); R4 multiple testing (~10³ looks); R5 timezone trust; R6 calendar gaps; R7 environment mismatch; R8 cross-instrument contemporaneity.

**NOT VERIFIED**
- `reports/d56379db37a0` and all its reported numbers (13 event types; 210 insufficient-sample groups; OOS continuation 50.7–61.4 % for the candidate event; ratio > 1 on 4/5 instruments; 9,087 rows/instrument; 45,435 rows; zero validation errors).
- The staged dataset itself (not in the repository) — hence no direct re-computation of any user-data statistic.
- User's local environment versions and Windows-specific behavior.

## Recommendations for Stage 2.2 (design only)

1. Persist `outcomes.csv` (full-precision per-event table incl. segments and completeness flags) — resolves D3/D4 and makes every future audit independently reproducible.
2. Wilson score intervals for all proportions; report them next to every percentage.
3. Moving-block or stationary-block bootstrap over consecutive trading days for CIs on percentages, medians and MFE/MAE ratios. Pre-specify and sensitivity-test block length; preserve synchronized blocks across instruments for joint inference; handle artificial block joins and discard edge outcomes that cross them.
4. Unconditional same-horizon baseline per instrument for continuation/positive shares; report detector minus baseline, not raw percentages.
5. Benjamini–Hochberg FDR (10 %) across OOS hypotheses; treat ALL-row statistics per D1 (prefer pooled recomputation once D3 is fixed).
6. Fix display semantics D1/D2 in code (one small, well-tested change each) — explicitly deferred to a later coding stage per this stage's READ-ONLY constraint.
7. Re-run this audit's checks against `d56379db37a0` when the report/data are available in the repository, closing the NOT-VERIFIED items.

---

*This audit assesses the statistical foundation, not any market pattern. Nothing here states or implies that any event type, direction, or instrument exhibits a profitable or statistically significant regularity.*
