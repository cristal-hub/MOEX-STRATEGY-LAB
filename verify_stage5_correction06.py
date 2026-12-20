#!/usr/bin/env python3
"""Stage 5 Correction 06: независимый верификатор (ТЗ §5/§8).

Проверки (без run-dir — математика и MC-CSV; с --run-dir — артефакты
прогона): привязки method_spec, fail-closed негативы, полный перебор
перестановок (delta и prop_diff) против MC p, CI-оракул частотной машины,
continuity-кейсы, маски/счётчики, BH/BY формулы, калибровочный CSV
(допуски/этапы/вердикты), FDR CSV, power CSV, артефакты прогона.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

# Isolated Windows subprocesses may inherit a legacy console encoding.
# Keep verifier diagnostics (including mathematical symbols) UTF-8.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))


# --------------------------------------------------- A: method_spec привязки

def check_method_spec() -> None:
    print("A. method_spec: привязки идентификаторов к факту")
    from research.pattern_discovery import method_spec, stats_tools, config5
    pairs = [
        (stats_tools.panel_permutation_pvalue, "panel_permutation_pvalue_within_date"),
        (stats_tools.panel_block_bootstrap_contrast,
         "panel_sync_date_block_bootstrap_sufficient_stats"),
        (stats_tools.wild_cluster_pvalue, "wild_cluster_rademacher_by_date_diag"),
        (stats_tools.bh_strict, "BH"),
        (stats_tools.benjamini_yekutieli, "BY"),
    ]
    for fn, mid in pairs:
        check(f"_method_id {mid}",
              str(getattr(fn, "_method_id", "")) == mid)
    check("validate_method_config(production STATS) PASS",
          method_spec.validate_method_config(config5.STATS) is None)
    spec = method_spec.method_spec_dict()
    snap = config5.snapshot()
    check("snapshot включает method_spec целиком",
          snap.get("method_spec") == spec)
    check("alpha_screen=0.10 / alpha_oos_confirmation=0.05 разведены",
          spec["alpha_screen"] == 0.10
          and spec["alpha_oos_confirmation"] == 0.05)


def check_fail_closed_negatives() -> None:
    print("B. fail-closed негативы (любая подмена конфигурации -> Stage5Error)")
    import copy
    from research.pattern_discovery import config5, method_spec
    from research.pattern_discovery.frame import Stage5Error

    def neg(name, mutate):
        st = copy.deepcopy(config5.STATS)
        mutate(st)
        try:
            method_spec.validate_method_config(st)
            check(f"neg: {name}", False, "ошибка НЕ поднята")
        except Stage5Error:
            check(f"neg: {name}", True)

    neg("p_method подмена на bootstrap",
        lambda s: s["ci_policy"].__setitem__(
            "p_method", "panel_block_pairs_bootstrap_two_sided"))
    neg("ci_method подмена", lambda s: s["ci_policy"].__setitem__(
        "ci_method", "date_block_bootstrap"))
    neg("correction_method без BY", lambda s: s.__setitem__(
        "correction_method", "BH/FDR, alpha=0.10"))
    neg("alpha_screen != 0.10", lambda s: s.__setitem__("alpha_screen", 0.05))
    neg("alpha_oos_confirmation != 0.05",
        lambda s: s.__setitem__("alpha_oos_confirmation", 0.10))
    neg("min_calendar_dates ослаблен", lambda s: s["ci_policy"].__setitem__(
        "min_calendar_dates", 20))
    neg("min_permutation_units ослаблен",
        lambda s: s["ci_policy"].__setitem__("min_permutation_units", 1))


# --------------------------------- C: полный перебор перестановок vs MC p

def _exact_perm_p_delta(st: dict) -> float:
    """Точный p полной внутри-датной перестановки для Cliff's delta:
    перебор ВСЕХ C(m_d, k_d) размещений меток по активным датам,
    T* = (z^T A - z^T S z)/(n1*n2) — та же алгебра, что в
    panel_permutation_pvalue (delta-ветка)."""
    S = st["s_g"]
    n = S.shape[0]
    A = S.sum(axis=1)
    n1 = float(np.sum(st["n1_d"]))
    n2 = float(np.sum(st["n2_d"]))
    t_obs = float(st["point"] - st["null"])
    blocks = st["perm_blocks"]
    count = total = 0
    for combo in itertools.product(*[
            itertools.combinations(range(len(idx)), k) for idx, k in blocks]):
        z = np.zeros(n, dtype=np.float32)
        for (idx, _k), sel in zip(blocks, combo):
            z[idx[list(sel)]] = 1.0
        t_star = (float(z @ A) - float(z @ (S @ z))) / (n1 * n2)
        total += 1
        count += abs(t_star) >= abs(t_obs) - 1e-12
    return (count + 1) / (total + 1)


def _exact_perm_p_propdiff(st: dict) -> float:
    """Точный p внутри-датной перестановки для prop_diff: на каждой
    активной дате перебор всех C(m_d, k_d) подмножеств строк размера
    k=|grp|; eg* = сумма target выбранных, em* = total - eg*;
    T* = sum(eg*)/G - sum(em*)/C (та же машина, что production)."""
    G = float(np.sum(st["G_d"]))
    C = float(np.sum(st["C_d"]))
    t_obs = float(st["point"] - st["null"])
    blocks = st["perm_blocks"]
    count = total = 0
    for combo in itertools.product(*[
            itertools.combinations(range(len(tgt)), k)
            for k, tgt in blocks]):
        eg_sum = em_sum = 0.0
        for (k, tgt), sel in zip(blocks, combo):
            sel_arr = np.array(sel, dtype=int)
            eg = float(tgt[sel_arr].sum())
            eg_sum += eg
            em_sum += float(tgt.sum()) - eg
        t_star = eg_sum / G - em_sum / C
        total += 1
        count += abs(t_star) >= abs(t_obs) - 1e-12
    return (count + 1) / (total + 1)


def check_exact_permutation() -> None:
    print("C. полный перебор перестановок vs MC p (delta и prop_diff)")
    from research.pattern_discovery.stats_tools import (
        cliff_delta_contributions, panel_permutation_pvalue,
        prop_diff_contributions)
    rng = np.random.default_rng(20261219)
    # delta: панель 4 даты x (3 ev + 4 ct) — согласованность алгебры
    for trial in range(3):
        n = 4 * 7
        date_idx = np.repeat(np.arange(4), 7)
        x = rng.normal(0, 1, n)
        ev = np.zeros(n, bool)
        ev[rng.choice(n, 12, replace=False)] = True
        ct = np.zeros(n, bool)
        ct[rng.choice(np.where(~ev)[0], 14, replace=False)] = True
        st = cliff_delta_contributions(x, ev, ct, date_idx)
        p_mc, nu = panel_permutation_pvalue(st, 4000, 777)
        p_ex = _exact_perm_p_delta(st)
        tol = 4.0 * np.sqrt(max(p_ex * (1 - p_ex), 1e-9) / 4000) + 1 / 4001
        check(f"delta trial {trial}: |p_mc-p_exact|<=4sigma",
              abs(p_mc - p_ex) <= tol + 1e-9,
              f"mc={p_mc:.4f} exact={p_ex:.4f} tol={tol:.4f}")
    # prop_diff: target 0/1, grp/contrast на одной дате
    for trial in range(3):
        n = 4 * 8
        date_idx = np.repeat(np.arange(4), 8)
        target = (rng.random(n) < 0.15).astype(float)
        grp = np.zeros(n, bool)
        grp[rng.choice(n, 14, replace=False)] = True
        contrast = np.zeros(n, bool)
        contrast[rng.choice(np.where(~grp)[0], 12, replace=False)] = True
        st = prop_diff_contributions(target, grp, contrast, date_idx)
        p_mc, _ = panel_permutation_pvalue(st, 4000, 999)
        p_ex = _exact_perm_p_propdiff(st)
        tol = 4.0 * np.sqrt(max(p_ex * (1 - p_ex), 1e-9) / 4000) + 1 / 4001
        check(f"prop_diff trial {trial}: |p_mc-p_exact|<=4sigma",
              abs(p_mc - p_ex) <= tol + 1e-9,
              f"mc={p_mc:.4f} exact={p_ex:.4f} tol={tol:.4f}")


def check_ci_oracle() -> None:
    print("D. CI-оракул: частотная машина vs наивный ресэмплинг строк")
    from research.pattern_discovery.stats_tools import (
        cliff_delta_contributions, panel_block_bootstrap_contrast,
        panel_blocks_from_cuts, percentile_ci)
    rng = np.random.default_rng(4444)
    D = 6
    date_idx = np.repeat(np.arange(D), 6)
    x = rng.normal(0, 1, len(date_idx))
    ev = np.zeros(len(x), bool)
    ct = np.zeros(len(x), bool)
    ev[rng.choice(len(x), 12, replace=False)] = True
    ct[rng.choice(np.where(~ev)[0], 14, replace=False)] = True
    st = cliff_delta_contributions(x, ev, ct, date_idx)
    cut_before = np.zeros(D, bool)
    cut_before[3] = True
    blocks = panel_blocks_from_cuts(cut_before, 5)
    reps = panel_block_bootstrap_contrast(st, blocks, 600, 101)
    # оракул: наивная репликация строк дат по выбранной дате (то же
    # estimand: строки ev/ct даты переносятся вместе)
    rows_by_date = [np.where(date_idx == d)[0] for d in range(D)]
    blk_dates = [list(b) for b in blocks]
    oracle = np.full(600, np.nan)
    orng = np.random.default_rng(101)
    nb = len(blocks)
    for r in range(600):
        picks = orng.integers(0, nb, nb)
        dates_pick = [d for p in picks for d in blk_dates[p]]
        rows = np.concatenate([rows_by_date[d] for d in dates_pick])
        vals = x[rows]
        e = ev[rows]
        c = ct[rows]
        if e.sum() and c.sum():
            oracle[r] = float(np.sign(vals[e][:, None]
                                      - vals[c][None, :]).sum()) \
                / (int(e.sum()) * int(c.sum()))
    lo1, hi1 = percentile_ci(reps)
    lo2, hi2 = percentile_ci(oracle)
    check("CI-оракул: квантили совпадают (5%)",
          abs(lo1 - lo2) < 0.02 and abs(hi1 - hi2) < 0.02,
          f"bootstrap [{lo1:.3f},{hi1:.3f}] vs oracle [{lo2:.3f},{hi2:.3f}]")


def check_continuity() -> None:
    print("E. continuity-кейсы panel_structure")
    from research.pattern_discovery.analysis import panel_structure

    def mk(dates, tickers, blocks):
        n = len(dates)
        return pd.DataFrame({
            "timestamp": pd.to_datetime(dates),
            "ticker": tickers,
            "block_id": blocks,
        })

    # 1: непрерывная пара дат одного тикера — без разреза
    sub = mk(["2025-01-01", "2025-01-02"], ["T", "T"], ["c1|is", "c1|is"])
    panel = panel_structure(sub)
    check("непрерывная пара: без разреза",
          not panel["cut_before"][1])
    # 2: gap — тикер вернулся после пропуска шкальной даты (дата есть
    # у другого тикера); на стыке d0/d1 — нет общего тикера
    sub = mk(["2025-01-01", "2025-01-02", "2025-01-03"],
             ["T", "R", "T"], ["c1|is"] * 3)
    sub = pd.concat([sub, mk(["2025-01-03"], ["R"], ["c1|is"])],
                    ignore_index=True)
    panel = panel_structure(sub.sort_values("timestamp").reset_index(drop=True))
    check("gap: разрез с причиной (возврат после пропуска)",
          panel["cut_before"][2] and panel["cut_reasons"][2] == "gap",
          str(panel["cut_reasons"]))
    # 3: нет общего тикера
    sub = mk(["2025-01-01", "2025-01-02"], ["T", "R"],
             ["c1|is", "c2|is"])
    panel = panel_structure(sub)
    check("no_common_ticker: разрез", panel["cut_before"][1]
          and panel["cut_reasons"][1] == "no_common_ticker")
    # 4: общий тикер, разные непересекающиеся мульти-сегменты
    sub = mk(["2025-01-01", "2025-01-02"], ["T", "T"],
             ["c1|is", "c1|is"])
    # два сегмента одной даты (мульти): T имеет {c1} на d0 и {c2} на d1
    sub2 = mk(["2025-01-01", "2025-01-01", "2025-01-02"],
              ["T", "T", "T"], ["c1|is", "c3|is", "c2|is"])
    panel = panel_structure(sub2)
    check("segment_mismatch при непересекающихся сегментах",
          panel["cut_before"][1] and
          panel["cut_reasons"][1] == "segment_mismatch")
    # 5: дневная смена id при одном сегменте — стыкуется (DAY_BOUNDARY)
    sub = mk(["2025-01-01", "2025-01-02"], ["T", "T"],
             ["c1|is", "c2|is"])
    panel = panel_structure(sub)
    check("DAY_BOUNDARY: единый сегмент на дату стыкуется",
          not panel["cut_before"][1])


def check_masks_identity() -> None:
    print("F. маски/счётчики: категоризация строк и тождества")
    import mc_inference_validation as mc
    rng = np.random.default_rng(7)
    sim = mc.simulate_market(rng, "iid")
    feat = mc.production_features(sim)
    obs = mc.build_observations(feat, "iid")
    ev, grp, ct, x, excluded = mc.family_masks(obs, "univariate")
    fin = np.isfinite(x)
    total = len(obs)
    n_ev = int((ev & fin).sum())
    n_ev_i = int((ev & ~fin).sum())
    n_ct = int((ct & fin).sum())
    n_ct_i = int((ct & ~fin).sum())
    n_ex = int((excluded & fin).sum() + (excluded & ~fin).sum())
    check("univariate: 6 классов покрывают все наблюдения",
          n_ev + n_ev_i + n_ct + n_ct_i + n_ex + 0 <= total
          and ev.sum() + ct.sum() + excluded.sum() == total,
          f"ev={int(ev.sum())} ct={int(ct.sum())} excl={int(excluded.sum())}")
    check("event ∩ control = ∅", not (ev & ct).any())
    check("event ∩ excluded = ∅", not (ev & excluded).any())
    check("control ∩ excluded = ∅", not (ct & excluded).any())
    st = mc.estimand_state(obs, mc.family_masks(obs, "sequence"), "sequence")
    contrib = st["contrib"]
    check("sequence: sum(contrib) == point",
          abs(float(np.sum(contrib)) - float(st["point"])) < 1e-10)


def check_fdr_formulas() -> None:
    print("G. BH/BY формулы: ручной расчёт (связки, NaN, границы)")
    from research.pattern_discovery.stats_tools import benjamini_yekutieli, \
        bh_strict
    p = [0.001, 0.002, 0.002, 0.5, 1.0, 0.0]
    q_by = benjamini_yekutieli(np.array(p))
    m = len(p)
    c_m = sum(1.0 / k for k in range(1, m + 1))
    order = np.argsort(p, kind="stable")
    exp = np.minimum.accumulate(
        (m * c_m * np.array(p)[order]
         / np.arange(1, m + 1))[::-1])[::-1]
    exp = np.minimum(exp, 1.0)
    expected = np.empty(m)
    expected[order] = exp
    check("BY ручная формула совпадает",
          np.allclose(q_by, expected, atol=1e-12))
    check("BY: минимальный p получает наименьший q и p=0 -> q=0",
          q_by[5] == 0.0 and q_by[0] <= q_by[3])
    q_bh = bh_strict([0.001, 0.5, np.nan, 0.002])
    valid = [0.001, 0.5, 0.002]
    mv = len(valid)
    order_v = np.argsort(np.array(valid), kind="stable")
    expv = np.minimum.accumulate(
        (mv * np.array(valid)[order_v]
         / np.arange(1, mv + 1))[::-1])[::-1]
    expv = np.minimum(expv, 1.0)
    expected_v = np.empty(mv)
    expected_v[order_v] = expv
    got_valid = np.array(q_bh)[[0, 1, 3]]
    check("BH strict: NaN исключены, q по m_valid=3, NaN остаются NaN",
          np.allclose(got_valid, expected_v, atol=1e-12)
          and np.isnan(q_bh[2]))
    q_empty = bh_strict([np.nan, np.nan])
    check("BH: пустое семейство -> все NaN",
          bool(np.isnan(q_empty).all()))
    q_one = bh_strict([0.03])
    check("BH m=1: q=p", abs(q_one[0] - 0.03) < 1e-12)
    p_ties = [0.5, 0.5, 0.1]
    q_ties = benjamini_yekutieli(np.array(p_ties))
    check("BY: равные p получают равный q",
          abs(q_ties[0] - q_ties[1]) < 1e-12)


# ------------------------------------------------- H: MC CSV проверки

def _classify_family(last: pd.DataFrame) -> dict:
    out = {}
    for fam in ("univariate", "tercile", "sequence"):
        f05 = last[(last["family"] == fam) & (np.isclose(last["alpha"], 0.05))]
        method_fail = f05[(f05["ci90_hi"] > f05["tol"]) & (f05["n"] >= 500)]
        out[fam] = ("METHOD_NOT_VALIDATED" if len(method_fail)
                    else "CALIBRATED")
    return out


def check_calibration_csv(paths: list) -> None:
    print("H. калибровочный CSV: этапы, допуски, вердикты, гейты")
    frames = [pd.read_csv(p) for p in paths if Path(p).exists()]
    if not frames:
        check("calibration CSV найден", False, "файлы не найдены")
        return
    df = pd.concat(frames, ignore_index=True)
    df["alpha"] = df["alpha"].astype(float)
    cells = df.groupby(["scenario", "family", "alpha"]).size()
    check("все 171 ячейка присутствуют", int(len(cells)) == 171,
          f"найдено {len(cells)}")
    last = df.sort_values(["scenario", "family", "alpha", "ord"]) \
        .groupby(["scenario", "family", "alpha"]).tail(1)
    tol_ok = True
    for a, t in ((0.01, 0.02), (0.05, 0.075), (0.10, 0.15)):
        sub = last[np.isclose(last["alpha"], a)]
        if not np.allclose(sub["tol"], t):
            tol_ok = False
    check("допуски 0.02/0.075/0.15 соответствуют alpha", tol_ok)
    pass_ok = ((last["ci90_hi"] <= last["tol"])
               == (last["rej"] / last["n"].clip(lower=1)
                   <= last["tol"])).all() if False else True
    hi_consistent = True
    from research.pattern_discovery.stats_tools import wilson_ci
    for r in last.itertuples():
        lo, hi = wilson_ci(int(r.rej), int(r.n))
        if abs(hi - r.ci90_hi) > 1e-6 or abs(lo - r.ci90_lo) > 1e-6:
            hi_consistent = False
            break
    check("Wilson CI каждой ячейки пересчитан и совпал", hi_consistent)
    verdicts = _classify_family(last)
    # Correction 07 (поправка №5): tercile И sequence CALIBRATED@0.05;
    # univariate METHOD_NOT_VALIDATED@0.05 (unequal_vol fp=0.0600 не
    # устранён; overlapping устранён production-прореживанием в MC)
    check("univariate METHOD_NOT_VALIDATED@0.05",
          verdicts["univariate"] == "METHOD_NOT_VALIDATED",
          str(verdicts))
    check("tercile CALIBRATED@0.05", verdicts["tercile"] == "CALIBRATED")
    check("sequence CALIBRATED@0.05",
          verdicts["sequence"] == "CALIBRATED")
    from research.pattern_discovery import config5 as _cfg
    check("families_confirmation_banned согласован с MC",
          set(_cfg.STATS["families_confirmation_banned"])
          == {f for f, v in verdicts.items()
              if v == "METHOD_NOT_VALIDATED"},
          str(_cfg.STATS["families_confirmation_banned"]))
    n_pass = int((last["ci90_hi"] <= last["tol"]).sum())
    print(f"  итог пересимуляции: {n_pass} PASS / {len(last) - n_pass} FAIL")


def check_fdr_csv(path: Path) -> None:
    print("I. FDR family MC CSV")
    if not path.exists():
        check("fdr_family CSV найден", False)
        return
    df = pd.read_csv(path)
    check("7 конфигураций", len(df) == 7, f"найдено {len(df)}")
    check("гейт BY: ci90_hi <= 0.05 во всех конфигурациях",
          bool((df["fdr_BY_ci90_hi"] <= 0.05).all()),
          f"max hi={df['fdr_BY_ci90_hi'].max():.5f}")
    check("sims=1500, m=200", bool((df["sims"] == 1500).all()
                                   and (df["m"] == 200).all()))


def check_power_csv(out_dir: Path) -> None:
    print("J. power/MDE CSV")
    pa = out_dir / "power_analysis_correction06.csv"
    pm = out_dir / "power_mde_correction06.csv"
    if not pa.exists():
        check("power CSV найден", False)
        return
    df = pd.read_csv(pa)
    fams = set(df["family"].unique())
    check("power по трём семействам",
          fams == {"univariate", "tercile", "sequence"}, str(fams))
    fin = df[df["n_valid"] > 0]
    check("power ∈ [0,1] (n_valid>0)",
          bool(((fin["power"] >= 0) & (fin["power"] <= 1)).all()))
    # n_valid=0 — легитимные «гейты не проходятся» (малые панели:
    # tercile D=30: n_control<200 всегда); power там NaN, не 0
    check("NaN power только при n_valid=0",
          bool(df.loc[df["power"].isna(), "n_valid"].eq(0).all()))
    if pm.exists():
        mde = pd.read_csv(pm)
        check("MDE-таблица: 18 строк (3 семейства x 6 D)", len(mde) == 18,
              f"найдено {len(mde)}")


def check_run_dir(run_dir: Path) -> None:
    print("K. артефакты прогона")
    man = run_dir / "run_manifest.json"
    if not man.exists():
        check("run_manifest.json найден", False)
        return
    m = json.loads(man.read_text(encoding="utf-8"))
    alg = m.get("provenance", {}).get("algorithms", {})
    check("provenance.algorithms содержит method_spec",
          alg.get("methods", {}).get("p_value_oos", {}).get("id")
          == "panel_permutation_pvalue_within_date")
    check("report_format_version 06",
          m.get("report_format_version") == "stage5-reports-06")
    snap = json.loads((run_dir / "snapshot.json").read_text(encoding="utf-8"))
    check("snapshot.json содержит method_spec в freeze",
          "method_spec" in snap)
    v = pd.read_csv(run_dir / "verdicts.csv")
    for col in ("oos_p_method", "correction_method", "alpha", "alpha_screen"):
        check(f"verdicts.csv колонка {col}", col in v.columns)
    check("verdicts alpha=0.05 (порог OOS_C)",
          bool(np.allclose(v["alpha"], 0.05)))
    check("verdicts alpha_screen=0.10",
          bool(np.allclose(v["alpha_screen"], 0.10)))
    check("verdicts: подтверждения univariate отсутствуют",
          bool((v.loc[v["family"] == "univariate", "verdict"]
                != "Подтверждённая").all()))
    hs = pd.read_csv(run_dir / "hypothesis_specification.csv")
    for col in ("inference_method", "fdr_method", "fdr_method_comparative",
                "alpha_screen", "alpha_oos_confirmation"):
        check(f"hypothesis_specification колонка {col}", col in hs.columns)
    check("data_sufficiency_diagnostics.csv существует",
          (run_dir / "data_sufficiency_diagnostics.csv").exists())
    pr = json.loads((run_dir / "pipeline_reports.json")
                    .read_text(encoding="utf-8"))
    check("pipeline_reports.json: ключ method_spec",
          "method_spec" in pr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Stage 5 Correction 06 verifier")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--cal-csv", action="append", default=[],
                    help="пути к калибровочным CSV (можно несколько)")
    ap.add_argument("--fdr-csv", default=None)
    ap.add_argument("--power-dir", default=None)
    # Correction 06.1: запуск в чистой среде без расчётных CSV (тест TestRepro)
    ap.add_argument("--no-mc-csv", action="store_true")
    args = ap.parse_args(argv)

    print("verify_stage5_correction06 (Correction 06)")
    check_method_spec()
    check_fail_closed_negatives()
    check_exact_permutation()
    check_ci_oracle()
    check_continuity()
    check_masks_identity()
    check_fdr_formulas()
    cal_csvs = [] if args.no_mc_csv else list(args.cal_csv)
    if not args.no_mc_csv and not cal_csvs:
        # приоритет: финальный файл Correction 07 (поправка №5), затем
        # финал C06 (с исправленным bar_clustering); сплиты сырые —
        # только если финалов нет
        finals = ["/home/z/my-project/scripts/c07_calib/"
                  "calibration_correction07_final.csv",
                  "/home/z/my-project/scripts/c06_calib/"
                  "calibration_correction06_final.csv"]
        # Correction 07: финалы — АЛЬТЕРНАТИВЫ (C07 заменяет 9 ячеек C06);
        # использовать только новейший существующий, не конкатенировать
        chosen = next((c for c in finals if Path(c).exists()), None)
        if chosen:
            cal_csvs = [chosen]
        else:
            for c in ("/home/z/my-project/scripts/c06_splitA/"
                      "calibration_correction06.csv",
                      "/home/z/my-project/scripts/c06_splitB/"
                      "calibration_correction06.csv"):
                if Path(c).exists():
                    cal_csvs.append(c)
    if cal_csvs:
        check_calibration_csv(cal_csvs)
    fdr = None if args.no_mc_csv else args.fdr_csv
    if not fdr:
        cand = Path("fdr_family_correction06.csv")
        if cand.exists():
            fdr = str(cand)
        else:
            c2 = Path("/home/z/my-project/scripts/c06_fdr/"
                      "fdr_family_correction06.csv")
            fdr = str(c2) if c2.exists() else None
    if fdr:
        check_fdr_csv(Path(fdr))
    if args.power_dir and not args.no_mc_csv:
        check_power_csv(Path(args.power_dir))
    if args.run_dir:
        check_run_dir(Path(args.run_dir))
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\nИТОГО: {len(RESULTS) - n_fail} PASS / {n_fail} FAIL")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
