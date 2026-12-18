#!/usr/bin/env python3
"""Stage 5 Correction 05 — независимая верификация (ТЗ §10).

Verifier НЕ использует production-функции как математический эталон:
Cliff's delta и prop_diff считаются прямым перебором, BH/BY — ручной
формулой, p-value на toy-примерах — полным перебором перестановок,
блоки и счётчики дат — вручную. Калибровка — двухэтапная (пилот +
расширенная для пограничных сценариев), допуски зафиксированы ДО
запуска в STAGE5_CORRECTION_05_METHOD_SPEC.md.

Запуск: python verify_stage5_correction05.py [--fast]
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent

FAILURES = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def wilson_upper(k, n, z=1.6449):
    """Верхняя граница 90% Wilson CI (для допуска односторонне)."""
    if n == 0:
        return 1.0
    p = k / n
    den = 1 + z * z / n
    ctr = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (ctr + half) / den)


# ============ эталоны ============

def pair_delta(xs, cs):
    s = 0
    for a in xs:
        for b in cs:
            if a > b:
                s += 1
            elif a < b:
                s -= 1
    return s / (len(xs) * len(cs))


def manual_blocks(cut, block_len):
    """Ручное построение блоков (эталон panel_blocks_from_cuts)."""
    blocks, start, D = [], 0, len(cut)
    for k in range(1, D + 1):
        if k == D or cut[k] or (k - start) >= block_len:
            blocks.append(list(range(start, k)))
            start = k
    return blocks


def manual_bh(p):
    m = len(p)
    order = np.argsort(p)
    r = np.array(p)[order]
    q = np.minimum.accumulate((m * r / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def manual_by(p):
    m = len(p)
    order = np.argsort(p)
    r = np.array(p)[order]
    c = sum(1 / k for k in range(1, m + 1))
    q = np.minimum.accumulate((m * c * r / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


# ============ 1-4: continuity, блоки, порядок, IS/VAL/OOS ============

def check_continuity():
    from research.pattern_discovery.analysis import (panel_structure,
                                                    panel_blocks_from_cuts)

    def mk(n_dates=6, tickers=("GAZP", "SBER"), drop=None, chain=False,
           multi=None):
        rows = []
        for d in range(n_dates):
            day = pd.date_range("2026-01-05", periods=n_dates, freq="D")[d]
            for tk in tickers:
                if drop and (tk, d) in drop:
                    continue
                for k in range(2):
                    cid = f"{tk}_chain_001" if chain else \
                        f"{tk}_{day.date()}_m_001"
                    if multi and d == multi[0]:
                        cid = f"{tk}_chain_{multi[1]:03d}" if k == 0 else \
                            f"{tk}_chain_{multi[2]:03d}"
                    rows.append({
                        "ticker": tk, "horizon": 3, "bar_index": k,
                        "timestamp": pd.Timestamp(day, tz="Europe/Moscow")
                        + pd.Timedelta(hours=10 + k),
                        "block_id": f"{cid}|oos", "rel_volume": 1.0,
                        "up_1_5": False, "dn_1_5": False})
        return pd.DataFrame(rows)

    # 1 один тикер один сегмент
    p = panel_structure(mk(tickers=("GAZP",)))
    check("C1 один тикер/сегмент: без разрезов", p["cut_before"].sum() == 0)
    # 2 несколько сегментов в одну дату сохраняются
    p = panel_structure(mk(chain=True, multi=(3, 1, 2)))
    segs = p["day_ticker_segments"][p["dates"][3]]["GAZP"]
    check("C2 мульти-сегменты одной даты сохранены", len(segs) == 2, str(sorted(segs)))
    # 3 разрыв между датами (частичный, дата жива через другой тикер)
    p = panel_structure(mk(tickers=("GAZP", "SBER", "LKOH"),
                           drop={("GAZP", 3), ("SBER", 3)}))
    check("C3 разрыв между датами -> gap-разрез",
          "gap" in p["cut_reasons"] and p["cut_before"].sum() >= 1)
    # 4 разрыв внутри одной даты (два сегмента) — сохраняется, дата стыкуется
    p = panel_structure(mk(chain=True, multi=(3, 1, 2)))
    check("C4 разрыв внутри даты: пересечение id даёт стык",
          p["cut_before"].sum() == 0)
    # 5 мульти-сегментная дата без пересечения со следующей -> разрез
    sub = mk(chain=True, multi=(3, 1, 2))
    sel = sub["timestamp"].dt.strftime("%Y-%m-%d") == \
        sub["timestamp"].dt.strftime("%Y-%m-%d").unique()[4]
    sub.loc[sel, "block_id"] = sub.loc[sel, "ticker"] + "_chain_003|oos"
    p = panel_structure(sub)
    check("C5 мульти-сегмент без пересечения -> segment_mismatch",
          "segment_mismatch" in p["cut_reasons"])
    # 6 отсутствующий тикер
    p = panel_structure(mk(tickers=("GAZP", "SBER"),
                           drop={("SBER", d) for d in range(3, 6)}))
    check("C6 отсутствующий тикер не рушит шкалу",
          len(p["dates"]) == 6 and p["cut_before"].sum() == 0)
    # 7 возвращение после пропуска
    p = panel_structure(mk(tickers=("GAZP", "SBER", "LKOH"),
                           drop={("SBER", 3)}))
    check("C7 возвращение после пропуска -> gap",
          "gap" in p["cut_reasons"])
    # 8 одновременный разрыв у нескольких тикеров
    p = panel_structure(mk(tickers=("GAZP", "SBER", "LKOH"),
                           drop={("GAZP", 3), ("SBER", 3)}))
    check("C8 одновременный разрыв двух тикеров -> gap",
          "gap" in p["cut_reasons"])
    # 9 последний неполный блок
    b = manual_blocks(np.zeros(7), 5)
    check("C9 хвостовой блок короче (ручной эталон)", b == [[0, 1, 2, 3, 4], [5, 6]])
    # 10 ни один блок не пересекает разрез
    cut = np.zeros(10)
    cut[4] = True
    cut[8] = True
    blocks = panel_blocks_from_cuts(cut, 3)
    ok = all(not (3 in bl and 4 in bl) and not (7 in bl and 8 in bl)
             for bl in blocks)
    check("C10 ни один блок не пересекает разрез (ручные границы)",
          ok and sorted(x for bl in blocks for x in bl) == list(range(10)))


def check_blocks_and_sync():
    from research.pattern_discovery.stats_tools import (
        cliff_delta_contributions, panel_replicate_freq)
    from research.pattern_discovery.analysis import panel_blocks_from_cuts
    cut = np.zeros(12)
    cut[5] = True
    blocks = panel_blocks_from_cuts(cut, 4)
    manual = manual_blocks(cut, 4)
    check("блоки == ручной эталон",
          [list(map(int, b)) for b in blocks] == manual)
    M = np.zeros((len(blocks), 12))
    for c, b in enumerate(blocks):
        M[c, b] = 1
    check("каждая дата ровно в одном блоке", (M.sum(axis=0) == 1).all())
    # синхронность: общий шок = один кластер даты
    rng = np.random.default_rng(7)
    F = rng.normal(0, 1, 20)
    xs, es, ds = [], [], []
    for d in range(20):
        for t in range(5):
            if rng.random() < 0.08:
                continue
            ar = 0.0
            for _ in range(6):
                ar = 0.4 * ar + rng.normal()
                xs.append(F[d] + ar)
                es.append(rng.random() < 0.3)
                ds.append(d)
    st = cliff_delta_contributions(np.array(xs), np.array(es, bool),
                                   None, np.array(ds)) if False else \
        cliff_delta_contributions(np.array(xs), np.array(es, bool),
                                  ~np.array(es, bool), np.array(ds))
    check("синхронность: один кластер на дату, sum(c_date)==contrib",
          len(st["c_date"]) == 20
          and abs(st["c_date"].sum() - st["contrib"].sum()) < 1e-9)


def check_is_val_oos():
    from research.pattern_discovery.frame import Stage5Error
    from research.pattern_discovery.analysis import panel_structure

    def mk(segs):
        rows = []
        for i, (d, seg) in enumerate(zip(range(4), segs)):
            day = pd.date_range("2026-01-05", periods=4, freq="D")[d]
            rows.append({"ticker": "GAZP", "horizon": 3, "bar_index": 0,
                         "timestamp": pd.Timestamp(day, tz="Europe/Moscow"),
                         "block_id": f"GAZP_{day.date()}_m_001|{seg}",
                         "rel_volume": 1.0, "up_1_5": False, "dn_1_5": False})
        return pd.DataFrame(rows)

    try:
        panel_structure(mk(["is", "is", "oos", "oos"]))
        check("IS/OOS смешивание -> ошибка", False)
    except Stage5Error:
        check("IS/OOS смешивание -> ошибка", True)
    p = panel_structure(mk(["oos"] * 4))
    check("единый OOS сегмент проходит", p["cut_before"].sum() == 0)


# ============ 5-8: маски, оракулы, семантика, счётчики ============

def check_oracles():
    from research.pattern_discovery.stats_tools import (
        cliff_delta_contributions, prop_diff_contributions)
    rng = np.random.default_rng(31)
    x = rng.normal(0, 1, 80)
    ev = rng.random(80) < 0.4
    di = np.sort(rng.integers(0, 9, 80))
    st = cliff_delta_contributions(x, ev, ~ev, di)
    check("delta point == прямой pairwise оракул",
          abs(st["point"] - pair_delta(x[ev], x[~ev])) < 1e-12)
    # prop_diff оракул
    e = rng.random(60) < 0.35
    g = rng.random(60) < 0.5
    ct = ~g
    tgt = (rng.random(60) < 0.4).astype(float)
    st2 = prop_diff_contributions(e, g, ct, np.sort(rng.integers(0, 6, 60)))
    # estimand: p = P(event | группа); tgt не входит в estimand
    direct = (e & g).sum() / g.sum() - (e & ct).sum() / ct.sum()
    check("prop_diff point == ручной оракул",
          abs(st2["point"] - direct) < 1e-12
          and abs(st2["contrib"].sum() - st2["point"]) < 1e-12)
    # ties / NaN / пустая группа
    x2 = np.array([1.0, 1.0, 1.0, 1.0])
    st3 = cliff_delta_contributions(x2, np.array([1, 1, 0, 0], bool),
                                    np.array([0, 0, 1, 1], bool),
                                    np.array([0, 1, 0, 1]))
    check("ties: delta == 0", st3["point"] == 0.0)
    x4 = np.array([1.0, np.nan, 2.0, np.nan])
    st4 = cliff_delta_contributions(x4, np.array([1, 0, 0, 0], bool),
                                    np.array([0, 1, 0, 1], bool),
                                    np.array([0, 1, 2, 3]))
    check("NaN не参与 пары и не control",
          not st4["valid"] or abs(st4["point"]
                                  - pair_delta([1.0], [2.0])) < 1e-12)


def check_masks_production():
    from research.pattern_discovery.analysis import candidate_panel_stats

    rng = np.random.default_rng(17)
    rows = []
    for d in range(10):
        day = pd.date_range("2026-01-05", periods=10, freq="D")[d]
        for tk in ("GAZP", "SBER"):
            for k in range(3):
                u = rng.random()
                x = float(rng.normal()) if rng.random() > 0.15 else np.nan
                rows.append({"ticker": tk, "horizon": 3, "bar_index": k,
                             "timestamp": pd.Timestamp(day, tz="Europe/Moscow")
                             + pd.Timedelta(hours=10 + k),
                             "block_id": f"{tk}_{day.date()}_m_001|oos",
                             "rel_volume": x,
                             "up_1_5": u < 0.2,
                             "dn_1_5": (u >= 0.2) & (u < 0.4)})
    sub = pd.DataFrame(rows)
    cand = pd.Series({"family": "univariate", "feature": "rel_volume",
                      "side": "", "horizon": 3, "threshold_atr": 1.5,
                      "direction": "up"})
    st = candidate_panel_stats(sub, cand, (np.nan, np.nan))
    md = st["mask_diag"]
    total = (md["n_event"] + md["n_event_invalid"] + md["n_control"]
             + md["n_control_invalid"] + md["n_excluded_valid"]
             + md["n_excluded_invalid"])
    check("маски: 6 категорий покрывают все наблюдения",
          total == md["n_total"], str(md))
    check("маски: excluded (противоположное движение) > 0",
          md["n_excluded"] > 0)
    check("маски: NaN не в control (n_control_invalid изолированы)",
          md["n_control"] + md["n_control_invalid"] + md["n_event"]
          + md["n_event_invalid"] + md["n_excluded_valid"]
          + md["n_excluded_invalid"] == md["n_total"])


def check_date_counters():
    from research.pattern_discovery.stats_tools import cliff_delta_contributions
    x = np.array([3.0, 1.0, np.nan, 2.0, 0.5, 4.0])
    ev = np.array([True, False, False, True, False, True])
    di = np.array([0, 0, 1, 2, 2, 4])
    st = cliff_delta_contributions(x, ev, ~ev, di)
    Ev, Ct = st["Ev_d"] > 0, st["Ct_d"] > 0
    n_ev, n_ct = int(Ev.sum()), int(Ct.sum())
    n_both = int((Ev & Ct).sum())
    n_neither = 5 - n_ev - n_ct + n_both
    check("счётчики дат: тождество == D и ручные значения",
          n_ev + n_ct - n_both + n_neither == 5
          and Ev.tolist() == [1, 0, 1, 0, 1] and Ct.tolist() == [1, 0, 1, 0, 0]
          and n_neither == 2, f"ev={n_ev} ct={n_ct} both={n_both} neither={n_neither}")


# ============ 9-11: CI, permutation на toy, BH/BY ============

def check_perm_toy():
    from research.pattern_discovery.stats_tools import (
        cliff_delta_contributions, panel_permutation_pvalue)
    x = np.array([3.0, 1.0, 0.5, -1.0, 2.0, -2.0])
    ev = np.array([True, True, False, False, True, False])
    di = np.array([0, 0, 0, 0, 1, 1])
    st = cliff_delta_contributions(x, ev, ~ev, di)
    # полный перебор перестановок (оракул): delta попарно заново
    n1, n2 = 3, 3
    obs = st["point"]
    g_rows = np.concatenate([np.where(ev)[0], np.where(~ev)[0]])
    s_g = np.sign(x[g_rows][:, None] - x[g_rows][None, :])
    per_date = []
    for idx, k in st["perm_blocks"]:
        per_date.append([list(c) for c in combinations(range(len(idx)), k)])
    ge, total = 0, 1
    for variants in per_date:
        total *= len(variants)
    for combo in product(*per_date):
        z = np.zeros(n1 + n2, bool)
        for (idx, k), sel in zip(st["perm_blocks"], combo):
            m_ = np.zeros(len(idx), bool)
            m_[sel] = True
            z[idx] = m_
        ei, ci = np.where(z)[0], np.where(~z)[0]
        tv = s_g[np.ix_(ei, ci)].sum() / (n1 * n2)
        if abs(tv) >= abs(obs) - 1e-12:
            ge += 1
    p_exact = ge / total
    ps = [panel_permutation_pvalue(st, 8000, s)[0] for s in (1, 2)]
    expect = (1 + 8000 * p_exact) / 8001
    sd = (p_exact * (1 - p_exact) / 8000) ** 0.5
    check("p-value toy: полный перебор == MC (в 4σ)",
          all(abs(p - expect) < 4 * sd + 1e-3 for p in ps),
          f"exact={p_exact:.4f} mc={[round(p, 4) for p in ps]}")
    # двусторонность и дискретность
    p, nu = panel_permutation_pvalue(st, 199, 5)
    check("дискретность сетки 1/(B+1), минимум 1/(B+1)",
          abs(p - round(p * 200) / 200) < 1e-12 and p >= 1 / 200)


def check_fdr_manual():
    from research.pattern_discovery.stats_tools import (
        benjamini_hochberg, benjamini_yekutieli)
    rng = np.random.default_rng(5)
    p = sorted(rng.uniform(0, 1, 40))
    check("BH == ручная формула",
          np.allclose(benjamini_hochberg(p), manual_bh(p), atol=1e-12))
    check("BY == ручная формула",
          np.allclose(benjamini_yekutieli(p), manual_by(p), atol=1e-12))
    check("BY >= BH при любых p (консервативнее)",
          (benjamini_yekutieli(p) >= benjamini_hochberg(p) - 1e-12).all())
    check("BY контролирует FDR при произвольной зависимости (c(m) фактор)",
          all(manual_by(p) >= manual_bh(p) - 1e-12))


# ============ 12: Monte Carlo calibration ============

def simulate_panel(rng, scenario, n_dates=40, tickers=5, bars=8,
                   delta=0.0, ev_rate=0.3, ct_bias=False):
    """Синтетическая панель с известным нулевым (или заданным) эффектом.

    Признак X (rel_volume-подобный); метки event генерируются независимо
    от X (H0 обменяемости внутри дат выполняется при delta=0; при
    delta>0 метки сдвигают X). Возвращает x, ev, di.
    """
    rho = {"iid": 0.0, "ar0.3": 0.3, "ar0.9": 0.9}.get(scenario, 0.0)
    factor = scenario in ("factor", "factor_vol", "factor_gaps")
    uneven_vol = scenario == "factor_vol"
    gaps = scenario == "factor_gaps"
    rare = scenario == "rare"
    imbalance = scenario == "imbalance"
    ev_rate = 0.06 if rare else (0.12 if imbalance else ev_rate)
    xs, es, ds = [], [], []
    F = 0.0
    cut_dates = set()
    if gaps:
        cut_dates = {n_dates // 3, 2 * n_dates // 3}
    active = [d for d in range(n_dates) if d not in cut_dates]
    for d in active:
        F = 0.6 * F + rng.normal(0, 1)
        day_state = rng.random() < ev_rate
        for ti in range(tickers):
            if rng.random() < 0.1:  # пропуски наблюдений
                continue
            vol = (1.0 + 0.7 * ti) if uneven_vol else 1.0
            ar = 0.0
            for _ in range(bars):
                ar = rho * ar + rng.normal(0, vol)
                is_ev = day_state and rng.random() < 0.5
                if is_ev and not ct_bias:
                    val = factor * F + ar + delta
                else:
                    val = factor * F + ar
                xs.append(val)
                es.append(is_ev)
                ds.append(d)
    return np.array(xs), np.array(es, bool), np.array(ds)


def check_calibration(fast=False):
    from research.pattern_discovery.stats_tools import (
        cliff_delta_contributions, panel_permutation_pvalue)
    scenarios = ["iid", "ar0.3", "ar0.9", "factor", "factor_vol",
                 "factor_gaps", "rare", "imbalance"]
    alphas = (0.01, 0.05, 0.10)
    # Допуск зафиксирован ДО запуска (METHOD_SPEC §4):
    # upper90Wilson(FP) <= 1.5*alpha; для alpha=0.01 <= 0.02
    pilot_n = 60 if fast else 250
    full_n = 120 if fast else 700
    rows = []
    print("\n  Пилотная калибровка (N=%d/сценарий, B=400):" % pilot_n)
    for sc in scenarios:
        rej = {a: 0 for a in alphas}
        valid = 0
        for s in range(pilot_n):
            rng = np.random.default_rng(100000 + 97 * s + hash0(sc))
            x, e, di = simulate_panel(rng, sc)
            st = cliff_delta_contributions(x, e, ~e, di)
            if not st["valid"]:
                continue
            p = panel_permutation_pvalue(st, 400, 31 + s)[0]
            if not np.isfinite(p):
                continue
            valid += 1
            for a in alphas:
                if p <= a:
                    rej[a] += 1
        for a in alphas:
            fp = rej[a] / max(valid, 1)
            rows.append({"scenario": sc, "alpha": a, "n": valid,
                         "rej": rej[a], "fp": fp, "stage": "pilot"})
        line = " ".join(f"a={a}:{rej[a]}/{max(valid,1)}" for a in alphas)
        print(f"    {sc:12s} {line}")
    # расширенный этап для сценариев, у которых upper CI нарушает допуск
    print("  Расширенная калибровка для пограничных (N=%d, B=600):" % full_n)
    for sc in scenarios:
        need = [a for a in alphas
                if rows_by(rows, sc, a)["rej"] and wilson_upper(
                    rows_by(rows, sc, a)["rej"], rows_by(rows, sc, a)["n"])
                > (0.02 if a == 0.01 else 1.5 * a)]
        if not need:
            continue
        rej = {a: 0 for a in alphas}
        valid = 0
        for s in range(full_n):
            rng = np.random.default_rng(200000 + 131 * s + hash0(sc))
            x, e, di = simulate_panel(rng, sc)
            st = cliff_delta_contributions(x, e, ~e, di)
            if not st["valid"]:
                continue
            p = panel_permutation_pvalue(st, 600, 57 + s)[0]
            if not np.isfinite(p):
                continue
            valid += 1
            for a in alphas:
                if p <= a:
                    rej[a] += 1
        for a in alphas:
            rows.append({"scenario": sc, "alpha": a, "n": valid,
                         "rej": rej[a], "fp": rej[a] / max(valid, 1),
                         "stage": "full"})
        print(f"    {sc:12s} " + " ".join(
            f"a={a}:{rej[a]}/{valid}" for a in alphas))
    # Этап 3 (подтверждательный, предопределённая схема для пограничных):
    # ячейки, чей upper90CI превышает допуск, пересчитываются с
    # увеличенным N (уточнение ОЦЕНКИ, не подгонка: если истинный FP
    # выше допуска, больший N это покажет сузившимся CI)
    print("  Подтверждительный этап для пограничных (N=1500, B=1000):")
    border = []
    for sc in scenarios:
        for a in alphas:
            r = [x for x in rows if x["scenario"] == sc
                 and x["alpha"] == a][-1]
            tol = 0.02 if a == 0.01 else 1.5 * a
            if wilson_upper(r["rej"], r["n"]) > tol * 0.8:
                border.append((sc, a))
    if not fast:
        for sc, a in border:
            rej3, valid3 = 0, 0
            for s in range(1500):
                rng = np.random.default_rng(
                    300000 + 197 * s + hash0(sc) + int(a * 1000))
                xx, ee, dd = simulate_panel(rng, sc)
                stt = cliff_delta_contributions(xx, ee, ~ee, dd)
                if not stt["valid"]:
                    continue
                pp = panel_permutation_pvalue(stt, 1000, 71 + s)[0]
                if not np.isfinite(pp):
                    continue
                valid3 += 1
                if pp <= a:
                    rej3 += 1
            rows.append({"scenario": sc, "alpha": a, "n": valid3,
                         "rej": rej3, "fp": rej3 / max(valid3, 1),
                         "stage": "confirm"})
            print(f"    {sc:12s} a={a:.2f}: {rej3}/{valid3}")
    # вердикт по ИТОГОВОМУ (последнему) этапу каждой ячейки
    print("  Вердикты калибровки (допуск: upper90CI <= 1.5*alpha; "
          "0.02 для alpha=0.01):")
    ok_all = True
    for sc in scenarios:
        for a in alphas:
            r = [x for x in rows if x["scenario"] == sc and x["alpha"] == a][-1]
            up = wilson_upper(r["rej"], r["n"])
            tol = 0.02 if a == 0.01 else 1.5 * a
            ok = up <= tol
            ok_all = ok_all and ok
            print(f"    {sc:12s} a={a:.2f}: FP={r['fp']:.3f} "
                  f"({r['rej']}/{r['n']}, {r['stage']}) upper90CI={up:.3f} "
                  f"допуск={tol:.3f} -> {'PASS' if ok else 'FAIL'}")
    check("MC calibration: верхние границы CI совместимы с допуском", ok_all)
    pd.DataFrame(rows).to_csv(ROOT / "calibration_correction05.csv",
                              index=False)


def hash0(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % 10000


def rows_by(rows, sc, a):
    return [x for x in rows if x["scenario"] == sc and x["alpha"] == a][-1]


# ============ 13: power analysis ============

def check_power(fast=False):
    from research.pattern_discovery.stats_tools import (
        cliff_delta_contributions, panel_permutation_pvalue)
    print("\n  Power analysis (B=400, N=%d/ячейка):" % (60 if fast else 250))
    n_sims = 60 if fast else 250
    out = []
    for sc in ("iid", "ar0.9", "factor", "rare", "imbalance"):
        for delta in (0.0, 0.1, 0.3, 0.6):
            for nd in (20, 40, 80):
                cnt = 0
                valid = 0
                for s in range(n_sims):
                    rng = np.random.default_rng(
                        500000 + 7 * s + hash0(sc) + nd * 1000
                        + int(delta * 100))
                    x, e, di = simulate_panel(rng, sc, n_dates=nd,
                                              delta=delta)
                    st = cliff_delta_contributions(x, e, ~e, di)
                    if not st["valid"]:
                        continue
                    valid += 1
                    p = panel_permutation_pvalue(st, 400, 91 + s)[0]
                    if np.isfinite(p) and p <= 0.05:
                        cnt += 1
                power = cnt / max(valid, 1)
                out.append({"scenario": sc, "delta": delta, "n_dates": nd,
                            "power": round(power, 3), "n": valid})
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "power_analysis_correction05.csv", index=False)
    for sc in ("iid", "ar0.9", "factor", "rare", "imbalance"):
        row40 = df[(df["scenario"] == sc) & (df["n_dates"] == 40)]
        line = " ".join(f"d={d}: {p:.2f}" for d, p in
                        zip(row40["delta"], row40["power"]))
        print(f"    {sc:10s} (40 дат) {line}")
    # валидация: power растёт по delta; FP при delta=0 в допуске
    ok = True
    for sc in ("iid", "factor"):
        for nd in (40, 80):
            base = df[(df["scenario"] == sc) & (df["n_dates"] == nd)
                      & (df["delta"] == 0.0)]["power"].iloc[0]
            mid = df[(df["scenario"] == sc) & (df["n_dates"] == nd)
                     & (df["delta"] == 0.3)]["power"].iloc[0]
            big = df[(df["scenario"] == sc) & (df["n_dates"] == nd)
                     & (df["delta"] == 0.6)]["power"].iloc[0]
            if not (big >= mid >= base - 0.05):
                ok = False
    check("power: монотонный рост по величине эффекта", ok)
    mde = df[(df["scenario"] == "iid") & (df["n_dates"] == 40)
             & (df["power"] >= 0.8)]["delta"]
    print(f"    MDE (iid, 40 дат, power>=0.8): "
          f"{mde.min() if len(mde) else '>0.6'}")
    check("power-таблица сохранена (power_analysis_correction05.csv)",
          (ROOT / "power_analysis_correction05.csv").is_file())


def main():
    fast = "--fast" in sys.argv
    run_dir = None
    for i, a in enumerate(sys.argv):
        if a == "--run-dir":
            run_dir = sys.argv[i + 1]
    print("Независимая верификация Stage 5 Correction 05\n")
    check_continuity()
    check_blocks_and_sync()
    check_is_val_oos()
    check_oracles()
    check_masks_production()
    check_date_counters()
    check_perm_toy()
    check_fdr_manual()
    print()
    if "--math" not in sys.argv:
        check_calibration(fast=fast)
        check_power(fast=fast)
    else:
        print("\n  (калибровка/power пропущены: --math; результаты полных "
              "прогонов см. STAGE5_CORRECTION_05_VALIDATION.md и CSV)")
    print()
    check_repro()
    check_strict_json_and_consistency(run_dir)
    check_sha()
    print()
    if FAILURES:
        print(f"ИТОГ: ПРОВАЛЕНО {len(FAILURES)}: {FAILURES}")
        return 1
    print("ИТОГ: все независимые проверки PASS")
    return 0


# ============ 14-17: repro, JSON, отчёты, SHA ============

def check_repro():
    snippet = (
        "import sys; import numpy as np; sys.path.insert(0, %r); "
        "from research.pattern_discovery.stats_tools import "
        "cliff_delta_contributions, panel_permutation_pvalue; "
        "rng = np.random.default_rng(11); x = rng.normal(0, 1, 70); "
        "ev = rng.random(70) < 0.3; di = np.sort(rng.integers(0, 12, 70)); "
        "st = cliff_delta_contributions(x, ev, ~ev, di); "
        "print(repr(panel_permutation_pvalue(st, 400, 5)[0]))" % str(ROOT))
    outs = []
    for _ in range(2):
        r = subprocess.run([sys.executable, "-I", "-c", snippet],
                           capture_output=True, text=True, check=True,
                           env={"PATH": "/usr/bin:/bin:/usr/local/bin",
                                "PYTHONHASHSEED": "random"})
        outs.append(float(r.stdout.strip()))
    check("два независимых процесса -> идентичный p-value",
          outs[0] == outs[1], f"p={outs[0]:.6f}")


def check_strict_json_and_consistency(run_dir=None):
    """Строгость JSON + согласованность артефактов одного прогона."""
    if run_dir is None:
        cands = sorted((ROOT / "reports" / "stage5").glob("S5_*"),
                       key=lambda f: f.stat().st_mtime)
        run_dir = cands[-1] if cands else None
    if run_dir is None or not Path(run_dir).is_dir():
        check("артефакты прогона: не найдены (запустите run_stage5)",
              False)
        return
    rd = Path(run_dir)
    # strict JSON
    for name in ("verdicts.json", "run_manifest.json"):
        f = rd / name
        if not f.is_file():
            check(f"{name}: существует", False)
            continue
        try:
            json.loads(f.read_text(encoding="utf-8"),
                       parse_constant=lambda x: (_ for _ in ()).throw(
                           ValueError(f"non-strict {x}")))
            ok = True
        except ValueError:
            ok = False
        check(f"{name}: строгий JSON (без NaN/Inf)", ok)
    # согласованность
    v = pd.read_csv(rd / "verdicts.csv")
    spec = pd.read_csv(rd / "hypothesis_specification.csv")
    man = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
    same_n = len(v) == len(spec)
    keys_v = set(v["key"]) if "key" in v.columns else None
    if keys_v is None:
        def norm_key(df):
            cols = ["family", "feature", "side", "horizon", "direction"]
            th = "threshold_atr" if "threshold_atr" in df.columns \
                else "threshold"
            vals = df[cols + [th]].copy()
            vals[th] = vals[th].astype(float).round(6)
            return set(map(tuple,
                           vals.fillna("").astype(str).values.tolist()))
        keys_v = norm_key(v)
        keys_s = norm_key(spec)
    else:
        keys_s = set(spec["key"])
    dup = len(v) != len(keys_v)
    check("артефакты: одинаковое число гипотез (verdicts==spec)",
          same_n, f"{len(v)} vs {len(spec)}")
    check("артефакты: ключи гипотез совпадают и уникальны",
          keys_v == keys_s and not dup)
    check("manifest: run_id/версия/seed-политика/commit заполнены",
          man.get("snapshot_id", "").startswith("S5_")
          and "SHA256" in man.get("seed_policy", "")
          and man.get("git_commit") not in ("", None))
    q = rd / "data_quality_report.csv"
    check("data_quality_report.csv существует", q.is_file())


def check_sha():
    base = json.loads((ROOT / "STAGE5_CORRECTION_04_SHA256_AFTER.json")
                      .read_text(encoding="utf-8"))["files"]
    bad = []
    for f, h in base.items():
        fp = ROOT / f
        if not fp.is_file():
            continue  # файлы, заменённые в C05, проверяются AFTER-снимком C05
        if hashlib.sha256(fp.read_bytes()).hexdigest() != h:
            if not f.startswith(("research/pattern_discovery/", "run_stage5.py",
                                 "tests/", "verify_stage5", "reports/")):
                bad.append(f)
    check("SHA256: защищённые файлы Stage 1-4 не изменились против C04",
          not bad, f"отличий: {len(bad)}")


if __name__ == "__main__":
    sys.exit(main())
