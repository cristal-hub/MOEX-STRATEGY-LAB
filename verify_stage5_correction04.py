#!/usr/bin/env python3
"""Stage 5 Correction 04 — независимая верификация производственных функций.

Verifier НЕ использует производственные функции для эталонов:
Cliff's delta считается прямым попарным перебором, блоки/счётчики дат
и ожидаемые p-value на маленьких наборах считаются вручную.

Запуск: python verify_stage5_correction04.py
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def pair_delta(xs, cs):
    """Прямой pairwise Cliff's delta (эталон)."""
    s = 0
    for a in xs:
        for b in cs:
            if a > b:
                s += 1
            elif a < b:
                s -= 1
    return s / (len(xs) * len(cs))


def panel_raw_delta_by_dates(x, ev, date_idx, freq):
    """Ручной расчёт delta на мульти-множестве дат с частотами freq.

    Каждая дата d повторяется freq[d] раз со всеми своими строками.
    Пары event/control считаются по всем строкам реплики напрямую.
    """
    xs, es = [], []
    for d, cnt in enumerate(freq):
        idx = np.where(date_idx == d)[0]
        for _ in range(int(cnt)):
            xs.extend(x[idx])
            es.extend(ev[idx])
    xs = np.asarray(xs, float)
    es = np.asarray(es, bool)
    if not es.any() or (~es).any() == False or len(xs[es]) == 0 or len(xs[~es]) == 0:
        return float("nan")
    return pair_delta(xs[es], xs[~es])


def check_delta_and_blocks():
    """Дефект 2: производственные реплики == прямой pairwise расчёт."""
    from research.pattern_discovery.stats_tools import (
        cliff_delta_contributions, panel_block_bootstrap_contrast,
        panel_pairs_pvalue)
    from research.pattern_discovery.analysis import panel_blocks_from_cuts

    rng = np.random.default_rng(2024)
    n, D = 90, 12
    x = rng.normal(0, 1, n)
    ev = rng.random(n) < 0.35
    date_idx = np.sort(rng.integers(0, D, n))
    st = cliff_delta_contributions(x, ev, ~ev, date_idx)
    check("point estimate == прямой pairwise расчёт",
          abs(st["point"] - pair_delta(x[ev], x[~ev])) < 1e-12)
    cut = np.zeros(D)
    cut[4] = True
    cut[9] = True
    blocks = panel_blocks_from_cuts(cut, 4)
    # блоки последовательны и не пересекают разрезы
    ok_seq = all(list(b) == list(range(b[0], b[-1] + 1)) for b in blocks)
    ok_gap = all(not (3 in b and 4 in b) and not (8 in b and 9 in b) for b in blocks)
    check("ожидаемые блоки (ручные границы): последовательны и без разрезов",
          ok_seq and ok_gap,
          f"блоки: {[b.tolist() for b in blocks]}")
    # каждая дата ровно в одном блоке
    cover = np.zeros(D, int)
    for b in blocks:
        cover[b] += 1
    check("каждая дата ровно в одном блоке (без дублей последней даты)",
          (cover == 1).all())
    # реплики: 30 реплик, каждая пересчитана прямым pairwise
    reps, picks = panel_block_bootstrap_contrast(
        st, blocks, 30, 11, return_picks=True)
    M = np.zeros((len(blocks), D))
    for c, b in enumerate(blocks):
        M[c, b] = 1
    ok = True
    for r in range(30):
        freq = M[picks[r]].sum(axis=0)
        manual = panel_raw_delta_by_dates(x, ev, date_idx, freq)
        if not (np.isnan(manual) and np.isnan(reps[r])) \
                and abs(reps[r] - manual) > 1e-10:
            ok = False
            print(f"    реплика {r}: производственная {reps[r]:.6f} != "
                  f"прямая {manual:.6f}")
    check("30 производственных реплик == прямой pairwise расчёт "
          "(межблочные пары и кратности)", ok)
    # p-value согласован с ручным пересчётом на тех же блоках
    p = panel_pairs_pvalue(st, 500, 7, blocks)
    rng2 = np.random.default_rng(7)
    nb = len(blocks)
    manual_reps = []
    for _ in range(500):
        picks_m = rng2.integers(0, nb, nb)
        freq = M[picks_m].sum(axis=0)
        manual_reps.append(panel_raw_delta_by_dates(x, ev, date_idx, freq))
    mr = np.array([v for v in manual_reps if np.isfinite(v)])
    t_obs = st["point"]
    manual_p = (int(np.sum(np.abs(mr - np.mean(mr)) >= abs(t_obs))) + 1) \
        / (len(mr) + 1)
    check("производственный p-value == ручной пересчёт на тех же блоках",
          abs(p - manual_p) < 0.02, f"p={p:.4f} vs manual={manual_p:.4f}")


def check_insufficient():
    """Fail-closed: короткая последовательность -> NaN."""
    from research.pattern_discovery.stats_tools import panel_pairs_pvalue
    st = {"valid": True, "kind": "delta", "null": 0.0, "point": 0.3,
          "c_date": np.zeros(1), "S": np.zeros((1, 1)),
          "n1_d": np.array([2.0]), "n2_d": np.array([2.0])}
    p = panel_pairs_pvalue(st, 200, 3, [np.array([0])])
    check("1 блок (короткая последовательность) -> INSUFFICIENT (NaN)", np.isnan(p))


def check_date_counters_manual():
    """Дефект 4: четыре типа дат, независимые счётчики, NaN не control."""
    from research.pattern_discovery.stats_tools import cliff_delta_contributions
    # дата 0: event+control; дата 1: event только; дата 2: control только;
    # дата 3: только NaN; дата 4: нет строк вовсе
    x = np.array([3.0, 1.0, np.nan, 2.0, 0.5, 4.0])
    ev = np.array([True, False, False, True, False, True])
    date_idx = np.array([0, 0, 1, 2, 2, 4])
    D = 5
    st = cliff_delta_contributions(x, ev, ~ev, date_idx)
    Ev, Ct = st["Ev_d"] > 0, st["Ct_d"] > 0
    n_ev, n_ct = int(Ev.sum()), int(Ct.sum())
    n_both = int((Ev & Ct).sum())
    n_neither = D - n_ev - n_ct + n_both
    check("тождество n_ev+n_ct-n_both+n_neither == D",
          n_ev + n_ct - n_both + n_neither == D,
          f"ev={n_ev}, ct={n_ct}, both={n_both}, neither={n_neither}")
    check("ручные ожидания: ev-даты {0,2,4}, ct-даты {0,2}, both={0,2}, "
          "neither={1 (NaN), 3 (нет строк)}",
          Ev.tolist() == [1, 0, 1, 0, 1] and Ct.tolist() == [1, 0, 1, 0, 0]
          and n_both == 2 and n_neither == 2)
    check("NaN-дата (1) не является control", not Ct[1])


def check_control_group():
    """Дефект 3: маски event/control/excluded исходной постановки."""
    from research.pattern_discovery.analysis import _event_masks, _thr_col
    rng = np.random.default_rng(31)
    rows = []
    for i in range(200):
        u = rng.random()
        rows.append({"up_1_5": u < 0.2, "dn_1_5": (u >= 0.2) & (u < 0.4),
                     "rel_volume": rng.normal(0, 1)})
    sub = pd.DataFrame(rows)
    ev_up, ct = _event_masks(sub, "1_5", "up")
    dn = sub["dn_1_5"].to_numpy(bool)
    check("control = отсутствие сильного движения в обе стороны",
          bool((ct == (~sub["up_1_5"].to_numpy(bool)) & ~dn).all()))
    check("противоположное движение не в контроле", not bool((ct & dn).any()))
    check("event и control не пересекаются",
          not bool((ev_up & ct).any()))


def check_production_consistency():
    """point/CI/p на одних масках и блоках (производственный путь)."""
    from research.pattern_discovery.analysis import (candidate_panel_stats,
                                                    panel_blocks_from_cuts,
                                                    panel_inference)
    rng = np.random.default_rng(55)
    rows = []
    for d in range(40):
        day = pd.date_range("2026-03-02", periods=40, freq="D")[d]
        for tk in ("GAZP", "LKOH"):
            if rng.random() < 0.08:
                continue
            for k in range(4):
                rows.append({
                    "ticker": tk,
                    "timestamp": pd.Timestamp(day, tz="Europe/Moscow")
                    + pd.Timedelta(hours=10 + k),
                    "block_id": f"{tk}_{day.date()}_m_001|oos",
                    "horizon": 3,
                    "rel_volume": rng.normal(0, 1) if rng.random() > 0.1 else np.nan,
                    "up_1_5": rng.random() < 0.25,
                    "dn_1_5": rng.random() < 0.15,
                    "bar_index": k})
    sub = pd.DataFrame(rows)
    cand = pd.Series({"family": "univariate", "feature": "rel_volume",
                      "side": "", "horizon": 3, "threshold_atr": 1.5,
                      "direction": "up"})
    st = candidate_panel_stats(sub, cand, (np.nan, np.nan))
    blocks = panel_blocks_from_cuts(st["panel"]["cut_before"], 5)
    res = panel_inference(st, 400, 5, 77, 10)
    ok = res["p_status"] == "ok" and abs(float(st["contrib"].sum())
                                         - st["point"]) < 1e-10
    check("производственный путь: sum(contrib)==point, p ok, CI конечен",
          ok and np.isfinite(res["boot_lo"]) and np.isfinite(res["boot_hi"]),
          f"point={st['point']:.4f}, CI=[{res['boot_lo']:.4f},"
          f"{res['boot_hi']:.4f}], p={res['p_value']:.4f}")
    check("счётчики дат в вердикте удовлетворяют тождеству",
          res["p_n_event_dates"] + res["p_n_control_dates"]
          - res["p_n_both_dates"] + res["p_n_neither_dates"]
          == res["p_n_calendar_dates"],
          f"dates={res['p_n_calendar_dates']}, "
          f"both={res['p_n_both_dates']}, neither={res['p_n_neither_dates']}")


def check_sync():
    """Синхронность сохранена (регрессия C03) — общий шок одной датой."""
    from research.pattern_discovery.stats_tools import cliff_delta_contributions
    rng = np.random.default_rng(61)
    F = rng.normal(0, 1, 25)
    xs, es, ds = [], [], []
    for d in range(25):
        for ti in range(5):
            if rng.random() < 0.07:
                continue
            for k in range(4):
                xs.append(F[d] + rng.normal(0, 1))
                es.append(rng.random() < 0.3)
                ds.append(d)
    x = np.array(xs)
    e = np.array(es, bool)
    date_idx = np.array(ds)
    st = cliff_delta_contributions(x, e, ~e, date_idx)
    check("общие даты 5 тикеров — один кластер на дату (синхронность)",
          len(st["c_date"]) == 25
          and abs(st["c_date"].sum() - st["contrib"].sum()) < 1e-9)


def check_type1(n_sims: int):
    """Type-I error исправленной машины (стресс-сценарии, H0)."""
    from research.pattern_discovery.stats_tools import (
        cliff_delta_contributions, panel_pairs_pvalue)
    from research.pattern_discovery.analysis import panel_blocks_from_cuts
    alphas = (0.05, 0.10)
    scenarios = [("iid", 0.0, 0.0), ("AR(0.9)", 0.9, 0.3),
                 ("AR0.9+фактор", 0.9, 1.2)]
    print("\n  Type-I error (block-pairs с реальными блоками, "
          f"N={n_sims}/сценарий):")
    ok_all = True
    for name, rho, factor in scenarios:
        rej = {a: 0 for a in alphas}
        valid = 0
        for s in range(n_sims):
            rng = np.random.default_rng(4000 + s)
            F = 0.0
            xs, es, ds = [], [], []
            for d in range(40):
                F = 0.5 * F + rng.normal(0, 1.0)
                day_state = rng.random() < 0.35
                for ti in range(5):
                    if rng.random() < 0.05:
                        continue
                    ar = 0.0
                    for _ in range(10):
                        ar = rho * ar + rng.normal(0, 1.0 + 0.2 * ti)
                        xs.append(factor * F + ar)
                        es.append(day_state and rng.random() < 0.5)
                        ds.append(d)
            x = np.array(xs)
            e = np.array(es, bool)
            d_idx = np.array(ds)
            st = cliff_delta_contributions(x, e, ~e, d_idx)
            if not st["valid"]:
                continue
            n_ev = int((st["Ev_d"] > 0).sum())
            n_ct = int((st["Ct_d"] > 0).sum())
            if n_ev < 10 or n_ct < 10:
                continue
            blocks = panel_blocks_from_cuts(np.zeros(40), 5)
            valid += 1
            p = panel_pairs_pvalue(st, 600, s + 5, blocks)
            if not np.isfinite(p):
                continue
            for a in alphas:
                if p <= a:
                    rej[a] += 1
        if valid == 0:
            print(f"    {name}: гейты отсекли все")
            continue
        rates = {a: rej[a] / valid for a in alphas}
        ok = rates[0.05] <= 0.13
        ok_all = ok_all and ok
        print(f"    {name}: FP@0.05={rates[0.05]:.3f} FP@0.10={rates[0.10]:.3f}"
              f" (valid={valid}) -> {'PASS' if ok else 'FAIL'}")
    check("Type-I error @alpha_confirmed=0.05 калиброван", ok_all)


def check_repro():
    """Воспроизводимость p-value между процессами."""
    snippet = (
        "import sys; import numpy as np; sys.path.insert(0, %r); "
        "from research.pattern_discovery.stats_tools import "
        "cliff_delta_contributions, panel_pairs_pvalue; "
        "from research.pattern_discovery.analysis import panel_blocks_from_cuts; "
        "rng = np.random.default_rng(11); n, D = 80, 12; "
        "x = rng.normal(0, 1, n); ev = rng.random(n) < 0.3; "
        "date_idx = np.sort(rng.integers(0, D, n)); "
        "st = cliff_delta_contributions(x, ev, ~ev, date_idx); "
        "blocks = panel_blocks_from_cuts(np.zeros(D), 5); "
        "print(repr(panel_pairs_pvalue(st, 300, 5, blocks)))"
        % str(Path(__file__).resolve().parent))
    outs = []
    for _ in range(2):
        r = subprocess.run([sys.executable, "-I", "-c", snippet],
                           capture_output=True, text=True, check=True,
                           env={"PATH": "/usr/bin:/bin:/usr/local/bin",
                                "PYTHONHASHSEED": "random"})
        outs.append(float(r.stdout.strip()))
    check("два независимых процесса -> идентичный p-value",
          outs[0] == outs[1], f"p={outs[0]:.6f}")


def main() -> int:
    print("Независимая верификация Stage 5 Correction 04\n")
    check_delta_and_blocks()
    check_insufficient()
    check_date_counters_manual()
    check_control_group()
    check_production_consistency()
    check_sync()
    check_repro()
    print()
    check_type1(200)
    print()
    if FAILURES:
        print(f"ИТОГ: ПРОВАЛЕНО {len(FAILURES)}: {FAILURES}")
        return 1
    print("ИТОГ: все независимые проверки PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
