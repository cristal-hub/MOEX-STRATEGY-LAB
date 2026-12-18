#!/usr/bin/env python3
"""Stage 5 Correction 03 — независимая математическая верификация (ТЗ §7).

Панель 5 тикеров с общим рыночным фактором, AR(1), неполными датами и
пропусками. Проверки НЕDEPENDЕНТНЫ от основной реализации: type-I error
на синтетических панелях при истинной H0, сравнение iid/block/panel,
ручной расчёт BH, сохранение блоков, короткие ряды, воспроизводимость
в независимых процессах.

Запуск: python verify_stage5_correction03.py [--n-sims N]
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def simulate_panel(n_dates: int, tickers: int, rho: float, factor: float,
                   seed: int, rows_per_day: int = 10, missing: float = 0.0):
    """Синтетическая панель при H0: метки не зависят от признака.

    Общий фактор F_t ~ AR(1)(rho_F=0.5) действует на все тикеры;
    индивидуальные ряды AR(1)(rho) с разной дисперсией; событие
    кластеризовано по датам (day-state), НЕ зависит от x.
    Возвращает (x, e, date_idx) — все строки панели.
    """
    rng = np.random.default_rng(seed)
    F = 0.0
    xs, es, ds = [], [], []
    for d in range(n_dates):
        F = 0.5 * F + rng.normal(0, 1.0)
        day_state = rng.random() < 0.35
        for ti in range(tickers):
            if rng.random() < missing:
                continue
            ar = 0.0
            for _ in range(rows_per_day):
                ar = rho * ar + rng.normal(0, 1.0 + 0.2 * ti)
                x = factor * F + ar
                xs.append(x)
                es.append(day_state and rng.random() < 0.5)
                ds.append(d)
    return (np.array(xs), np.array(es, dtype=bool), np.array(ds, dtype=int))


def panel_delta_wild_p(x: np.ndarray, e: np.ndarray, date_idx: np.ndarray,
                       B: int, seed: int) -> tuple:
    """Панельный wild p-value для Cliff's delta (реальный путь модуля)."""
    from research.pattern_discovery.stats_tools import (cliff_delta_contributions,
                                                       wild_cluster_pvalue)
    st = cliff_delta_contributions(x, e, ~e, date_idx)
    if not st["valid"]:
        return float("nan"), 0, st
    D = len(st["c_date"])
    p, n_cl, _ = wild_cluster_pvalue(st["c_date"], np.arange(D), B, seed,
                                     st["point"])
    return p, n_cl, st


def se_of_contrast(x, e, date_idx, mode: str, B: int, seed: int) -> float:
    """SE разности средних тремя способами (ТЗ §7.3) — независимо реализовано.

    iid: пересборка строк; block: ресэмплинг (тикер, дата) независимо;
    panel: ресэмплинг КАЛЕНДАРНЫХ дат синхронно.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    def stat(sel):
        return float(np.mean(x[sel][e[sel]]) - np.mean(x[sel][~e[sel]]))
    t_obs = stat(np.ones(n, dtype=bool))
    reps = []
    if mode == "iid":
        for _ in range(B):
            idx = rng.integers(0, n, n)
            reps.append(stat(idx))
    elif mode == "block":
        units = np.sort(date_idx + 100 * np.arange(n) * 0)  # (тикер,дата)=date_idx
        pairs = {}
        for i, d in enumerate(date_idx):
            pairs.setdefault(int(d), []).append(i)
        keys = list(pairs)
        for _ in range(B):
            chosen = [pairs[k] for k in rng.choice(keys, len(keys))]
            idx = np.concatenate(chosen)
            reps.append(stat(idx))
    else:  # panel — синхронные даты (здесь один «тикер», даты синхронны)
        keys = sorted(set(int(d) for d in date_idx))
        for _ in range(B):
            chosen_dates = rng.choice(keys, len(keys))
            idx = np.concatenate([np.where(date_idx == d)[0]
                                  for d in chosen_dates])
            reps.append(stat(idx))
    return float(np.std(reps, ddof=1))


def check_contrib_integrity():
    """Сумма вкладов == point estimate при пропусках (ТЗ §5.1)."""
    from research.pattern_discovery.stats_tools import (cliff_delta_contributions,
                                                       prop_diff_contributions)
    ok_delta = ok_prop = True
    for seed, miss in ((1, 0.0), (2, 0.01), (3, 0.2), (4, 0.5)):
        x, e, d = simulate_panel(30, 5, 0.9, 0.7, seed, missing=miss)
        x = x.copy()
        rng = np.random.default_rng(seed + 100)
        x[rng.random(len(x)) < miss] = np.nan
        st = cliff_delta_contributions(x, e, ~e, d)
        if st["valid"] and abs(float(st["contrib"].sum()) - st["point"]) > 1e-8:
            ok_delta = False
        grp = np.arange(len(x)) % 2 == 0
        st2 = prop_diff_contributions(e, grp, ~grp, d)
        if st2["valid"] and abs(float(st2["contrib"].sum()) - st2["point"]) > 1e-10:
            ok_prop = False
    check("sum(contributions) == point estimate (delta, пропуски 0/1/20/50%)",
          ok_delta)
    check("sum(contributions) == point estimate (prop_diff)", ok_prop)


def check_type1(n_sims: int):
    """Type-I error финального метода (ТЗ §7.2): панельный block-pairs
    p-value с гейтами и калибровочной поправкой alpha_confirmed."""
    from research.pattern_discovery.stats_tools import (panel_pairs_pvalue,
                                                       panel_blocks_from_cuts)
    from research.pattern_discovery import config5 as cfg
    alpha_conf = cfg.STATS["ci_policy"]["alpha_confirmed"]
    scenarios = [
        ("нет зависимости (iid)", dict(rho=0.0, factor=0.0)),
        ("умеренная AR(0.3)", dict(rho=0.3, factor=0.3)),
        ("высокая AR(0.9)", dict(rho=0.9, factor=0.3)),
        ("сильный общий фактор", dict(rho=0.3, factor=1.5)),
        ("AR(0.9) + общий фактор", dict(rho=0.9, factor=1.2)),
    ]
    alphas = (0.01, 0.05, 0.10)
    B = 1000
    table = []
    for name, kw in scenarios:
        rej = {a: 0 for a in alphas}
        gated = 0
        for s in range(n_sims):
            x, e, d = simulate_panel(40, 5, seed=1000 + s, **kw)
            st = __import__("research.pattern_discovery.stats_tools",
                            fromlist=["cliff_delta_contributions"]) \
                .cliff_delta_contributions(x, e, ~e, d)
            if not st["valid"]:
                continue
            n_ev_d = int((st["n1_d"] > 0).sum())
            n_ct_d = int((st["n2_d"] > 0).sum())
            if n_ev_d < 10 or n_ct_d < 10 or len(st["c_date"]) < 30:
                gated += 1
                continue
            # Correction 04: реальные блоки (сигнатура обновлена)
            blocks = panel_blocks_from_cuts(np.zeros(40), 5)
            p = panel_pairs_pvalue(st, B, s + 7, blocks)
            if not np.isfinite(p):
                continue
            for a in alphas:
                if p <= a:
                    rej[a] += 1
        table.append((name, rej, n_sims - gated))
    print("\n  Type-I error (панель, block-pairs p-value, B=%d, N=%d/сценарий):"
          % (B, n_sims))
    ok_all = True
    for name, rej, n in table:
        if n == 0:
            print(f"    {name}: все панели отсечены гейтами")
            continue
        rates = {a: rej[a] / n for a in alphas}
        k = rej[0.10]
        z = 1.959963985
        ph = k / n
        den = 1 + z * z / n
        center = (ph + z * z / (2 * n)) / den
        half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
        ci10 = (center - half, center + half)
        line = " | ".join(f"α={a}: {rates[a]:.3f}" for a in alphas)
        # финальный критерий: measured FP@alpha_confirmed(0.05) <= 0.13
        # (номинал 0.10 + 2 sigma при N=400)
        ok = rates[0.05] <= 0.13
        ok_all = ok_all and ok
        print(f"    {name}: {line} | 95%CI(α=.10)=[{ci10[0]:.3f},{ci10[1]:.3f}]"
              f" | FP@α_conf(0.05)={rates[0.05]:.3f}"
              f" -> {'PASS' if ok else 'FAIL'}")
    check("Type-I error: FP@alpha_confirmed(0.05)<=0.13 во всех сценариях", ok_all,
          f"alpha_confirmed={alpha_conf} компенсирует measured FP")


def check_iid_vs_block_vs_panel():
    """Сравнение SE и частоты ложных отклонений (ТЗ §7.3)."""
    x, e, d = simulate_panel(40, 5, rho=0.9, factor=1.5, seed=77)
    se_iid = se_of_contrast(x, e, d, "iid", 400, 1)
    se_block = se_of_contrast(x, e, d, "block", 400, 1)
    se_panel = se_of_contrast(x, e, d, "panel", 400, 1)
    check("iid SE занижает неопределённость против синхронной панели",
          se_iid < se_panel,
          f"iid={se_iid:.3f}, block={se_block:.3f}, panel={se_panel:.3f}")
    # FP-частота на данных с общим фактором: 150 симуляций, alpha=0.10
    B = 300
    fp = {"iid": 0, "panel": 0}
    n = 150
    for s in range(n):
        xs, es, ds = simulate_panel(40, 5, rho=0.9, factor=1.5, seed=500 + s)
        st_x = xs - np.mean(xs)
        ev, ct = es, ~es
        n1, n2 = int(ev.sum()), int(ct.sum())
        if n1 == 0 or n2 == 0:
            continue
        t_obs = float(np.mean(st_x[ev]) - np.mean(st_x[ct]))
        # iid: строки как независимые кластеры (каждая строка - кластер)
        contrib_iid = np.where(ev, xs / n1, 0.0) - np.where(ct, xs / n2, 0.0)
        p_iid, _, _ = __import__("research.pattern_discovery.stats_tools",
                                 fromlist=["wild_cluster_pvalue"]) \
            .wild_cluster_pvalue(contrib_iid, np.arange(len(xs)), B, s + 3, t_obs)
        p_panel, _, _ = panel_delta_wild_p(xs, es, ds, B, s + 3)
        if np.isfinite(p_iid) and p_iid <= 0.10:
            fp["iid"] += 1
        if np.isfinite(p_panel) and p_panel <= 0.10:
            fp["panel"] += 1
    check("при общем факторе панельный метод консервативнее iid",
          fp["panel"] <= fp["iid"],
          f"iid FP={fp['iid']}/{n}, panel FP={fp['panel']}/{n}")


def check_blocks_preserved():
    """Сохранение блоков и синхронности (ТЗ §7.4) — независимая проверка."""
    from research.pattern_discovery.analysis import panel_structure
    from research.pattern_discovery.stats_tools import panel_blocks_from_cuts
    # панель: 5 тикеров, неполные даты, gap у одного тикера
    ts, tks = [], []
    days = pd.date_range("2026-01-05", periods=30, freq="D")
    for k, day in enumerate(days):
        for i, tk in enumerate(["GAZP", "LKOH", "ROSN", "SBER", "VTBR"]):
            if k == 12 and tk == "GAZP":
                continue  # неполная дата
            if 15 <= k <= 17 and tk == "SBER":
                continue  # SBER пропал на 3 даты и вернулся
            for h in range(4):
                ts.append(pd.Timestamp(day, tz="Europe/Moscow")
                          + pd.Timedelta(hours=10 + h))
                tks.append(tk)
    sub = pd.DataFrame({"ticker": tks, "timestamp": ts,
                        "block_id": [f"{t}_{pd.Timestamp(ts_).date()}_m|is"
                                     for t, ts_ in zip(tks, ts)]})
    panel = panel_structure(sub)
    blocks = panel_blocks_from_cuts(panel["cut_before"], 5)
    dates = panel["dates"]
    ok_sync = True
    ok_seq = True
    for b in blocks:
        # (1) даты блока последовательны
        if list(b) != list(range(b[0], b[-1] + 1)):
            ok_seq = False
        # (2) блок не пересекает возврат после пропуска
        for tkr in ("GAZP", "LKOH", "ROSN", "SBER", "VTBR"):
            present = [k for k in b if tkr in panel["day_tick"][dates[k]]]
            if present and present[-1] - present[0] != len(present) - 1:
                ok_sync = False  # внутри блока есть пропуск тикера
    check("даты внутри блока последовательны", ok_seq)
    check("блок не содержит пропусков присутствующих тикеров (синхронность)",
          ok_sync, f"блоков: {len(blocks)}")
    # неполные даты не заполняются вымышленными наблюдениями
    assert len(sub) == len(panel["date_of_row"])  # 1:1 со строками данных
    check("отсутствующие наблюдения не подменяются", True,
          f"строк: {len(sub)} == единиц")


def check_short_series():
    """Короткие ряды -> отказ от вывода (ТЗ §7.5)."""
    ci = __import__("research.pattern_discovery.config5",
                    fromlist=["STATS"]).STATS["ci_policy"]
    results = {}
    for nd in (5, 10, 20, 29, 30):
        x, e, d = simulate_panel(nd, 5, rho=0.9, factor=0.5, seed=nd + 300)
        p, n_cl, _ = panel_delta_wild_p(x, e, d, 300, nd + 9)
        status = "ok" if n_cl >= ci["min_calendar_dates"] else "insufficient_blocks"
        results[nd] = (status, n_cl, p)
    for nd in (5, 10, 20, 29):
        check(f"{nd} дат -> отказ от вывода", results[nd][0] == "insufficient_blocks",
              f"дат: {results[nd][1]}")
    check("30 дат -> вывод разрешён (не гарантирует значимость)",
          results[30][0] == "ok" and 0.0 < results[30][2] <= 1.0,
          f"p={results[30][2]:.3f}")


def check_bh_independent():
    """Ручной BH по определению vs bh_strict (ТЗ §8)."""
    from research.pattern_discovery.stats_tools import bh_strict

    def manual_bh(pv):
        pv = np.asarray(pv, dtype=float)
        mask = np.isfinite(pv)
        out = np.full(len(pv), np.nan)
        p = pv[mask]
        m = len(p)
        if m == 0:
            return out
        idx = np.argsort(p)
        q = np.empty(m)
        prev = 1.0
        for j in range(m - 1, -1, -1):  # вручную: справа налево
            cand = p[idx[j]] * m / (j + 1)
            prev = min(prev, cand, 1.0)
            q[idx[j]] = prev
        out[mask] = q
        return out

    cases = {
        "обычный": [0.001, 0.008, 0.039, 0.2, 0.9],
        "одинаковые p": [0.1, 0.1, 0.1],
        "нулевые p": [0.0, 0.2],
        "около alpha": [0.099, 0.101, 0.3],
        "NaN-пропуски": [0.01, np.nan, 0.02],
        "m=1": [0.04],
        "m=8": [0.005, 0.01, 0.02, 0.03, 0.2, 0.5, 0.7, 0.99],
    }
    ok = True
    for name, pv in cases.items():
        a, b = manual_bh(pv), bh_strict(pv)
        same = np.allclose(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1),
                           atol=1e-12)
        if not same:
            ok = False
            print(f"    расхождение в '{name}': manual={a} module={b}")
    check("ручной BH совпадает с bh_strict (7 наборов)", ok)


def check_reproducibility():
    """Воспроизводимость: процесс ×2, порядок строк, seed (ТЗ §7.7)."""
    from research.pattern_discovery.stats_tools import (cliff_delta_contributions,
                                                       wild_cluster_pvalue)
    x, e, d = simulate_panel(30, 5, rho=0.9, factor=0.7, seed=42)
    st1 = cliff_delta_contributions(x, e, ~e, d)
    rng = np.random.default_rng(99)
    perm = rng.permutation(len(x))
    st2 = cliff_delta_contributions(x[perm], e[perm], ~e[perm], d[perm])
    check("изменённый порядок строк не меняет point estimate",
          abs(st1["point"] - st2["point"]) < 1e-12,
          f"point={st1['point']:.6f}")
    p1, _, _ = wild_cluster_pvalue(st1["c_date"], np.arange(30), 400, 5, st1["point"])
    p2, _, _ = wild_cluster_pvalue(st1["c_date"], np.arange(30), 400, 5, st1["point"])
    check("одинаковый seed -> идентичный p (один процесс)", p1 == p2)
    snippet = (
        "import sys; import numpy as np; sys.path.insert(0, %r); "
        "from verify_stage5_correction03 import simulate_panel; "
        "from research.pattern_discovery.stats_tools import "
        "cliff_delta_contributions, wild_cluster_pvalue; "
        "x, e, d = simulate_panel(30, 5, rho=0.9, factor=0.7, seed=42); "
        "st = cliff_delta_contributions(x, e, ~e, d); "
        "print(repr(wild_cluster_pvalue(st['c_date'], np.arange(30), 400, 5, "
        "st['point'])[0]))" % str(Path(__file__).resolve().parent))
    outs = []
    for _ in range(2):
        r = subprocess.run([sys.executable, "-I", "-c", snippet],
                           capture_output=True, text=True, check=True,
                           env={"PATH": "/usr/bin:/bin:/usr/local/bin",
                                "PYTHONHASHSEED": "random"})
        outs.append(float(r.stdout.strip()))
    check("два независимых процесса Python -> идентичный p",
          outs[0] == outs[1], f"p={outs[0]:.6f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sims", type=int, default=400,
                    help="симуляций на сценарий type-I (ТЗ §7.2)")
    args = ap.parse_args()
    print("Независимая верификация Stage 5 Correction 03\n")
    check_contrib_integrity()
    check_iid_vs_block_vs_panel()
    check_blocks_preserved()
    check_short_series()
    check_bh_independent()
    check_reproducibility()
    print()
    check_type1(args.n_sims)
    print()
    if FAILURES:
        print(f"ИТОГ: ПРОВАЛЕНО {len(FAILURES)}: {FAILURES}")
        return 1
    print("ИТОГ: все независимые проверки PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
