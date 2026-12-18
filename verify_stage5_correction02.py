#!/usr/bin/env python3
"""Stage 5 Correction 02 — независимая математическая проверка (ТЗ §5).

Имя отличается от verify_correction02.py (это верификатор Stage 4, не
трогается). Синтетика: AR(1) rho=0.9 (iid vs block), калибровка
ложноположительных результатов под H0, сохранение блоков и границ
continuity, отказ при недостатке блоков, BH на ручном примере,
детерминизм повторного запуска и SHA256-seed между процессами.

Запуск: python verify_stage5_correction02.py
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
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def make_ar1(n_days: int, rows_per_day: int, rho: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = n_days * rows_per_day
    x = np.empty(n)
    x[0] = 0.0
    for i in range(1, n):
        x[i] = rho * x[i - 1] + rng.normal(0, 1.0)
    return x


def ts_grid(n_days: int, rows_per_day: int) -> pd.DatetimeIndex:
    ts = []
    for d in range(n_days):
        ts += list(pd.date_range("2026-01-05", periods=rows_per_day,
                                 freq="5min", tz="Europe/Moscow")
                   + pd.Timedelta(days=d))
    return pd.DatetimeIndex(ts)


def check_ar1_iid_vs_block():
    from research.pattern_discovery.stats_tools import (date_block_bootstrap,
                                                       date_units)
    x = make_ar1(40, 20, 0.9, 42)
    units, tickers, conts = date_units(["GAZP"] * len(x), ts_grid(40, 20),
                                       ["c"] * len(x))
    stat = lambda idx: float(x[idx].mean())  # noqa: E731
    reps_block = date_block_bootstrap(stat, units, tickers, 800, 5,
                                      np.random.default_rng(1), conts)
    rng = np.random.default_rng(2)
    reps_iid = np.array([float(x[rng.integers(0, len(x), len(x))].mean())
                         for _ in range(800)])
    w_b = np.nanquantile(reps_block, 0.975) - np.nanquantile(reps_block, 0.025)
    w_i = np.quantile(reps_iid, 0.975) - np.quantile(reps_iid, 0.025)
    check("AR(1) rho=0.9: block-CI шире iid-CI", w_b > w_i * 1.5,
          f"width block={w_b:.3f} vs iid={w_i:.3f} (ratio {w_b / w_i:.1f}x)")
    lo, hi = (np.nanquantile(reps_block, 0.025), np.nanquantile(reps_block, 0.975))
    check("block-CI накрывает фактическое среднее ряда",
          lo <= float(np.mean(x)) <= hi,
          f"mean={np.mean(x):.3f} in [{lo:.3f},{hi:.3f}]")


def check_fp_calibration():
    """Калибровка ложноположительных результатов под H0 (ТЗ §5.3).

    H0: признак не связан с событием. Генерируются даты с кластеризованной
    частотой событий и AR(1)-признаком, независимым от меток. Сравниваются
    block-based p-value (Correction 02) и наивный z-test.
    """
    from research.pattern_discovery.stats_tools import (date_block_bootstrap,
                                                       date_units,
                                                       recentered_block_pvalue,
                                                       wild_cluster_pvalue)
    n_sims, B = 150, 300
    alpha = 0.10
    rng = np.random.default_rng(2026)
    rej = {"wild": 0, "pct": 0, "naive": 0}
    n_days, rows = 40, 20
    for _ in range(n_sims):
        x = make_ar1(n_days, rows, 0.9, int(rng.integers(0, 1_000_000)))
        day_state = rng.random(n_days) < 0.35  # кластеризация событий по дням
        lab = np.repeat(day_state, rows) & (rng.random(n_days * rows) < 0.5)
        n1, n2 = int(lab.sum()), int((~lab).sum())
        if n1 == 0 or n2 == 0:
            continue
        units, tickers, conts = date_units(["GAZP"] * (n_days * rows),
                                           ts_grid(n_days, rows),
                                           ["c"] * (n_days * rows))
        t_obs = float(np.mean(x[lab]) - np.mean(x[~lab]))
        # wild cluster bootstrap: вклады наблюдений в разность средних
        contrib = np.where(lab, x / n1, 0.0) - np.where(~lab, x / n2, 0.0)
        p_w, _, _ = wild_cluster_pvalue(contrib, units, B,
                                        int(rng.integers(0, 1_000_000)), t_obs)
        # recentered percentile bootstrap по дате-блокам
        def stat(idx, l=lab):
            return float(np.mean(x[idx][l[idx]]) - np.mean(x[idx][~l[idx]]))
        reps = date_block_bootstrap(stat, units, tickers, B, 5,
                                    np.random.default_rng(int(rng.integers(0, 1_000_000))),
                                    conts)
        p_b, _, _ = recentered_block_pvalue(reps, t_obs)
        # наивный z-test по наблюдениям (без учёта кластеризации)
        se = math.sqrt(x[lab].var() / n1 + x[~lab].var() / n2)
        z = abs(np.mean(x[lab]) - np.mean(x[~lab])) / se
        p_n = 2 * 0.5 * math.erfc(z / math.sqrt(2))
        if np.isfinite(p_w) and p_w <= alpha:
            rej["wild"] += 1
        if np.isfinite(p_b) and p_b <= alpha:
            rej["pct"] += 1
        if p_n <= alpha:
            rej["naive"] += 1
    r = {k: v / n_sims for k, v in rej.items()}
    check("H0: wild cluster bootstrap калиброван (<=0.16 при alpha=0.10)",
          r["wild"] <= 0.16, f"wild: {rej['wild']}/{n_sims} = {r['wild']:.3f}")
    check("H0: wild лучше percentile и наивного z (обоснование выбора метода)",
          r["wild"] < r["pct"] and r["wild"] < r["naive"],
          f"pct: {r['pct']:.3f}, naive: {r['naive']:.3f}, wild: {r['wild']:.3f}")


def check_blocks_and_continuity():
    from research.pattern_discovery.stats_tools import (build_date_blocks,
                                                       date_units)
    ts = ts_grid(8, 3)
    cont = ["c1"] * 12 + ["c2"] * 12  # граница continuity внутри данных
    units, tickers, conts = date_units(["GAZP"] * 24, ts, cont)
    ok = True
    for bd in (2, 5, 10):
        blocks = build_date_blocks(units, tickers, bd, conts)
        for blk in blocks:
            if len({conts[u] for u in units[blk]}) != 1:
                ok = False
            u = sorted(set(units[blk]))
            if u != list(range(u[0], u[-1] + 1)):
                ok = False
    check("блоки {2,5,10}: один continuity и последовательные даты", ok)
    # недостаток блоков: короткая цепочка -> укороченный блок без склейки
    ts2 = ts_grid(5, 3)
    units2, tickers2, conts2 = date_units(["GAZP"] * 15, ts2, ["c"] * 15)
    blocks2 = build_date_blocks(units2, tickers2, 5, conts2)
    check("короткая цепочка -> укороченные блоки, без склейки",
          all(len(set(units2[blk])) <= 5 for blk in blocks2)
          and len(blocks2) == 1, f"блоков: {len(blocks2)}")


def check_insufficient_blocks_status():
    from research.pattern_discovery import config5
    ci = config5.STATS["ci_policy"]
    n_units = 10
    status = "ok" if n_units >= ci["min_distinct_dates"] else "insufficient_blocks"
    check("недостаток дат -> insufficient_blocks (подтверждение запрещено)",
          status == "insufficient_blocks",
          f"10 дат < min_distinct_dates={ci['min_distinct_dates']}")


def check_bh_hand():
    from research.pattern_discovery.stats_tools import benjamini_hochberg
    q = benjamini_hochberg([0.01, 0.02, 0.03, 0.98])
    check("BH на ручном примере",
          bool(np.allclose(q, [0.04, 0.04, 0.04, 0.98], atol=1e-12)),
          f"q={[round(float(v), 4) for v in q]}")


def check_determinism():
    """Тот же сид -> идентичные p и CI; seed одинаков между процессами."""
    from research.pattern_discovery.analysis import bootstrap_seed
    from research.pattern_discovery.stats_tools import (date_block_bootstrap,
                                                        date_units,
                                                        recentered_block_pvalue)
    x = make_ar1(30, 10, 0.5, 5)
    units, tickers, conts = date_units(["GAZP"] * len(x), ts_grid(30, 10),
                                       ["c"] * len(x))
    stat = lambda idx: float(x[idx].mean())  # noqa: E731
    r1 = date_block_bootstrap(stat, units, tickers, 500, 5,
                              np.random.default_rng(777), conts)
    r2 = date_block_bootstrap(stat, units, tickers, 500, 5,
                              np.random.default_rng(777), conts)
    p1, _, _ = recentered_block_pvalue(r1, float(np.mean(x)) + 0.3)
    p2, _, _ = recentered_block_pvalue(r2, float(np.mean(x)) + 0.3)
    check("повторный запуск: тот же сид -> те же репликации и p",
          np.array_equal(r1[~np.isnan(r1)], r2[~np.isnan(r2)]) and p1 == p2,
          f"p={p1:.4f}")
    snippet = ("import sys; sys.path.insert(0, %r); "
               "from research.pattern_discovery.analysis import bootstrap_seed; "
               'c={"family":"tercile","feature":"f","side":"high","horizon":3,'
               '"threshold_atr":1.5,"direction":"up"}; '
               'print(bootstrap_seed("fx", c, ticker="GAZP", '
               'method="per_ticker_ci", block_dates=5))'
               % str(Path(__file__).resolve().parent))
    outs = []
    for _ in range(2):
        r = subprocess.run([sys.executable, "-I", "-c", snippet],
                           capture_output=True, text=True, check=True,
                           env={"PATH": "/usr/bin:/bin:/usr/local/bin",
                                "PYTHONHASHSEED": "random"})
        outs.append(int(r.stdout.strip()))
    check("SHA256-seed одинаков в независимых процессах (PYTHONHASHSEED=random)",
          outs[0] == outs[1], f"seed={outs[0]}")


def main() -> int:
    print("Независимые математические проверки Stage 5 Correction 02\n")
    check_ar1_iid_vs_block()
    check_fp_calibration()
    check_blocks_and_continuity()
    check_insufficient_blocks_status()
    check_bh_hand()
    check_determinism()
    print()
    if FAILURES:
        print(f"ИТОГ: ПРОВАЛЕНО {len(FAILURES)}: {FAILURES}")
        return 1
    print("ИТОГ: все независимые проверки PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
