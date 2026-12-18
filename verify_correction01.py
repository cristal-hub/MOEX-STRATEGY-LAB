#!/usr/bin/env python3
"""Correction 01 — независимая проверка реализации (ТЗ §11).

Эталонные расчёты написаны С НУЛЯ (без вызова функций модуля) и сравниваются
с результатами модуля; проверяются вердикты реального пересчёта, терцили,
строгий JSON, свойство AR(1)-бутстрапа и повторяемость сида.

Запуск: python verify_correction01.py [--run-dir reports/stage5/S5_<id>]
"""
from __future__ import annotations

import argparse
import json
import math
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


# ------------------------------------------------- эталонные реализации

def ref_mannwhitney_u_p(x, y):
    """MW U и двусторонний p: ранги через сортировку, поправка на связки."""
    nx, ny = len(x), len(y)
    z_all = sorted([(float(v), 0) for v in x] + [(float(v), 1) for v in y])
    ranks = [0.0] * len(z_all)
    i = 0
    tie_sum = 0.0
    while i < len(z_all):
        j = i
        while j + 1 < len(z_all) and z_all[j + 1][0] == z_all[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        if t > 1:
            tie_sum += t ** 3 - t
        i = j + 1
    r1 = sum(r for r, (_, g) in zip(ranks, z_all) if g == 0)
    u1 = r1 - nx * (nx + 1) / 2
    n = nx + ny
    var = nx * ny / 12 * ((n + 1) - tie_sum / (n * (n - 1)))
    if var <= 0:
        return u1, 1.0
    zz = (abs(u1 - nx * ny / 2) - 0.5) / math.sqrt(var)
    p = 0.5 * math.erfc(zz / math.sqrt(2))
    return u1, min(1.0, 2 * p)


def ref_cliffs_delta(x, y):
    """Cliff's delta честным двойным циклом: P(x>y) - P(x<y)."""
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / (len(x) * len(y))


def ref_bh(pvals):
    """BH q-values явным циклом: q_i = min_{j>=i} m*p_j/j, монотонизация."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(1.0, m * pvals[idx] / rank)
        running = min(running, val)
        q[idx] = running
    return q


def ref_wilson(k, n, z=1.959963985):
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def ref_katz(k1, n1, k2, n2, z=1.959963985):
    if min(k1, k2) <= 0:
        return float("nan"), float("nan")
    p1, p2 = k1 / n1, k2 / n2
    se = math.sqrt((1 - p1) / k1 + (1 - p2) / k2)
    r = p1 / p2
    return r * math.exp(-z * se), r * math.exp(z * se)


def ref_two_prop_z(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return float("nan"), 1.0
    p1, p2 = k1 / n1, k2 / n2
    pp = (k1 + k2) / (n1 + n2)
    var = pp * (1 - pp) * (1 / n1 + 1 / n2)
    if var <= 0:
        return p1 - p2, 1.0
    zed = abs(p1 - p2) / math.sqrt(var)
    return p1 - p2, min(1.0, 2 * 0.5 * math.erfc(zed / math.sqrt(2)))


# ------------------------------------------------------------ проверки

def check_reference_math():
    rng = np.random.default_rng(2026)
    from research.pattern_discovery.stats_tools import (cliffs_delta,
                                                        mann_whitney_u,
                                                        benjamini_hochberg,
                                                        two_prop_z, wilson_ci,
                                                        lift_ci_katz)
    x = rng.normal(0.4, 1.0, 137)
    y = rng.normal(0.0, 1.0, 219)
    x = np.concatenate([x, [1.0, 1.0, 2.0]])  # связки
    y = np.concatenate([y, [1.0, 0.5]])

    u_mod, p_mod = mann_whitney_u(x, y)
    u_ref, p_ref = ref_mannwhitney_u_p(x, y)
    check("MW U/p vs эталон (со связками)",
          abs(u_mod - u_ref) < 1e-9 and abs(p_mod - p_ref) < 1e-9,
          f"U={u_mod:.6f}/{u_ref:.6f}, p={p_mod:.6f}/{p_ref:.6f}")

    d_mod = cliffs_delta(x, y)
    d_ref = ref_cliffs_delta(list(x), list(y))
    check("Cliff's delta vs эталон O(n*m)",
          abs(d_mod - d_ref) < 1e-9, f"delta={d_mod:.6f}/{d_ref:.6f}")

    ps = list(rng.uniform(0.001, 0.9, 40))
    q_mod = benjamini_hochberg(ps)
    q_ref = ref_bh(ps)
    check("BH/FDR vs эталон (m=40)",
          np.allclose(q_mod, q_ref, atol=1e-12),
          f"max|diff|={float(np.max(np.abs(np.array(q_mod) - q_ref))):.2e}")

    k, n = 33, 400
    w_mod = wilson_ci(k, n)
    w_ref = ref_wilson(k, n)
    check("Wilson CI vs эталон",
          all(abs(a - b) < 1e-12 for a, b in zip(w_mod, w_ref)),
          f"[{w_mod[0]:.6f},{w_mod[1]:.6f}] vs [{w_ref[0]:.6f},{w_ref[1]:.6f}]")

    kz_mod = lift_ci_katz(60, 300, 300, 2000)
    kz_ref = ref_katz(60, 300, 300, 2000)
    check("Katz lift-CI vs эталон",
          all(abs(a - b) < 1e-12 for a, b in zip(kz_mod, kz_ref)),
          f"lift CI [{kz_mod[0]:.4f},{kz_mod[1]:.4f}]")

    _, pz_mod = two_prop_z(60, 300, 45, 400)
    _, pz_ref = ref_two_prop_z(60, 300, 45, 400)
    check("two-prop z vs эталон", abs(pz_mod - pz_ref) < 1e-12,
          f"p={pz_mod:.6f}/{pz_ref:.6f}")


def check_bh_hand_example():
    from research.pattern_discovery.stats_tools import benjamini_hochberg
    q = benjamini_hochberg([0.01, 0.02, 0.03, 0.98])
    # вручную: m=4; q_(i)=min_{j>=i} 4*p_j/j -> [0.04, 0.04, 0.04, 0.98]
    check("BH на ручном примере [0.01,0.02,0.03,0.98]",
          bool(np.allclose(q, [0.04, 0.04, 0.04, 0.98], atol=1e-12)),
          f"q={[round(float(v), 4) for v in q]}")


def pytest_approx(values):
    return values


def check_tercile_disjoint(run_dir: Path, expect_defects: bool = False):
    ter = pd.read_csv(run_dir / "screen_tercile_is.csv")
    grp = ter.groupby(["feature", "horizon", "threshold_atr", "direction"])
    bad = 0
    for _, g in grp:
        lows = g[g["side"] == "low"]
        highs = g[g["side"] == "high"]
        if not len(lows) or not len(highs):
            continue
        n_low, n_mid, n_high = (int(lows["n_group"].iloc[0]),
                                int(lows["n_mid"].iloc[0]),
                                int(highs["n_group"].iloc[0]))
        n_base = int(lows["n_base"].iloc[0])
        mid_lo = int(lows["n_mid"].iloc[0])
        mid_hi = int(highs["n_mid"].iloc[0])
        if n_low + n_mid + n_high != n_base or mid_lo != mid_hi:
            bad += 1
    if expect_defects:
        check("дефект №3 воспроизведён на историческом прогоне (контаминированный mid)",
              bad > 0, f"групп: {len(grp)}, нарушений: {bad} (все 1260 ожидаемо)")
    else:
        check("терцили IS: low+mid+high == n_base и mid чистый",
              bad == 0, f"проверено групп: {len(grp)}, нарушений: {bad}")


def check_verdict_gating(run_dir: Path, old_dir: Path):
    v = pd.read_csv(run_dir / "verdicts.csv")
    if not len(v):
        print("[SKIP] вердиктов нет — проверка пропусков по факту")
        return
    conf = v[v["verdict"] == "Подтверждённая"]
    if "oos_boot_lo" not in conf.columns:
        print("[SKIP] это исторический прогон без CI в verdicts — "
              "gating проверяется после пересчёта Correction 01")
        return
    bad_q = conf[conf["oos_q_value_fdr"] >= 0.10]
    check("ни одно подтверждение не имеет oos_q >= 0.10",
          len(bad_q) == 0, f"подтверждённых {len(conf)}, с плохим q: {len(bad_q)}")
    bad_ci = conf[~((conf["oos_boot_lo"] > conf["oos_boot_null"])
                    | (conf["oos_boot_hi"] < conf["oos_boot_null"]))]
    check("ни одно подтверждение не имеет CI, накрывающего null",
          len(bad_ci) == 0, f"нарушений: {len(bad_ci)}")
    bad_b = conf[conf["oos_boot_B"] < 2000]
    check("все подтверждения имеют B>=2000", len(bad_b) == 0)
    bad_block = conf[conf["oos_boot_block_dates"] != 5]
    check("все подтверждения используют блок 5 торговых дат", len(bad_block) == 0)
    # историческое сравнение: старые подтверждённые с плохим q
    old = pd.read_csv(old_dir / "verdicts.csv")
    old_bad = old[(old["verdict"] == "Подтверждённая")
                  & (old["oos_q_value_fdr"] >= 0.10)]
    check("исторический прогон содержал подтверждения с oos_q>=0.10 (дефект №1)",
          len(old_bad) == 20, f"найдено {len(old_bad)} (ожидалось 20)")


def check_strict_json(run_dir: Path, expect_defects: bool = False):
    strict = lambda c: (_ for _ in ()).throw(ValueError(f"нестандартный {c}"))
    ok = True
    names = []
    for f in sorted(run_dir.glob("*.json")):
        try:
            json.loads(f.read_text(encoding="utf-8"), parse_constant=strict)
        except ValueError as e:
            ok = False
            names.append(f"{f.name}: {e}")
    if expect_defects:
        check("дефект №7 воспроизведён на историческом прогоне (NaN в JSON)",
              not ok, f"нарушения: {names[:1]}")
    else:
        check("все JSON прогона парсятся строгим стандартным парсером",
              ok, "; ".join(names[:3]) if names else
              f"файлов: {len(list(run_dir.glob('*.json')))}")
    vc = pd.read_csv(run_dir / "verdicts.csv") if (run_dir / "verdicts.csv").exists() \
        else pd.DataFrame()
    vj = json.loads((run_dir / "verdicts.json").read_text())["verdicts"] \
        if (run_dir / "verdicts.json").exists() else []
    check("verdicts.csv и verdicts.json согласованы",
          len(vc) == len(vj), f"csv={len(vc)}, json={len(vj)}")


def check_bootstrap_properties():
    rng = np.random.default_rng(101)
    from research.pattern_discovery.stats_tools import date_block_bootstrap, date_units
    rows_per_day, n_days = 20, 40
    n = rows_per_day * n_days
    x = np.empty(n)
    x[0] = 0.0
    for i in range(1, n):
        x[i] = 0.9 * x[i - 1] + rng.normal(0, 1.0)
    ts = []
    for d in range(n_days):
        ts += list(pd.date_range("2026-01-05", periods=rows_per_day, freq="5min",
                                 tz="Europe/Moscow") + pd.Timedelta(days=d))
    units, tickers = date_units(["GAZP"] * n, ts)
    stat = lambda idx: float(x[idx].mean())  # noqa: E731
    reps_block = date_block_bootstrap(stat, units, tickers, 800, 5,
                                      np.random.default_rng(1))
    reps_iid = np.array([float(x[np.random.default_rng(1000 + b).integers(0, n, n)].mean())
                         for b in range(800)])
    w_b = np.nanquantile(reps_block, 0.975) - np.nanquantile(reps_block, 0.025)
    w_i = np.quantile(reps_iid, 0.975) - np.quantile(reps_iid, 0.025)
    check("AR(1): date-block CI шире iid (зависимость не занижается)",
          w_b > w_i * 1.3, f"width block={w_b:.3f} vs iid={w_i:.3f}")
    # известный сдвиг: CI должен накрывать истинное среднее ряда
    lo, hi = (np.nanquantile(reps_block, 0.025), np.nanquantile(reps_block, 0.975))
    check("date-block CI накрывает фактическое среднее ряда",
          lo <= float(np.mean(x)) <= hi,
          f"mean={np.mean(x):.3f}, CI=[{lo:.3f},{hi:.3f}]")


def check_same_seed_reproducible(run_dir: Path):
    from research.pattern_discovery.analysis import (_feature_matrix,
                                                     _thin_mask,
                                                     bootstrap_effect_ci,
                                                     candidate_seed)
    from research.pattern_discovery.config5 import freeze_sha
    from research.pattern_discovery.frame import build_frames
    oos = pd.read_csv(run_dir / "candidates_oos.csv")
    snap = json.loads((run_dir / "snapshot.json").read_text())
    if not len(oos):
        print("[SKIP] нет OOS-кандидатов")
        return
    import tempfile
    data_dir = None
    # данные воспроизводим по manifest: используем реальные CSV владельца песочницы
    cand = Path("/home/z/my-project/stage_s2/MOEX-STRATEGY-LAB/data/raw")
    if not cand.exists():
        print("[SKIP] реальные CSV недоступны")
        return
    frame = build_frames("config", str(cand))
    tgt, _ = build_targets(frame)
    oos_matrix = _feature_matrix(frame.bars, tgt, "oos")
    row = oos.iloc[0]
    cuts = {}
    ter = pd.read_csv(run_dir / "screen_tercile_is.csv")
    for _, r in ter.iterrows():
        cuts[(r["feature"], int(r["horizon"]))] = (r["cut_low"], r["cut_high"])
    r1 = bootstrap_effect_ci(frame.bars, tgt, "oos", row, oos_matrix, cuts,
                             300, 5, np.random.default_rng(candidate_seed(snap["freeze_sha256"], row)))
    r2 = bootstrap_effect_ci(frame.bars, tgt, "oos", row, oos_matrix, cuts,
                             300, 5, np.random.default_rng(candidate_seed(snap["freeze_sha256"], row)))
    check("bootstrap: тот же сид -> тот же CI",
          r1["boot_lo"] == r2["boot_lo"] and r1["boot_hi"] == r2["boot_hi"],
          f"[{r1['boot_lo']:.4f},{r1['boot_hi']:.4f}]")


def build_targets(frame):
    from research.pattern_discovery.targets import build_targets_with_meta
    return build_targets_with_meta(frame.bars)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--old-dir",
                    default="reports/stage5/S5_4cf5a230a2d5")
    ap.add_argument("--expect-defects", action="store_true",
                    help="режим аудита исторического прогона: нарушения ожидаемы")
    args = ap.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else None
    if run_dir is None:
        dirs = sorted(Path("reports/stage5").glob("S5_*"))
        if not dirs:
            print("нет каталогов прогона; математические проверки всё равно выполняются")
        run_dir = dirs[-1]
    print(f"Прогон для проверки: {run_dir}\n")
    check_reference_math()
    check_bh_hand_example()
    if (run_dir / "screen_tercile_is.csv").exists():
        check_tercile_disjoint(run_dir, args.expect_defects)
    if (run_dir / "verdicts.csv").exists() and Path(args.old_dir).exists():
        vd = pd.read_csv(run_dir / "verdicts.csv")
        if "oos_boot_lo" in vd.columns:
            check_verdict_gating(run_dir, Path(args.old_dir))
        else:
            print("[SKIP] gating-проверки — прогон без CI (запустите после пересчёта)")
    if run_dir.exists():
        check_strict_json(run_dir, args.expect_defects)
    check_bootstrap_properties()
    check_same_seed_reproducible(run_dir)
    print()
    if FAILURES:
        print(f"ИТОГ: ПРОВАЛЕНО {len(FAILURES)}: {FAILURES}")
        return 1
    print("ИТОГ: все независимые проверки PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
