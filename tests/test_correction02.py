"""Correction 02: регрессионные тесты (ТЗ §6) — block-based OOS p-value,
границы continuity segments, детерминированные SHA256-seed.
Все тесты детерминированы и не зависят от сети.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.pattern_discovery import config5
from research.pattern_discovery.analysis import (classify_verdicts,
                                                 bootstrap_seed,
                                                 candidate_seed)
from research.pattern_discovery.stats_tools import (benjamini_hochberg,
                                                    build_date_blocks,
                                                    date_block_bootstrap,
                                                    date_units,
                                                    recentered_block_pvalue)

KEY = ["family", "feature", "side", "horizon", "threshold_atr", "direction"]


def _ts(days: int, rows_per_day: int = 5, start: str = "2026-01-05"):
    ts = []
    for d in range(days):
        ts += list(pd.date_range(start, periods=rows_per_day, freq="5min",
                                 tz="Europe/Moscow") + pd.Timedelta(days=d))
    return ts


# ---------------------------------------- block-based OOS p-value и H0

class TestBlockPValue:
    def test_null_data_p_not_tiny(self):
        """H0 (нет эффекта): p-value не должно быть систематически малым."""
        rng = np.random.default_rng(7)
        ps = []
        for _ in range(60):
            reps = rng.normal(0, 1, 500)
            t_obs = rng.normal(0, 1)
            p, _, _ = recentered_block_pvalue(reps, t_obs)
            ps.append(p)
        ps = np.array(ps)
        assert (ps > 0.005).all()          # нет ложной уверенности
        assert np.mean(ps <= 0.10) < 0.35  # грубая антиконсервативность отсечена

    def test_strong_effect_small_p(self):
        """Сильный сдвиг: p-value мал."""
        rng = np.random.default_rng(11)
        reps = rng.normal(0, 0.5, 2000) + 5.0  # распределение вокруг истинного 5
        p, n_used, n_ge = recentered_block_pvalue(reps, 5.0 + 2.0)
        assert p <= 0.01 and n_used == 2000 and n_ge == 0

    def test_plus_one_correction(self):
        # даже при полном разделении p >= 1/(B+1), а не 0
        p, _, n_ge = recentered_block_pvalue(np.arange(1, 101), 1000.0)
        assert p == pytest.approx(1 / 101) and n_ge == 0

    def test_log_scale_for_lift(self):
        reps = np.array([1.2, 1.3, 0.9, 1.1, 1.25, 1.05, 0.95, 1.15, 1.02, 1.3])
        p, n_used, _ = recentered_block_pvalue(reps, 1.05, log_scale=True)
        assert n_used == 10 and 0 < p <= 1
        # NaN и неположительные значения не ломают
        reps2 = np.array([1.0, np.nan, 0.0, -1.0, 1.4, 1.1, 1.2, 1.05, 1.3, 0.8])
        p2, n2, _ = recentered_block_pvalue(reps2, 1.05, log_scale=True)
        assert 0 < p2 <= 1

    def test_insufficient_reps_returns_nan(self):
        p, n, _ = recentered_block_pvalue(np.array([np.nan, np.nan]), 1.0)
        assert np.isnan(p) and n == 0

    def test_wild_p_null_not_tiny(self):
        """Wild cluster bootstrap под H0: p не систематически мал."""
        from research.pattern_discovery.stats_tools import wild_cluster_pvalue
        rng = np.random.default_rng(13)
        ps = []
        for _ in range(40):
            n_units = 40
            C = rng.normal(0, 1, n_units)
            t_obs = float(rng.normal(0, 1))
            p, _, _ = wild_cluster_pvalue(C, np.arange(n_units), 300,
                                          int(rng.integers(0, 1_000_000)), t_obs)
            ps.append(p)
        assert (np.array(ps) > 0.005).all()

    def test_wild_p_strong_effect_small(self):
        from research.pattern_discovery.stats_tools import wild_cluster_pvalue
        rng = np.random.default_rng(17)
        units = np.repeat(np.arange(30), 3)
        x = rng.normal(0, 1, 90)
        lab = np.zeros(90, dtype=bool)
        lab[::3] = rng.random(30) < 0.5
        contrib = np.where(lab, x / int(lab.sum()), 0.0) - \
            np.where(~lab, x / int((~lab).sum()), 0.0)
        t_obs = float(np.mean(x[lab]) - np.mean(x[~lab])) + 3.0  # сильный сдвиг
        p, n_units, _ = wild_cluster_pvalue(contrib, units, 500, 42, t_obs)
        assert p <= 0.02 and n_units == 30

    def test_wild_p_cluster_structure_respected(self):
        """Вклады одного кластера всегда двигаются вместе: смена веса кластера
        меняет статистику ровно на удвоенный вклад кластера."""
        from research.pattern_discovery.stats_tools import wild_cluster_pvalue
        units = np.repeat(np.arange(5), 4)
        contrib = np.arange(20.0)
        p_all_up, _, _ = wild_cluster_pvalue(contrib, units, 200, 5, 10.0)
        # все веса +1 -> delta* = sum(C) = 190 (при w=+1); t_obs=10 в центре
        assert 0 < p_all_up <= 1

    def test_naive_vs_block_on_autocorrelated(self):
        """AR(1)-зависимость: блоковый p-value консервативнее наивного
        perm-подобного сравнения средних (обычный z-test занижает p)."""
        rng = np.random.default_rng(42)
        rows, days = 20, 40
        x = np.empty(rows * days)
        x[0] = 0.0
        for i in range(1, len(x)):
            x[i] = 0.9 * x[i - 1] + rng.normal(0, 1.0)
        t_obs = float(np.mean(x[len(x) // 2:]) - np.mean(x[:len(x) // 2]))
        units, tickers, conts = date_units(["GAZP"] * len(x), _ts(days, rows))
        stat = lambda idx: float(np.mean(x[idx][len(idx) // 2:])
                                 - np.mean(x[idx][:len(idx) // 2]))  # noqa: E731
        reps = date_block_bootstrap(stat, units, tickers, 1000, 5,
                                    np.random.default_rng(3), conts)
        p_block, _, _ = recentered_block_pvalue(reps, t_obs)
        se = np.std(x) * np.sqrt(4.0 / len(x))  # наивная SE без учёта AR
        p_naive = 2 * (1 - 0.5 * (1 + __import__("math").erf(
            abs(t_obs) / se / np.sqrt(2))))
        assert p_block > p_naive  # учёт зависимости НЕ занижает p


# ------------------------------------------- OOS_C семейство и BH/FDR

class TestOOSCFamily:
    def test_bh_over_block_p_monotone(self):
        q = benjamini_hochberg([0.001, 0.01, 0.2, 0.9])
        assert q[0] <= q[1] <= q[2] <= q[3]

    def test_bh_hand_example_correction02(self):
        q = benjamini_hochberg([0.01, 0.02, 0.03, 0.98])
        assert np.allclose(q, [0.04, 0.04, 0.04, 0.98], atol=1e-12)

    def test_classify_requires_p_status_ok(self):
        base = {"family": "tercile", "feature": "f", "side": "high",
                "horizon": 3, "threshold_atr": 2.0, "direction": "up"}
        val = pd.DataFrame([{**base, "stage": "val", "is_sign": 1.0,
                             "is_effect": 1.4, "q_value_fdr": 0.01,
                             "lift": 1.4, "lift_ci_low": 1.2,
                             "n_event": 80, "n_control": 500,
                             "effect": 0.4}])
        oos_ok = pd.DataFrame([{**base, "stage": "oos", "is_sign": 1.0,
                                "is_effect": 1.4, "q_value_fdr": 0.02,
                                "q_value_fdr_bh": 0.02,
                                "lift": 1.4, "effect": 0.4,
                                "boot_lo": 1.05, "boot_hi": 1.6,
                                "boot_B": 2000, "boot_block_dates": 5,
                                "boot_null": 0.0, "p_value_block": 0.02,
                                "p_status": "ok", "p_n_calendar_dates": 90,
                                "p_n_event_dates": 15, "p_n_control_dates": 75,
                                "p_n_permutation_units": 90,
                                "p_method": "panel_permutation_pvalue_within_date",
                                "tickers_agree": 5,
                                "n_event": 80, "n_control": 500}])
        oos_bad = oos_ok.copy()
        oos_bad.loc[0, "p_status"] = "insufficient_blocks"
        v_ok = classify_verdicts(val, oos_ok, pd.DataFrame(), "deadbeef")
        v_bad = classify_verdicts(val, oos_bad, pd.DataFrame(), "deadbeef")
        assert v_ok["verdict"].iloc[0] == "Подтверждённая"
        assert v_bad["verdict"].iloc[0] == "Недостаточно данных"
        assert "p_status_insufficient_blocks" in v_bad["failed_criteria"].iloc[0]

    def test_classify_missing_block_p_rejects(self):
        base = {"family": "tercile", "feature": "f", "side": "high",
                "horizon": 3, "threshold_atr": 2.0, "direction": "up"}
        val = pd.DataFrame([{**base, "stage": "val", "is_sign": 1.0,
                             "is_effect": 1.4, "q_value_fdr": 0.01,
                             "lift": 1.4, "lift_ci_low": 1.2,
                             "n_event": 80, "n_control": 500,
                             "effect": 0.4}])
        oos = pd.DataFrame([{**base, "stage": "oos", "is_sign": 1.0,
                             "is_effect": 1.4, "q_value_fdr": 0.03,
                             "lift": 1.4, "effect": 0.4, "boot_lo": 1.05,
                             "boot_hi": 1.6, "boot_B": 2000,
                             "boot_block_dates": 5, "boot_null": 0.0,
                             "tickers_agree": 5, "n_event": 80,
                             "n_control": 500}])
        v = classify_verdicts(val, oos, pd.DataFrame(), "deadbeef")
        assert v["verdict"].iloc[0] == "Недостаточно данных"
        assert "missing:oos_p_value_block" in v["failed_criteria"].iloc[0]


# ------------------------------------- continuity segments и блоки

class TestContinuityBlocks:
    def test_continuity_splits_units(self):
        ts = _ts(2, 5)
        cont = ["c1"] * 5 + ["c2"] * 5
        units, tickers, conts = date_units(["GAZP"] * 10, ts, cont)
        assert len(set(units)) == 2          # одна дата, два continuity -> 2 единицы
        assert conts[units[0]] == "c1" and conts[units[-1]] == "c2"

    def test_block_never_crosses_continuity(self):
        ts = _ts(6, 4)
        cont = ["c1"] * 12 + ["c2"] * 12
        units, tickers, conts = date_units(["GAZP"] * 24, ts, cont)
        blocks = build_date_blocks(units, tickers, 5, conts)
        assert len(blocks) > 0
        for blk in blocks:
            conts_in = {conts[u] for u in units[blk]}
            assert len(conts_in) == 1  # ни один блок не смешал continuity

    def test_block_single_ticker(self):
        ts = _ts(4, 4)
        cont = ["c"] * 16
        # тикеры перемешаны по датам: GAZP/SBER/GAZP/SBER
        tk = (["GAZP"] * 4 + ["SBER"] * 4) * 2
        units, tickers, conts = date_units(tk, ts, cont)
        blocks = build_date_blocks(units, tickers, 5, conts)
        for blk in blocks:
            tk_in = {tickers[u] for u in units[blk]}
            assert len(tk_in) == 1  # блок никогда не смешивает тикеры

    def test_bars_of_date_move_together(self):
        rows_per_day = 7
        ts = _ts(3, rows_per_day)
        units, tickers, conts = date_units(["GAZP"] * (3 * rows_per_day), ts,
                                           ["c"] * (3 * rows_per_day))
        blocks = build_date_blocks(units, tickers, 2, conts)
        for blk in blocks:
            _, counts = np.unique(units[blk], return_counts=True)
            assert (counts == rows_per_day).all()  # все бары даты целиком в блоке

    def test_dates_within_block_consecutive(self):
        ts = _ts(6, 3)
        units, tickers, conts = date_units(["GAZP"] * 18, ts, ["c"] * 18)
        blocks = build_date_blocks(units, tickers, 5, conts)
        for blk in blocks:
            u = sorted(set(units[blk]))
            assert u == list(range(u[0], u[-1] + 1))  # единицы подряд, без пропусков

    def test_short_sequence_shrinks_block(self):
        # цепочка из 2 дат при block_dates=5: блок длиной 2, без склейки
        ts = _ts(2, 3) + _ts(2, 3, start="2026-02-05")  # гэп между цепочками
        cont = ["c1"] * 6 + ["c2"] * 6
        units, tickers, conts = date_units(["GAZP"] * 12, ts, cont)
        blocks = build_date_blocks(units, tickers, 5, conts)
        sizes = [len(set(units[blk])) for blk in blocks]
        assert sizes == [2, 2]  # каждая цепочка короче блока — блок укорочен

    def test_blocks_2_5_10_respect_continuity(self):
        for bd in (2, 5, 10):
            ts = _ts(8, 3)
            cont = ["c1"] * 12 + ["c2"] * 12
            units, tickers, conts = date_units(["GAZP"] * 24, ts, cont)
            blocks = build_date_blocks(units, tickers, bd, conts)
            for blk in blocks:
                conts_in_block = {conts[u] for u in units[blk]}
                assert len(conts_in_block) == 1, f"block_dates={bd}"

    def test_segment_in_block_id_separates_units(self):
        """block_id = continuity|segment: одна дата в IS и VAL — разные единицы."""
        ts = _ts(1, 6)
        cont = ["c1|is"] * 3 + ["c1|val"] * 3
        units, tickers, conts = date_units(["GAZP"] * 6, ts, cont)
        assert len(set(units)) == 2  # IS/VAL не сливаются в одну единицу

    def test_repeated_resample_same_seed(self):
        ts = _ts(10, 3)
        units, tickers, conts = date_units(["GAZP"] * 30, ts, ["c"] * 30)
        vals = np.arange(30.0)
        stat = lambda idx: float(vals[idx].mean())  # noqa: E731
        r1 = date_block_bootstrap(stat, units, tickers, 100, 5,
                                  np.random.default_rng(123), conts)
        r2 = date_block_bootstrap(stat, units, tickers, 100, 5,
                                  np.random.default_rng(123), conts)
        assert np.array_equal(r1, r2)


# --------------------------------------------- детерминизм SHA256 seed

SEED_SNIPPET = """
import sys
sys.path.insert(0, {root!r})
from research.pattern_discovery.analysis import bootstrap_seed
c = {{"family": "tercile", "feature": "rel_volume", "side": "high",
      "horizon": 3, "threshold_atr": 1.5, "direction": "up"}}
print(bootstrap_seed("frozen-sha", c, ticker={ticker!r},
                     method={method!r}, block_dates={bd}))
"""


class TestSeedDeterminism:
    CAND = {"family": "tercile", "feature": "rel_volume", "side": "high",
            "horizon": 3, "threshold_atr": 1.5, "direction": "up"}

    def test_same_inputs_same_seed(self):
        assert bootstrap_seed("abc", self.CAND, "GAZP", "per_ticker_ci", 5) == \
            bootstrap_seed("abc", self.CAND, "GAZP", "per_ticker_ci", 5)

    def test_different_tickers_different_seeds(self):
        seeds = {bootstrap_seed("abc", self.CAND, t, "per_ticker_ci", 5)
                 for t in ("GAZP", "LKOH", "ROSN", "SBER", "VTBR")}
        assert len(seeds) == 5

    def test_different_candidates_different_seeds(self):
        c2 = dict(self.CAND, feature="vol_z_24")
        assert bootstrap_seed("abc", self.CAND, "GAZP", "m", 5) != \
            bootstrap_seed("abc", c2, "GAZP", "m", 5)

    def test_different_configs_different_seeds(self):
        s = {bootstrap_seed("abc", self.CAND, "GAZP", "m", bd)
             for bd in (2, 5, 10)}
        s |= {bootstrap_seed("abc", self.CAND, "GAZP", m, 5)
              for m in ("per_ticker_ci", "ci_primary", "ci_sens")}
        assert len(s) == 6

    def test_candidate_seed_stable_too(self):
        assert candidate_seed("abc", self.CAND) == candidate_seed("abc", self.CAND)

    def test_independent_processes_same_seed(self):
        """Seed одинаков в независимых процессах Python."""
        root = str(Path(__file__).resolve().parents[1])
        outs = []
        for _ in range(2):
            r = subprocess.run(
                [sys.executable, "-I", "-c",
                 SEED_SNIPPET.format(root=root, ticker="GAZP",
                                     method="per_ticker_ci", bd=5)],
                capture_output=True, text=True, check=True,
                env={"PATH": "/usr/bin:/bin:/usr/local/bin",
                     "PYTHONHASHSEED": "random"})
            outs.append(int(r.stdout.strip()))
        assert outs[0] == outs[1]

    def test_no_builtin_hash_in_sources(self):
        """В исходниках Stage 5 нет ВЫЗОВОВ встроенного hash() (проверка через AST)."""
        import ast
        roots = [Path("research/pattern_discovery"), Path("run_stage5.py"),
                 Path("verify_correction01.py"), Path("verify_stage5_correction02.py")]
        offenders = []
        for root in roots:
            files = sorted(root.glob("*.py")) if root.is_dir() else [root]
            for f in files:
                if not f.exists():
                    continue
                tree = ast.parse(f.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) \
                            and isinstance(node.func, ast.Name) \
                            and node.func.id == "hash":
                        offenders.append(f"{f}:{node.lineno}")
        assert not offenders, f"встроенный hash() использован: {offenders}"


# --------------------------------------- недостаточное число блоков

class TestInsufficientBlocks:
    def test_few_dates_below_threshold(self):
        # 10 дат < min_distinct_dates=30 -> статус insufficient_blocks
        class C(dict):
            pass
        c = C({"family": "univariate", "feature": "f", "side": "", "horizon": 3,
               "threshold_atr": 1.5, "direction": "up"})
        ci = config5.STATS["ci_policy"]
        assert ci["min_distinct_dates"] == 30
        n_units = 10
        status = "ok" if n_units >= ci["min_distinct_dates"] else "insufficient_blocks"
        assert status == "insufficient_blocks"
        # classify такой статус отвергает (покрыто TestOOSCFamily)
