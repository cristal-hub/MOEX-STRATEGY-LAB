"""Correction 03: панельная синхронная машина — регрессионные тесты (ТЗ §5-§8).

Все тесты детерминированы и не зависят от сети. Пропуски покрываются
10 кейсами §5.2, панельная синхронность — синтетикой с общим фактором.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.pattern_discovery import config5
from research.pattern_discovery.analysis import (candidate_panel_stats,
                                                 classify_verdicts,
                                                 panel_structure,
                                                 bootstrap_seed)
from research.pattern_discovery.stats_tools import (bh_strict,
                                                    cliff_delta_contributions,
                                                    panel_block_bootstrap_contrast,
                                                    panel_blocks_from_cuts,
                                                    percentile_ci,
                                                    prop_diff_contributions,
                                                    wild_cluster_pvalue)


def _panel(n_dates: int, tickers=("GAZP", "LKOH", "ROSN", "SBER", "VTBR"),
           seed: int = 1, common_factor: float = 0.5, missing: float = 0.0,
           date_of_missing: int | None = None):
    """Синтетическая панель: общий фактор + индивидуальные шумы + AR(1).

    Возвращает (x, e, date_idx) — строки всех тикеров всех дат.
    """
    rng = np.random.default_rng(seed)
    xs, es, ds = [], [], []
    f = 0.0
    for d in range(n_dates):
        f = common_factor * f + rng.normal(0, 1.0)  # AR(1) общий фактор
        for ti, tk in enumerate(tickers):
            if missing > 0 and rng.random() < missing:
                continue
            if date_of_missing is not None and d == date_of_missing and tk == tickers[0]:
                continue  # неполная дата: тикер отсутствует
            ar = 0.0
            for _ in range(6):
                ar = 0.9 * ar + rng.normal(0, 1.0 + 0.2 * ti)  # разная дисперсия
            xs.append(0.7 * f + ar)
            es.append(rng.random() < 0.3)
            ds.append(d)
    return (np.array(xs), np.array(es, dtype=bool), np.array(ds, dtype=int))


# ------------------------- панельная синхронность и календарь

class TestPanelSync:
    def test_one_weight_per_calendar_date(self):
        """Пять тикеров одной даты получают ОДИН вес (не 5 независимых)."""
        x, e, date_idx = _panel(30)
        ev, ct = e, ~e
        st = cliff_delta_contributions(x, ev, ct, date_idx)
        assert st["c_date"].shape[0] == 30
        # c_date агрегирует вклады ВСЕХ тикеров даты
        assert abs(st["c_date"].sum() - st["contrib"].sum()) < 1e-9
        # wild по датам: кластеров ровно n_dates, не ticker*dates
        p, n_cl, _ = wild_cluster_pvalue(st["c_date"], np.arange(30), 300, 7,
                                         st["point"])
        assert n_cl == 30

    def test_missing_ticker_is_not_zero(self):
        """Отсутствующий тикер — отсутствие данных, не нулевое наблюдение."""
        x1, e1, d1 = _panel(20, tickers=("GAZP", "SBER"), seed=5)
        st1 = cliff_delta_contributions(x1, e1, ~e1, d1)
        # та же панель, но GAZP нет ни на одной дате
        x2, e2, d2 = _panel(20, tickers=("SBER",), seed=5)
        st2 = cliff_delta_contributions(x2, e2, ~e2, d2)
        assert st1["valid"] and st2["valid"]
        assert st2["n1_d"].sum() < st1["n1_d"].sum()  # строк меньше, нулей нет

    def test_blocks_never_cross_gap_return(self):
        from research.pattern_discovery.analysis import calendar_diagnostics
        ts = []
        tickers = []
        for k, day in enumerate(pd.date_range("2026-01-05", periods=8, freq="D")):
            tks = ["GAZP", "SBER"] if k != 4 else ["SBER"]  # GAZP пропускает 5-ю дату
            for tk in tks:
                tickers.append(tk)
                ts.append(pd.Timestamp(day, tz="Europe/Moscow") + pd.Timedelta(hours=10))
        sub = pd.DataFrame({"ticker": tickers, "timestamp": ts,
                            "block_id": ["c1|is"] * len(tickers)})
        panel = panel_structure(sub)
        blocks = panel_blocks_from_cuts(panel["cut_before"], 5)
        # разрез перед возвращением GAZP: блок не содержит даты 4 и 5 вместе
        for b in blocks:
            assert not (3 in b and 5 in b), f"блок через разрыв: {b}"
        diag = calendar_diagnostics(panel)
        assert diag["n_dates_partial"] == 1
        assert diag["n_calendar_dates"] == 8

    def test_blocks_synchronize_all_tickers(self):
        """Все доступные тикеры даты ресэмплируются вместе."""
        x, e, date_idx = _panel(40)
        st = prop_diff_contributions(e, np.arange(len(x)) % 2 == 0,
                                     np.arange(len(x)) % 2 == 1, date_idx)
        blocks = panel_blocks_from_cuts(np.zeros(39, dtype=bool), 5)
        reps = panel_block_bootstrap_contrast(st, blocks, 200, 42)
        assert np.isfinite(reps).all()  # синхронная выборка не вырождается


# ------------------------------ estimand согласован (ТЗ §4)

class TestEstimandConsistency:
    def test_delta_sum_matches_point(self):
        x, e, date_idx = _panel(30, seed=9)
        st = cliff_delta_contributions(x, e, ~e, date_idx)
        assert abs(float(st["contrib"].sum()) - st["point"]) < 1e-8

    def test_prop_diff_sum_matches_point(self):
        x, e, date_idx = _panel(30, seed=9)
        grp = np.arange(len(x)) % 2 == 0
        st = prop_diff_contributions(e, grp, ~grp, date_idx)
        assert abs(float(st["contrib"].sum()) - st["point"]) < 1e-10

    def test_ci_on_same_estimand(self):
        """CI на той же величине, что point и p-value (панель, достаточные
        статистики блоков): percentile CI содержит point при H0-данных."""
        for seed in (3, 17, 29):
            x, e, date_idx = _panel(35, seed=seed, common_factor=0.7)
            st = cliff_delta_contributions(x, e, ~e, date_idx)
            blocks = panel_blocks_from_cuts(np.zeros(34, dtype=bool), 5)
            reps = panel_block_bootstrap_contrast(st, blocks, 800, seed + 1)
            lo, hi = percentile_ci(reps)
            if lo <= st["point"] <= hi:
                ok = True
                break
        else:
            ok = False
        assert ok, "percentile CI систематически не накрывает point"


# ------------------------------ пропуски: 10 кейсов §5.2

class TestMissingData:
    def _delta_case(self, x, ev, ct, date_idx):
        st = cliff_delta_contributions(x, ev, ct, date_idx)
        if not st["valid"]:
            return None
        assert abs(float(st["contrib"].sum()) - st["point"]) < 1e-8
        return st

    def test_case1_no_missing(self):
        rng = np.random.default_rng(11)
        n, D = 300, 30
        x = rng.normal(0, 1, n)
        date_idx = np.sort(rng.integers(0, D, n))
        ev = rng.random(n) < 0.3
        st = self._delta_case(x, ev, ~ev, date_idx)
        assert st is not None

    def test_cases_2_3_4_missing_share(self):
        for share in (0.01, 0.20, 0.50):
            rng = np.random.default_rng(12)
            n, D = 300, 30
            x = rng.normal(0, 1, n)
            x[rng.random(n) < share] = np.nan  # NaN остаются NaN
            date_idx = np.sort(rng.integers(0, D, n))
            ev = rng.random(n) < 0.3
            st = self._delta_case(x, ev, ~ev, date_idx)
            assert st is not None  # NaN исключены из пар, сумма сходится

    def test_case5_missing_concentrated_ticker(self):
        rng = np.random.default_rng(13)
        n_per, D, n_tk = 20, 30, 5
        xs, ds, tks = [], [], []
        for d in range(D):
            for ti in range(n_tk):
                vals = rng.normal(0, 1, n_per)
                if ti == 2 and d > D // 2:
                    vals[:] = np.nan  # один тикер пропал во второй половине
                xs.append(vals)
                ds += [d] * n_per
                tks += [f"T{ti}"] * n_per
        x = np.concatenate(xs)
        date_idx = np.array(ds)
        ev = rng.random(len(x)) < 0.3
        st = self._delta_case(x, ev, ~ev, date_idx)
        assert st is not None

    def test_case6_missing_concentrated_dates(self):
        rng = np.random.default_rng(14)
        n, D = 300, 30
        x = rng.normal(0, 1, n)
        date_idx = np.sort(rng.integers(0, D, n))
        x[np.isin(date_idx, [5, 6, 7])] = np.nan  # целые даты пустые
        ev = rng.random(n) < 0.3
        st = self._delta_case(x, ev, ~ev, date_idx)
        assert st is not None

    def test_case7_group_with_few_valid(self):
        rng = np.random.default_rng(15)
        n, D = 300, 30
        x = rng.normal(0, 1, n)
        date_idx = np.sort(rng.integers(0, D, n))
        ev = rng.random(n) < 0.3
        x[ev] = np.nan  # в event-группе почти нет валидных
        st = self._delta_case(x, ev, ~ev, date_idx)
        assert st is None  # группа вырождена -> отказ, не нули

    def test_case8_empty_group(self):
        rng = np.random.default_rng(16)
        n, D = 300, 30
        x = rng.normal(0, 1, n)
        date_idx = np.sort(rng.integers(0, D, n))
        ev = np.zeros(n, dtype=bool)
        st = self._delta_case(x, ev, ~ev, date_idx)
        assert st is None

    def test_case9_single_valid_ticker(self):
        x, e, date_idx = _panel(30, tickers=("GAZP",), seed=17)
        st = self._delta_case(x, e, ~e, date_idx)
        assert st is not None  # один тикер допустим: дата-кластеры сохранены

    def test_case10_missing_correlated_with_feature(self):
        """Пропуски зависят от величины признака: сумма вкладов всё равно
        сходится, но inference требует осторожности (документируется)."""
        rng = np.random.default_rng(18)
        n, D = 300, 30
        x = rng.normal(0, 1, n)
        x[x > 0.8] = np.nan  # MNAR: пропуски у больших значений
        date_idx = np.sort(rng.integers(0, D, n))
        ev = rng.random(n) < 0.3
        st = self._delta_case(x, ev, ~ev, date_idx)
        assert st is not None

    def test_nan_never_enters_numeric(self):
        rng = np.random.default_rng(19)
        n, D = 200, 25
        x = rng.normal(0, 1, n)
        x[:50] = np.nan
        date_idx = np.sort(rng.integers(0, D, n))
        ev = rng.random(n) < 0.3
        st = cliff_delta_contributions(x, ev, ~ev, date_idx)
        assert np.isfinite(st["S"]).all() and np.isfinite(st["point"])

    def test_row_order_invariance(self):
        rng = np.random.default_rng(20)
        n, D = 250, 28
        x = rng.normal(0, 1, n)
        x[rng.random(n) < 0.1] = np.nan
        date_idx = np.sort(rng.integers(0, D, n))
        ev = rng.random(n) < 0.3
        st1 = cliff_delta_contributions(x, ev, ~ev, date_idx)
        perm = rng.permutation(n)
        st2 = cliff_delta_contributions(x[perm], ev[perm], ~ev[perm], date_idx[perm])
        assert abs(st1["point"] - st2["point"]) < 1e-12


# ------------------------------ короткие ряды (ТЗ §7.5)

class TestShortSeries:
    @pytest.mark.parametrize("n_dates,expect", [(5, False), (10, False),
                                                (20, False), (29, False),
                                                (30, True)])
    def test_min_dates_gate_counts_unique_dates(self, n_dates, expect):
        x, e, date_idx = _panel(n_dates, seed=21)
        st = cliff_delta_contributions(x, e, ~e, date_idx)
        p, n_cl, _ = wild_cluster_pvalue(st["c_date"], np.arange(n_dates),
                                         300, 7, st["point"])
        status = "ok" if n_cl >= config5.STATS["ci_policy"]["min_calendar_dates"] \
            else "insufficient_blocks"
        assert (status == "ok") is expect
        # 5 тикеров не увеличивают число дат: n_cl == n_dates
        assert n_cl == n_dates


# ------------------------------ BH/FDR (ТЗ §8)

class TestBHCorrection03:
    def test_regular_case(self):
        # m=5: q_i = min_{j>=i} m*p_(j)/j
        q = bh_strict([0.001, 0.008, 0.039, 0.2, 0.9])
        assert np.allclose(q, [0.005, 0.02, 0.065, 0.25, 0.9], atol=1e-10)

    def test_equal_p_values(self):
        q = bh_strict([0.1, 0.1, 0.1])
        assert np.allclose(q, [0.1, 0.1, 0.1], atol=1e-12)

    def test_zero_p_values_not_invented(self):
        q = bh_strict([0.0, 0.2])
        assert q[0] == 0.0 and q[1] == 0.2

    def test_p_around_alpha(self):
        q = bh_strict([0.099, 0.101, 0.3])
        # m=3: q_(1)=min(0.297, q_(2))=0.1515 (монотонность BH)
        assert np.allclose(q, [0.1515, 0.1515, 0.3], atol=1e-10)
        assert q[0] >= q[1]

    def test_family_size_changes_q(self):
        p = [0.01, 0.02]
        q1 = bh_strict(p)
        q2 = bh_strict(p + [0.9])
        assert q2[0] > q1[0]  # больший family size -> менее строгий q
        assert q2[2] == pytest.approx(0.9)

    def test_nan_p_excluded_not_zeroed(self):
        """NaN p не превращается в ноль/единицу и не портит q валидных."""
        q = bh_strict([np.nan, 0.3])
        assert np.isnan(q[0])
        assert q[1] == pytest.approx(0.3)  # m_valid=1: 1*0.3/1

    def test_nan_does_not_poison_neighbours(self):
        q = bh_strict([0.01, np.nan, 0.02])
        assert np.isnan(q[1])
        assert np.allclose(q[[0, 2]], [0.02, 0.02], atol=1e-12)  # m_valid=2


# ------------------------------ воспроизводимость (ТЗ §7.7)

SEED_SNIPPET = """
import sys
sys.path.insert(0, {root!r})
from research.pattern_discovery.analysis import bootstrap_seed
c = {{"family": "tercile", "feature": "f", "side": "high", "horizon": 3,
      "threshold_atr": 1.5, "direction": "up"}}
print(bootstrap_seed("fx", c, ticker={ticker!r}, method={method!r}, block_dates={bd}))
"""


class TestReproducibility:
    def test_seed_same_same_inputs(self):
        c = {"family": "tercile", "feature": "f", "side": "high",
             "horizon": 3, "threshold_atr": 1.5, "direction": "up"}
        assert bootstrap_seed("fx", c, "GAZP", "oos_panel_wild", 5) == \
            bootstrap_seed("fx", c, "GAZP", "oos_panel_wild", 5)

    def test_seed_differs_across_tickers_methods_blocks(self):
        c = {"family": "tercile", "feature": "f", "side": "high",
             "horizon": 3, "threshold_atr": 1.5, "direction": "up"}
        s_tickers = {bootstrap_seed("fx", c, t, "oos_panel_wild", 5)
                     for t in ("GAZP", "SBER", "VTBR")}
        assert len(s_tickers) == 3
        s_methods = {bootstrap_seed("fx", c, "GAZP", m, 5)
                     for m in ("oos_panel_wild", "oos_panel_sens",
                               "per_ticker_ci")}
        assert len(s_methods) == 3
        s_blocks = {bootstrap_seed("fx", c, "GAZP", "oos_panel_sens", b)
                    for b in (2, 5, 10)}
        assert len(s_blocks) == 3

    def test_two_independent_processes(self):
        root = str(Path(__file__).resolve().parents[1])
        outs = []
        for _ in range(2):
            r = subprocess.run(
                [sys.executable, "-I", "-c",
                 SEED_SNIPPET.format(root=root, ticker="GAZP",
                                     method="oos_panel_wild", bd=5)],
                capture_output=True, text=True, check=True,
                env={"PATH": "/usr/bin:/bin:/usr/local/bin",
                     "PYTHONHASHSEED": "random"})
            outs.append(int(r.stdout.strip()))
        assert outs[0] == outs[1]

    def test_wild_p_same_seed_same_result(self):
        x, e, date_idx = _panel(30, seed=23)
        st = cliff_delta_contributions(x, e, ~e, date_idx)
        p1, _, _ = wild_cluster_pvalue(st["c_date"], np.arange(30), 500, 99,
                                       st["point"])
        p2, _, _ = wild_cluster_pvalue(st["c_date"], np.arange(30), 500, 99,
                                       st["point"])
        assert p1 == p2

    def test_no_builtin_hash(self):
        import ast
        offenders = []
        for f in Path("research/pattern_discovery").glob("*.py"):
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                        and node.func.id == "hash":
                    offenders.append(f"{f}:{node.lineno}")
        assert not offenders


# ------------------------------ candidate_panel_stats интеграция

class TestCandidatePanelStats:
    def _sub(self, n_dates=35):
        rng = np.random.default_rng(31)
        rows = []
        for d in range(n_dates):
            day = pd.date_range("2026-09-14", periods=n_dates, freq="D")[d]
            for tk in ("GAZP", "LKOH", "ROSN", "SBER", "VTBR"):
                for h in range(6):
                    rows.append({
                        "ticker": tk,
                        "timestamp": pd.Timestamp(day, tz="Europe/Moscow")
                        + pd.Timedelta(hours=10 + h),
                        "block_id": f"{tk}_{day.date()}_main_001|oos",
                        "horizon": 3,
                        "rel_volume": rng.normal(0, 1),
                        "up_1_5": rng.random() < 0.25,
                        "dn_1_5": rng.random() < 0.25,
                        "bar_index": h})
        return pd.DataFrame(rows)

    def test_univariate_uses_delta(self):
        sub = self._sub()
        cand = pd.Series({"family": "univariate", "feature": "rel_volume",
                          "side": "", "horizon": 3, "threshold_atr": 1.5,
                          "direction": "up"})
        st = candidate_panel_stats(sub, cand, (np.nan, np.nan))
        assert st["estimand"] == "cliffs_delta" and st["null"] == 0.0

    def test_tercile_uses_prop_diff_vs_mid(self):
        sub = self._sub()
        q1, q2 = np.quantile(sub["rel_volume"], [1 / 3, 2 / 3])
        cand = pd.Series({"family": "tercile", "feature": "rel_volume",
                          "side": "high", "horizon": 3, "threshold_atr": 1.5,
                          "direction": "up"})
        st = candidate_panel_stats(sub, cand, (q1, q2))
        assert st["estimand"] == "prop_diff_vs_mid"
        assert st["comparison"] == "high_tercile_vs_mid"
        assert abs(float(st["contrib"].sum()) - st["point"]) < 1e-10

    def test_nan_feature_rows_excluded_from_contrast(self):
        sub = self._sub()
        sub.loc[sub.index[:100], "rel_volume"] = np.nan
        cand = pd.Series({"family": "tercile", "feature": "rel_volume",
                          "side": "high", "horizon": 3, "threshold_atr": 1.5,
                          "direction": "up"})
        q1, q2 = np.quantile(sub["rel_volume"].dropna(), [1 / 3, 2 / 3])
        st = candidate_panel_stats(sub, cand, (q1, q2))
        # контраст vs MID (Correction 03: estimand согласован с effect)
        valid = np.isfinite(sub["rel_volume"])
        grp = valid & (sub["rel_volume"] > q2)
        mid = valid & (sub["rel_volume"] >= q1) & (sub["rel_volume"] <= q2)
        ev = sub["up_1_5"].fillna(False)
        check = (ev & grp).sum() / grp.sum() - (ev & mid).sum() / mid.sum()
        assert abs(st["point"] - float(check)) < 1e-10
