"""Correction 04: производственные regression-тесты (ТЗ §9).

Тесты проверяют ПРОИЗВОДСТВЕННЫЕ функции (panel_pairs_pvalue,
panel_block_bootstrap_contrast, candidate_panel_stats, panel_inference)
против независимых ручных расчётов, а не самих себя.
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
                                                 panel_structure,
                                                 panel_inference,
                                                 panel_blocks_from_cuts,
                                                 _event_masks)
from research.pattern_discovery.stats_tools import (
    cliff_delta_contributions, panel_block_bootstrap_contrast,
    panel_pairs_pvalue, panel_replicate_freq, percentile_ci,
    prop_diff_contributions)
from research.pattern_discovery.frame import Stage5Error


def independent_delta(x_ev: np.ndarray, x_ct: np.ndarray) -> float:
    """Независимый прямой расчёт Cliff's delta (без производственных функций)."""
    s = 0
    for a in x_ev:
        for b in x_ct:
            if a > b:
                s += 1
            elif a < b:
                s -= 1
    return s / (len(x_ev) * len(x_ct))


def _mini_panel(n_dates=8, tickers=("GAZP", "SBER"), seed=5, nan_share=0.0,
                split_moves=False):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_dates):
        day = pd.date_range("2026-01-05", periods=n_dates, freq="D")[d]
        for ti, tk in enumerate(tickers):
            if rng.random() < 0.1:
                continue  # неполная дата
            for k in range(4):
                x = float(rng.normal(0, 1)) if rng.random() >= nan_share else np.nan
                rows.append({
                    "ticker": tk,
                    "timestamp": pd.Timestamp(day, tz="Europe/Moscow")
                    + pd.Timedelta(hours=10 + k),
                    "block_id": f"{tk}_{day.date()}_main_001|oos",
                    "horizon": 3, "rel_volume": x,
                    "up_1_5": False, "dn_1_5": False,
                    "bar_index": k})
    sub = pd.DataFrame(rows)
    # события: пометить часть строк (по х % строк даты) вверх/вниз
    rng2 = np.random.default_rng(seed + 1)
    for d in range(n_dates):
        rows_d = sub.index[(sub["timestamp"].dt.strftime("%Y-%m-%d")
                            == pd.date_range("2026-01-05", periods=n_dates,
                                             freq="D")[d].strftime("%Y-%m-%d"))]
        for i in rows_d:
            u = rng2.random()
            if split_moves:
                sub.loc[i, "up_1_5"] = u < 0.15
                sub.loc[i, "dn_1_5"] = (u >= 0.15) & (u < 0.30)
            else:
                sub.loc[i, "up_1_5"] = u < 0.3
    return sub


CAND_UP = {"family": "univariate", "feature": "rel_volume", "side": "",
           "horizon": 3, "threshold_atr": 1.5, "direction": "up"}
THR_LABEL = "1_5"


# ---------------- Дефект 1: continuity и дублирование последней даты

class TestContinuityBlocks:
    def test_blocks_from_cuts_respect_gaps(self):
        cut = np.zeros(10, dtype=bool)  # контракт: len == число дат (10)
        cut[5] = True  # разрез перед датой 5
        blocks = panel_blocks_from_cuts(cut, 5)
        all_dates = [d for b in blocks for d in b]
        assert all_dates == list(range(10))  # без пропусков и дублей
        for b in blocks:
            assert not (4 in b and 5 in b), "блок пересёк continuity gap"

    def test_no_artificial_last_date_fill(self):
        """D=7, block_len=5: хвостовой блок [5,6], а не дубль даты 6."""
        blocks = panel_blocks_from_cuts(np.zeros(7), 5)  # len == D
        assert [list(b) for b in blocks] == [[0, 1, 2, 3, 4], [5, 6]]
        rng = np.random.default_rng(1)
        V = panel_replicate_freq(blocks, 50, rng, 7)
        assert V.max() <= 50 // 2 + 1  # частоты от повторов блоков, не слота
        # реплика с ровно одним выбором каждого блока = полная панель
        # прямая проверка: блоки покрывают каждую дату ровно 1 раз
        M = np.zeros((len(blocks), 7))
        for c, b in enumerate(blocks):
            M[c, b] = 1
        assert (M.sum(axis=0) == 1).all()

    def test_short_series_fail_closed(self):
        st = {"valid": True, "kind": "delta", "null": 0.0, "point": 0.1,
              "c_date": np.zeros(1), "S": np.zeros((1, 1)),
              "n1_d": np.array([1.0]), "n2_d": np.array([1.0])}
        # одна последовательность из 1 блока -> отказ
        p = panel_pairs_pvalue(st, 100, 7, [np.array([0])])
        assert np.isnan(p)

    def test_pvalue_uses_same_blocks_as_ci(self):
        """p-value и CI на ТЕХ ЖЕ блоках: интеграция на маленькой панели."""
        sub = _mini_panel(10, seed=12)
        sub["up_1_5"] = sub["rel_volume"] > 0.5
        cand = pd.Series({**CAND_UP, "threshold_atr": 1.5})
        st = candidate_panel_stats(sub, cand, (np.nan, np.nan))
        panel = st["panel"]
        blocks = panel_blocks_from_cuts(panel["cut_before"], 5)
        p_val = panel_pairs_pvalue(st, 400, 42, blocks)
        reps = panel_block_bootstrap_contrast(st, blocks, 400, 44)
        lo, hi = percentile_ci(reps)
        assert np.isfinite(p_val) and np.isfinite(lo) and np.isfinite(hi)
        # point estimate входит в CI, p согласован с |point|/разбросом
        assert lo <= st["point"] <= hi or np.abs(st["point"]) > 1.5 * 4

    def test_is_val_oos_not_crossed(self):
        """panel_structure на смешанном sub по segmentам — исключение."""
        sub = _mini_panel(6, seed=3)
        sub.loc[sub.index[:10], "block_id"] = sub.loc[
            sub.index[:10], "block_id"].str.replace("|oos", "|is")
        with pytest.raises(Exception):
            panel_structure(sub)


# ---------------- Дефект 2: межблочные пары Cliff's delta

class TestCrossBlockPairs:
    def test_replica_includes_cross_block_pairs(self):
        """Две даты в разных блоках: реплика (оба блока) содержит
        межблочную пару; сверка с прямым pairwise расчётом."""
        x = np.array([2.0, 1.0, 0.5, -1.0])  # строки
        ev = np.array([True, True, False, False])
        date_idx = np.array([0, 0, 1, 1])  # дата 0 и дата 1
        st = cliff_delta_contributions(x, ev, ~ev, date_idx)
        blocks = [np.array([0]), np.array([1])]  # блоки по 1 дате
        # обе даты: delta по ВСЕМ парам (2x2), включая межблочную
        direct = independent_delta(x[ev], x[~ev])
        assert abs(st["point"] - direct) < 1e-12
        # полная матрица пар дат: S00+S01+S10+S11 = сумме всех пар
        S_full = st["S"][np.ix_([0, 1], [0, 1])]
        n1, n2 = 2, 2
        assert abs(float(S_full.sum()) / (n1 * n2) - direct) < 1e-12
        # частотная машина на реплике (оба блока) даёт то же
        V = np.array([[1.0, 1.0]])
        Sstar = float((V @ st["S"] @ V.T)[0, 0])
        got = Sstar / (float((V @ st["n1_d"])[0]) * float((V @ st["n2_d"])[0]))
        assert abs(got - direct) < 1e-12

    def test_manual_replica_with_multiplier(self):
        """Реплика с повтором блока: кратности пар учитываются.

        Дата 0: 2 ev-строки; дата 1: 2 ct-строки; реплика (2,1) ->
        ev-строки удвоены, ct одинарные: 8 пар, все +1 -> delta = 1.0.
        """
        xx = np.array([3.0, 1.0, 0.0, -2.0])  # ev: даты 0; ct: дата 1
        ev = np.array([True, True, False, False])
        date_idx = np.array([0, 0, 1, 1])
        st = cliff_delta_contributions(xx, ev, ~ev, date_idx)
        manual = independent_delta(np.array([3.0, 1.0, 3.0, 1.0]),
                                   np.array([0.0, -2.0]))
        V = np.array([[2.0, 1.0]])
        Sstar = float((V @ st["S"] @ V.T)[0, 0])  # квадратичная форма
        n1 = float((V @ st["n1_d"])[0])
        n2 = float((V @ st["n2_d"])[0])
        got = Sstar / (n1 * n2)
        assert abs(got - manual) < 1e-12, f"{got} != {manual}"

    def test_full_pairwise_agreement_production(self):
        """Производственные реплики == прямой pairwise расчёт (при
        известных picks) на 20 репликах случайной панели."""
        rng = np.random.default_rng(99)
        n = 40
        x = rng.normal(0, 1, n)
        ev = rng.random(n) < 0.4
        date_idx = np.sort(rng.integers(0, 8, n))
        st = cliff_delta_contributions(x, ev, ~ev, date_idx)
        blocks = panel_blocks_from_cuts(np.zeros(7, dtype=bool), 3)
        reps, picks = panel_block_bootstrap_contrast(
            st, blocks, 20, 13, return_picks=True)
        M = np.zeros((len(blocks), 8))
        for c, b in enumerate(blocks):
            M[c, b] = 1
        for r in range(20):
            v = M[picks[r]].sum(axis=0)  # частоты дат реплики
            xs, es, ds = [], [], []
            for d, cnt in enumerate(v):
                idx = np.where(date_idx == d)[0]
                for _ in range(int(cnt)):
                    xs.extend(x[idx])
                    es.extend(ev[idx])
            xs = np.array(xs)
            es = np.array(es, dtype=bool)
            direct = independent_delta(xs[es], xs[~es])
            assert abs(reps[r] - direct) < 1e-10, f"реплика {r} разошлась"

    def test_point_estimate_matches_independent(self):
        rng = np.random.default_rng(4)
        x = rng.normal(0, 1, 100)
        ev = rng.random(100) < 0.3
        date_idx = np.sort(rng.integers(0, 10, 100))
        st = cliff_delta_contributions(x, ev, ~ev, date_idx)
        assert abs(st["point"] - independent_delta(x[ev], x[~ev])) < 1e-12

    def test_ties_nan_empty(self):
        # полные ties: все пары равны -> delta = 0
        x = np.array([1.0, 1.0, 1.0, 1.0])
        ev = np.array([True, True, False, False])
        st = cliff_delta_contributions(x, ev, ~ev, np.array([0, 1, 0, 1]))
        assert st["point"] == 0.0
        # NaN исключаются из пар
        x2 = np.array([1.0, np.nan, 2.0, np.nan])
        st2 = cliff_delta_contributions(x2, ev, ~ev, np.array([0, 1, 0, 1]))
        assert abs(st2["point"] - independent_delta([1.0], [2.0])) < 1e-12
        # пустая группа
        st3 = cliff_delta_contributions(np.array([1.0, 2.0, 3.0, 4.0]),
                                        np.zeros(4, bool),
                                        ~np.zeros(4, bool),
                                        np.array([0, 1, 0, 1]))
        assert not st3["valid"]  # пустая event-группа


# ---------------- Дефект 3: контрольная группа univariate

class TestControlGroup:
    def test_control_excludes_opposite_move(self):
        sub = _mini_panel(10, seed=21, split_moves=True)
        event, control = _event_masks(sub, THR_LABEL, "up")
        dn = sub["dn_1_5"].to_numpy(bool)
        assert not (control & dn).any(), "противоположное движение в контроле"
        assert not (event & control).any()
        excluded = dn & ~event
        assert excluded.sum() > 0

    def test_masks_consistent_across_stages(self):
        """candidate_panel_stats использует ТУ ЖЕ маску, что _event_masks."""
        sub = _mini_panel(12, seed=22, split_moves=True)
        cand = pd.Series({**CAND_UP})
        st = candidate_panel_stats(sub, cand, (np.nan, np.nan))
        event, control = _event_masks(sub, THR_LABEL, "up")
        fin = np.isfinite(sub["rel_volume"].to_numpy(float))
        n1 = int((event & fin).sum())
        n2 = int((control & fin).sum())
        x = sub["rel_volume"].to_numpy(float)
        assert abs(st["point"] - independent_delta(x[event & fin],
                                                   x[control & fin])) < 1e-12
        assert n1 == int(st["n1_d"].sum()) and n2 == int(st["n2_d"].sum())

    def test_up_and_down_use_same_neutral_control(self):
        sub = _mini_panel(10, seed=23, split_moves=True)
        ev_up, ct_up = _event_masks(sub, THR_LABEL, "up")
        ev_dn, ct_dn = _event_masks(sub, THR_LABEL, "dn")
        assert np.array_equal(ct_up, ct_dn), "контроли up/down различны"
        up_rows = sub["up_1_5"].to_numpy(bool)
        dn_rows = sub["dn_1_5"].to_numpy(bool)
        assert not (ct_up & (up_rows | dn_rows)).any()

    def test_point_ci_p_use_same_masks(self):
        """Интеграция: point/CI/p-value на одном estimand и одних масках."""
        sub = _mini_panel(14, seed=24, split_moves=True)
        sub["up_1_5"] = (sub["rel_volume"] > 0.6).astype(bool)
        sub["dn_1_5"] = (sub["rel_volume"] < -0.6).astype(bool)
        cand = pd.Series({**CAND_UP})
        st = candidate_panel_stats(sub, cand, (np.nan, np.nan))
        panel = st["panel"]
        blocks = panel_blocks_from_cuts(panel["cut_before"], 5)
        res = panel_inference(st, 400, 5, 55, 2)
        assert res["p_status"] == "ok"
        # сумма вкладов == point (null=0)
        assert abs(float(st["contrib"].sum()) - st["point"]) < 1e-10
        assert res["t_obs"] == st["point"]
        lo, hi = res["boot_lo"], res["boot_hi"]
        assert np.isfinite(lo) and np.isfinite(hi)


# ---------------- Дефект 4: счётчики дат

class TestDateCounters:
    def test_four_types_of_dates(self):
        """Даты: обе группы, только event, только control, ни одной."""
        x = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
        ev = np.array([True, True, False, False, True, False])
        # дата 0: ev+ct; дата 1: ev only; дата 2: ct only; дата 3: нет строк
        date_idx = np.array([0, 0, 0, 0, 1, 2])
        st = cliff_delta_contributions(x, ev, ~ev, date_idx)
        Ev, Ct = st["Ev_d"] > 0, st["Ct_d"] > 0
        D = 4
        n_ev, n_ct = int(Ev.sum()), int(Ct.sum())
        n_both = int((Ev & Ct).sum())
        n_neither = D - n_ev - n_ct + n_both
        assert n_ev + n_ct - n_both + n_neither == D
        assert (n_ev, n_ct, n_both, n_neither) == (2, 2, 1, 1)

    def test_neither_and_nan_not_control(self):
        # даты 1 и 2: строки есть, но все NaN -> не event и не control;
        # дата 3 содержит обе группы (both)
        x = np.array([1.0, np.nan, np.nan, 2.0, 0.5])
        ev = np.array([True, False, False, True, False])
        date_idx = np.array([0, 1, 2, 3, 3])
        st = cliff_delta_contributions(x, ev, ~ev, date_idx)
        Ev, Ct = st["Ev_d"] > 0, st["Ct_d"] > 0
        assert not Ev[1] and not Ev[2], "NaN стал event-датой"
        assert not Ct[1] and not Ct[2], "NaN стал control-датой"
        D = 4
        n_ev, n_ct = int(Ev.sum()), int(Ct.sum())
        n_both = int((Ev & Ct).sum())
        n_neither = D - n_ev - n_ct + n_both
        assert n_ev + n_ct - n_both + n_neither == D
        assert n_neither == 2

    def test_event_and_control_same_date_different_tickers(self):
        """event у GAZP, control у SBER на одной дате — both, без превращения
        отсутствующего тикера в control."""
        x = np.array([1.0, 2.0, 3.0, 4.0])
        ev = np.array([True, False, True, False])
        date_idx = np.array([0, 0, 1, 1])  # GAZP: даты 0,1(ev); SBER: 0,1(ct)
        st = cliff_delta_contributions(x, ev, ~ev, date_idx)
        assert int((st["Ev_d"] > 0).sum()) == 2
        assert int((st["Ct_d"] > 0).sum()) == 2
        assert int(((st["Ev_d"] > 0) & (st["Ct_d"] > 0)).sum()) == 2

    def test_production_counters_identity(self):
        sub = _mini_panel(12, seed=31, nan_share=0.15)
        cand = pd.Series({**CAND_UP})
        st = candidate_panel_stats(sub, cand, (np.nan, np.nan))
        res = panel_inference(st, 300, 5, 31, 2)
        D = res["p_n_event_dates"] + res["p_n_control_dates"] \
            - res["p_n_both_dates"] + res["p_n_neither_dates"]
        assert D == res["p_n_calendar_dates"]
        assert res["p_n_both_dates"] > 0


# ---------------- Синхронность и воспроизводимость

class TestSyncAndRepro:
    def test_sync_preserved(self):
        """Общая дата одного шока — один кластер (регрессия C03)."""
        x, e = [], []
        rng = np.random.default_rng(41)
        F = rng.normal(0, 1, 15)  # общий фактор по датам
        for d in range(15):
            for ti in range(5):
                for k in range(3):
                    x.append(F[d] + rng.normal(0, 1))
                    e.append(rng.random() < 0.35)
        x = np.array(x)
        e = np.array(e, dtype=bool)
        date_idx = np.repeat(np.arange(15), 15)
        st = cliff_delta_contributions(x, e, ~e, date_idx)
        assert len(st["c_date"]) == 15
        assert abs(st["c_date"].sum() - st["contrib"].sum()) < 1e-9

    def test_repro_two_processes(self):
        snippet = (
            "import sys; import numpy as np; "
            "sys.path.insert(0, %r); "
            "from tests.test_correction04 import _mini_panel, CAND_UP; "
            "import pandas as pd; "
            "from research.pattern_discovery.analysis import candidate_panel_stats, "
            "panel_blocks_from_cuts, panel_inference; "
            "sub = _mini_panel(12, seed=77); sub['up_1_5'] = (sub['rel_volume'] > 0.6); "
            "st = candidate_panel_stats(sub, pd.Series({**CAND_UP}), (np.nan, np.nan)); "
            "blocks = panel_blocks_from_cuts(st['panel']['cut_before'], 5); "
            "from research.pattern_discovery.stats_tools import panel_pairs_pvalue; "
            "print(repr(panel_pairs_pvalue(st, 200, 88, blocks)))"
            % str(Path(__file__).resolve().parents[1]))
        outs = []
        for _ in range(2):
            r = subprocess.run([sys.executable, "-I", "-c", snippet],
                               capture_output=True, text=True, check=True,
                               env={"PATH": "/usr/bin:/bin:/usr/local/bin",
                                    "PYTHONHASHSEED": "random"})
            outs.append(float(r.stdout.strip()))
        assert outs[0] == outs[1]

    def test_pvalue_seed_stable_same_input(self):
        sub = _mini_panel(10, seed=51)
        sub["up_1_5"] = sub["rel_volume"] > 0.5
        st = candidate_panel_stats(sub, pd.Series({**CAND_UP}), (np.nan, np.nan))
        blocks = panel_blocks_from_cuts(st["panel"]["cut_before"], 5)
        p1 = panel_pairs_pvalue(st, 300, 99, blocks)
        p2 = panel_pairs_pvalue(st, 300, 99, blocks)
        assert p1 == p2
