"""Correction 05: production-путь и отрицательные сценарии (ТЗ §11).

Все проверки идут через реальные функции Stage 5; изолированные
вспомогательные функции не считаются покрытием.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from itertools import combinations, product

from research.pattern_discovery import config5
from research.pattern_discovery.analysis import (
    candidate_panel_stats, panel_structure, panel_blocks_from_cuts,
    panel_inference, validate_stage5_inputs, per_ticker_aggregates,
    _event_masks)
from research.pattern_discovery.frame import Stage5Error
from research.pattern_discovery.stats_tools import (
    benjamini_hochberg, benjamini_yekutieli, cliff_delta_contributions,
    panel_permutation_pvalue, panel_block_bootstrap_contrast,
    percentile_ci, prop_diff_contributions)

ROOT = Path(__file__).resolve().parents[1]
DATA = "/home/z/my-project/stage_s2/MOEX-STRATEGY-LAB/data/raw"


def _panel(n_dates=8, tickers=("GAZP", "SBER"), seed=5,
           multi_seg=False, seg_change=False, absent_from=None):
    rows = []
    rng = np.random.default_rng(seed)
    for d in range(n_dates):
        day = pd.date_range("2026-01-05", periods=n_dates, freq="D")[d]
        for ti, tk in enumerate(tickers):
            if absent_from is not None and ti == 1 and d >= absent_from:
                continue  # тикер исчезает после absent_from
            for k in range(3):
                cont = f"{tk}_{day.date()}_m_001"
                if multi_seg and k == 2:  # второй сегмент внутри одной даты
                    cont = f"{tk}_chain_002"  # chain-id (пересекается по датам)
                elif seg_change and d >= n_dates // 2:
                    cont = f"{tk}_{day.date()}_m_002"  # per-day смена
                rows.append({
                    "ticker": tk,
                    "timestamp": pd.Timestamp(day, tz="Europe/Moscow")
                    + pd.Timedelta(hours=10 + k),
                    "block_id": f"{cont}|oos", "horizon": 3,
                    "rel_volume": float(rng.normal()), "bar_index": k,
                    "up_1_5": rng.random() < 0.3,
                    "dn_1_5": rng.random() < 0.2})
    return pd.DataFrame(rows)


CAND = {"family": "univariate", "feature": "rel_volume", "side": "",
        "horizon": 3, "threshold_atr": 1.5, "direction": "up"}


# ---------------- 1. Continuity: 10 сценариев (ТЗ §1.1) ---------------

class TestContinuityProduction:
    def test_one_ticker_one_segment(self):
        panel = panel_structure(_panel(tickers=("GAZP",)))
        assert panel["cut_before"].sum() == 0
        assert len(panel["dates"]) == 8

    def test_multi_segments_same_date_kept_separately(self):
        """Несколько сегментов тикера в одну дату НЕ перезаписывают друг
        друга (Correction 04 терял это через словарь)."""
        panel = panel_structure(_panel(multi_seg=True))
        d0 = panel["dates"][0]
        segs = panel["day_ticker_segments"][d0]["GAZP"]
        assert len(segs) == 2, "сегменты потеряны"

    def test_gap_between_dates_cuts(self):
        """Разрыв данных тикера между датами: дата остаётся в шкале
        (её держит другой тикер), разорванный тикер возвращается."""
        sub = _panel(8, tickers=("GAZP", "SBER", "LKOH"))
        days = sorted(sub["timestamp"].dt.strftime("%Y-%m-%d").unique())
        drop = (sub["ticker"].isin(["GAZP", "SBER"])) & \
            (sub["timestamp"].dt.strftime("%Y-%m-%d") == days[3])
        panel = panel_structure(sub[~drop])
        assert "gap" in panel["cut_reasons"]
        assert panel["cut_before"].sum() >= 1

    def test_gap_inside_one_date_two_segments(self):
        """Разрыв внутри одной даты: два continuity у тикера в дате —
        сохраняются; стыковка с соседней датой по пересечению множеств."""
        sub = _panel(multi_seg=True)
        panel = panel_structure(sub)
        # стык возможен, т.к. у GAZP/SBER сегмент _001 есть на обеих датах
        assert panel["cut_before"].sum() == 0

    def test_different_segments_same_dates_across_tickers(self):
        """Мульти-сегментная дата без пересечения id со следующей ->
        segment_mismatch (Correction 05: несовместимые последовательности
        не объединяются). Пер-дневная смена одиночных id — норма
        торгового календаря (DAY_BOUNDARY), не разрез."""
        # пер-дневные одиночные id: стыкуется
        assert panel_structure(_panel(seg_change=True))["cut_before"].sum() == 0
        # мульти-сегментная дата 3 ({c001,c002}) -> дата 4 {c003}:
        # пересечения нет, |prev|>1 -> ни один тикер не стыкуется
        sub = _panel(6)
        days = sorted(sub["timestamp"].dt.strftime("%Y-%m-%d").unique())
        d3, d4 = days[3], days[4]
        sel3 = sub["timestamp"].dt.strftime("%Y-%m-%d") == d3
        sub.loc[sel3, "block_id"] = sub.loc[sel3, "ticker"] + "_chain_001|oos"
        extra = sub[sel3].copy()
        extra["block_id"] = extra["ticker"] + "_chain_002|oos"
        sub = pd.concat([sub, extra])
        sel4 = sub["timestamp"].dt.strftime("%Y-%m-%d") == d4
        sub.loc[sel4, "block_id"] = sub.loc[sel4, "ticker"] + "_chain_003|oos"
        panel = panel_structure(sub)
        assert "segment_mismatch" in panel["cut_reasons"]
        assert panel["cut_before"].sum() >= 1

    def test_absent_ticker(self):
        panel = panel_structure(_panel(absent_from=4))
        assert panel["cut_before"].sum() == 0  # один тикер остаётся

    def test_return_after_absence_cuts(self):
        sub = _panel()
        days = sorted(sub["timestamp"].dt.strftime("%Y-%m-%d").unique())
        mask = (sub["ticker"] == "SBER") & \
            (sub["timestamp"].dt.strftime("%Y-%m-%d") == days[3])
        sub = sub[~mask]  # SBER пропал на одну дату и вернулся
        panel = panel_structure(sub)
        assert "gap" in panel["cut_reasons"]

    def test_simultaneous_gap_cuts(self):
        """Одновременный разрыв у нескольких тикеров: оба разорваны,
        дата остаётся в шкале через третий тикер."""
        sub = _panel(8, tickers=("GAZP", "SBER", "LKOH"))
        days = sorted(sub["timestamp"].dt.strftime("%Y-%m-%d").unique())
        drop = (sub["ticker"].isin(["GAZP", "SBER"])) & \
            (sub["timestamp"].dt.strftime("%Y-%m-%d").isin([days[3]]))
        panel = panel_structure(sub[~drop])
        assert panel["cut_before"].sum() >= 1
        assert "gap" in panel["cut_reasons"]

    def test_tail_block_shorter(self):
        blocks = panel_blocks_from_cuts(np.zeros(7), 5)
        assert [list(map(int, b)) for b in blocks] == \
            [[0, 1, 2, 3, 4], [5, 6]]

    def test_no_block_crosses_cut(self):
        panel = panel_structure(_panel(seg_change=True))
        for b in panel_blocks_from_cuts(panel["cut_before"], 3):
            for d in range(int(b[0]), int(b[-1])):
                assert not panel["cut_before"][d + 1], "блок пересёк разрез"


# ---------------- 2. Перестановочный p-value: production --------------

class TestPermutationP:
    def brute_force_perm_p(self, x, ev, date_idx):
        """Полный перебор всех перестановок меток внутри дат (оракул):
        delta пересчитывается ПОПАРНО для каждого допустимого назначения."""
        st = cliff_delta_contributions(x, ev, ~ev, date_idx)
        n1, n2 = int(ev.sum()), int((~ev).sum())
        obs = st["point"]
        gr = st["perm_blocks"]  # (позиции даты в g_rows, |ev| даты)
        s_g = np.sign(x[np.concatenate([np.where(ev)[0],
                                        np.where(~ev)[0]])][:, None]
                      - x[np.concatenate([np.where(ev)[0],
                                          np.where(~ev)[0]])][None, :])
        per_date = []
        for idx, k in gr:
            per_date.append([list(c) for c in combinations(range(len(idx)), k)])
        total = 1
        for variants in per_date:
            total *= len(variants)
        ge = 0
        for combo in product(*per_date):
            chosen = []
            for (idx, k), sel in zip(gr, combo):
                mask = np.zeros(len(idx), bool)
                mask[sel] = True
                chosen.append((idx, mask))
            z = np.zeros(n1 + n2, bool)
            for idx, mask in chosen:
                z[idx] = mask
            ei = np.where(z)[0]
            ci = np.where(~z)[0]
            t_val = s_g[np.ix_(ei, ci)].sum() / (n1 * n2)
            if abs(t_val) >= abs(obs) - 1e-12:
                ge += 1
        return ge / total, total  # полный перебор: наблюдаемая входит

    def test_exact_toy_vs_brute_force(self):
        x = np.array([3.0, 1.0, 0.5, -1.0, 2.0, -2.0])
        ev = np.array([True, True, False, False, True, False])
        date_idx = np.array([0, 0, 0, 0, 1, 1])
        p_exact, n_perm = self.brute_force_perm_p(x, ev, date_idx)
        st = cliff_delta_contributions(x, ev, ~ev, date_idx)
        ps = [panel_permutation_pvalue(st, 6000, s)[0] for s in (1, 2, 3)]
        for p in ps:
            # E[p_MC] = (1 + B*p_exact)/(B+1); SD ~ sqrt(pq/B) ~ 0.005
            expect = (1 + 6000 * p_exact) / 6001
            assert abs(p - expect) < 4 * (p_exact * (1 - p_exact) / 6000) ** 0.5 + 0.002, \
                (p, expect, p_exact, n_perm)

    def test_p_grid_and_min(self):
        x = np.array([3.0, 1.0, 0.5, -1.0, 2.0, -2.0])
        ev = np.array([True, True, False, False, True, False])
        st = cliff_delta_contributions(x, ev, ~ev, np.array([0, 0, 0, 0, 1, 1]))
        p, nu = panel_permutation_pvalue(st, 199, 7)
        assert nu == 2
        k = round(p * 200) - 1
        assert abs(p - (k + 1) / 200) < 1e-12  # сетка 1/(B+1)
        assert p >= 1 / 200  # минимальный p, не 0

    def test_one_active_date_fail_closed(self):
        x = np.array([1.0, 2.0, 3.0])
        ev = np.array([True, False, False])
        st = cliff_delta_contributions(x, ev, ~ev, np.array([0, 0, 0]))
        p, nu = panel_permutation_pvalue(st, 100, 1)
        assert np.isnan(p) and nu == 1

    def test_production_pipeline_p(self):
        sub = _panel(12, seed=21)
        sub["up_1_5"] = sub["rel_volume"] > 0.4
        st = candidate_panel_stats(sub, pd.Series({**CAND}), (np.nan, np.nan))
        res = panel_inference(st, 500, 5, 42, 2)
        assert res["p_status"] in ("ok", "insufficient_permutation_units")
        if res["p_status"] == "ok":
            assert res["p_value"] >= 1 / 501
            assert res["p_n_permutation_units"] >= 2


# ---------------- 3. Маски и estimand (ТЗ §2.1/2.2) -------------------

class TestMasksEstimand:
    def test_up_dn_intersection_is_event(self):
        """Строка с двумя сильными движениями (up&dn) — event, не control."""
        sub = _panel(6, seed=9)
        sub["up_1_5"] = True
        sub["dn_1_5"] = True
        ev, ct = _event_masks(sub, "1_5", "up")
        assert ev.all() and not ct.any()

    def test_mask_identity_production(self):
        sub = _panel(10, seed=11, )
        sub["dn_1_5"] = sub["rel_volume"] < -0.3
        st = candidate_panel_stats(sub, pd.Series({**CAND}), (np.nan, np.nan))
        md = st["mask_diag"]
        assert md["n_event"] + md["n_event_invalid"] + md["n_control"] + \
            md["n_control_invalid"] + md["n_excluded_valid"] + \
            md["n_excluded_invalid"] == md["n_total"]
        assert md["n_excluded"] > 0  # противоположные движения исключены

    def test_prop_diff_point_matches_direct(self):
        e = np.array([1, 0, 1, 0, 1, 0], bool)
        grp = np.array([1, 1, 1, 0, 0, 0], bool)
        contrast = ~grp
        tgt = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        date_idx = np.array([0, 0, 0, 1, 1, 1])
        st = prop_diff_contributions(e, grp, contrast, date_idx)
        # estimand: p_grp - p_contrast, где p = доля event-строк в группе
        direct = (e & grp).sum() / grp.sum() - (e & contrast).sum() \
            / contrast.sum()
        assert abs(st["point"] - direct) < 1e-12
        assert abs(st["point"] - float(st["contrib"].sum())) < 1e-12
        assert abs(st["contrib"].sum() - st["point"]) < 1e-12


# ---------------- 4. FDR: BH и BY независимая проверка ----------------

class TestFDR:
    def test_by_known_example(self):
        p = np.array([0.01, 0.02, 0.03])
        q = benjamini_yekutieli(p)
        m, c = 3, 1 + 1 / 2 + 1 / 3
        manual = sorted([min(1.0, m * c * v / (i + 1))
                         for i, v in enumerate(sorted(p))])
        manual = np.minimum.accumulate(manual[::-1])[::-1]
        assert np.allclose(sorted(q), manual)

    def test_by_at_least_bh(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(0, 1, 50)
        assert (benjamini_yekutieli(p) >= benjamini_hochberg(p) - 1e-12).all()


# ---------------- 5. IS/VAL/OOS и fail-closed данных ------------------

class TestFailClosed:
    def _bars(self):
        idx = pd.date_range("2026-01-05 10:00", periods=10, freq="5min")
        return pd.DataFrame({
            "timestamp": idx, "open": 1.0, "high": 1.1, "low": 0.9,
            "close": 1.0, "volume": 100.0, "ticker": "GAZP",
            "continuity_id": "GAZP_c1", "block_id": "GAZP_c1|oos",
            "segment": "oos", "rel_volume": 1.0})

    def test_duplicate_timestamps(self):
        df = pd.concat([self._bars(), self._bars().iloc[[0]]])
        with pytest.raises(Stage5Error, match="duplicate_timestamps"):
            validate_stage5_inputs({"GAZP": df}, (df["timestamp"].min(),
                                                  df["timestamp"].max()))

    def test_unsorted(self):
        df = self._bars()
        df = df.iloc[::-1]
        with pytest.raises(Stage5Error, match="unsorted"):
            validate_stage5_inputs({"GAZP": df}, (df["timestamp"].min(),
                                                  df["timestamp"].max()))

    def test_nonfinite_close(self):
        df = self._bars()
        df.loc[3, "close"] = np.nan
        with pytest.raises(Stage5Error, match="nonfinite_close"):
            validate_stage5_inputs({"GAZP": df}, (df["timestamp"].min(),
                                                  df["timestamp"].max()))

    def test_negative_volume(self):
        df = self._bars()
        df.loc[2, "volume"] = -5
        with pytest.raises(Stage5Error, match="negative_volume"):
            validate_stage5_inputs({"GAZP": df}, (df["timestamp"].min(),
                                                  df["timestamp"].max()))

    def test_bad_ohlc(self):
        df = self._bars()
        df.loc[1, "high"] = 0.5  # high < body
        with pytest.raises(Stage5Error, match="high_lt_body"):
            validate_stage5_inputs({"GAZP": df}, (df["timestamp"].min(),
                                                  df["timestamp"].max()))

    def test_malformed_block_id(self):
        df = self._bars()
        df.loc[0, "block_id"] = "OTHER|oos"
        with pytest.raises(Stage5Error, match="malformed_block_id"):
            validate_stage5_inputs({"GAZP": df}, (df["timestamp"].min(),
                                                  df["timestamp"].max()))

    def test_gap_inside_segment(self):
        df = pd.concat([self._bars(), self._bars()])
        df = df.iloc[10:].copy()
        df["timestamp"] = df["timestamp"] + pd.Timedelta(hours=2)
        df = pd.concat([self._bars(), df])
        with pytest.raises(Stage5Error, match="gap_inside_continuity"):
            validate_stage5_inputs({"GAZP": df}, (df["timestamp"].min(),
                                                  df["timestamp"].max()))

    def test_zero_volume_diag_not_fail(self):
        df = self._bars()
        df.loc[1, "volume"] = 0.0
        rep = validate_stage5_inputs({"GAZP": df}, (df["timestamp"].min(),
                                                    df["timestamp"].max()))
        assert (rep["issue"] == "zero_volume_diag").any()

    def test_empty_segment_rejected(self):
        sub = _panel(6)
        sub.loc[sub.index, "block_id"] = sub["block_id"].str.replace(
            "|oos", "|is")
        panel = panel_structure(_panel(6))
        sub2 = pd.concat([sub, _panel(4)])
        with pytest.raises(Stage5Error, match="несколько сегментов"):
            panel_structure(sub2)

    def test_short_series_insufficient(self):
        sub = _panel(3, seed=13)
        sub["up_1_5"] = sub["rel_volume"] > 0.4
        st = candidate_panel_stats(sub, pd.Series({**CAND}), (np.nan, np.nan))
        res = panel_inference(st, 200, 5, 7, 30)  # min 30 дат
        assert res["p_status"] == "insufficient_blocks"


# ---------------- 6. Воспроизводимость между процессами ---------------

class TestRepro:
    def test_perm_p_cross_process(self):
        snippet = (
            "import sys; import numpy as np; sys.path.insert(0, %r); "
            "from research.pattern_discovery.stats_tools import "
            "cliff_delta_contributions, panel_permutation_pvalue; "
            "rng = np.random.default_rng(77); x = rng.normal(0, 1, 60); "
            "ev = rng.random(60) < 0.35; di = np.sort(rng.integers(0, 10, 60)); "
            "st = cliff_delta_contributions(x, ev, ~ev, di); "
            "print(repr(panel_permutation_pvalue(st, 500, 9)[0]))" % str(ROOT))
        outs = []
        for _ in range(2):
            r = subprocess.run([sys.executable, "-I", "-c", snippet],
                               capture_output=True, text=True, check=True,
                               env={"PATH": "/usr/bin:/bin:/usr/local/bin",
                                    "PYTHONHASHSEED": "random"})
            outs.append(float(r.stdout.strip()))
        assert outs[0] == outs[1]


# ---------------- 7. Межтикерный аудит (ТЗ §6) ------------------------

class TestPerTickerAudit:
    def test_single_ticker_effect_not_universal(self):
        rows = []
        for tk, eff in zip(("GAZP", "LKOH", "ROSN", "SBER", "VTBR"),
                           (5.0, -1.0, -1.0, -1.0, -1.0)):
            rows.append({"family": "univariate", "feature": "f", "side": "",
                         "horizon": 3, "threshold_atr": 1.5, "direction": "up",
                         "ticker": tk, "t_obs": eff, "boot_lo": eff - 0.1,
                         "boot_hi": eff + 0.1})
        agg = per_ticker_aggregates(pd.DataFrame(rows))
        r = agg.iloc[0]
        assert r["pt_classification"] == "panel_only"  # 1 против 4
        assert r["pt_n_neg"] == 4 and r["pt_n_pos"] == 1

    def test_universal_requires_all_significant(self):
        rows = []
        for tk in ("GAZP", "LKOH", "ROSN", "SBER", "VTBR"):
            rows.append({"family": "u", "feature": "f", "side": "",
                         "horizon": 3, "threshold_atr": 1.5, "direction": "up",
                         "ticker": tk, "t_obs": 1.0, "boot_lo": 0.2,
                         "boot_hi": 2.0})
        agg = per_ticker_aggregates(pd.DataFrame(rows))
        assert agg.iloc[0]["pt_classification"] == "universal_effect"


# ---------------- 8. Monte Carlo calibration smoke --------------------

class TestCalibrationSmoke:
    def test_perm_under_h0_near_nominal(self):
        """Мини-калибровка: 100 симуляций iid, FP@0.05 с Wilson CI."""
        n = 100
        rej = 0
        for s in range(n):
            rng = np.random.default_rng(9000 + s)
            xs, es, ds = [], [], []
            for d in range(24):
                for ti in range(4):
                    ar = 0.0
                    for _ in range(8):
                        ar = 0.5 * ar + rng.normal()
                        xs.append(ar)
                        es.append(rng.random() < 0.3)
                        ds.append(d)
            x = np.array(xs)
            e = np.array(es, bool)
            di = np.array(ds)
            st = cliff_delta_contributions(x, e, ~e, di)
            p = panel_permutation_pvalue(st, 300, s + 1)[0]
            if np.isfinite(p) and p <= 0.05:
                rej += 1
        fp = rej / n
        z = 1.96
        lo = (fp + z * z / (2 * n) - z * np.sqrt(
            fp * (1 - fp) / n + z * z / (4 * n * n))) / (1 + z * z / n)
        assert lo <= 0.10, f"FP@0.05={fp:.3f}, Wilson_lo={lo:.3f}"
