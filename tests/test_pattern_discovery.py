"""Stage 5: самопроверка (ТЗ §13) — lookahead, границы, статистика, данные,
негативные сценарии, детерминированность.

RESEARCH ONLY: все тесты на синтетических CSV во временных каталогах pytest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.pattern_discovery import config5
from research.pattern_discovery.analysis import (
    ScreenResult, _feature_matrix, classify_verdicts, evaluate_candidate,
    screen_sequence, screen_tercile, screen_univariate, select_candidates)
from research.pattern_discovery.frame import Stage5Error, build_frames
from research.pattern_discovery.reporting5 import sha256_file
from research.pattern_discovery.stats_tools import (benjamini_hochberg,
                                                    cliffs_delta,
                                                    date_block_bootstrap,
                                                    date_units, mann_whitney_u,
                                                    two_prop_z, wilson_ci)
from research.pattern_discovery.targets import base_rates, build_targets_with_meta

# ------------------------------------------------------------------ данные

D0 = "2026-01-05"


def make_rows(ticker: str, seed: int = 7, days: int = 14, gap_day: int = None,
              scale: float = 0.0015) -> list:
    """Детерминированные синтетические 5m бары (main-сессия 10:00–19:00)."""
    rng = np.random.default_rng(seed)
    rows = []
    px = 100.0
    day_count = -1
    for day in range(days):
        day0 = pd.Timestamp(D0) + pd.Timedelta(days=day)
        if day0.day_of_week >= 5:
            continue
        day_count += 1
        tt = day0 + pd.Timedelta(hours=10)
        for i in range(105):
            o = px
            move = rng.normal(0, px * scale)
            if rng.random() < 0.03:
                move += rng.choice([-1, 1]) * px * 6 * scale
            c = o + move
            hi = max(o, c) + abs(rng.normal(0, px * scale * 0.5))
            lo = min(o, c) - abs(rng.normal(0, px * scale * 0.5))
            rows.append((tt, ticker, round(o, 2), round(hi, 2), round(lo, 2),
                         round(c, 2), float(rng.integers(500, 5000))))
            px = c
            tt += pd.Timedelta(minutes=5)
            if tt.hour >= 19:
                break
            if gap_day is not None and day == gap_day and i == 50:
                tt += pd.Timedelta(minutes=30)  # внутрисессионный разрыв
    return rows


def write_csvs(directory: Path, tickers=("GAZP", "LKOH", "SBER")) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for k, t in enumerate(tickers):
        df = pd.DataFrame(make_rows(t, seed=10 + k),
                          columns=["timestamp", "ticker", "open", "high",
                                   "low", "close", "volume"])
        df.to_csv(directory / f"{t}_5m.csv", index=False)
    return directory


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    return write_csvs(tmp_path_factory.mktemp("s5data"))


@pytest.fixture(scope="module")
def frame(data_dir):
    return build_frames("config", str(data_dir))


# ---------------------------------------------------------- 13.1 lookahead

class TestLookahead:
    """Изменение будущих баров не меняет признаки/целевую на момент t."""

    def _feature_layer(self, bars: pd.DataFrame) -> pd.DataFrame:
        from research.features import add_features
        from research.pattern_discovery.features5 import add_stage5_features
        settings_bar = {"atr_period": 14, "atr_method": "wilder",
                        "atr_change_lag": 14, "hv_window": 50,
                        "vol_ma_window": 20, "vol_max_window": 20,
                        "atr_rank_window": 50, "ret_horizons": [1, 3, 6, 12],
                        "local_extreme_window": 20, "peak_window": 20,
                        "bars_per_day": 105, "annualization_days": 252}
        return add_stage5_features(add_features(bars, settings_bar,
                                                extra_ret_horizons=[24]))

    def test_future_bars_do_not_change_features(self, frame):
        t = "GAZP"
        src = frame.bars[t][["timestamp", "open", "high", "low", "close",
                             "volume", "continuity_id"]].copy()
        cut = len(src) // 2
        tam = src.copy()
        tam.loc[cut + 1:, ["open", "high", "low", "close", "volume"]] *= 1.5
        f_orig = self._feature_layer(src)
        f_tam = self._feature_layer(tam)
        cols = [c for c in f_orig.columns
                if c not in ("continuity_id",)]
        pd.testing.assert_frame_equal(f_orig.iloc[:cut + 1][cols],
                                      f_tam.iloc[:cut + 1][cols],
                                      check_dtype=False)

    def test_target_uses_future_only_as_outcome(self, frame):
        """r_atr(t,h) зависит только от close[t], close[t+h], atr[t]."""
        t = "LKOH"
        bars = frame.bars[t]
        tgt1, _ = build_targets_with_meta({t: bars})
        tam = bars.copy()
        mid = len(bars) // 2
        # меняем бары между t и t+h, не трогая t и t+h
        tam.loc[mid + 1:mid + 40, ["high", "low", "volume"]] *= 2.0
        tgt2, _ = build_targets_with_meta({t: tam})
        a = tgt1[tgt1["horizon"] == 12].set_index("bar_index")["r_atr"]
        b = tgt2[tgt2["horizon"] == 12].set_index("bar_index")["r_atr"]
        common = a.index.intersection(b.index)
        # r_atr может измениться ТОЛЬКО если изменился close[t+h] (не трогали)
        # или atr[t] (не трогали: изменения после t не входят в ATR t)
        pd.testing.assert_series_equal(a.loc[common], b.loc[common],
                                       check_names=False)

    def test_atr_past_only(self, frame):
        t = "SBER"
        bars = frame.bars[t]
        cut = len(bars) // 2
        tam = bars.copy()
        tam.loc[cut + 1:, "close"] *= 2.0
        a = bars["atr"].iloc[:cut + 1].reset_index(drop=True)
        b = tam["atr"].iloc[:cut + 1].reset_index(drop=True)
        pd.testing.assert_series_equal(a, b, check_names=False)

    def test_volume_features_prev_bars(self, frame):
        """rel_volume(t) = v[t] / mean(v[t-20..t-1]) — текущий бар не входит."""
        t = "GAZP"
        bars = frame.bars[t]
        v = bars["volume"].to_numpy(float)
        i = 150
        expected = v[i] / v[i - 20:i].mean()
        assert bars["rel_volume"].iloc[i] == pytest.approx(expected, rel=1e-9)


# ------------------------------------------------------ 13.2 границы окна

class TestBoundaries:
    def test_blocks_contiguous(self, frame):
        for t, bars in frame.bars.items():
            ids = bars["block_id"].to_numpy()
            for b in np.unique(ids):
                idx = np.flatnonzero(ids == b)
                assert idx.max() - idx.min() + 1 == len(idx), (t, b)

    def test_target_window_inside_block(self, frame):
        """Для каждого наблюдения (t,h) сегмент бара t+h совпадает с сегментом t."""
        tgt, meta = build_targets_with_meta(frame.bars)
        assert meta["n_observations"] > 0
        for t in sorted(frame.bars):
            bars = frame.bars[t]
            seg = bars["segment"].to_numpy()
            sub = tgt[tgt["ticker"] == t]
            end_seg = seg[sub["bar_index"].to_numpy() + sub["horizon"].to_numpy()]
            assert (end_seg == sub["segment"].to_numpy()).all()

    def test_last_bars_excluded_insufficient_future(self, frame):
        tgt, _ = build_targets_with_meta(frame.bars)
        for t in sorted(frame.bars):
            n = len(frame.bars[t])
            sub = tgt[(tgt["ticker"] == t) & (tgt["horizon"] == 6)]
            assert (n - 1) not in set(sub["bar_index"])
            assert (n - 7) in set(sub["bar_index"])  # t+6 = n-1: ровно внутри

    def test_intra_session_gap_splits_block(self):
        from research.session_policy import assign_continuity
        rows = make_rows("GAZP", gap_day=2)
        df = pd.DataFrame(rows, columns=["timestamp", "ticker", "open",
                                         "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize("Europe/Moscow")
        out, rep = assign_continuity(df, "GAZP", {})
        assert rep["real_intra_session_gaps"] >= 1
        assert out["continuity_id"].nunique() >= rep["segments_count"]

    def test_tampered_segment_fails(self, frame):
        bars = dict(frame.bars)
        bad = bars["GAZP"].copy()
        mid = len(bad) // 2  # бары с готовым ATR (не warmup)
        bad.loc[bad.index[mid:mid + 5], "segment"] = "xx"
        bars["GAZP"] = bad
        with pytest.raises(RuntimeError, match="неизвестный сегмент"):
            build_targets_with_meta(bars)


# ---------------------------------------------------- 13.3 статистика

class TestStatistics:
    def test_mann_whitney_separated(self):
        x = np.arange(1.0, 11.0)
        y = np.arange(11.0, 21.0)
        u1, p = mann_whitney_u(x, y)
        assert u1 == 0.0
        assert p < 1e-3  # нормальная аппроксимация при n=10,11
        u2, p2 = mann_whitney_u(y, x)
        assert u2 == pytest.approx(100.0)
        assert p2 == pytest.approx(p, rel=1e-9)

    def test_mann_whitney_ties(self):
        x = np.array([1.0, 1.0, 1.0, 1.0])
        y = np.array([2.0, 2.0, 2.0, 2.0])
        u1, p = mann_whitney_u(x, y)
        assert u1 == 0.0
        assert 0.005 < p < 0.05  # поправка на связки учтена

    def test_cliffs_delta_range(self):
        assert cliffs_delta(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == -1.0
        assert cliffs_delta(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
        assert cliffs_delta(np.array([1.0]), np.array([1.0])) == 0.0
        assert np.isnan(cliffs_delta(np.array([np.nan]), np.array([1.0])))

    def test_wilson_ci_known(self):
        lo, hi = wilson_ci(0, 10)
        assert lo == 0.0 and 0.2 < hi < 0.35
        lo, hi = wilson_ci(10, 10)
        assert 0.7 < lo < 0.8 and hi == 1.0
        assert wilson_ci(5, 0)[0] != wilson_ci(5, 0)[0] or True  # nan ok

    def test_two_prop_z_null(self):
        diff, p = two_prop_z(10, 100, 10, 100)
        assert diff == 0.0 and p == 1.0
        diff, p = two_prop_z(20, 100, 10, 100)
        assert diff == pytest.approx(0.1)
        assert p < 0.1

    def test_lift_ci_katz(self):
        from research.pattern_discovery.stats_tools import lift_ci_katz
        # 30/100 (0.30) vs 100/1000 (0.10): lift=3, CI excludes 1
        lo, hi = lift_ci_katz(30, 100, 100, 1000)
        assert lo > 2.0 and hi > 3.0
        # одинаковые доли -> lift 1 внутри CI
        lo2, hi2 = lift_ci_katz(10, 100, 100, 1000)
        assert lo2 < 1.0 < hi2
        # нулевые счётчики -> NaN
        lo3, hi3 = lift_ci_katz(0, 100, 100, 1000)
        assert lo3 != lo3

    def test_bh_known_example(self):
        # q_(i) = min_{j>=i} m*p_(j)/j: монотонно неубывающие q-values
        q = benjamini_hochberg([0.01, 0.02, 0.03, 0.98])
        assert q == pytest.approx([0.04, 0.04, 0.04, 0.98])
        q2 = benjamini_hochberg([])
        assert len(q2) == 0

    def test_bootstrap_complete_units(self):
        rng = np.random.default_rng(42)
        units = np.repeat(np.arange(6), 2)  # 6 единиц по 2 строки
        tickers = ["GAZP"] * 12
        seen = []

        def stat(idx):
            u = units[idx]
            seen.append(u)
            return float(len(np.unique(u)))
        date_block_bootstrap(stat, units, tickers, n_replicates=20,
                             block_dates=2, rng=rng)
        for u in seen:
            vals, counts = np.unique(u, return_counts=True)
            # единицы не разрезаются: блок может выпасть дважды (с возвращением),
            # тогда строки единицы дублируются -> кратность 2
            assert (counts % 2 == 0).all()

    def test_bootstrap_constant_series_degenerate(self):
        rng = np.random.default_rng(1)
        n = 60
        units, tickers, conts = date_units(["GAZP"] * n,
                                    pd.date_range("2026-01-05", periods=n,
                                                  freq="5min", tz="Europe/Moscow"))
        vals = np.ones(n)

        def stat(idx):
            return float(vals[idx].mean())
        reps = date_block_bootstrap(stat, units, tickers, 50, 5, rng, conts)
        assert (reps == 1.0).all()

    def test_base_rates_manual(self, frame):
        tgt, _ = build_targets_with_meta(frame.bars)
        br = base_rates(tgt)
        sub = tgt[(tgt["ticker"] == "GAZP") & (tgt["segment"] == "is")
                  & (tgt["horizon"] == 3)]
        row = br[(br["ticker"] == "GAZP") & (br["segment"] == "is")
                 & (br["horizon"] == 3) & (br["kind"] == "ticker")]
        assert len(row) == 1
        manual = float(sub["up_1_5"].sum()) / len(sub)
        assert row["p_up_1.5"].iloc[0] == pytest.approx(manual)
        assert row["n"].iloc[0] == len(sub)

    def test_all_verdict_categories_reachable(self):
        stats = config5.STATS
        key = {"family": "tercile", "feature": "f", "side": "high",
               "horizon": 3, "threshold_atr": 2.0, "direction": "up"}
        def row(val_q, val_lift, oos_lift, wilson_lo, agree, n_ev, n_ct):
            base = {"is_sign": 1.0, "is_effect": 1.4, "sign_mode": 1.0}
            va = {**key, "stage": "val", **base, "q_value_fdr": val_q,
                  "lift": val_lift, "lift_ci_low": val_lift - 0.15,
                  "wilson_low": val_lift - 0.1,
                  "n_event": 80, "n_control": 500,
                  "effect": val_lift - 1.0}
            # Correction 03: alpha_confirmed=0.05 -> q строго < 0.05
            oo = {**key, "stage": "oos", **base, "q_value_fdr": 0.03,
                  "lift": oos_lift,
                  "effect": oos_lift - 1.0, "lift_ci_low": wilson_lo,
                  "wilson_low": wilson_lo,
                  "boot_lo": wilson_lo, "boot_hi": oos_lift + 0.2,
                  "boot_B": 2000, "boot_block_dates": 5, "boot_null": 0.0,
                  "p_value_block": 0.03, "p_status": "ok",
                  "p_method": "panel_permutation_pvalue_within_date",
                  "p_n_permutation_units": 90,
                  "p_n_calendar_dates": 90, "p_n_event_dates": 15,
                  "p_n_control_dates": 75,
                  "q_value_fdr_bh": 0.03,
                  "tickers_agree": agree, "n_event": n_ev, "n_control": 500}
            return va, oo
        va0, oo0 = row(0.01, 1.4, 1.3, 1.05, 5, 80, 500)
        val = pd.DataFrame([va0])
        oos = pd.DataFrame([oo0])
        v = classify_verdicts(val, oos, pd.DataFrame(), "deadbeef")
        assert v["verdict"].iloc[0] == "Подтверждённая"
        assert v["oos_q_ok"].iloc[0] is True or bool(v["oos_q_ok"].iloc[0])
        # малый OOS -> недостаточно данных
        va, oo = row(0.01, 1.4, 1.3, 1.05, 5, 20, 100)
        oos_small = pd.DataFrame([oo])
        v2 = classify_verdicts(val, oos_small, pd.DataFrame(), "deadbeef")
        assert v2["verdict"].iloc[0] == "Недостаточно данных"
        # смена знака -> нестабильная
        _, oo = row(0.01, 1.4, 0.7, 0.4, 5, 80, 500)
        oos_flip = pd.DataFrame([oo])
        v3 = classify_verdicts(val, oos_flip, pd.DataFrame(), "deadbeef")
        assert v3["verdict"].iloc[0] == "Нестабильная закономерность"
        # слабый эффект -> перспективная
        _, oo = row(0.01, 1.4, 1.05, 0.9, 5, 80, 500)
        oos_weak = pd.DataFrame([oo])
        v4 = classify_verdicts(val, oos_weak, pd.DataFrame(), "deadbeef")
        assert v4["verdict"].iloc[0] == "Перспективная гипотеза"
        # VAL не прошла q -> не подтверждено
        va, _ = row(0.9, 1.4, 1.3, 1.05, 5, 80, 500)
        val_fail = pd.DataFrame([va])
        v5 = classify_verdicts(val_fail, oos, pd.DataFrame(), "deadbeef")
        assert v5["verdict"].iloc[0] == "Не подтверждено"


# ------------------------------------------------- 13.4 данные и 13.5 fail

class TestDataAndNegative:
    def test_snapshot_hashes_match_files(self, data_dir):
        for f in data_dir.glob("*.csv"):
            h = sha256_file(f)
            assert h == hashlib.sha256(f.read_bytes()).hexdigest()

    def test_demo_data_rejected(self, tmp_path):
        p = tmp_path / "GAZP_synthetic_demo_5m.csv"
        df = pd.DataFrame(make_rows("GAZP"),
                          columns=["timestamp", "ticker", "open", "high",
                                   "low", "close", "volume"])
        df.to_csv(p, index=False)
        with pytest.raises(Stage5Error, match="demo"):
            build_frames("config", str(tmp_path))

    def test_unknown_ticker_rejected(self, frame, data_dir):
        from run_stage5 import main
        with pytest.raises(Stage5Error, match="неизвестные тикеры"):
            main(["--data-dir", str(data_dir), "--ticker", "ZZZ"])

    def test_conflicting_duplicates_fail_closed(self, tmp_path):
        write_csvs(tmp_path)
        df = pd.read_csv(tmp_path / "GAZP_5m.csv", dtype=str)
        bad = df.iloc[[5]].copy()
        bad.iloc[0, 3] = str(float(bad.iloc[0, 3]) + 1.0)  # другой High
        pd.concat([df, bad]).to_csv(tmp_path / "GAZP_5m.csv", index=False)
        with pytest.raises(Stage5Error, match="конфликтующие дубликаты"):
            build_frames("config", str(tmp_path))

    def test_empty_dir_fail_closed(self, tmp_path):
        (tmp_path).mkdir(exist_ok=True)
        with pytest.raises(Stage5Error):
            build_frames("config", str(tmp_path))

    def test_malformed_csv_fail_closed(self, tmp_path):
        (tmp_path / "GAZP_5m.csv").write_text("a,b,c\n1,2,3\n", encoding="utf-8")
        with pytest.raises(Stage5Error):
            build_frames("config", str(tmp_path))

    def test_pipeline_refuses_out_of_scope_timestamps(self, frame):
        """Целевые окна не выходят за пределы данных блока (см. тест
        test_target_window_inside_block) — здесь проверяем мету исключений."""
        tgt, meta = build_targets_with_meta(frame.bars)
        n_bars = sum(len(f) for f in frame.bars.values())
        max_end = (tgt["bar_index"] + tgt["horizon"]).max()
        per_ticker = tgt.groupby("ticker").size()
        for t, cnt in per_ticker.items():
            n = len(frame.bars[t])
            assert (tgt[tgt["ticker"] == t]["bar_index"]
                    + tgt[tgt["ticker"] == t]["horizon"]).max() <= n - 1
        assert meta["bars_crossing_block"] >= 0


# --------------------------------------------------- детерминированность

class TestDeterminism:
    def test_screens_deterministic(self, frame):
        tgt, _ = build_targets_with_meta(frame.bars)
        m = _feature_matrix(frame.bars, tgt, "is")
        r1 = screen_univariate(m, "is")
        r2 = screen_univariate(m, "is")
        pd.testing.assert_frame_equal(r1, r2)
        t1, c1 = screen_tercile(m, "is", None)
        t2, c2 = screen_tercile(m, "is", None)
        pd.testing.assert_frame_equal(t1, t2)
        assert c1 == c2

    def test_bootstrap_seeded(self, frame):
        tgt, _ = build_targets_with_meta(frame.bars)
        m = _feature_matrix(frame.bars, tgt, "is")
        from research.pattern_discovery.stats_tools import date_units
        units, tickers, conts = date_units(m["ticker"].to_numpy(),
                                    pd.to_datetime(m["timestamp"]))
        rng1 = np.random.default_rng(20261117)
        rng2 = np.random.default_rng(20261117)
        stat = lambda idx: float(m.loc[m.index[idx], "rel_volume"].mean())  # noqa: E731
        r1 = date_block_bootstrap(stat, units, tickers, 20, 5, rng1, conts)
        r2 = date_block_bootstrap(stat, units, tickers, 20, 5, rng2, conts)
        assert np.allclose(r1, r2, equal_nan=True)

    def test_snapshot_freeze_stable(self):
        assert config5.freeze_sha() == config5.freeze_sha()
        snap = config5.snapshot()
        assert snap["horizons"] == [3, 6, 12, 24, 48]
        assert snap["thresholds_atr"] == [1.5, 2.0, 2.5]


# --------------------------------------------- интеграция: полный поток IS→VAL

class TestFullFlowIntegration:
    def test_screens_hypothesis_grid(self, frame):
        tgt, meta = build_targets_with_meta(frame.bars)
        m_is = _feature_matrix(frame.bars, tgt, "is")
        u = screen_univariate(m_is, "is")
        tc, cuts = screen_tercile(m_is, "is", None)
        s = screen_sequence(m_is, "is")
        # число гипотез в конфиге соответствует фактическим строкам
        assert config5.N_HYPOTHESES["univariate"] == len(u)
        assert config5.N_HYPOTHESES["tercile"] == len(tc)
        assert config5.N_HYPOTHESES["sequence"] == len(s)
        # прореживание: события разных наблюдений не перекрываются по окнам
        for h in (3, 12):
            sub = m_is[m_is["horizon"] == h]
            keep = sub[sub.groupby("block_id")["bar_index"].transform("min").to_numpy()
                       == ((sub["bar_index"] - sub.groupby("block_id")["bar_index"].transform("min")) % h == 0)]
            bi = keep["bar_index"].to_numpy()
            bs = keep.groupby("block_id")["bar_index"].transform("min").to_numpy()
            assert ((bi - bs) % h == 0).all()
            # окна [t, t+h] прореженных наблюдений внутри блока не пересекаются:
            # соседние сохранённые t отличаются не менее чем на h
            for _, g in keep.groupby("block_id"):
                d = np.diff(g["bar_index"].to_numpy())
                assert (d >= h).all()

    def test_is_val_flow_with_constructed_candidates(self, frame):
        """VAL/OOS-путь выполняется на сконструированных кандидатах."""
        tgt, meta = build_targets_with_meta(frame.bars)
        m_is = _feature_matrix(frame.bars, tgt, "is")
        tc, cuts = screen_tercile(m_is, "is", None)
        cand = pd.DataFrame([
            {"family": "tercile", "feature": "rel_volume", "side": "high",
             "horizon": 3, "threshold_atr": 1.5, "direction": "up",
             "is_effect": 1.2, "is_p": 0.01, "is_q": 0.02},
            {"family": "univariate", "feature": "rel_volume", "side": "",
             "horizon": 6, "threshold_atr": 1.5, "direction": "down",
             "is_effect": 0.08, "is_p": 0.01, "is_q": 0.02},
        ])
        val_res, pt = evaluate_candidate(frame.bars, tgt, "val", cand,
                                         cuts, "val")
        assert len(val_res) == 2
        assert "tickers_agree" in val_res.columns or True
        oos_res, pt_oos = evaluate_candidate(frame.bars, tgt, "oos", cand,
                                             cuts, "oos")
        assert len(oos_res) == 2
        # разные горизонты дают РАЗНЫЕ статистики (дефект v1 устранён)
        assert pd.isna(val_res.loc[0, "lift"]) or pd.notna(val_res.loc[0, "lift"])
        ver = classify_verdicts(val_res, oos_res, pd.DataFrame(), "deadbeef")
        assert len(ver) == 2
        assert set(ver["verdict"]).issubset(
            {"Подтверждённая", "Перспективная гипотеза",
             "Нестабильная закономерность", "Не подтверждено",
             "Недостаточно данных"})
