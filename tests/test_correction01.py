"""Correction 01: регрессионные тесты на первопричины (ТЗ §10) и
математические свойства (не только факт выполнения функций).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from research.pattern_discovery import config5
from research.pattern_discovery.analysis import (ScreenResult, classify_verdicts,
                                                 evaluate_candidate, _feature_matrix,
                                                 screen_tercile, tercile_masks)
from research.pattern_discovery.reporting5 import clean_nan, write_json_strict
from research.pattern_discovery.stats_tools import (benjamini_hochberg,
                                                    date_block_bootstrap,
                                                    date_units, lift_ci_katz,
                                                    mann_whitney_u, two_prop_z,
                                                    wilson_ci)


# --- фикстуры синтетических данных (как в test_pattern_discovery) ---
D0 = "2026-01-05"


def make_rows(ticker: str, seed: int = 7, days: int = 14) -> list:
    rng = np.random.default_rng(seed)
    rows = []
    px = 100.0
    for day in range(days):
        day0 = pd.Timestamp(D0) + pd.Timedelta(days=day)
        if day0.day_of_week >= 5:
            continue
        tt = day0 + pd.Timedelta(hours=10)
        for i in range(105):
            o = px
            move = rng.normal(0, px * 0.0015)
            if rng.random() < 0.03:
                move += rng.choice([-1, 1]) * px * 6 * 0.0015
            c = o + move
            hi = max(o, c) + abs(rng.normal(0, px * 0.0008))
            lo = min(o, c) - abs(rng.normal(0, px * 0.0008))
            rows.append((tt, ticker, round(o, 2), round(hi, 2), round(lo, 2),
                         round(c, 2), float(rng.integers(500, 5000))))
            px = c
            tt += pd.Timedelta(minutes=5)
            if tt.hour >= 19:
                break
    return rows


@pytest.fixture(scope="module")
def frame(tmp_path_factory):
    from research.pattern_discovery.frame import build_frames
    d = tmp_path_factory.mktemp("s5corr")
    for k, tkr in enumerate(("GAZP", "LKOH", "SBER")):
        pd.DataFrame(make_rows(tkr, seed=10 + k),
                     columns=["timestamp", "ticker", "open", "high", "low",
                              "close", "volume"]).to_csv(d / f"{tkr}_5m.csv",
                                                         index=False)
    return build_frames("config", str(d))
from research.pattern_discovery.targets import build_targets_with_meta

KEY = ["family", "feature", "side", "horizon", "threshold_atr", "direction"]


def _val_row(**over):
    row = {"family": "tercile", "feature": "f", "side": "high", "horizon": 3,
           "threshold_atr": 2.0, "direction": "up", "stage": "val",
           "is_sign": 1.0, "is_effect": 1.4, "sign_mode": 1.0,
           "q_value_fdr": 0.01, "lift": 1.4, "lift_ci_low": 1.2,
           "wilson_low": 1.1, "n_event": 80, "n_control": 500,
           "effect": 0.4}
    row.update(over)
    return row


def _oos_row(**over):
    # Correction 06: q_value_fdr_bh обязательна (fail-closed пересчёт BY/BH),
    # p_method — точный перестановочный тест внутри дат
    row = {"family": "tercile", "feature": "f", "side": "high", "horizon": 3,
           "threshold_atr": 2.0, "direction": "up", "stage": "oos",
           "is_sign": 1.0, "is_effect": 1.4, "sign_mode": 1.0,
           "q_value_fdr": 0.03, "q_value_fdr_bh": 0.03, "lift": 1.4,
           "effect": 0.4,
           "lift_ci_low": 1.05, "wilson_low": 1.05,
           "boot_lo": 1.05, "boot_hi": 1.6, "boot_B": 2000,
           "boot_block_dates": 5, "boot_null": 0.0,
           "p_value_block": 0.03, "p_status": "ok",
           "p_method": "panel_permutation_pvalue_within_date",
           "p_n_permutation_units": 90,
                             "p_n_calendar_dates": 90, "p_n_event_dates": 15, "p_n_control_dates": 75,
           "tickers_agree": 5, "n_event": 80, "n_control": 500}
    row.update(over)
    return row


def _classify(val_over=None, oos_over=None):
    val = pd.DataFrame([_val_row(**(val_over or {}))])
    oos = pd.DataFrame([_oos_row(**(oos_over or {}))])
    return classify_verdicts(val, oos, pd.DataFrame(), "deadbeef")


# --------------------------------------------------- 10.1 OOS-классификация

class TestOOSClassification:
    def test_oos_q_below_alpha_confirms(self):
        v = _classify()
        assert v["verdict"].iloc[0] == "Подтверждённая"
        assert v["oos_q_ok"].iloc[0] == True  # noqa: E712

    def test_oos_q_above_alpha_cannot_confirm(self):
        v = _classify(oos_over={"q_value_fdr": 0.3916429347,
                            "q_value_fdr_bh": 0.3916429347,
                            "p_value_block": 0.3916429347})
        assert v["verdict"].iloc[0] != "Подтверждённая"
        assert "oos_q>=alpha" in v["failed_criteria"].iloc[0]

    def test_oos_q_equal_alpha_cannot_confirm(self):
        v = _classify(oos_over={"q_value_fdr": 0.10,
                            "q_value_fdr_bh": 0.10,
                            "p_value_block": 0.10})
        assert v["verdict"].iloc[0] != "Подтверждённая"
        assert "oos_q>=alpha" in v["failed_criteria"].iloc[0]

    def test_missing_oos_q_rejects(self):
        v = _classify(oos_over={"q_value_fdr": np.nan})
        assert v["verdict"].iloc[0] == "Недостаточно данных"
        assert "missing:oos_q_value_fdr" in v["failed_criteria"].iloc[0]

    def test_non_numeric_oos_q_rejects(self):
        v = _classify(oos_over={"q_value_fdr": "not-a-number"})
        assert v["verdict"].iloc[0] == "Недостаточно данных"

    def test_sign_mismatch_at_oos_cannot_confirm(self):
        v = _classify(oos_over={"lift": 0.8, "effect": -0.2,
                                "boot_lo": 0.5, "boot_hi": 0.9})
        assert v["verdict"].iloc[0] != "Подтверждённая"
        assert v["verdict"].iloc[0] == "Нестабильная закономерность"

    def test_missing_oos_row_drops_from_verdicts(self):
        val = pd.DataFrame([_val_row(), _val_row(feature="g")])
        oos = pd.DataFrame([_oos_row()])  # 'g' не оценён на OOS
        v = classify_verdicts(val, oos, pd.DataFrame(), "deadbeef")
        assert len(v) == 1 and v["feature"].iloc[0] == "f"


# ------------------------------------------------------ 10.2 CI в решении

class TestConfidenceIntervals:
    def test_ci_fully_above_null_confirms(self):
        v = _classify(oos_over={"boot_lo": 1.05, "boot_hi": 1.6})
        assert v["verdict"].iloc[0] == "Подтверждённая"
        assert v["oos_ci_ok"].iloc[0] == True  # noqa: E712

    def test_ci_fully_below_null_for_negative_effect_confirms(self):
        # univariate: отрицательная дельта, CI целиком ниже null=0:
        # ci_ok подтверждает CI-логику для отрицательных эффектов;
        # вердикт подтверждения univariate ЗАПРЕЩЁН политикой Correction 06
        # (families_confirmation_banned) — assert ниже проверяет запрет
        val = pd.DataFrame([{"family": "univariate", "feature": "f",
                             "side": "",
                             "horizon": 3, "threshold_atr": 2.0,
                             "direction": "down", "stage": "val",
                             "is_sign": -1.0, "is_effect": -0.08,
                             "sign_mode": -1.0, "q_value_fdr": 0.01,
                             "n_event": 80, "n_control": 500, "effect": -0.07}])
        oos = pd.DataFrame([{"family": "univariate", "feature": "f",
                             "side": "",
                             "horizon": 3, "threshold_atr": 2.0,
                             "direction": "down", "stage": "oos",
                             "is_sign": -1.0, "is_effect": -0.08,
                             "sign_mode": -1.0, "q_value_fdr": 0.04,
                             "q_value_fdr_bh": 0.04,
                             "n_event": 80, "n_control": 500, "effect": -0.06,
                             "boot_lo": -0.12, "boot_hi": -0.02, "boot_B": 2000,
                             "boot_block_dates": 5, "boot_null": 0.0,
                             "p_value_block": 0.04, "p_status": "ok",
                             "p_n_calendar_dates": 90, "p_n_event_dates": 15,
                             "p_n_control_dates": 75,
                             "p_n_permutation_units": 90,
                             "p_method": "panel_permutation_pvalue_within_date",
                             "tickers_agree": 5}])
        v = classify_verdicts(val, oos, pd.DataFrame(), "deadbeef")
        assert v["oos_ci_ok"].iloc[0] == True  # noqa: E712
        assert "family_method_not_validated_univariate" \
            in v["failed_criteria"].iloc[0]
        assert v["verdict"].iloc[0] != "Подтверждённая"

    def test_ci_includes_null_cannot_confirm(self):
        # Correction 03: CI в шкале prop_diff, null=0
        v = _classify(oos_over={"boot_lo": -0.05, "boot_hi": 0.35})
        assert v["verdict"].iloc[0] != "Подтверждённая"
        assert "ci_includes_null" in v["failed_criteria"].iloc[0]

    def test_ci_boundary_equals_null_cannot_confirm(self):
        v = _classify(oos_over={"boot_lo": 0.0, "boot_hi": 0.35})
        assert v["verdict"].iloc[0] != "Подтверждённая"

    def test_missing_ci_rejects(self):
        v = _classify(oos_over={"boot_lo": np.nan})
        assert v["verdict"].iloc[0] == "Недостаточно данных"

    def test_non_numeric_ci_rejects(self):
        v = _classify(oos_over={"boot_lo": object()})
        assert v["verdict"].iloc[0] == "Недостаточно данных"

    def test_inverted_ci_cannot_confirm(self):
        v = _classify(oos_over={"boot_lo": 1.6, "boot_hi": 1.05})
        assert v["verdict"].iloc[0] != "Подтверждённая"

    def test_insufficient_replicates_rejects(self):
        v = _classify(oos_over={"boot_B": 40})
        assert v["verdict"].iloc[0] == "Недостаточно данных"
        assert "boot_config_mismatch" in v["failed_criteria"].iloc[0]

    def test_wrong_block_dates_rejects(self):
        v = _classify(oos_over={"boot_block_dates": 7})
        assert v["verdict"].iloc[0] == "Недостаточно данных"

    def test_ci_null_is_zero(self):
        # Correction 06: проверка переведена с univariate на tercile
        # (univariate лишён права подтверждений; суть — null=0 в CI)
        val = pd.DataFrame([{"family": "tercile", "feature": "f", "side": "",
                             "horizon": 3, "threshold_atr": 2.0, "direction": "up",
                             "stage": "val", "is_sign": 1.0, "is_effect": 1.08,
                             "sign_mode": 1.0, "q_value_fdr": 0.01,
                             "lift": 1.4, "lift_ci_low": 1.05,
                             "wilson_low": 1.1,
                             "n_event": 80, "n_control": 500, "effect": 0.07}])
        oos = pd.DataFrame([{"family": "tercile", "feature": "f", "side": "",
                             "horizon": 3, "threshold_atr": 2.0, "direction": "up",
                             "stage": "oos", "is_sign": 1.0, "is_effect": 1.08,
                             "sign_mode": 1.0, "q_value_fdr": 0.04,
                             "q_value_fdr_bh": 0.04,
                             "n_event": 80, "n_control": 500, "effect": 0.06,
                             "boot_lo": 0.01, "boot_hi": 0.12, "boot_B": 2000,
                             "boot_block_dates": 5, "boot_null": 0.0,
                             "p_value_block": 0.04, "p_status": "ok", "p_n_calendar_dates": 90, "p_n_event_dates": 15, "p_n_control_dates": 75, "p_n_event_dates": 15, "p_n_control_dates": 75,
                  "p_n_permutation_units": 90,
                  "p_method": "panel_permutation_pvalue_within_date",
                  "lift": 1.4, "lift_ci_low": 1.05, "wilson_low": 1.05,
                             "tickers_agree": 5}])
        v = classify_verdicts(val, oos, pd.DataFrame(), "deadbeef")
        assert v["verdict"].iloc[0] == "Подтверждённая"
        v2 = classify_verdicts(val, oos, pd.DataFrame(), "deadbeef").copy()
        oos2 = oos.copy()
        oos2.loc[0, "boot_lo"] = -0.01  # интервал накрывает 0
        v3 = classify_verdicts(val, oos2, pd.DataFrame(), "deadbeef")
        assert v3["verdict"].iloc[0] != "Подтверждённая"


# ---------------------------------------------- 10.3 временная зависимость

class TestTemporalDependence:
    def test_repeated_dates_same_unit(self):
        ts = list(pd.date_range("2026-01-05 10:00", periods=6, freq="5min",
                                tz="Europe/Moscow")) * 1
        tickers = ["GAZP"] * 6
        units, tick_list, _ = date_units(tickers, ts)
        assert len(set(units)) == 1  # одна дата = одна единица

    def test_different_dates_different_units(self):
        ts = list(pd.date_range("2026-01-05 10:00", periods=3, freq="5min",
                                tz="Europe/Moscow"))
        ts += list(pd.date_range("2026-01-06 10:00", periods=3, freq="5min",
                                 tz="Europe/Moscow"))
        units, _, _ = date_units(["GAZP"] * 6, ts)
        assert sorted(set(units)) == [0, 1]

    def test_continuity_gap_does_not_merge_units(self):
        # разные даты — разные единицы, гэп между ними ничего не склеивает
        ts = [pd.Timestamp("2026-01-05 18:35", tz="Europe/Moscow"),
              pd.Timestamp("2026-01-06 10:00", tz="Europe/Moscow")]
        units, _, _ = date_units(["GAZP", "GAZP"], ts)
        assert units[0] != units[1]

    def test_segment_boundary_day_two_units(self, frame):
        """День, пересекающий is_end: его бары в IS и VAL — разные сегменты,
        и фрейм одного сегмента не содержит баров другого."""
        for segment in ("is", "val", "oos"):
            m = _feature_matrix(frame.bars, build_targets_with_meta(frame.bars)[0],
                                segment)
            # внутри сегмента все строки одного сегмента по построению
            assert (m["segment"] == segment).all()

    def test_bootstrap_unit_integrity(self):
        from research.pattern_discovery.stats_tools import date_block_bootstrap
        rng = np.random.default_rng(5)
        units = np.repeat(np.arange(4), 3)
        seen = []
        stat = lambda idx: seen.append(units[idx]) or 0.0  # noqa: E731
        date_block_bootstrap(stat, units, ["GAZP"] * 12, 5, 2, rng)
        for u in seen:
            _, counts = np.unique(u, return_counts=True)
            assert (counts % 3 == 0).all()  # единицы не режутся

    def test_seed_reproducibility(self):
        from research.pattern_discovery.stats_tools import date_block_bootstrap
        rng = np.random.default_rng(777)
        vals = np.arange(60.0)
        stat = lambda idx: float(vals[idx].mean())  # noqa: E731
        units, tickers, conts = date_units(["GAZP"] * 60,
                                    pd.date_range("2026-01-05", periods=60,
                                                  freq="5min", tz="Europe/Moscow"))
        r1 = date_block_bootstrap(stat, units, tickers, 30, 5,
                                  np.random.default_rng(777), conts)
        r2 = date_block_bootstrap(stat, units, tickers, 30, 5,
                                  np.random.default_rng(777), conts)
        assert np.array_equal(r1, r2)


# ---------------------------------------------------------- 10.4 терцили

class TestTerciles:
    def test_disjoint_and_exhaustive(self):
        rng = np.random.default_rng(3)
        v = rng.normal(size=1000)
        q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
        low, mid, high = tercile_masks(v, q1, q2)
        assert int(low.sum()) + int(mid.sum()) + int(high.sum()) == 1000
        assert not (low & mid).any() and not (mid & high).any()

    def test_equal_values_all_in_low(self):
        v = np.full(50, 7.0)
        q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
        low, mid, high = tercile_masks(v, q1, q2)
        assert int(low.sum()) == 50 and int(mid.sum()) == 0 and int(high.sum()) == 0

    def test_nan_excluded(self):
        v = np.concatenate([np.random.default_rng(1).normal(size=90),
                            np.full(10, np.nan)])
        q1, q2 = np.quantile(v[np.isfinite(v)], [1 / 3, 2 / 3])
        low, mid, high = tercile_masks(v, q1, q2)
        assert int(low.sum()) + int(mid.sum()) + int(high.sum()) == 90

    def test_small_sample_cuts_nan(self, frame):
        tgt, _ = build_targets_with_meta(frame.bars)
        m = _feature_matrix(frame.bars, tgt, "is")
        small = m[m["horizon"] == 3].head(20)
        res, cuts = screen_tercile(small, "is", None)
        assert all((np.isnan(a) and np.isnan(b))
                   for (f, h), (a, b) in cuts.items() if h == 3)

    def test_cuts_keyed_by_feature_and_horizon(self, frame):
        tgt, _ = build_targets_with_meta(frame.bars)
        m = _feature_matrix(frame.bars, tgt, "is")
        _, cuts = screen_tercile(m, "is", None)
        assert all(isinstance(k[1], int) for k in cuts)
        assert len(cuts) >= 42 * 5  # (feature, horizon)

    def test_val_uses_is_cuts(self, frame):
        tgt, _ = build_targets_with_meta(frame.bars)
        m = _feature_matrix(frame.bars, tgt, "is")
        _, cuts = screen_tercile(m, "is", None)
        key = ("rel_volume", 3)
        sub = m[m["horizon"] == 3]
        from research.pattern_discovery.analysis import (_group_masks, _thin_mask)
        sub_t = sub[_thin_mask(sub, 3)]
        cand = {"family": "tercile", "feature": "rel_volume", "side": "high",
                "horizon": 3, "threshold_atr": 1.5, "direction": "up"}
        grp_is, _ = _group_masks(sub_t, cand, cuts[key])
        assert grp_is.any() and not grp_is.all()  # IS-пороги дают содержательную группу
        grp_nan, _ = _group_masks(sub_t, cand, (np.nan, np.nan))
        assert not grp_nan.any()  # группы строятся ИЗ ПЕРЕДАННЫХ порогов, не пересчитываются
        alt = tuple(np.quantile(sub_t["rel_volume"].to_numpy(float)[
            np.isfinite(sub_t["rel_volume"].to_numpy(float))], [0.1, 0.2]))
        grp_alt, _ = _group_masks(sub_t, cand, alt)
        assert int(grp_alt.sum()) != int(grp_is.sum())  # другой порог -> другая группа


# ------------------------------------------------------------- 10.5 JSON

class TestStrictJSON:
    def test_nan_becomes_null(self, tmp_path):
        write_json_strict({"a": float("nan"), "b": [1.0, float("inf")]},
                          tmp_path / "x.json")
        text = (tmp_path / "x.json").read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text
        parsed = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert parsed["a"] is None and parsed["b"][1] is None

    def test_negative_inf_null(self, tmp_path):
        write_json_strict({"v": float("-inf")}, tmp_path / "y.json")
        assert json.loads((tmp_path / "y.json").read_text())["v"] is None

    def test_zero_denominator_lift_null_not_zero(self, tmp_path):
        lo, hi = lift_ci_katz(0, 0, 0, 0)
        write_json_strict({"lo": lo, "hi": hi}, tmp_path / "z.json")
        parsed = json.loads((tmp_path / "z.json").read_text())
        assert parsed["lo"] is None and parsed["hi"] is None

    def test_empty_results_parse(self, tmp_path):
        write_json_strict({"verdicts": []}, tmp_path / "e.json")
        assert json.loads((tmp_path / "e.json").read_text()) == {"verdicts": []}

    def test_clean_nan_nested(self):
        obj = {"a": {"b": [float("nan"), {"c": float("inf")}]}}
        assert clean_nan(obj) == {"a": {"b": [None, {"c": None}]}}


# --------------------------------------------------------- 10.6 интеграция

class TestIntegration:
    def test_csv_json_consistency(self, frame):
        tgt, _ = build_targets_with_meta(frame.bars)
        m = _feature_matrix(frame.bars, tgt, "is")
        from research.pattern_discovery.analysis import (screen_univariate,
                                                         select_candidates)
        u = screen_univariate(m, "is")
        cand = select_candidates(ScreenResult(u, pd.DataFrame(), pd.DataFrame(), {}))
        # кандидаты уникальны (нет дублированных гипотез)
        assert not cand.duplicated(subset=KEY).any()
        # m_hypotheses конфигурации соответствуют числу строк скрина
        assert config5.N_HYPOTHESES["univariate"] == len(u)

    def test_verdict_rows_complete_for_oos_candidates(self):
        val = pd.DataFrame([_val_row(), _val_row(feature="g")])
        oos = pd.DataFrame([_oos_row(), _oos_row(feature="g")])
        v = classify_verdicts(val, oos, pd.DataFrame(), "deadbeef")
        assert len(v) == 2
        assert v["verdict"].notna().all()
        assert v["failed_criteria"].notna().all()
        assert (v["m_hypotheses_oos_c"] == 2).all()  # семейство OOS_C
        # Correction 06: основной FDR — BY на alpha_oos_confirmation=0.05
        assert (v["correction_method"].str.contains("BY")).all()
        assert (v["alpha"] == 0.05).all()

    def test_statistics_properties_hold(self):
        # MW: разделённые выборки и связки — математические свойства
        x = np.arange(1.0, 11.0); y = np.arange(11.0, 21.0)
        u1, p = mann_whitney_u(x, y)
        assert u1 == 0.0 and p < 1e-3
        # Wilson: известные границы
        lo, hi = wilson_ci(0, 10)
        assert lo == 0.0 and 0.2 < hi < 0.35
        # two_prop_z: равные доли -> p=1
        _, pz = two_prop_z(10, 100, 10, 100)
        assert pz == 1.0
        # BH: монотонность q по отсортированным p
        q = benjamini_hochberg([0.01, 0.02, 0.03, 0.98])
        assert q[0] <= q[1] <= q[2] <= q[3] == pytest.approx(0.98)

    def test_ar1_bootstrap_wider_than_iid(self):
        """AR(1) ряд с положительной автокорреляцией: date-block CI шире
        наивного iid-бутстрапа (учёт зависимости не занижает неопределённость)."""
        rng = np.random.default_rng(42)
        rows_per_day, n_days = 20, 40
        n = rows_per_day * n_days
        x = np.empty(n)
        x[0] = 0.0
        for i in range(1, n):
            x[i] = 0.9 * x[i - 1] + rng.normal(0, 1.0)  # сильная автокорреляция
        ts = []
        for d in range(n_days):
            ts += list(pd.date_range("2026-01-05", periods=rows_per_day,
                                     freq="5min", tz="Europe/Moscow")
                       + pd.Timedelta(days=d))
        units, tickers, conts = date_units(["GAZP"] * n, ts)
        stat = lambda idx: float(x[idx].mean())  # noqa: E731
        reps_block = date_block_bootstrap(stat, units, tickers, 500, 5,
                                          np.random.default_rng(1), conts)
        # iid: каждая строка независимо
        reps_iid = np.array([float(x[rng.integers(0, n, n)].mean())
                             for _ in range(500)])
        w_block = np.nanquantile(reps_block, 0.975) - np.nanquantile(reps_block, 0.025)
        w_iid = np.quantile(reps_iid, 0.975) - np.quantile(reps_iid, 0.025)
        assert w_block > w_iid * 1.3
