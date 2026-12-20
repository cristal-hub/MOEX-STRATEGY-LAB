"""Correction 06: тесты единой спецификации метода (ТЗ §1/§5/§8/§11).

41 собираемых теста (pytest --collect-only): привязки method_spec,
fail-closed негативы, вердикты v6 (alpha/alpha_screen, запрет univariate;
Correction 07: sequence CALIBRATED, право подтверждения восстановлено),
fail-closed q-пересчёт
(включая нечисловые q-колонки), BH/BY формулы, полный перебор
перестановок, MC-гейты и Wilson, детерминизм между процессами.
"""
from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from research.pattern_discovery import config5, method_spec  # noqa: E402
from research.pattern_discovery import stats_tools as stt  # noqa: E402
from research.pattern_discovery.analysis import classify_verdicts  # noqa: E402
from research.pattern_discovery.frame import Stage5Error  # noqa: E402

# ---------------- 1. method_spec: привязки идентификаторов ---------------


class TestMethodSpec:
    def test_bindings(self):
        pairs = [
            (stt.panel_permutation_pvalue,
             "panel_permutation_pvalue_within_date"),
            (stt.panel_block_bootstrap_contrast,
             "panel_sync_date_block_bootstrap_sufficient_stats"),
            (stt.wild_cluster_pvalue, "wild_cluster_rademacher_by_date_diag"),
            (stt.bh_strict, "BH"),
            (stt.benjamini_yekutieli, "BY"),
        ]
        for fn, mid in pairs:
            assert getattr(fn, "_method_id", "") == mid

    def test_validate_production_config_passes(self):
        assert method_spec.validate_method_config(config5.STATS) is None

    def test_snapshot_includes_method_spec(self):
        snap = config5.snapshot()
        assert snap["method_spec"]["methods"]["p_value_oos"]["id"] \
            == "panel_permutation_pvalue_within_date"

    def test_alpha_split(self):
        assert config5.STATS["alpha_screen"] == 0.10
        assert config5.STATS["alpha_oos_confirmation"] == 0.05
        assert config5.STATS["ci_policy"]["alpha_confirmed"] == 0.05

    def test_p_method_id_matches_stats(self):
        assert config5.STATS["ci_policy"]["p_method"] \
            == stt.panel_permutation_pvalue._method_id

    def test_freeze_changes_with_spec(self):
        snap = config5.snapshot()
        snap["method_spec"]["alpha_oos_confirmation"] = 0.99
        blob = __import__("json").dumps(snap, ensure_ascii=False,
                                        sort_keys=True, separators=(",", ":"))
        assert "0.99" in blob  # method_spec входит в freeze-снимок

    def test_min_requirements_not_weakened(self):
        spec = method_spec.method_spec_dict()
        req = spec["min_data_requirements"]
        assert req["min_calendar_dates"] == 30
        assert req["min_n_event"] == 50
        assert req["min_n_control"] == 200
        assert req["min_permutation_units"] == 2


# ---------------- 2. fail-closed негативы --------------------------------


class TestFailClosed:
    @pytest.mark.parametrize("mutate", [
        lambda s: s["ci_policy"].__setitem__(
            "p_method", "panel_block_pairs_bootstrap_two_sided"),
        lambda s: s["ci_policy"].__setitem__("ci_method", "date_block_bootstrap"),
        lambda s: s.__setitem__("correction_method", "BH/FDR, alpha=0.10"),
        lambda s: s.__setitem__("alpha_screen", 0.05),
        lambda s: s.__setitem__("alpha_oos_confirmation", 0.10),
        lambda s: s["ci_policy"].__setitem__("min_calendar_dates", 20),
        lambda s: s["ci_policy"].__setitem__("min_permutation_units", 1),
        lambda s: s.__setitem__("min_group_n_event", 10),
    ], ids=["p_method", "ci_method", "correction", "alpha_screen",
            "alpha_oos", "min_dates", "min_perm_units", "min_n_event"])
    def test_mutation_raises(self, mutate):
        st = copy.deepcopy(config5.STATS)
        mutate(st)
        with pytest.raises(Stage5Error):
            method_spec.validate_method_config(st)


# ---------------- 3. вердикты v6 -----------------------------------------

KEY = ["family", "feature", "side", "horizon", "threshold_atr", "direction"]


def _stats_rows(family="tercile", q_val=0.01, q=0.001, qb=0.001,
                boot_lo=0.3, boot_hi=0.6, n_ev=300, n_ct=500, dates=40,
                perm_units=12, p_block=0.001, lift=2.0, effect=0.2,
                agree=5, method_ok=True):
    """ЧИСТЫЕ имена колонок: classify_verdicts сам добавляет префиксы
    val_/oos_ (add_prefix) и переименовывает KEY-ключи обратно."""
    base = {k: "" for k in KEY}
    base.update({"family": family, "feature": "vol_burst_3", "side": "",
                 "horizon": 6, "threshold_atr": 1.5, "direction": "up"})
    val = {**base, "q_value_fdr": q_val, "effect": effect, "lift": lift,
           "lift_ci_low": 1.3, "is_effect": 2.0, "is_sign": 1.0}
    oos = {**base, "q_value_fdr": q, "q_value_fdr_bh": qb,
           "effect": effect, "lift": lift,
           "n_event": n_ev, "n_control": n_ct,
           "p_value_block": p_block,
           "p_n_calendar_dates": dates,
           "p_n_event_dates": 15, "p_n_control_dates": 20,
           "p_n_permutation_units": perm_units,
           "p_method": config5.STATS["ci_policy"]["p_method"]
           if method_ok else "WRONG",
           "p_status": "ok", "boot_lo": boot_lo, "boot_hi": boot_hi,
           "boot_null": 0.0,
           "boot_B": config5.STATS["ci_policy"]["n_replicates"],
           "boot_block_dates": config5.STATS["ci_policy"]["block_dates"],
           "tickers_agree": agree}
    return val, oos


def _classify_one(**kw):
    val, oos = _stats_rows(**kw)
    pt = pd.DataFrame(columns=["effect", "ticker", "stage"])
    v = classify_verdicts(pd.DataFrame([val]), pd.DataFrame([oos]), pt,
                          "TESTFREEZE")
    return v.iloc[0]


class TestVerdictV6:
    def test_alpha_columns(self):
        v = _classify_one()
        assert np.isclose(v["alpha"], 0.05)
        assert np.isclose(v["alpha_screen"], 0.10)

    def test_univariate_confirmation_banned(self):
        v = _classify_one(family="univariate", effect=0.3)
        assert v["verdict"] != "Подтверждённая"
        assert "family_method_not_validated_univariate" \
            in v["failed_criteria"]

    def test_univariate_not_marked_insufficient(self):
        # все гейты данных выполнены: категория НЕ «Недостаточно данных»
        v = _classify_one(family="univariate", effect=0.3)
        assert v["verdict"] != "Недостаточно данных"

    def test_tercile_confirmed_when_all_ok(self):
        v = _classify_one()
        assert v["verdict"] == "Подтверждённая", v["failed_criteria"]

    def test_p_method_mismatch_blocks(self):
        v = _classify_one(method_ok=False)
        assert v["verdict"] == "Недостаточно данных"
        assert "missing:oos_p_method" in v["failed_criteria"] \
            or "p_method_mismatch" in v["failed_criteria"]

    def test_perm_units_gate(self):
        v = _classify_one(perm_units=1)
        assert v["verdict"] == "Недостаточно данных"
        assert "insufficient_permutation_units" in v["failed_criteria"]

    def test_small_n_gate(self):
        v = _classify_one(n_ev=13, n_ct=87)
        assert v["verdict"] == "Недостаточно данных"
        assert "n_event=13<50" in v["data_gate_reasons"]
        assert "n_control=87<200" in v["data_gate_reasons"]

    def test_q_recalc_mismatch_blocks(self):
        # подмена q-колонки относительно p_value_block ловится fail-closed
        # пересчётом BY/BH внутри classify_verdicts
        v = _classify_one(q=0.5, qb=0.4)
        assert v["verdict"] == "Недостаточно данных"
        assert "q_recalc_mismatch" in v["failed_criteria"]

    def test_correction_method_names_BY(self):
        v = _classify_one()
        assert "BY" in v["correction_method"]

    def test_sequence_confirmation_allowed(self):
        # Correction 07 (поправка №5): sequence CALIBRATED@0.05 —
        # MC overlapping PASS (fp 0.0940 -> 0.0030, upper 0.0088 <= 0.075)
        # после унификации production-прореживания в MC-симуляторе
        assert "sequence" \
            not in config5.STATS["families_confirmation_banned"]
        v = _classify_one(family="sequence")
        assert v["verdict"] == "Подтверждённая"
        assert "family_method_not_validated_sequence" \
            not in v["failed_criteria"]

    def test_univariate_confirmation_banned(self):
        # univariate остаётся METHOD_NOT_VALIDATED@0.05:
        # unequal_vol fp=0.0600 (upper 0.0765 > 0.075) не устранён
        assert "univariate" in config5.STATS["families_confirmation_banned"]
        v = _classify_one(family="univariate", effect=0.3)
        assert v["verdict"] != "Подтверждённая"
        assert "family_method_not_validated_univariate" \
            in v["failed_criteria"]

    def test_tercile_not_banned(self):
        # tercile CALIBRATED@0.05 — право подтверждения сохраняется
        assert "tercile" not in config5.STATS["families_confirmation_banned"]


# ---------------- 4. BH/BY формулы ---------------------------------------


class TestFDRFunctions:
    def test_bh_strict_nan_family(self):
        q = stt.bh_strict([0.001, 0.5, np.nan, 0.002])
        assert np.isnan(q[2])
        valid = np.array([0.001, 0.5, 0.002])
        mv = 3
        order = np.argsort(valid, kind="stable")
        exp = np.minimum.accumulate(
            (mv * valid[order] / np.arange(1, mv + 1))[::-1])[::-1]
        exp = np.minimum(exp, 1.0)
        expected = np.empty(mv)
        expected[order] = exp
        assert np.allclose(np.array(q)[[0, 1, 3]], expected)

    def test_bh_empty(self):
        assert np.isnan(stt.bh_strict([np.nan])).all()

    def test_by_formula_ties_and_zero(self):
        p = np.array([0.001, 0.002, 0.002, 0.5, 1.0, 0.0])
        q = stt.benjamini_yekutieli(p)
        m = len(p)
        c_m = sum(1.0 / k for k in range(1, m + 1))
        order = np.argsort(p, kind="stable")
        exp = np.minimum.accumulate(
            (m * c_m * p[order] / np.arange(1, m + 1))[::-1])[::-1]
        exp = np.minimum(exp, 1.0)
        expected = np.empty(m)
        expected[order] = exp
        assert np.allclose(q, expected)
        assert q[5] == 0.0

    def test_by_ties_equal_q(self):
        q = stt.benjamini_yekutieli(np.array([0.5, 0.5, 0.1]))
        assert abs(q[0] - q[1]) < 1e-12


# ---------------- 5. точная перестановка vs MC ---------------------------


class TestExactPermutation:
    def test_delta_exact_vs_mc(self):
        sys.path.insert(0, str(ROOT))
        import verify_stage5_correction06 as V
        from research.pattern_discovery.stats_tools import (
            cliff_delta_contributions, panel_permutation_pvalue)
        rng = np.random.default_rng(5)
        n = 3 * 7
        di = np.repeat(np.arange(3), 7)
        x = rng.normal(0, 1, n)
        ev = np.zeros(n, bool)
        ev[rng.choice(n, 9, replace=False)] = True
        ct = np.zeros(n, bool)
        ct[rng.choice(np.where(~ev)[0], 9, replace=False)] = True
        st = cliff_delta_contributions(x, ev, ct, di)
        p_mc, _ = panel_permutation_pvalue(st, 3000, 42)
        p_ex = V._exact_perm_p_delta(st)
        assert abs(p_mc - p_ex) <= 4 * np.sqrt(
            max(p_ex * (1 - p_ex), 1e-9) / 3000) + 1 / 3001 + 1e-9

    def test_propdiff_exact_vs_mc(self):
        sys.path.insert(0, str(ROOT))
        import verify_stage5_correction06 as V
        from research.pattern_discovery.stats_tools import (
            panel_permutation_pvalue, prop_diff_contributions)
        rng = np.random.default_rng(6)
        n = 3 * 8
        di = np.repeat(np.arange(3), 8)
        target = (rng.random(n) < 0.15).astype(float)
        grp = np.zeros(n, bool)
        grp[rng.choice(n, 12, replace=False)] = True
        contrast = np.zeros(n, bool)
        contrast[rng.choice(np.where(~grp)[0], 10, replace=False)] = True
        st = prop_diff_contributions(target, grp, contrast, di)
        p_mc, _ = panel_permutation_pvalue(st, 3000, 43)
        p_ex = V._exact_perm_p_propdiff(st)
        assert abs(p_mc - p_ex) <= 4 * np.sqrt(
            max(p_ex * (1 - p_ex), 1e-9) / 3000) + 1 / 3001 + 1e-9


# ---------------- 6. MC-механика (симулятор/гейты/Wilson) ----------------


class TestMC:
    def test_wilson_zero_of_250(self):
        import mc_inference_validation as mc
        lo, hi = mc.wilson_upper_90(0, 250)
        assert abs(hi - 0.015133) < 2e-5

    def test_production_gates_reasons(self):
        import mc_inference_validation as mc
        obs = pd.DataFrame({"date": [0] * 10, "bar": list(range(10)),
                            "ticker": [0] * 10,
                            "event": [True] * 3 + [False] * 7,
                            "dn": [False] * 10,
                            "control": [False] * 3 + [True] * 7,
                            "x": np.arange(10.0),
                            "vol_pattern": [True] * 5 + [False] * 5,
                            "date_idx": [0] * 10})
        masks = mc.family_masks(obs, "univariate")
        ok, reason = mc.production_gates(obs, "univariate", masks)
        assert not ok and "n_event=3<50" in reason \
            and "calendar_dates=1<30" in reason

    def test_volume_independent_of_future_returns(self):
        import mc_inference_validation as mc
        rng = np.random.default_rng(11)
        sim = mc.simulate_market(rng, "ar1_09")
        close, vol = sim["close"][0], sim["volume"][0]
        fut = close[6:] / close[:-6] - 1.0
        v = vol[:-6]
        ok = np.isfinite(fut) & np.isfinite(v)
        corr = abs(np.corrcoef(fut[ok], v[ok])[0, 1])
        assert corr < 0.1, corr

    def test_perm_seed_deterministic(self):
        import mc_inference_validation as mc
        from research.pattern_discovery.stats_tools import (
            cliff_delta_contributions, panel_permutation_pvalue)
        rng = np.random.default_rng(2)
        x = rng.normal(0, 1, 60)
        ev = rng.random(60) < 0.35
        di = np.sort(rng.integers(0, 10, 60))
        st = cliff_delta_contributions(x, ev, ~ev, di)
        p1, _ = panel_permutation_pvalue(st, 300, 91)
        p2, _ = panel_permutation_pvalue(st, 300, 91)
        assert p1 == p2

    def test_family_index_order(self):
        import mc_inference_validation as mc
        assert mc.FAMILY_INDEX["sequence"] == 0
        assert mc.FAMILY_INDEX["tercile"] == 1
        assert mc.FAMILY_INDEX["univariate"] == 2

    def test_confirm_sizes(self):
        import mc_inference_validation as mc
        assert mc.CONFIRM_N[0.01] == 1500
        assert mc.CONFIRM_N[0.05] == 1000 and mc.CONFIRM_N[0.10] == 1000
        assert mc.PILOT_N == 250 and mc.EXT_N == 700


# ---------------- 7. воспроизводимость между процессами ------------------


class TestRepro:
    def test_perm_p_cross_process(self):
        snippet = (
            "import sys; import numpy as np; sys.path.insert(0, %r); "
            "from research.pattern_discovery.stats_tools import "
            "cliff_delta_contributions, panel_permutation_pvalue; "
            "rng = np.random.default_rng(77); x = rng.normal(0, 1, 60); "
            "ev = rng.random(60) < 0.35; di = np.sort(rng.integers(0, 10, 60)); "
            "st = cliff_delta_contributions(x, ev, ~ev, di); "
            "print(repr(panel_permutation_pvalue(st, 500, 9)[0]))"
            % str(ROOT))
        outs = []
        for _ in range(2):
            r = subprocess.run(
                [sys.executable, "-I", "-c", snippet],
                capture_output=True, text=True, check=True,
                env={"PATH": "/usr/bin:/bin:/usr/local/bin",
                     "PYTHONHASHSEED": "random"})
            outs.append(float(r.stdout.strip()))
        assert outs[0] == outs[1]

    def test_mc_cell_cross_process(self):
        snippet = (
            "import sys; sys.path.insert(0, %r); "
            "import mc_inference_validation as mc; "
            "ok, pt, p = mc.run_sim_once('iid', 5, 'sequence', 0.0, 200); "
            "print(repr((ok, round(pt, 8), p)))" % str(ROOT))
        outs = []
        for _ in range(2):
            r = subprocess.run(
                [sys.executable, "-I", "-c", snippet],
                capture_output=True, text=True, check=True,
                env={"PATH": "/usr/bin:/bin:/usr/local/bin",
                     "PYTHONHASHSEED": "random"})
            outs.append(r.stdout.strip())
        assert outs[0] == outs[1]

    def test_verifier_runs_green_without_run_dir(self):
        r = subprocess.run(
            [sys.executable, "-I", str(ROOT
             / "verify_stage5_correction06.py"), "--no-mc-csv"],
            capture_output=True, text=True, encoding="utf-8",
            env={"PATH": "/usr/bin:/bin:/usr/local/bin"})
        # верификатор обязан завершаться 0 (все математические группы PASS)
        assert r.returncode == 0, r.stdout[-800:]
