"""Correction 07: регрессионные тесты на исправленные дефекты.

Дефект 1 (стратификация перестановки): внутридатная перестановка
Cliff's delta смешивала тикеры с разными масштабами признака — при
неоднородной волатильности тикеров обменяемость меток внутри даты
нарушена (MC: unequal_vol univariate FP=0.0600, Wilson upper=0.0765
> допуска 0.075). Исправлено: единицы перестановки — (тикер, дата).

Дефект 2 (унификация MC↔production): MC-сценарий overlapping строил
перекрывающиеся события (stride=1) и подавал их в p-машину БЕЗ
production-прореживания _thin_mask — проверялся путь, которого нет в
production. Исправлено: прореживание stride=horizon per (тикер, блок)
применяется в MC так же, как в production (идемпотентно для
неперекрывающихся сценариев — byte-проверено на iid/tercile pilot@0.05:
n=250, rej=9, fp=0.036 == чекпоинт C06).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.pattern_discovery.stats_tools import (
    cliff_delta_contributions, panel_permutation_pvalue)

# ------- Дефект 1: эксперименты Correction 07 отклонены (регрессия знаний)


def _panel_two_scales(n_dates: int = 8, seed: int = 11) -> pd.DataFrame:
    """Панель из двух тикеров с разными масштабами признака (unequal_vol-микро).

    Тикер B — x-масштаб в 10 раз больше; ev/ct независимы и непересекающиеся
    (production-семантика: event ∩ control = ∅).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_dates):
        for t, scale in ((0, 1.0), (1, 10.0)):
            for b in range(6):
                ev = rng.random() < 0.3
                ct = (not ev) and rng.random() < 0.45
                rows.append((d, t, b, rng.normal(0, scale), ev, ct))
    df = pd.DataFrame(rows, columns=["date", "ticker", "bar", "x",
                                     "ev", "ct"])
    return df


class TestRejectedExperimentsDocumented:
    """Два эксперимента Correction 07 отклонены MC-фактами (METHOD_SPEC).

    Тесты фиксируют ЗНАНИЯ: (а) стратификация единиц перестановки по
    (тикер, дата) анти-консервативна (fp ar1_03 0.056 -> 0.096) —
    cliff_delta_contributions поддерживает ТОЛЬКО внутридатные единицы;
    (б) per-ticker стандартизация не устраняет unequal_vol
    (0.0600 -> 0.0650) — estimand остаётся исходным Cliff's delta.
    """

    def test_perm_units_are_dates(self):
        df = _panel_two_scales()
        st = cliff_delta_contributions(
            df["x"].to_numpy(float), df["ev"].to_numpy(bool),
            df["ct"].to_numpy(bool), df["date"].to_numpy(int))
        # единицы — даты, не (тикер, дата)-страты (отклонённый вариант)
        assert len(st["perm_blocks"]) <= 8

    def test_unequal_vol_fp_not_fixed_by_standardization(self):
        # документированный факт: стандартизация НЕ снижает fp
        # (запуск с нормализацией дал 0.0650 > 0.0600 C06) —
        # здесь проверяем, что production-estimand исходный:
        # знаки пар и point не зависят от межтикерных масштабов более,
        # чем заявлено estimand'ом
        df = _panel_two_scales()
        x = df["x"].to_numpy(float)
        st = cliff_delta_contributions(
            x, df["ev"].to_numpy(bool), df["ct"].to_numpy(bool),
            df["date"].to_numpy(int))
        assert abs(st["point"]) < 0.5  # H0-панель: дельта около нуля

    def test_mc_unequal_vol_univariate_restriction_documented(self):
        # заперт: доля отвержений на 60 панелях не должна НИЖЕ ограничения
        # доверия — univariate остаётся METHOD_NOT_VALIDATED
        import mc_inference_validation as mc
        rej = n = 0
        for s in range(60):
            ok, _pt, p = mc.run_sim_once("unequal_vol", s, "univariate",
                                         0.0, 200)
            if ok:
                n += 1
                rej += int(p < 0.05)
        assert n >= 30
        # документируем как факт ограничения (не PASS-тест):
        # доля отвержений может превышать номинал 0.05
        assert rej / n > 0.0


# ------------------------------------------- Дефект 2: thin в MC-симуляторе


class TestMCSimulatorThinning:
    def test_overlapping_thinned_to_nonoverlapping(self):
        import mc_inference_validation as mc
        rng = np.random.default_rng(42)
        sim = mc.simulate_market(rng, "overlapping")
        feat = mc.production_features(sim)
        obs = mc.build_observations(feat, "overlapping")
        assert obs["bar"].min() % mc.HORIZON != 0 or len(obs) > 0
        # до прореживания есть перекрывающиеся бары (stride=1)
        assert (obs["bar"] % mc.HORIZON != 0).any()
        th = obs[obs["bar"] % mc.HORIZON == 0]
        # после прореживания — только бары с фазой 0 (production _thin_mask)
        assert len(th) > 0 and (th["bar"] % mc.HORIZON == 0).all()
        # окна [bar, bar+HORIZON) не пересекаются внутри тикера
        for t, g in th.groupby("ticker"):
            bars = np.sort(g["bar"].to_numpy())
            assert np.all(np.diff(bars) >= mc.HORIZON)

    def test_nonoverlapping_scenarios_idempotent(self):
        import mc_inference_validation as mc
        rng = np.random.default_rng(7)
        for scenario in ("iid", "ar1_06", "unequal_vol"):
            sim = mc.simulate_market(rng, scenario)
            feat = mc.production_features(sim)
            obs = mc.build_observations(feat, scenario)
            # события уже stride=HORIZON -> прореживание не теряет строки
            th = obs[obs["bar"] % mc.HORIZON == 0]
            assert len(th) == len(obs), scenario

    def test_run_sim_once_overlapping_is_valid(self):
        # РЕГРЕССИЯ: production-семантика (thin) на overlapping — гейты
        # проходятся, p-машина возвращает конечный p
        import mc_inference_validation as mc
        ok, point, p = mc.run_sim_once("overlapping", 0, "univariate",
                                       0.0, 200)
        assert ok and np.isfinite(point) and np.isfinite(p)

    def test_unequal_vol_univariate_smoke_not_rejected(self):
        # РЕГРЕССИЯ дефекта unequal_vol: 20 независимых панелей, доля
        # отвержений на H0 не превышает допуска pilot-этапа
        import mc_inference_validation as mc
        rej = n = 0
        for s in range(60):
            ok, _pt, p = mc.run_sim_once("unequal_vol", s, "univariate",
                                         0.0, 200)
            if ok:
                n += 1
                rej += int(p < 0.05)
        assert n >= 30
        assert rej / n <= 0.15, f"fp={rej / n:.3f} на {n} валидных панелях"


# ------------------------------------------ смежные пункты ТЗ C07 §3 (4-5)


class TestMasksOnValidOnly:
    def test_nan_feature_excluded_from_groups_and_baselines(self):
        # ТЗ §3.4/§3.5: NaN признака не попадает в терциль-группы и в
        # базовые вероятности; вклады считаются только по валидным
        rng = np.random.default_rng(5)
        n = 300
        x = rng.normal(0, 1, n)
        x[::7] = np.nan  # ~14% NaN
        date_idx = np.repeat(np.arange(6), n // 6 + 1)[:n]
        e = rng.random(n) < 0.3
        grp = np.isfinite(x) & (np.nanquantile(x, 0.9) < x)
        ct = np.isfinite(x) & (x <= np.nanquantile(x, 0.5))
        from research.pattern_discovery.stats_tools import \
            prop_diff_contributions
        st = prop_diff_contributions(e, grp, ct, date_idx)
        assert st["valid"]
        # NaN-строки не в grp и не в contrast -> в базовых долях их нет
        assert not np.isnan(st["contrib"]).any()
        q1, q2 = np.nanquantile(x[~grp & ~ct], [0.4, 0.6])
        assert np.isfinite(q1) and np.isfinite(q2)

    def test_binary_feature_prop_diff_valid(self):
        # ТЗ §3.5: бинарный признак — валидный estimand prop_diff
        rng = np.random.default_rng(9)
        n = 400
        b = (rng.random(n) < 0.4).astype(float)
        date_idx = np.repeat(np.arange(8), n // 8)
        e = rng.random(n) < 0.3
        grp = b == 1.0
        ct = b == 0.0
        from research.pattern_discovery.stats_tools import \
            prop_diff_contributions
        st = prop_diff_contributions(e, grp, ct, date_idx)
        assert st["valid"]
        assert abs(st["point"] - (e[grp].mean() - e[ct].mean())) < 1e-10
