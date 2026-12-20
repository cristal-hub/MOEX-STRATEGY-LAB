"""Stage 5: анализ признаков (IS разведка → VAL подтверждение → OOS финал).

Поток зафиксирован в config5.SELECTION_FLOW. Никакой элемент анализа не
меняется после просмотра OOS: точки разбиения терцилей считаются ТОЛЬКО на
IS; кандидаты отбираются ТОЛЬКО на IS; VAL подтверждает; OOS оценивает как
есть. Управляющие пороги — config5.STATS.
"""
from __future__ import annotations

from .frame import Stage5Error
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config5
from .stats_tools import (benjamini_hochberg, benjamini_yekutieli,
                          cliff_delta_contributions,
                          date_block_bootstrap, date_units, lift_ci_katz,
                          mann_whitney_u, panel_block_bootstrap_contrast,
                          panel_blocks_from_cuts, panel_pairs_pvalue,
                          panel_permutation_pvalue, percentile_ci,
                          prop_diff_contributions,
                          recentered_block_pvalue, two_prop_z,
                          wild_cluster_pvalue, wilson_ci)

CONT_FEATURES = config5.FEATURE_NAMES_BASE + config5.FEATURE_NAMES_S5
BIN_FEATURES = config5.FEATURE_NAMES_BINARY

_Q = {"1_5": 1.5, "2_0": 2.0, "2_5": 2.5}


def _thr_col(direction: str, thr: str) -> str:
    return ("up_" if direction == "up" else "dn_") + thr


def _attach_features(bars: Dict[str, pd.DataFrame], sub: pd.DataFrame,
                     cols: List[str]) -> pd.DataFrame:
    """Проставляет значения признаков в наблюдения по (ticker, bar_index)."""
    out = sub.copy()
    for col in cols:
        if col not in out.columns:
            if col in BIN_FEATURES:
                out[col] = pd.array([pd.NA] * len(out), dtype="boolean")
            else:
                out[col] = np.nan
    for ticker in sorted(set(out["ticker"])):
        rows = np.flatnonzero(out["ticker"].to_numpy() == ticker)
        bi = out["bar_index"].to_numpy()[rows]
        src = bars[ticker]
        for col in cols:
            out.iloc[rows, out.columns.get_loc(col)] = \
                src[col].to_numpy()[bi]
    return out


def _finite(v: np.ndarray) -> np.ndarray:
    return v[np.isfinite(v)]


@dataclass
class ScreenResult:
    univariate: pd.DataFrame = field(default_factory=pd.DataFrame)
    tercile: pd.DataFrame = field(default_factory=pd.DataFrame)
    sequence: pd.DataFrame = field(default_factory=pd.DataFrame)
    cuts: Dict[str, Tuple[float, float]] = field(default_factory=dict)


def _segment_rows(tgt: pd.DataFrame, segment: str) -> pd.DataFrame:
    return tgt[tgt["segment"] == segment].reset_index(drop=True)


def _feature_matrix(bars, tgt, segment) -> pd.DataFrame:
    """Наблюдения сегмента с присоединёнными признаками (по горизонтам)."""
    rows = _segment_rows(tgt, segment)
    parts = []
    for h in config5.HORIZONS:
        sub = rows[rows["horizon"] == h]
        if len(sub):
            parts.append(_attach_features(bars, sub, CONT_FEATURES + BIN_FEATURES))
    return pd.concat(parts, ignore_index=True)


def _event_masks(sub: pd.DataFrame, thr_label: str, direction: str
                 ) -> tuple[np.ndarray, np.ndarray]:
    up = sub[_thr_col("up", thr_label)].to_numpy(dtype=bool)
    dn = sub[_thr_col("dn", thr_label)].to_numpy(dtype=bool)
    event = up if direction == "up" else dn
    control = ~up & ~dn  # контроль: нет сильного движения ни вверх, ни вниз
    return event, control


def _thin_mask(sub: pd.DataFrame, horizon: int) -> np.ndarray:
    """Маска неперекрывающихся окон (stride = horizon, фаза 0 от начала блока).

    ТЗ §8: перекрывающиеся будущие горизонты размножают одну траекторию
    движения на h наблюдений и искусственно увеличивают статистическую
    уверенность. Поэтому каждая гипотеза оценивается на наблюдениях,
    чьи окна [t, t+h] не пересекаются: (bar_index - начало блока) % h == 0.
    """
    bi = sub["bar_index"].to_numpy()
    bstart = sub.groupby("block_id")["bar_index"].transform("min").to_numpy()
    return ((bi - bstart) % horizon) == 0


def screen_univariate(sub: pd.DataFrame, stage: str,
                      cuts=None) -> pd.DataFrame:
    """Семейство 1: Mann-Whitney/Cliff's delta для каждого непрерывного признака.

    Отдельная гипотеза на (признак × горизонт × порог × направление);
    наблюдения прореживаются до неперекрывающихся окон (_thin_mask).
    """
    rows = []
    for horizon in config5.HORIZONS:
        sub_h_all = sub[sub["horizon"] == horizon]
        if not len(sub_h_all):
            continue
        keep = _thin_mask(sub_h_all, horizon)
        sub_h = sub_h_all[keep]
        for feature in CONT_FEATURES:
            v_all = sub_h[feature].to_numpy(float)
            finite = np.isfinite(v_all)
            for thr_label, thr in _Q.items():
                for direction in ("up", "down"):
                    event, control = _event_masks(sub_h, thr_label, direction)
                    m_ev = event & finite
                    m_ct = control & finite
                    n_ev, n_ct = int(m_ev.sum()), int(m_ct.sum())
                    x, y = v_all[m_ev], v_all[m_ct]
                    u1, p = mann_whitney_u(x, y)
                    delta = 2.0 * u1 / (n_ev * n_ct) - 1.0 if n_ev and n_ct else float("nan")
                    rows.append({
                        "family": "univariate", "stage": stage,
                        "feature": feature, "horizon": horizon,
                        "threshold_atr": thr, "direction": direction,
                        "n_event": n_ev, "n_control": n_ct,
                        "effect": delta, "stat_name": "cliffs_delta",
                        "p_value": p,
                    })
    res = pd.DataFrame(rows)
    res["q_value_fdr"] = benjamini_hochberg(res["p_value"].tolist())
    return res


TercileCuts = Dict[Tuple[str, int], Tuple[float, float]]


def tercile_masks(v_all: np.ndarray, q1: float, q2: float
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """НЕпересекающиеся группы low/mid/high по конечным значениям.

    low  = v <= q1;  mid = q1 < v <= q2;  high = v > q2.
    Связки на границах: значение, равное q1, попадает в low, равное q2 —
    в mid (одно наблюдение — ровно одна группа). Возвращает (low, mid, high).
    """
    finite = np.isfinite(v_all)
    low = finite & (v_all <= q1)
    mid = finite & (v_all > q1) & (v_all <= q2)
    high = finite & (v_all > q2)
    if np.isfinite(q1) and np.isfinite(q2):
        n = int(finite.sum())
        assert int(low.sum()) + int(mid.sum()) + int(high.sum()) == n, \
            "терцильные группы не покрывают выборку ровно один раз"
        assert not (low & mid).any() and not (mid & high).any() \
            and not (low & high).any(), "пересечение терцильных групп"
    return low, mid, high


def screen_tercile(sub: pd.DataFrame, stage: str,
                   cuts: Optional[TercileCuts]) -> tuple[pd.DataFrame, TercileCuts]:
    """Семейство 2: тертили low/mid/high, условные вероятности и lift.

    Correction 01: (а) группы low/mid/high НЕПЕРЕСЕКАЮЩИЕСЯ (раньше mid для
    low включал low+mid, для high — mid+high); (б) пороги хранятся по ключу
    (feature, horizon) — раньше перезаписывались последним горизонтом.
    Точки разбиения — только на IS (pooled, все тикеры); на VAL/OOS
    используются те же значения (cuts передаются дальше, без пересчёта).
    Гипотеза — отклонение частоты события в группе от чистой mid, z-тест.
    """
    stats = config5.STATS
    own_cuts = cuts is None
    cuts = dict(cuts or {})
    rows = []
    for horizon in config5.HORIZONS:
        sub_h_all = sub[sub["horizon"] == horizon]
        if not len(sub_h_all):
            continue
        sub_h = sub_h_all[_thin_mask(sub_h_all, horizon)]
        for feature in CONT_FEATURES:
            v_all = sub_h[feature].to_numpy(float)
            finite = np.isfinite(v_all)
            key = (feature, horizon)
            if own_cuts:
                v_is_finite = _finite(v_all)
                if len(v_is_finite) < 30:
                    cuts[key] = (np.nan, np.nan)
                else:
                    cuts[key] = tuple(np.quantile(v_is_finite, [1 / 3, 2 / 3]))
            q1, q2 = cuts[key]
            low, mid, high = tercile_masks(v_all, q1, q2)
            for thr_label, thr in _Q.items():
                for direction in ("up", "down"):
                    event, _ = _event_masks(sub_h, thr_label, direction)
                    base_n = int((event & finite).sum())
                    base_p = base_n / int(finite.sum()) if finite.sum() else np.nan
                    for side, mask in (("low", low), ("high", high)):
                        n_g = int(mask.sum())
                        n_eg = int((event & mask).sum())
                        p_g = n_eg / n_g if n_g else np.nan
                        lo, hi = wilson_ci(n_eg, n_g, stats["z_alpha"])
                        n_mid = int(mid.sum())
                        n_em = int((event & mid).sum())
                        diff, p_z = two_prop_z(n_eg, n_g, n_em, n_mid)
                        lift = p_g / base_p if n_g and base_p and np.isfinite(base_p) and base_p > 0 else np.nan
                        l_lo, l_hi = lift_ci_katz(n_eg, n_g, base_n, int(finite.sum()), stats["z_alpha"])
                        rows.append({
                            "family": "tercile", "stage": stage,
                            "feature": feature, "side": side,
                            "horizon": horizon,
                            "threshold_atr": thr, "direction": direction,
                            "cut_low": q1, "cut_high": q2,
                            "n_group": n_g, "n_event_group": n_eg,
                            "p_group": p_g, "wilson_low": lo, "wilson_high": hi,
                            "p_base": base_p, "n_base": int(finite.sum()),
                            "n_event_base": base_n,
                            "lift": lift, "lift_ci_low": l_lo, "lift_ci_high": l_hi,
                            "share_no_event": (1.0 - p_g) if n_g else np.nan,
                            "miss_rate": (1.0 - n_eg / base_n) if base_n else np.nan,
                            "n_mid": n_mid, "n_event_mid": n_em,
                            "effect": diff, "stat_name": "prop_diff_vs_mid",
                            "p_value": p_z,
                        })
    res = pd.DataFrame(rows)
    if len(res):
        res["q_value_fdr"] = benjamini_hochberg(res["p_value"].tolist())
    return res, cuts


def screen_sequence(sub: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Семейство 3: бинарные свечные/объёмные шаблоны (частота и lift)."""
    stats = config5.STATS
    rows = []
    for horizon in config5.HORIZONS:
        sub_h_all = sub[sub["horizon"] == horizon]
        if not len(sub_h_all):
            continue
        sub_h = sub_h_all[_thin_mask(sub_h_all, horizon)]
        for feature in BIN_FEATURES:
            col = sub_h[feature]
            valid = col.notna().to_numpy()
            pat = (col == True).fillna(False).to_numpy(dtype=bool) & valid  # noqa: E712
            not_pat = (col == False).fillna(False).to_numpy(dtype=bool) & valid  # noqa: E712
            for thr_label, thr in _Q.items():
                for direction in ("up", "down"):
                    event, _ = _event_masks(sub_h, thr_label, direction)
                    base_n = int((event & valid).sum())
                    base_p = base_n / int(valid.sum()) if valid.sum() else np.nan
                    n_g = int(pat.sum())
                    n_eg = int((event & pat).sum())
                    p_g = n_eg / n_g if n_g else np.nan
                    lo, hi = wilson_ci(n_eg, n_g, stats["z_alpha"])
                    n_np = int(not_pat.sum())
                    n_enp = int((event & not_pat).sum())
                    diff, p_z = two_prop_z(n_eg, n_g, n_enp, n_np)
                    lift = p_g / base_p if n_g and base_p and np.isfinite(base_p) and base_p > 0 else np.nan
                    l_lo, l_hi = lift_ci_katz(n_eg, n_g, base_n, int(valid.sum()), stats["z_alpha"])
                    rows.append({
                        "family": "sequence", "stage": stage,
                        "feature": feature, "side": "pattern",
                        "horizon": horizon,
                        "threshold_atr": thr, "direction": direction,
                        "n_group": n_g, "n_event_group": n_eg,
                        "p_group": p_g, "wilson_low": lo, "wilson_high": hi,
                        "p_base": base_p, "n_base": int(valid.sum()),
                        "n_event_base": base_n,
                        "lift": lift, "lift_ci_low": l_lo, "lift_ci_high": l_hi,
                        "share_no_event": (1.0 - p_g) if n_g else np.nan,
                        "miss_rate": (1.0 - n_eg / base_n) if base_n else np.nan,
                        "n_mid": n_np, "n_event_mid": n_enp,
                        "effect": diff, "stat_name": "prop_diff_vs_not_pattern",
                        "p_value": p_z,
                    })
    res = pd.DataFrame(rows)
    if len(res):
        res["q_value_fdr"] = benjamini_hochberg(res["p_value"].tolist())
    return res


def select_candidates(is_results: ScreenResult) -> pd.DataFrame:
    """Отбор кандидатов на IS (правила — config5.STATS, зафиксированы заранее)."""
    stats = config5.STATS
    out = []
    uni = is_results.univariate
    sel = uni[(uni["q_value_fdr"] < stats["fdr_q"])
              & (uni["n_event"] >= stats["min_group_n_event"])
              & (uni["n_control"] >= stats["min_group_n_control"])
              & (uni["effect"].abs() >= stats["min_abs_delta"])]
    for _, r in sel.iterrows():
        out.append({"family": "univariate", "feature": r["feature"],
                    "side": "", "horizon": r["horizon"],
                    "threshold_atr": r["threshold_atr"],
                    "direction": r["direction"],
                    "is_effect": r["effect"], "is_p": r["p_value"],
                    "is_q": r["q_value_fdr"]})
    for fam in ("tercile", "sequence"):
        df = getattr(is_results, fam)
        if not len(df) or "q_value_fdr" not in df.columns:
            continue
        sel = df[(df["q_value_fdr"] < stats["fdr_q"])
                 & (df["n_event_group"] >= stats["min_group_n_event"])
                 & (df["lift"] > 1.0)
                 & (df["effect"] > 0.0)
                 & (df["lift_ci_low"] > stats["min_lift_ci_lower"])]
        for _, r in sel.iterrows():
            out.append({"family": fam, "feature": r["feature"],
                        "side": r["side"], "horizon": r["horizon"],
                        "threshold_atr": r["threshold_atr"],
                        "direction": r["direction"],
                        "is_effect": r["lift"], "is_p": r["p_value"],
                        "is_q": r["q_value_fdr"]})
    cand = pd.DataFrame(out,
                        columns=["family", "feature", "side", "horizon",
                                 "threshold_atr", "direction", "is_effect",
                                 "is_p", "is_q"])
    return cand.sort_values(
        ["family", "feature", "side", "horizon", "threshold_atr", "direction"],
        kind="mergesort").reset_index(drop=True)


def _valid_event_baseline(event: np.ndarray, valid: np.ndarray) -> tuple[int, int]:
    """Counts for the same feature-valid universe used by the group masks."""
    event = np.asarray(event, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if event.shape != valid.shape:
        raise ValueError("event and valid masks must have the same shape")
    return int((event & valid).sum()), int(valid.sum())


def _group_masks(sub: pd.DataFrame, cand_row, cut: Tuple[float, float]
                 ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Маски (группа, контраст) для кандидата на данном сегменте."""
    feature = cand_row["feature"]
    side = cand_row["side"]
    fam = cand_row["family"]
    thr_label = str(float(cand_row["threshold_atr"])).replace(".", "_")
    direction = cand_row["direction"]
    event, control = _event_masks(sub, thr_label, direction)
    if fam == "univariate":
        v = sub[feature].to_numpy(float)
        m = np.isfinite(v)
        return m, None
    if fam == "tercile":
        q1, q2 = cut
        v = sub[feature].to_numpy(float)
        low, mid, high = tercile_masks(v, q1, q2)
        if side == "low":
            return low, mid
        return high, mid
    col = sub[feature]
    valid = col.notna().to_numpy()
    grp = (col == True).fillna(False).to_numpy(dtype=bool) & valid  # noqa: E712
    contrast = (col == False).fillna(False).to_numpy(dtype=bool) & valid  # noqa: E712
    return grp, contrast


def evaluate_candidate(bars, tgt, segment, cand: pd.DataFrame,
                       cuts: Dict[str, Tuple[float, float]], stage: str
                       ) -> pd.DataFrame:
    """Переоценка кандидатов на сегменте (VAL/OOS) по правилам IS."""
    stats = config5.STATS
    sub = _feature_matrix(bars, tgt, segment)
    rows = []
    per_ticker = []
    for _, c in cand.iterrows():
        # гипотеза оценивается ТОЛЬКО на своём горизонте (дефект v1:
        # смешивание горизонтов давал одинаковые статистики h=3..48)
        same_h = sub["horizon"] == c["horizon"]
        sub_f = sub[same_h]
        sub_h = sub_f[_thin_mask(sub_f, int(c["horizon"]))]
        cut = cuts.get((c["feature"], int(c["horizon"])), (np.nan, np.nan))
        grp, contrast = _group_masks(sub_h, c, cut)
        if c["family"] == "univariate":
            thr_label = str(float(c["threshold_atr"])).replace(".", "_")
            event, control = _event_masks(sub_h, thr_label, c["direction"])
            v = sub_h[c["feature"]].to_numpy(float)
            finite = np.isfinite(v)
            m_ev = event & finite
            m_ct = control & finite
            n_ev, n_ct = int(m_ev.sum()), int(m_ct.sum())
            u1, p = mann_whitney_u(v[m_ev], v[m_ct])
            delta = 2.0 * u1 / (n_ev * n_ct) - 1.0 if n_ev and n_ct else np.nan
            # торговые даты групп (число независимых единиц, ТЗ §5)
            tkd = pd.to_datetime(sub_h.loc[m_ev, "timestamp"]).dt.date if n_ev else pd.Series([], dtype=object)
            ctd = pd.to_datetime(sub_h.loc[m_ct, "timestamp"]).dt.date if n_ct else pd.Series([], dtype=object)
            base_n_u = int((event & finite).sum())
            rows.append({**c.to_dict(), "stage": stage,
                         "n_event": n_ev, "n_group": n_ev,
                         "n_control": n_ct, "n_contrast": n_ct,
                         "n_obs": int(len(sub_h)),
                         "n_dates_event": int(tkd.nunique()),
                         "n_dates_control": int(ctd.nunique()),
                         "p_base": base_n_u / int(finite.sum()) if finite.sum() else np.nan,
                         "effect": delta, "lift": np.nan,
                         "p_group": np.nan, "wilson_low": np.nan,
                         "wilson_high": np.nan,
                         "share_no_event": np.nan, "miss_rate": np.nan,
                         "p_value": p, "effect_sign": np.sign(delta),
                         "is_sign": np.sign(c["is_effect"])})
            # по тикерам: знак дельты на каждом тикере (согласованность §11)
            tk_all = sub_h["ticker"].to_numpy()
            for ticker in sorted(set(tk_all)):
                tk = tk_all == ticker
                m_ev_t = m_ev & tk
                m_ct_t = m_ct & tk
                n_ev_t, n_ct_t = int(m_ev_t.sum()), int(m_ct_t.sum())
                u1_t, _ = mann_whitney_u(v[m_ev_t], v[m_ct_t])
                d_t = 2.0 * u1_t / (n_ev_t * n_ct_t) - 1.0 \
                    if n_ev_t and n_ct_t else np.nan
                per_ticker.append({"family": c["family"],
                                   "feature": c["feature"], "side": "",
                                   "horizon": c["horizon"],
                                   "threshold_atr": c["threshold_atr"],
                                   "direction": c["direction"],
                                   "stage": stage, "ticker": ticker,
                                   "n_group": n_ev_t, "n_event_group": n_ev_t,
                                   "p_group": np.nan, "lift": np.nan,
                                   "effect": d_t, "sign": np.sign(d_t)})
        else:
            thr_label = str(float(c["threshold_atr"])).replace(".", "_")
            event, _ = _event_masks(sub_h, thr_label, c["direction"])
            n_g = int(grp.sum())
            n_eg = int((event & grp).sum())
            p_g = n_eg / n_g if n_g else np.nan
            lo, hi = wilson_ci(n_eg, n_g, stats["z_alpha"])
            n_c = int(contrast.sum())
            n_ec = int((event & contrast).sum())
            diff, p_z = two_prop_z(n_eg, n_g, n_ec, n_c)
            if c["family"] == "tercile":
                valid = np.isfinite(sub_h[c["feature"]].to_numpy(float))
            else:
                valid = sub_h[c["feature"]].notna().to_numpy(dtype=bool)
            base_n, denom = _valid_event_baseline(event, valid)
            base_p = base_n / denom if denom else np.nan
            lift = p_g / base_p if n_g and base_p and base_p > 0 else np.nan
            l_lo, l_hi = lift_ci_katz(n_eg, n_g, base_n, denom, stats["z_alpha"])
            gd = pd.to_datetime(sub_h.loc[grp, "timestamp"]).dt.date if n_g else pd.Series([], dtype=object)
            rows.append({**c.to_dict(), "stage": stage,
                         "n_event": base_n, "n_group": n_g,
                         "n_event_group": n_eg,
                         "n_control": n_c, "n_contrast": n_c,
                         "n_event_contrast": n_ec,
                         "n_obs": int(len(sub_h)),
                         "n_dates_group": int(gd.nunique()),
                         "p_base": base_p,
                         "effect": diff, "lift": lift,
                         "lift_ci_low": l_lo, "lift_ci_high": l_hi,
                         "p_group": p_g, "wilson_low": lo,
                         "wilson_high": hi,
                         "share_no_event": (1.0 - p_g) if n_g else np.nan,
                         "miss_rate": (1.0 - n_eg / base_n) if base_n else np.nan,
                         "p_value": p_z,
                         "effect_sign": np.sign(lift - 1.0) if np.isfinite(lift) else np.nan,
                         "is_sign": np.sign(c["is_effect"] - 1.0)})
            # по тикерам (согласованность направления)
            for ticker in sorted(set(sub_h["ticker"])):
                tk = sub_h["ticker"].to_numpy() == ticker
                g = int((grp & tk).sum())
                e = int((event & grp & tk).sum())
                p_t = e / g if g else np.nan
                base_t, valid_t = _valid_event_baseline(event, tk & valid)
                base_pt = base_t / valid_t if valid_t else np.nan
                lift_t = p_t / base_pt if g and base_pt and base_pt > 0 else np.nan
                per_ticker.append({"family": c["family"], "feature": c["feature"],
                                   "side": c["side"], "horizon": c["horizon"],
                                   "threshold_atr": c["threshold_atr"],
                                   "direction": c["direction"], "stage": stage,
                                   "ticker": ticker, "n_group": g,
                                   "n_event_group": e, "p_group": p_t,
                                   "lift": lift_t,
                                   "sign": np.sign(lift_t - 1.0) if np.isfinite(lift_t) else np.nan})
    res = pd.DataFrame(rows)
    pt = pd.DataFrame(per_ticker)
    if len(res) and len(pt):
        res["q_value_fdr"] = benjamini_hochberg(res["p_value"].tolist())
        key_cols = ["family", "feature", "side", "horizon", "threshold_atr",
                    "direction"]
        sign_mode = pt.groupby(key_cols + ["stage"], sort=False)["sign"].agg(
            lambda s: s.mode().iloc[0] if len(s.mode()) else np.nan)
        res = res.merge(sign_mode.rename("sign_mode").reset_index(),
                        on=key_cols + ["stage"], how="left")
        agree_df = (pt.assign(match=(pt["sign"] == pt.groupby(key_cols + ["stage"])
                                     ["sign"].transform(
                                         lambda s: s.mode().iloc[0]
                                         if len(s.mode()) else np.nan)))
                    .groupby(key_cols + ["stage"], sort=False)["match"]
                    .sum().rename("tickers_agree").reset_index())
        res = res.merge(agree_df, on=key_cols + ["stage"], how="left")
    elif len(res):
        res["q_value_fdr"] = benjamini_hochberg(res["p_value"].tolist())
    return res, pt


def candidate_seed(freeze: str, cand_row) -> int:
    """Детерминированный сид на кандидата: SHA256(freeze + ключ кандидата)."""
    import hashlib
    key = "|".join(str(cand_row[k]) for k in ("family", "feature", "side",
                                              "horizon", "threshold_atr",
                                              "direction"))
    return int(hashlib.sha256((freeze + "|" + key).encode("utf-8")).hexdigest()[:16], 16)


def bootstrap_seed(freeze: str, cand_row, ticker: str = "",
                   method: str = "date_block", block_dates: int = 5) -> int:
    """Полностью детерминированный сид bootstrap (ТЗ Correction 02 §4).

    SHA256(freeze|ключ кандидата|тикер|метод|размер блока) -> 60-битный int.
    Не использует встроенный Python hash(); одинаковые входы дают одинаковый
    seed, разные тикеры/кандидаты/конфигурации — разные seed; результат
    одинаков во всех процессах и на любых платформах (PYTHONSEED не влияет).
    """
    import hashlib
    key = "|".join(str(cand_row[k]) for k in ("family", "feature", "side",
                                              "horizon", "threshold_atr",
                                              "direction"))
    payload = f"{freeze}|{key}|{ticker}|{method}|{block_dates}"
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:15], 16)


def panel_structure(sub: pd.DataFrame) -> dict:
    """Календарная структура панели (Correction 05, ТЗ §1.1).

    МУЛЬТИ-СЕГМЕНТНОСТЬ: на каждую дату для каждого тикера сохраняется
    ВСЁ множество continuity-сегментов (frozenset) — несколько сегментов
    одного тикера в одной торговой дате не перезаписывают друг друга
    (в Correction 04 словарь ticker->id терял эту информацию).

    Явные правила разреза перед датой k (каждый разрез получает причину):
      gap              — общий тикер вернулся после пропуска шкальных дат;
      no_common_ticker — на соседних датах нет ни одного общего тикера;
      segment_mismatch — общий тикер присутствует на обеих датах
                         непрерывно (без пропуска), но его множества
                         continuity-сегментов НЕ пересекаются: объединять
                         несовместимые последовательности запрещено.
    Стыковка соседних дат возможна, только если существует общий тикер,
    чьё множество сегментов пересекается на обеих датах ("continuous").
    Возвращает date_of_row, dates, cut_before, cut_reasons,
    day_ticker_segments (мульти), day_tick, day_cont, segment_change
    счётчики для диагностики.
    """
    ts = pd.to_datetime(sub["timestamp"])
    day = ts.dt.strftime("%Y-%m-%d")
    segs = sub["block_id"].astype(str).str.split("|").str[-1].unique()
    if len(segs) > 1:
        raise Stage5Error(f"панель содержит несколько сегментов: {segs} "
                          "(IS/VAL/OOS не смешиваются)")
    cont = sub["block_id"].astype(str).str.split("|").str[0]
    tk = sub["ticker"].astype(str)
    dates = sorted(day.unique())
    pos = {d: i for i, d in enumerate(dates)}
    date_of_row = day.map(pos).to_numpy()
    day_cont: Dict[str, set] = {}
    day_tick: Dict[str, set] = {}
    for d, tkr, c in zip(day.to_numpy(), tk.to_numpy(), cont.to_numpy()):
        day_cont.setdefault(d, set()).add(c)
        day_tick.setdefault(d, set()).add(tkr)
    # Correction 05: мульти-сегментные множества (без потери информации)
    day_ticker_segments: Dict[str, Dict[str, frozenset]] = {}
    for d, tkr, c in zip(day.to_numpy(), tk.to_numpy(), cont.to_numpy()):
        per = day_ticker_segments.setdefault(d, {})
        per[tkr] = frozenset(per.get(tkr, frozenset()) | {c})
    cut_before = np.zeros(len(dates), dtype=bool)
    cut_reasons = [""] * len(dates)
    last_seen: Dict[str, int] = {}
    for k, d in enumerate(dates):
        if k == 0:
            for tkr in day_ticker_segments[d]:
                last_seen[tkr] = k
            continue
        prev = day_ticker_segments[dates[k - 1]]
        curr = day_ticker_segments[d]
        common = set(prev) & set(curr)
        reason = ""
        if not common:
            reason = "no_common_ticker"
        else:
            # gap: возврат ЛЮБОГО тикера текущей даты после пропуска
            # шкальных дат (проверка по curr, не по common: тикер может
            # отсутствовать на дате k-1)
            for tkr in set(curr):
                if last_seen.get(tkr, k) < k - 1:
                    reason = "gap"
                    break
            if not reason:
                # Correction 05, ТЗ §1.1: стыковка пары дат по тикеру:
                #  CONTINUOUS  — множества сегментов пересекаются
                #               (multi-day chain);
                #  DAY_BOUNDARY — ровно один сегмент на каждую из дат
                #               (пер-дневная нумерация Stage 2: смена id
                #               на ночной перерыв торгов — не разрыв
                #               данных; документировано в METHOD_SPEC).
                # Мульти-сегментная дата без пересечения id НЕ стыкуется
                # (несовместимые последовательности не объединяются).
                joints = [tkr for tkr in common
                          if (prev[tkr] & curr[tkr])
                          or (len(prev[tkr]) == 1 and len(curr[tkr]) == 1)]
                if not joints:
                    reason = "segment_mismatch"
        cut_before[k] = bool(reason)
        cut_reasons[k] = reason
        for tkr in curr:
            last_seen[tkr] = k
    return {"date_of_row": date_of_row, "dates": dates,
            "cut_before": cut_before, "cut_reasons": cut_reasons,
            "day_cont": day_cont, "day_tick": day_tick,
            "day_ticker_segments": day_ticker_segments}


def calendar_diagnostics(panel: dict) -> dict:
    """Диагностика объёма независимой информации (ТЗ §3.4)."""
    dates = panel["dates"]
    all_tickers = set().union(*panel["day_tick"].values()) if dates else set()
    full = sum(1 for d in dates if panel["day_tick"][d] == all_tickers)
    partial = sum(1 for d in dates if 0 < len(panel["day_tick"][d]) < len(all_tickers))
    # непрерывные последовательности на общей шкале (по разрезам)
    seqs, start = [], 0
    for k in range(1, len(dates) + 1):
        if k == len(dates) or panel["cut_before"][k]:
            seqs.append(k - start)
            start = k
    return {"n_calendar_dates": len(dates),
            "n_tickers_total": len(all_tickers),
            "n_dates_all_tickers": full,
            "n_dates_partial": partial,
            "n_continuity_sequences": len(seqs),
            "min_seq_len": int(min(seqs)) if seqs else 0,
            "max_seq_len": int(max(seqs)) if seqs else 0}


def candidate_panel_stats(sub: pd.DataFrame, cand_row, cut) -> dict:
    """Вклады кандидата на единой календарной шкале (согласованный estimand).

    univariate: Cliff's delta = P(X_ev>X_ct) - P(X_ev<X_ct), null=0.
    tercile:    prop_diff = p_group - p_mid (контраст, как в effect),
                valid = finite(feature); null=0.
    sequence:   prop_diff = p_pattern - p_not_pattern; null=0.
    Проверка sum(contrib) == point выполняется в contribution-функциях.
    """
    thr_label = str(float(cand_row["threshold_atr"])).replace(".", "_")
    direction = cand_row["direction"]
    event, _ = _event_masks(sub, thr_label, direction)
    panel = sub.attrs.get("panel")
    if panel is None:
        panel = panel_structure(sub)
    date_idx = panel["date_of_row"]
    if cand_row["family"] == "univariate":
        x = sub[cand_row["feature"]].to_numpy(float)
        # Correction 04 (Дефект 3): control — исходное определение Stage 5:
        # отсутствие сильного движения НИ ВВЕРХ, НИ ВНИЗ (~up & ~dn).
        # Противоположное сильное движение (excluded) не является контролем.
        # Correction 05: excluded = dn & ~event — строка с ДВУМЯ сильными
        # движениями (up&dn возможна на волатильном баре) остаётся event.
        event, control = _event_masks(sub, thr_label, direction)
        excluded = sub[
            _thr_col("dn" if direction == "up" else "up", thr_label)
        ].to_numpy(dtype=bool) & ~event
        st = cliff_delta_contributions(x, event, control, date_idx)
        st["comparison"] = "event_vs_neutral_control"
        st["estimand"] = "cliffs_delta"
        st["excluded_mask"] = excluded
        # Correction 05 (ТЗ §2.1): полная категоризация строк кандидата —
        # 6 непересекающихся классов, покрывающих все наблюдения
        fin = np.isfinite(x)
        up = sub[_thr_col("up", thr_label)].to_numpy(dtype=bool)
        dn = sub[_thr_col("dn", thr_label)].to_numpy(dtype=bool)
        assert not (event & control).any(), "event ∩ control != empty"
        assert not (event & excluded).any(), "event ∩ excluded != empty"
        assert not (control & excluded).any(), "control ∩ excluded != empty"
        n_total = int(len(sub))
        n_ev = int((event & fin).sum())           # event, признак валиден
        n_ev_i = int((event & ~fin).sum())        # event, признак NaN/Inf
        n_ct = int((control & fin).sum())         # нейтральный контроль
        n_ct_i = int((control & ~fin).sum())      # нейтральный, без признака
        n_ex_v = int((excluded & fin).sum())      # excluded, признак валиден
        n_ex_i = int((excluded & ~fin).sum())     # excluded, признак NaN/Inf
        # тождество: total = ev + ev_i + ct + ct_i + ex_v + ex_i
        assert n_ev + n_ev_i + n_ct + n_ct_i + n_ex_v + n_ex_i == n_total, \
            "категоризация строк не покрывает все наблюдения"
        st["mask_diag"] = {
            "n_total": n_total, "n_event": n_ev, "n_event_invalid": n_ev_i,
            "n_control": n_ct, "n_control_invalid": n_ct_i,
            "n_excluded": n_ex_v + n_ex_i,
            "n_excluded_valid": n_ex_v, "n_excluded_invalid": n_ex_i,
            "n_other": 0, "n_valid_feature": int(fin.sum())}
    else:
        grp, contrast = _group_masks(sub, cand_row, cut)
        if cand_row["family"] == "tercile":
            valid = np.isfinite(sub[cand_row["feature"]].to_numpy(float))
            grp = grp & valid
            contrast = (contrast & valid) if contrast is not None else None
            st = prop_diff_contributions(event, grp, contrast, date_idx)
            st["comparison"] = f"{cand_row['side']}_tercile_vs_mid"
            st["estimand"] = "prop_diff_vs_mid"
        else:
            st = prop_diff_contributions(event, grp, contrast, date_idx)
            st["comparison"] = "pattern_vs_not_pattern"
            st["estimand"] = "prop_diff_vs_not_pattern"
        # Correction 05 (ТЗ §2.1): категории grp/contrast-семейств —
        # разбиение по группам контраста: grp_v, ct_v, grp_i, ct_i, other
        if cand_row["family"] == "tercile":
            fin = np.isfinite(sub[cand_row["feature"]].to_numpy(float))
        else:
            fin = np.ones(len(sub), bool)
        grp_m = grp.astype(bool)
        ct_m = (contrast.astype(bool) if contrast is not None
                else np.zeros(len(sub), bool))
        n_total = int(len(sub))
        n_ev = int((event & fin).sum())           # инфо: сильные движения
        n_grp_v = int((grp_m & fin).sum())
        n_ct = int((ct_m & fin).sum())
        n_grp_i = int((grp_m & ~fin).sum())
        n_ct_i = int((ct_m & ~fin).sum())
        n_other = int((~grp_m & ~ct_m).sum())     # вне контраста (мид и пр.)
        assert n_grp_v + n_ct + n_grp_i + n_ct_i + n_other == n_total, \
            "категоризация grp/contrast не покрывает все наблюдения"
        st["mask_diag"] = {
            "n_total": n_total, "n_event": n_ev, "n_event_invalid": 0,
            "n_control": n_ct, "n_control_invalid": n_ct_i,
            "n_excluded": 0, "n_excluded_valid": 0,
            "n_excluded_invalid": 0,
            "n_other": n_other, "n_valid_feature": int(fin.sum())}
    st["date_idx"] = date_idx
    st["panel"] = panel
    return st


def panel_inference(st: dict, n_replicates: int, block_dates: int,
                    seed: int, min_calendar_dates: int) -> dict:
    """Панельный вывод: точный условный перестановочный p-value внутри дат
    + панельный date-block bootstrap CI достаточных статистик (Correction 06).

    p-value: метки event/contrast перемешиваются ВНУТРИ каждой активной
    синхронной календарной даты (panel_permutation_pvalue_within_date);
    временная структура признака и синхронность тикеров не разрушаются.
    CI: панельный date-block bootstrap достаточных статистик (блок не
    пересекает continuity разрывы, переносит все тикеры даты вместе) —
    тот же estimand, что у p-value и эффекта.
    Wild cluster по датам — ТОЛЬКО диагностический метод (в решения не
    входит). validate_method_config вызывается перед КАЖДЫМ выводом
    (fail-closed, ТЗ §1.10).
    """
    from . import method_spec
    method_spec.validate_method_config(config5.STATS)
    panel = st["panel"]
    D = len(panel["dates"])
    blocks = panel_blocks_from_cuts(panel["cut_before"], block_dates)
    ci = config5.STATS["ci_policy"]
    res = {"p_method": ci["p_method"],
           "p_B": n_replicates, "p_block_dates": block_dates,
           "p_seed": f"{seed:x}", "p_n_calendar_dates": D,
           "n_blocks": len(blocks)}
    # Correction 04 (Дефект 4): счётчики независимы — дата может
    # содержать ОБЕ группы; NaN/отсутствующий тикер не являются control
    ev_mask = st.get("Ev_d", np.zeros(D)) > 0
    ct_mask = st.get("Ct_d", np.zeros(D)) > 0
    n_event_dates = int(ev_mask.sum())
    n_control_dates = int(ct_mask.sum())
    n_both_dates = int((ev_mask & ct_mask).sum())
    n_neither_dates = int(D - n_event_dates - n_control_dates + n_both_dates)
    assert n_event_dates + n_control_dates - n_both_dates \
        + n_neither_dates == D, "тождество дат нарушено"
    res["p_n_event_dates"] = n_event_dates
    res["p_n_control_dates"] = n_control_dates
    res["p_n_both_dates"] = n_both_dates
    res["p_n_neither_dates"] = n_neither_dates
    # Correction 06: машино-читаемые причины несработавших гейтов данных
    # (для data_sufficiency_diagnostics.csv; пусто = все гейты пройдены)
    gate_reasons = []
    if not st.get("valid"):
        gate_reasons.append("estimand_invalid")
    if D < min_calendar_dates:
        gate_reasons.append(f"calendar_dates={D}<{min_calendar_dates}")
    if n_event_dates < ci["min_event_dates"]:
        gate_reasons.append(f"event_dates={n_event_dates}"
                            f"<{ci['min_event_dates']}")
    if n_control_dates < ci["min_control_dates"]:
        gate_reasons.append(f"control_dates={n_control_dates}"
                            f"<{ci['min_control_dates']}")
    res["p_gate_reasons"] = ";".join(gate_reasons)
    if gate_reasons:
        res.update({"p_value": float("nan"), "p_status": "insufficient_blocks",
                    "boot_lo": float("nan"), "boot_hi": float("nan"),
                    "boot_empty": n_replicates,
                    "t_obs": st.get("point", float("nan"))})
        return res
    # Correction 05: точный условный перестановочный тест внутри дат
    # (единица перестановки — строки синхронной календарной даты;
    # временная структура и синхронность тикеров не разрушаются).
    p_val, n_perm_units = panel_permutation_pvalue(st, n_replicates, seed)
    res["p_n_permutation_units"] = n_perm_units
    # wild по датам — диагностическая альтернатива (антиконсервативна
    # при малом числе событийных кластеров, в отчётах для сравнения)
    p_wild, _, _ = wild_cluster_pvalue(st["c_date"], np.arange(D),
                                       n_replicates, seed + 2,
                                       st["point"] - st["null"])
    reps = panel_block_bootstrap_contrast(st, blocks, n_replicates, seed + 1)
    lo, hi = percentile_ci(reps)
    finite = reps[np.isfinite(reps)]
    res.update({"p_value": p_val, "p_wild_diag": p_wild,
                "p_status": "ok" if np.isfinite(p_val)
                else "insufficient_permutation_units",
                "boot_lo": lo, "boot_hi": hi,
                "boot_empty": int(n_replicates - len(finite)),
                "t_obs": st["point"],
                "n_blocks": len(blocks),          # допустимых блоков primary
                "n_insufficient_reason": (
                    f"calendar_dates={D}<{min_calendar_dates}"
                    if D < min_calendar_dates else "")})
    return res


def bootstrap_effect_ci(bars, tgt, segment, cand_row, sub_all,
                        cuts, n_replicates, block_dates, rng) -> Dict[str, float]:
    """Панельный date-block bootstrap CI эффекта (Correction 03).

    Correction 01: CI обязателен для каждого кандидата (лимит снят).
    Correction 03: единица — общая календарная дата (все тикеры даты
    вместе), блок не пересекает continuity разрывы; estimand согласован
    с эффектом вердикта (delta / prop_diff_vs_mid / prop_diff_vs_pattern).
    """
    h_c = int(cand_row["horizon"])
    sub_f = sub_all[sub_all["horizon"] == h_c]
    sub = sub_f[_thin_mask(sub_f, h_c)]
    cut = cuts.get((cand_row["feature"], h_c), (np.nan, np.nan))
    st = candidate_panel_stats(sub, cand_row, cut)
    seed = int(rng.integers(0, 2**31 - 1))
    inf = panel_inference(st, n_replicates, block_dates, seed,
                          config5.STATS["ci_policy"]["min_calendar_dates"])
    return {"boot_lo": inf["boot_lo"], "boot_hi": inf["boot_hi"],
            "boot_empty": inf["boot_empty"], "t_obs": inf["t_obs"],
            "reps": np.full(1, inf["t_obs"]), "n_units": inf["p_n_calendar_dates"],
            "n_blocks": inf["n_blocks"]}


def _candidate_sign_chain(r, univariate: bool) -> tuple:
    """(dir_sign_oos, sign_ok цепочки is->val->oos, sign_flip).

    Знак эффекта: univariate — знак дельты (null=0); tercile/sequence —
    знак (lift - 1) по ОДНОЙ И ТОЙ ЖЕ метрике lift на всех стадиях.
    """
    # Correction 03: знаковая цепочка по СВЯЗАННОМУ estimand
    # (delta / prop_diff); IS-стадия — в шкале screening (lift), VAL/OOS —
    # в шкале estimand; расхождение фиксируется как sign_flip
    # IS — в шкале screening (lift: null=1); VAL/OOS — в шкале estimand
    # (delta / prop_diff: null=0)
    null_is = 0.0 if univariate else 1.0
    s_is = np.sign(r["val_is_effect"] - null_is)
    s_val = np.sign(r["val_effect"])
    dir_sign = np.sign(r["oos_effect"])
    sign_ok = bool(s_is == s_val == dir_sign)
    return dir_sign, sign_ok, bool(np.isfinite(dir_sign) and dir_sign != s_is)


def classify_verdicts(val_res: pd.DataFrame, oos_res: pd.DataFrame,
                      pt_oos: pd.DataFrame, freeze: str) -> pd.DataFrame:
    """Вердикты v6 (Correction 06): OOS FDR (BY, alpha=0.05) + реальный CI.

    Правила зафиксированы в config5.STATS["verdict_rules_v5"] ДО пересчёта:
    1) Недостаточно данных — малые группы или отсутствующая статистика
       (каждая причина гейта — в failed_criteria и data_gate_reasons);
    2) Подтверждённая — val_pass И oos_q<0.05, где q рассчитан BY
       (основной метод, fail-closed пересчёт из p_value_block; BH —
       сравнительный, в решении не участвует) И точечный эффект >= порога
       И знак IS->VAL->OOS совпадает И date-block bootstrap CI не накрывает
       null И согласие >=4/5 тикеров; подтверждение univariate гипотез
       ЗАПРЕЩЕНО (METHOD_NOT_VALIDATED@0.05 по MC-калибровке, ТЗ §3);
    3) Нестабильная; 4) Перспективная; 5) Не подтверждено.
    Каждая строка несёт family/m_hypotheses/correction_method/alpha (=0.05,
    порог OOS_C) /alpha_screen (=0.10, порог IS/VAL screening) и список
    невыполненных критериев failed_criteria.
    """
    from .stats_tools import bh_strict
    stats = config5.STATS
    alpha = stats["alpha_oos_confirmation"]
    alpha_screen = stats["alpha_screen"]
    key_cols = ["family", "feature", "side", "horizon", "threshold_atr",
                "direction"]
    val = val_res.add_prefix("val_")
    oo = oos_res.add_prefix("oos_")
    val = val.rename(columns={"val_" + k: k for k in key_cols})
    oo = oo.rename(columns={"oos_" + k: k for k in key_cols})
    m_oos = int(len(oo))
    # Correction 06: fail-closed пересчёт q-колонок из p_value_block
    # семейства OOS_C (основной BY; сравнительный BH). Расхождение
    # сохранённой колонки с пересчётом (или NaN q при конечном p) помечает
    # строку q_recalc_mismatch -> Недостаточно данных (ТЗ §1.9).
    # ВАЖНО: до merge — колонка должна попасть в merged.
    if len(oo) and "oos_p_value_block" in oo.columns:
        # Correction 06.1: нечисловые значения (строка вместо float)
        # приводятся к NaN, а не роняют пересчёт: NaN-сохранённая q при
        # конечном p попадает в mismatch (fail-closed прочность);
        # p_value_block также через to_numeric — NaN в BY исключается
        pb = pd.to_numeric(oo["oos_p_value_block"], errors="coerce") \
            .to_numpy(dtype=float)
        q_by = benjamini_yekutieli(pb)
        q_bh = bh_strict(list(pb))

        def _q_mismatch(saved, recalc):
            saved = pd.to_numeric(pd.Series(saved), errors="coerce") \
                .to_numpy(dtype=float)
            recalc = np.asarray(recalc, dtype=float)
            mism = np.zeros(len(saved), dtype=bool)
            both = np.isfinite(saved) & np.isfinite(recalc)
            mism[both] |= np.abs(saved[both] - recalc[both]) > 1e-12
            mism[np.isfinite(recalc) & ~np.isfinite(saved)] = True
            mism[~np.isfinite(recalc) & np.isfinite(saved)] = True
            return mism

        oo["q_recalc_mismatch"] = (
            _q_mismatch(oo["oos_q_value_fdr"], q_by)
            | _q_mismatch(oo["oos_q_value_fdr_bh"], q_bh))
    else:
        oo["q_recalc_mismatch"] = True
    # stage НЕ ключ merge: у VAL/OOS он различается по определению
    merged = val.merge(oo, on=key_cols, how="inner", suffixes=("", "_o"))
    # разброс эффекта и число тикеров — из per-ticker результатов OOS
    if len(pt_oos) and {"effect", "ticker", "stage"}.issubset(pt_oos.columns):
        spread = (pt_oos.drop(columns=["stage"])
                  .groupby(key_cols, sort=False)
                  .agg(effect_min=("effect", "min"), effect_max=("effect", "max"),
                       effect_std=("effect", "std"),
                       n_tickers=("ticker", "nunique")).reset_index())
    else:
        spread = pd.DataFrame(columns=key_cols + ["effect_min",
                                                  "effect_max", "effect_std",
                                                  "n_tickers"])
    merged = merged.merge(spread, on=key_cols, how="left")
    rows = []
    for _, r in merged.iterrows():
        univariate = r["family"] == "univariate"
        failed = []
        # 1) отсутствующая статистика
        required = ["oos_effect", "oos_q_value_fdr", "oos_q_value_fdr_bh",
                    "oos_boot_lo", "oos_boot_hi"]
        if not univariate:
            required += ["oos_lift"]
        # Correction 02: block-based OOS p-value обязателен
        required += ["oos_p_value_block"]
        # Correction 03: панельный метод, число КАЛЕНДАРНЫХ дат, null=0
        required += ["oos_p_n_calendar_dates", "oos_p_method", "oos_boot_null",
                     "oos_p_n_event_dates", "oos_p_n_control_dates"]
        ci_policy = stats["ci_policy"]
        if ci_policy.get("required_for_confirmation"):
            required += ["oos_boot_B", "oos_boot_block_dates"]
        missing = []
        str_fields = {"oos_p_method"}
        for f in required:
            v_raw = r.get(f, np.nan)
            if f in str_fields:
                if not isinstance(v_raw, str) or not v_raw:
                    missing.append(f)
                continue
            try:
                v_num = float(v_raw)
            except (TypeError, ValueError):
                missing.append(f)
                continue
            if not np.isfinite(v_num):
                missing.append(f)
        # B и длина блока должны соответствовать замороженной политике CI
        if not missing and ci_policy.get("required_for_confirmation"):
            if float(r["oos_boot_B"]) < ci_policy["n_replicates"] \
                    or float(r["oos_boot_block_dates"]) != ci_policy["block_dates"]:
                missing.append("boot_config_mismatch")
        # статус пригодности блоковой оценки p-value
        p_status = r.get("oos_p_status", None)
        if p_status is None or (isinstance(p_status, float) and np.isnan(p_status)) \
                or str(p_status) != "ok":
            missing.append(f"p_status_{p_status}")
        else:
            # Correction 03: число независимых дат = уникальные календарные
            # даты (НЕ ticker/date комбинации, ТЗ §3.1); метод и null согласованы
            if float(r["oos_p_n_calendar_dates"]) < ci_policy["min_calendar_dates"]:
                missing.append("insufficient_calendar_dates")
            if float(r["oos_p_n_event_dates"]) < ci_policy["min_event_dates"] \
                    or float(r["oos_p_n_control_dates"]) < ci_policy["min_control_dates"]:
                missing.append("insufficient_event_or_control_dates")
            if str(r["oos_p_method"]) != ci_policy["p_method"]:
                missing.append("p_method_mismatch")
            if float(r["oos_boot_null"]) != 0.0:
                missing.append("boot_null_mismatch")
            # Correction 06: гейт числа перестановочных единиц
            n_perm_u = r.get("oos_p_n_permutation_units", np.nan)
            try:
                if not np.isfinite(float(n_perm_u)) or float(n_perm_u) \
                        < ci_policy["min_permutation_units"]:
                    missing.append("insufficient_permutation_units")
            except (TypeError, ValueError):
                missing.append("insufficient_permutation_units")
        # Correction 06: fail-closed сверка q-колонок с пересчётом
        if bool(r.get("q_recalc_mismatch", False)):
            missing.append("q_recalc_mismatch")
        # машино-читаемые причины гейтов данных (diagnostics CSV)
        data_gates = list(missing)
        if missing:
            rows.append({**r.to_dict(), "val_pass": np.nan,
                         "m_hypotheses_oos_c": m_oos, "alpha": alpha,
                         "alpha_screen": alpha_screen,
                         "correction_method": stats["correction_method"],
                         "failed_criteria": ";".join(["missing:" + f for f in missing]),
                         "data_gate_reasons": ";".join(data_gates),
                         "oos_point_ok": np.nan, "oos_sign_ok": np.nan,
                         "oos_ci_ok": np.nan, "oos_q_ok": np.nan,
                         "oos_agree_ok": np.nan, "ticker_scope": np.nan,
                         "verdict": "Недостаточно данных"})
            continue
        # 2) малые группы
        n_ev_oos = r["oos_n_event"]
        n_ct_oos = r["oos_n_control"]
        if n_ev_oos < stats["min_group_n_event"] or n_ct_oos < stats["min_group_n_control"]:
            gates_n = []
            if n_ev_oos < stats["min_group_n_event"]:
                gates_n.append(f"n_event={int(n_ev_oos)}<"
                               f"{stats['min_group_n_event']}")
            if n_ct_oos < stats["min_group_n_control"]:
                gates_n.append(f"n_control={int(n_ct_oos)}<"
                               f"{stats['min_group_n_control']}")
            rows.append({**r.to_dict(), "val_pass": np.nan,
                         "m_hypotheses_oos_c": m_oos, "alpha": alpha,
                         "alpha_screen": alpha_screen,
                         "correction_method": stats["correction_method"],
                         "failed_criteria": "insufficient_n",
                         "data_gate_reasons": ";".join(gates_n),
                         "oos_point_ok": np.nan, "oos_sign_ok": np.nan,
                         "oos_ci_ok": np.nan, "oos_q_ok": np.nan,
                         "oos_agree_ok": np.nan, "ticker_scope": np.nan,
                         "verdict": "Недостаточно данных"})
            continue
        # 3) строгие критерии подтверждения
        # VAL — screening-этап: BH при alpha_screen=0.10 (порог НИКОГДА не
        # смешивается с порогом подтверждения OOS 0.05, ТЗ §1.6)
        val_pass = bool(r["val_q_value_fdr"] < alpha_screen)
        if not val_pass:
            failed.append("val_q")
        if univariate:
            val_pass = val_pass and (np.sign(r["val_effect"]) == r["val_is_sign"]) \
                and abs(r["val_effect"]) >= stats["min_abs_delta"]
        else:
            val_pass = val_pass and (r["val_lift"] > 1.0) \
                and (r["val_lift_ci_low"] > 1.0) \
                and (np.sign(r["val_lift"] - 1.0) == r["val_is_sign"])
        # Correction 03: effect, p-value и CI теперь на одном estimand
        # (delta / prop_diff); null = 0 для всех семейств
        oos_effect = r["oos_effect"]
        null = 0.0
        point_ok = (abs(oos_effect) >= stats["min_abs_delta"]) if univariate \
            else (oos_effect >= stats["min_prop_diff"]
                  and r["oos_lift"] >= stats["confirm_lift_point"])
        if not point_ok:
            failed.append("point_effect")
        dir_sign, sign_ok, sign_flip = _candidate_sign_chain(r, univariate)
        if not sign_ok:
            failed.append("sign_chain")
        # Correction 06: порог подтверждения = alpha_oos_confirmation (0.05,
        # основной FDR — BY; validate_method_config гарантирует равенство
        # ci_policy.alpha_confirmed == stats.alpha_oos_confirmation)
        alpha_conf = stats["ci_policy"]["alpha_confirmed"]
        q_ok = bool(r["oos_q_value_fdr"] < alpha_conf)
        if not q_ok:
            failed.append("oos_q>=alpha")
        # ДЕФЕКТ №2 исправлен: реальный bootstrap CI; инвертированные
        # границы (lo > hi) невалидны и подтверждение запрещают
        ci_ok = bool(r["oos_boot_lo"] <= r["oos_boot_hi"]
                     and ((r["oos_boot_lo"] > null and r["oos_boot_hi"] > null)
                          or (r["oos_boot_lo"] < null and r["oos_boot_hi"] < null))
                     and np.isfinite(r["oos_boot_lo"])
                     and np.isfinite(r["oos_boot_hi"]))
        if not ci_ok:
            failed.append("ci_includes_null" if r["oos_boot_lo"] <= r["oos_boot_hi"]
                          else "ci_inverted")
        agree_ok = bool(r["oos_tickers_agree"] >= stats["min_tickers_agree"])
        if not agree_ok:
            failed.append("tickers_agree<4")
        n_same = int(r.get("oos_tickers_agree", np.nan))
        scope = ("universal_5of5" if n_same == 5
                 else ("multi_4of5" if n_same == 4 else "single_ticker"))
        # Correction 06: подтверждения семейств из
        # families_confirmation_banned ЗАПРЕЩЕНЫ (METHOD_NOT_VALIDATED@0.05
        # по MC-калибровке 171 ячейки: univariate — overlapping fp=0.0710/
        # upper=0.0886, unequal_vol fp=0.0600/upper=0.0765; sequence —
        # overlapping fp=0.0940/upper=0.1137; tercile CALIBRATED@0.05).
        banned = stats.get("families_confirmation_banned", ["univariate"])
        family_ok = r["family"] not in banned
        if not family_ok:
            failed.append("family_method_not_validated_" + str(r["family"]))
        if val_pass and q_ok and point_ok and sign_ok and ci_ok \
                and agree_ok and family_ok:
            verdict = "Подтверждённая"
        elif (not agree_ok) or sign_flip:
            verdict = "Нестабильная закономерность"
        else:
            if univariate:
                stage_point_ok = (abs(r["val_is_effect"]) >= stats["min_abs_delta"]
                                  and abs(r["val_effect"]) >= stats["min_abs_delta"])
            else:
                stage_point_ok = (r["val_is_effect"] >= stats["confirm_lift_point"]
                                  and r["val_lift"] >= stats["confirm_lift_point"]
                                  and r["val_effect"] >= stats["min_prop_diff"])
            verdict = "Перспективная гипотеза" if (val_pass and stage_point_ok) \
                else "Не подтверждено"
        rows.append({**r.to_dict(), "val_pass": val_pass,
                     "m_hypotheses_oos_c": m_oos, "alpha": alpha,
                     "alpha_screen": alpha_screen,
                     "correction_method": stats["correction_method"],
                     "failed_criteria": ";".join(failed) if failed else "",
                     "data_gate_reasons": "",
                     "oos_point_ok": point_ok, "oos_sign_ok": sign_ok,
                     "oos_ci_ok": ci_ok, "oos_q_ok": q_ok,
                     "oos_agree_ok": agree_ok, "ticker_scope": scope,
                     "verdict": verdict})
    return pd.DataFrame(rows)


def validate_stage5_inputs(bars: dict, period: tuple) -> pd.DataFrame:
    """Fail-closed аудит входных баров (Correction 05, ТЗ §7).

    Политика: ошибки данных не превращаются молча в статистические
    наблюдения. Fail (Stage5Error): дубликаты (ticker, timestamp),
    несортированные бары, NaN/Inf в OHLC, close<=0, volume<0,
    high<max(open,close), low>min(open,close), timestamps вне периода,
    некорректный block_id (не 'continuity_id|segment'), разрыв шага
    ВНУТРИ заявленного continuity-сегмента (continuity_id невалиден).
    volume==0 — легитимно, попадает в диагностику, не fail.
    Признаки с NaN — легитимны (исключаются fin-масками, counts в отчёте).
    Возвращает DataFrame диагностики (тикер, причина, count, диапазон).
    """
    rows = []
    problems = []
    for tk, df in sorted(bars.items()):
        def issue(kind, cnt, ts_first=None, ts_last=None, fail=True):
            rows.append({"ticker": tk, "issue": kind, "count": int(cnt),
                         "first_ts": ts_first, "last_ts": ts_last})
            if fail and cnt:
                problems.append(f"{tk}: {kind}={cnt}")

        ts = df["timestamp"]
        # 1. несортированные бары
        if not ts.is_monotonic_increasing:
            issue("unsorted_timestamps",
                  int((ts.diff().dropna() < pd.Timedelta(0)).sum()))
        # 2. дубликаты (ticker, timestamp)
        dup = int(ts.duplicated().sum())
        issue("duplicate_timestamps", dup)
        # 3. NaN/Inf в OHLC
        for col in ("open", "high", "low", "close"):
            bad = ~np.isfinite(df[col].to_numpy(float))
            issue(f"nonfinite_{col}", int(bad.sum()))
        # 4. некорректные OHLC-соотношения
        o, h = df["open"].to_numpy(float), df["high"].to_numpy(float)
        lo, c = df["low"].to_numpy(float), df["close"].to_numpy(float)
        issue("high_lt_body", int((h < np.maximum(o, c)).sum()))
        issue("low_gt_body", int((lo > np.minimum(o, c)).sum()))
        issue("nonpositive_close", int((c <= 0).sum()))
        # 5. объёмы
        v = df["volume"].to_numpy(float)
        issue("negative_volume", int((v < 0).sum()))
        issue("zero_volume_diag", int((v == 0).sum()), fail=False)
        # 6. timestamps вне периода
        out_p = ((ts < period[0]) | (ts > period[1])).sum()
        issue("outside_period", int(out_p))
        # 7. block_id = continuity_id|segment
        bad_block = (df["block_id"].astype(str)
                     != df["continuity_id"].astype(str) + "|"
                     + df["segment"].astype(str))
        issue("malformed_block_id", int(bad_block.sum()))
        bad_seg = ~df["segment"].isin(["is", "val", "oos"])
        issue("unknown_segment", int((~bad_seg.isna() & bad_seg).sum()))
        # 8. разрыв шага внутри continuity-сегмента (continuity невалиден)
        gaps = 0
        for cid, g in df.groupby("continuity_id", sort=False):
            gt = pd.to_datetime(g["timestamp"]).sort_values()
            step = gt.diff().dropna()
            med = step.mode()
            if len(step) and len(med):
                gaps += int((step != med.iloc[0]).sum())
        issue("gap_inside_continuity_segment", gaps)
        # 9. признаки NaN (диагностика, не fail)
        feat_nan = int(sum(
            (~np.isfinite(df[c].to_numpy(float))).sum()
            for c in ("rel_volume", "vol_burst_3", "atr_pct", "hv_ratio_50")
            if c in df))
        issue("feature_nan_diag", feat_nan, fail=False)
    if problems:
        raise Stage5Error("validate_stage5_inputs (fail-closed, ТЗ §7): "
                          + "; ".join(problems[:12]))
    return pd.DataFrame(rows)


def per_ticker_aggregates(pt_boot: pd.DataFrame,
                          tickers=("GAZP", "LKOH", "ROSN", "SBER",
                                   "VTBR")) -> pd.DataFrame:
    """Межтикерный аудит (Correction 05, ТЗ §6): различает ТРИ понятия —
    панельный эффект, повторяемость между тикерами, универсальность.

    pt_n_pos/pt_n_neg — знаки point по тикерам; pt_sign_agreement —
    доля тикеров с знаком, совпадающим с панельным; pt_n_significant —
    тикеров с CI, не содержащим 0; classification:
      panel_only            — панельный CI значим, но знак не повторяется
                              устойчиво (сильный эффект одного тикера не
                              скрывает противоположные);
      consistent_effect     — знак повторяется у >= 4/5 тикеров;
      universal_effect      — 5/5 тикеров значимы одного знака;
      no_data               — per-ticker CI недоступны.
    """
    if not len(pt_boot):
        return pd.DataFrame(
            columns=["_key", "pt_n_pos", "pt_n_neg", "pt_n_significant",
                     "pt_sign_agreement", "pt_classification"])
    key_cols = ["family", "feature", "side", "horizon", "threshold_atr",
                "direction"]
    rows = []
    for key, g in pt_boot.groupby(key_cols, dropna=False):
        pts = g["t_obs"].to_numpy(float)
        los = g["boot_lo"].to_numpy(float)
        his = g["boot_hi"].to_numpy(float)
        ok = np.isfinite(pts)
        pts = pts[ok]
        n_pos = int((pts > 0).sum())
        n_neg = int((pts < 0).sum())
        n_sig = int(((los > 0) | (his < 0))[ok].sum())
        panel_sign = np.sign(pts.sum())
        agree = float((np.sign(pts) == panel_sign).mean()) if len(pts) else 0.0
        majority_sign = np.sign(n_pos - n_neg)  # знак большинства тикеров
        if len(pts) < len(tickers):
            cls = "no_data"
        elif n_sig == len(tickers) and (n_pos == 0 or n_neg == 0):
            cls = "universal_effect"
        elif (n_pos >= 4 or n_neg >= 4) and panel_sign == majority_sign:
            cls = "consistent_effect"
        elif n_pos and n_neg and panel_sign != majority_sign:
            # панельный эффект противоречит большинству тикеров: его тянет
            # меньшинство — НЕ засчитывать как повторяемость (ТЗ §6)
            cls = "panel_only"
        elif n_pos and n_neg:
            cls = "split_effect"
        else:
            cls = "inconclusive"
        rows.append({**{k: v for k, v in zip(key_cols, key)},
                     "pt_n_pos": n_pos, "pt_n_neg": n_neg,
                     "pt_n_significant": n_sig,
                     "pt_sign_agreement": round(agree, 3),
                     "pt_classification": cls})
    return pd.DataFrame(rows)


def bootstrap_oos_candidates(bars, tgt, cand: pd.DataFrame, cuts: TercileCuts,
                             freeze: str) -> tuple:
    """Панельный вывод для ВСЕХ кандидатов на OOS (Correction 03).

    Единая структура: estimand (Cliff's delta / prop_diff) -> вклады на
    общей календарной шкале -> p-value (синхронный wild cluster bootstrap:
    один вес Радемахера на дату для ВСЕХ тикеров) -> CI (панельный
    date-block bootstrap достаточных статистик, блоки не пересекают
    continuity разрывы и IS/VAL/OOS). Число независимых дат = уникальные
    календарные даты, НЕ ticker/date комбинации (ТЗ §3.1/3.4).
    Чувствительность: блоки {2,5,10} на тех же вкладах.
    Возвращает (DataFrame кандидатов, diagnostics календаря).
    """
    ci = config5.STATS["ci_policy"]
    oos_matrix = _feature_matrix(bars, tgt, "oos")
    out = []
    cal_diag_done = False
    cal_diag = {}
    for _, c in cand.iterrows():
        row = {k: c[k] for k in ("family", "feature", "side", "horizon",
                                 "threshold_atr", "direction")}
        h_c = int(c["horizon"])
        sub_f = oos_matrix[oos_matrix["horizon"] == h_c]
        sub_t = sub_f[_thin_mask(sub_f, h_c)]
        cut = cuts.get((c["feature"], h_c), (np.nan, np.nan))
        st = candidate_panel_stats(sub_t, c, cut)
        if not cal_diag_done and st.get("panel") is not None:
            cal_diag = calendar_diagnostics(st["panel"])
            cal_diag_done = True
        seed_w = bootstrap_seed(freeze, c, method="oos_panel_wild",
                                block_dates=ci["block_dates"])
        primary = panel_inference(st, ci["n_replicates"], ci["block_dates"],
                                  seed_w, ci["min_calendar_dates"])
        row.update({"boot_lo": primary["boot_lo"], "boot_hi": primary["boot_hi"],
                    "boot_empty": primary["boot_empty"],
                    "boot_B": ci["n_replicates"],
                    "boot_block_dates": ci["block_dates"],
                    "boot_null": st.get("null", 0.0),
                    "t_obs": primary["t_obs"],
                    "p_value_block": primary["p_value"],
                    "p_n_calendar_dates": primary["p_n_calendar_dates"],
                    "p_n_event_dates": primary["p_n_event_dates"],
                    "p_n_control_dates": primary["p_n_control_dates"],
                    "p_n_both_dates": primary["p_n_both_dates"],
                    "p_n_neither_dates": primary["p_n_neither_dates"],
                    "p_wild_diag": primary.get("p_wild_diag", float("nan")),
                    "p_n_permutation_units": primary.get(
                        "p_n_permutation_units", 0),
                    "n_mask_event": st.get("mask_diag", {}).get("n_event", 0),
                    "n_mask_control": st.get("mask_diag", {}).get(
                        "n_control", 0),
                    "n_mask_excluded": st.get("mask_diag", {}).get(
                        "n_excluded", 0),
                    "n_mask_excluded_invalid": st.get("mask_diag", {}).get(
                        "n_excluded_invalid", 0),
                    "n_mask_neutral_invalid": st.get("mask_diag", {}).get(
                        "n_control_invalid", 0),
                    "n_mask_event_invalid": st.get("mask_diag", {}).get(
                        "n_event_invalid", 0),
                    "n_mask_total": st.get("mask_diag", {}).get("n_total", 0),
                    "p_method": primary["p_method"],
                    "p_B": primary["p_B"],
                    "p_block_dates": primary["p_block_dates"],
                    "p_seed": primary["p_seed"],
                    "p_estimand": st.get("estimand", ""),
                    "p_comparison": st.get("comparison", ""),
                    "p_status": primary["p_status"],
                    "p_gate_reasons": primary.get("p_gate_reasons", "")})
        row["n_blocks_primary"] = len(panel_blocks_from_cuts(
            st["panel"]["cut_before"], ci["block_dates"]))
        for b in ci["sensitivity_block_dates"]:
            nb = len(panel_blocks_from_cuts(st["panel"]["cut_before"], b))
            row[f"n_blocks_b{b}"] = nb
        for b in ci["sensitivity_block_dates"]:
            if b == ci["block_dates"]:
                continue
            seed_b = bootstrap_seed(freeze, c, method="oos_panel_sens",
                                    block_dates=b)
            res_b = panel_inference(st, ci["n_replicates"], b, seed_b,
                                    ci["min_calendar_dates"])
            row[f"boot_lo_b{b}"] = res_b["boot_lo"]
            row[f"boot_hi_b{b}"] = res_b["boot_hi"]
        out.append(row)
    oos_df = pd.DataFrame(out)
    # Correction 06: q-колонки пересчитываются fail-closed из p_value_block
    # (основной — BY, сравнительный — BH). NaN p исключаются bh_strict/
    # benjamini_yekutieli по-своему: BY оставляет NaN как NaN, BH (strict)
    # тоже; число валидных гипотез m_valid фиксируется ДО пересчёта.
    if len(oos_df) and "p_value_block" in oos_df.columns:
        from .stats_tools import benjamini_yekutieli, bh_strict
        p_block = oos_df["p_value_block"].to_numpy(dtype=float)
        oos_df["q_value_fdr"] = benjamini_yekutieli(p_block)
        oos_df["q_value_fdr_bh"] = bh_strict(list(p_block))
        oos_df["m_hypotheses_oos_c_valid"] = int(np.isfinite(p_block).sum())
    return oos_df, cal_diag


def per_ticker_bootstrap_ci(bars, tgt, cand: pd.DataFrame, cuts: TercileCuts,
                            freeze: str, n_replicates: int = 2000,
                            block_dates: int = 5) -> pd.DataFrame:
    """Per-ticker bootstrap CI для финалистов (отчётный уровень, ТЗ §6)."""
    oos_matrix = _feature_matrix(bars, tgt, "oos")
    out = []
    for _, c in cand.iterrows():
        for ticker in ("GAZP", "LKOH", "ROSN", "SBER", "VTBR"):
            row = {k: c[k] for k in ("family", "feature", "side", "horizon",
                                     "threshold_atr", "direction")}
            row["ticker"] = ticker
            rng = np.random.default_rng(bootstrap_seed(freeze, c, ticker=ticker,
                                                       method="per_ticker_ci",
                                                       block_dates=block_dates))
            sub_all = oos_matrix[oos_matrix["ticker"] == ticker]
            res = bootstrap_effect_ci(bars, tgt, "oos", c, sub_all, cuts,
                                      n_replicates, block_dates, rng)
            row.update(res)
            out.append(row)
    return pd.DataFrame(out)
