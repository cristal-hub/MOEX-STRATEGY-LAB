"""Stage 5: анализ признаков (IS разведка → VAL подтверждение → OOS финал).

Поток зафиксирован в config5.SELECTION_FLOW. Никакой элемент анализа не
меняется после просмотра OOS: точки разбиения терцилей считаются ТОЛЬКО на
IS; кандидаты отбираются ТОЛЬКО на IS; VAL подтверждает; OOS оценивает как
есть. Управляющие пороги — config5.STATS.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config5
from .stats_tools import (benjamini_hochberg, date_block_bootstrap, date_units,
                          lift_ci_katz, mann_whitney_u, two_prop_z, wilson_ci)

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


def screen_tercile(sub: pd.DataFrame, stage: str,
                   cuts: Optional[Dict[str, Tuple[float, float]]]) -> tuple[pd.DataFrame, Dict[str, Tuple[float, float]]]:
    """Семейство 2: тертили low/mid/high, условные вероятности и lift.

    Точки разбиения — только на IS (pooled, все тикеры); на VAL/OOS
    используются те же значения (cuts передаются дальше). Гипотеза —
    отклонение частоты события в группе от середины (mid), z-тест.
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
            if own_cuts:
                v_is_finite = _finite(v_all)
                if len(v_is_finite) < 30:
                    cuts[feature] = (np.nan, np.nan)
                else:
                    cuts[feature] = tuple(np.quantile(v_is_finite, [1 / 3, 2 / 3]))
            q1, q2 = cuts[feature]
            for thr_label, thr in _Q.items():
                for direction in ("up", "down"):
                    event, _ = _event_masks(sub_h, thr_label, direction)
                    base_n = int((event & finite).sum())
                    base_p = base_n / int(finite.sum()) if finite.sum() else np.nan
                    for side, mask in (("low", finite & (v_all <= q1)),
                                       ("high", finite & (v_all > q2))):
                        n_g = int(mask.sum())
                        n_eg = int((event & mask).sum())
                        p_g = n_eg / n_g if n_g else np.nan
                        lo, hi = wilson_ci(n_eg, n_g, stats["z_alpha"])
                        mid = finite & (v_all > q1 if side == "high" else v_all <= q2)
                        mid &= finite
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
            pat = (col == True).to_numpy() & valid  # noqa: E712
            not_pat = (col == False).to_numpy() & valid  # noqa: E712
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
        sel = df[(df["q_value_fdr"] < stats["fdr_q"])
                 & (df["n_event_group"] >= stats["min_group_n_event"])
                 & (df["lift"] > 1.0)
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
        finite = np.isfinite(v) & np.isfinite(q1)
        if side == "low":
            grp = finite & (v <= q1)
            contrast = finite & (v > q1) & (v <= q2)
        else:
            grp = finite & (v > q2)
            contrast = finite & (v <= q2) & (v > q1)
        return grp, contrast
    col = sub[feature]
    valid = col.notna().to_numpy()
    grp = (col == True).to_numpy() & valid  # noqa: E712
    contrast = (col == False).to_numpy() & valid  # noqa: E712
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
        cut = cuts.get(c["feature"], (np.nan, np.nan))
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
            rows.append({**c.to_dict(), "stage": stage,
                         "n_event": n_ev, "n_group": n_ev,
                         "n_control": n_ct, "n_contrast": n_ct,
                         "effect": delta, "lift": np.nan,
                         "p_group": np.nan, "wilson_low": np.nan,
                         "wilson_high": np.nan,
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
                                   "sign": np.sign(d_t)})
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
            base_n = int(event.sum())
            base_p = base_n / len(sub_h) if len(sub_h) else np.nan
            lift = p_g / base_p if n_g and base_p and base_p > 0 else np.nan
            l_lo, l_hi = lift_ci_katz(n_eg, n_g, base_n, len(sub_h), stats["z_alpha"])
            rows.append({**c.to_dict(), "stage": stage,
                         "n_event": base_n, "n_group": n_g,
                         "n_event_group": n_eg,
                         "n_control": n_c, "n_contrast": n_c,
                         "n_event_contrast": n_ec,
                         "effect": diff, "lift": lift,
                         "lift_ci_low": l_lo, "lift_ci_high": l_hi,
                         "p_group": p_g, "wilson_low": lo,
                         "wilson_high": hi,
                         "p_value": p_z,
                         "effect_sign": np.sign(lift - 1.0) if np.isfinite(lift) else np.nan,
                         "is_sign": np.sign(c["is_effect"] - 1.0)})
            # по тикерам (согласованность направления)
            for ticker in sorted(set(sub_h["ticker"])):
                tk = sub_h["ticker"].to_numpy() == ticker
                g = int((grp & tk).sum())
                e = int((event & grp & tk).sum())
                p_t = e / g if g else np.nan
                base_t = int((event & tk).sum())
                base_pt = base_t / int(tk.sum()) if tk.sum() else np.nan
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


def bootstrap_effect_ci(bars, tgt, segment, cand_row,
                        cuts, n_replicates, block_dates, rng) -> Dict[str, float]:
    """Date-block bootstrap CI эффекта кандидата (только для финалистов OOS)."""
    sub_all = _feature_matrix(bars, tgt, segment)
    h_c = int(cand_row["horizon"])
    sub_f = sub_all[sub_all["horizon"] == h_c]
    sub = sub_f[_thin_mask(sub_f, h_c)]
    cut = cuts.get(cand_row["feature"], (np.nan, np.nan))
    grp, contrast = _group_masks(sub, cand_row, cut)
    thr_label = str(float(cand_row["threshold_atr"])).replace(".", "_")
    direction = cand_row["direction"]
    event, _ = _event_masks(sub, thr_label, direction)
    if cand_row["family"] == "univariate":  # univariate: delta
        v = sub[cand_row["feature"]].to_numpy(float)
        finite = np.isfinite(v)

        def stat(idx):
            m_ev = event[idx] & finite[idx]
            m_ct = _event_masks(sub, thr_label, direction)[1][idx] & finite[idx]
            n_ev, n_ct = int(m_ev.sum()), int(m_ct.sum())
            if n_ev == 0 or n_ct == 0:
                return np.nan
            u1, _ = mann_whitney_u(v[idx][m_ev], v[idx][m_ct])
            return 2.0 * u1 / (n_ev * n_ct) - 1.0
    else:
        feat_finite = np.isfinite(sub[cand_row["feature"]].to_numpy(float)) \
            if cand_row["family"] == "tercile" else np.ones(len(sub), dtype=bool)

        def stat(idx):
            g = int(grp[idx].sum())
            e = int((event[idx] & grp[idx]).sum())
            if g == 0:
                return np.nan
            p_g = e / g
            base_n = int((event[idx] & feat_finite[idx]).sum())
            denom = int(feat_finite[idx].sum())
            if base_n == 0 or denom == 0:
                return np.nan
            return p_g / (base_n / denom)
    units, unit_tickers = date_units(sub["ticker"].to_numpy(),
                                     pd.to_datetime(sub["timestamp"]))
    reps = date_block_bootstrap(stat, units, unit_tickers, n_replicates,
                                block_dates, rng)
    finite = reps[np.isfinite(reps)]
    if len(finite) == 0:
        return {"boot_lo": float("nan"), "boot_hi": float("nan"),
                "boot_empty": int(n_replicates - len(finite))}
    return {"boot_lo": float(np.quantile(finite, 0.025)),
            "boot_hi": float(np.quantile(finite, 0.975)),
            "boot_empty": int(n_replicates - len(finite))}


def classify_verdicts(val_res: pd.DataFrame, oos_res: pd.DataFrame,
                      stats: Dict) -> pd.DataFrame:
    """Категории ТЗ §12 по заранее зафиксированным критериям."""
    stats = config5.STATS
    val = val_res.copy()
    oo = oos_res.copy()
    key_cols = ["family", "feature", "side", "horizon", "threshold_atr",
                "direction"]
    val = val.add_prefix("val_")
    oo = oo.add_prefix("oos_")
    val = val.rename(columns={"val_" + k: k for k in key_cols})
    oo = oo.rename(columns={"oos_" + k: k for k in key_cols})
    merged = val.merge(oo, on=key_cols, how="inner", suffixes=("", "_o"))
    rows = []
    for _, r in merged.iterrows():
        univariate = r["family"] == "univariate"
        val_pass = bool(r["val_q_value_fdr"] < stats["fdr_q"])
        if univariate:
            val_pass = val_pass and (np.sign(r["val_effect"]) == r["val_is_sign"]) \
                and abs(r["val_effect"]) >= stats["min_abs_delta"]
        else:
            val_pass = val_pass and (r["val_lift"] > 1.0) \
                and (r["val_lift_ci_low"] > 1.0) \
                and (np.sign(r["val_lift"] - 1.0) == r["val_is_sign"])
        n_ev_oos = r["oos_n_event"]
        n_ct_oos = r["oos_n_control"]
        if n_ev_oos < stats["min_group_n_event"] or n_ct_oos < stats["min_group_n_control"]:
            rows.append({**r.to_dict(), "val_pass": val_pass,
                         "oos_point_ok": np.nan,
                         "verdict": "Недостаточно данных"})
            continue
        if univariate:
            oos_effect = r["oos_effect"]
            dir_sign = np.sign(oos_effect)
            point_ok = abs(oos_effect) >= stats["min_abs_delta"]
            sign_ok = dir_sign == r["val_is_sign"]
            ci_ok = point_ok and sign_ok  # для дельты CI — bootstrap ниже
            agree_ok = r["oos_tickers_agree"] >= stats["min_tickers_agree"]
        else:
            oos_effect = r["oos_lift"]
            dir_sign = np.sign(oos_effect - 1.0)
            point_ok = oos_effect >= stats["confirm_lift_point"]
            sign_ok = dir_sign == r["val_is_sign"]
            ci_ok = r["oos_lift_ci_low"] > 1.0
            agree_ok = r["oos_tickers_agree"] >= stats["min_tickers_agree"]
        sign_flip = bool(np.isfinite(dir_sign) and dir_sign != r["val_is_sign"])
        # перспектива: точечный эффект >= порога на IS и VAL (независимо от OOS)
        if univariate:
            stage_point_ok = (abs(r["val_is_effect"]) >= stats["min_abs_delta"]
                              and abs(r["val_effect"]) >= stats["min_abs_delta"])
        else:
            stage_point_ok = (r["val_is_effect"] >= stats["confirm_lift_point"]
                              and r["val_lift"] >= stats["confirm_lift_point"])
        if val_pass and point_ok and sign_ok and ci_ok and agree_ok:
            verdict = "Подтверждённая"
        elif (not agree_ok) or sign_flip:
            verdict = "Нестабильная закономерность"
        elif val_pass and stage_point_ok:
            verdict = "Перспективная гипотеза"
        else:
            verdict = "Не подтверждено"
        rows.append({**r.to_dict(), "val_pass": val_pass,
                     "oos_point_ok": point_ok, "oos_sign_ok": sign_ok,
                     "oos_ci_ok": ci_ok, "oos_agree_ok": agree_ok,
                     "verdict": verdict})
    return pd.DataFrame(rows)
