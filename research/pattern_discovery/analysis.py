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
                          lift_ci_katz, mann_whitney_u, recentered_block_pvalue,
                          two_prop_z, wild_cluster_pvalue, wilson_ci)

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
        if not len(df) or "q_value_fdr" not in df.columns:
            continue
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
        low, mid, high = tercile_masks(v, q1, q2)
        if side == "low":
            return low, mid
        return high, mid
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
                denom = int(np.isfinite(sub_h[c["feature"]].to_numpy(float)).sum())
            else:
                denom = int(sub_h[c["feature"]].notna().sum())
            base_n = int(event.sum())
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


def bootstrap_effect_ci(bars, tgt, segment, cand_row, sub_all,
                        cuts, n_replicates, block_dates, rng) -> Dict[str, float]:
    """Date-block bootstrap CI эффекта кандидата на сегменте OOS.

    Correction 01: CI обязателен для каждого кандидата (лимит снят);
    единица — (тикер, дата), блок — block_dates подряд дат одного тикера.
    """
    h_c = int(cand_row["horizon"])
    sub_f = sub_all[sub_all["horizon"] == h_c]
    sub = sub_f[_thin_mask(sub_f, h_c)]
    cut = cuts.get((cand_row["feature"], h_c), (np.nan, np.nan))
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
    units, unit_tickers, unit_cont = date_units(
        sub["ticker"].to_numpy(), pd.to_datetime(sub["timestamp"]),
        sub["block_id"].astype(str).to_numpy() if "block_id" in sub else None)
    t_obs = float(stat(np.arange(len(sub))))
    reps = date_block_bootstrap(stat, units, unit_tickers, n_replicates,
                                block_dates, rng, unit_cont)
    finite = reps[np.isfinite(reps)]
    if len(finite) == 0:
        return {"boot_lo": float("nan"), "boot_hi": float("nan"),
                "boot_empty": int(n_replicates - len(finite)),
                "t_obs": t_obs, "reps": reps,
                "n_units": int(len(set(units.tolist())))}
    return {"boot_lo": float(np.quantile(finite, 0.025)),
            "boot_hi": float(np.quantile(finite, 0.975)),
            "boot_empty": int(n_replicates - len(finite)),
            "t_obs": t_obs, "reps": reps,
            "n_units": int(len(set(units.tolist())))}


def _candidate_sign_chain(r, univariate: bool) -> tuple:
    """(dir_sign_oos, sign_ok цепочки is->val->oos, sign_flip).

    Знак эффекта: univariate — знак дельты (null=0); tercile/sequence —
    знак (lift - 1) по ОДНОЙ И ТОЙ ЖЕ метрике lift на всех стадиях.
    """
    if univariate:
        s_is = np.sign(r["val_is_effect"])
        s_val = np.sign(r["val_effect"])
        dir_sign = np.sign(r["oos_effect"])
    else:
        s_is = np.sign(r["val_is_effect"] - 1.0)
        s_val = np.sign(r["val_lift"] - 1.0)
        dir_sign = np.sign(r["oos_lift"] - 1.0)
    sign_ok = bool(s_is == s_val == dir_sign)
    return dir_sign, sign_ok, bool(np.isfinite(dir_sign) and dir_sign != s_is)


def classify_verdicts(val_res: pd.DataFrame, oos_res: pd.DataFrame,
                      pt_oos: pd.DataFrame, freeze: str) -> pd.DataFrame:
    """Вердикты v5 (Correction 01): OOS FDR + реальный CI в решении.

    Правила зафиксированы в config5.STATS["verdict_rules_v5"] ДО пересчёта:
    1) Недостаточно данных — малые группы или отсутствующая статистика;
    2) Подтверждённая — val_pass И oos_q<alpha (семейство OOS_C) И
       точечный эффект >= порога И знак IS->VAL->OOS совпадает И
       date-block bootstrap CI не накрывает null И согласие >=4/5 тикеров;
    3) Нестабильная; 4) Перспективная; 5) Не подтверждено.
    Каждая строка несёт family/m_hypotheses/correction_method/alpha
    и список невыполненных критериев failed_criteria.
    """
    stats = config5.STATS
    alpha = stats["fdr_q"]
    key_cols = ["family", "feature", "side", "horizon", "threshold_atr",
                "direction"]
    val = val_res.add_prefix("val_")
    oo = oos_res.add_prefix("oos_")
    val = val.rename(columns={"val_" + k: k for k in key_cols})
    oo = oo.rename(columns={"oos_" + k: k for k in key_cols})
    # stage НЕ ключ merge: у VAL/OOS он различается по определению
    merged = val.merge(oo, on=key_cols, how="inner", suffixes=("", "_o"))
    m_oos = int(len(oo))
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
        required = ["oos_effect", "oos_q_value_fdr", "oos_boot_lo", "oos_boot_hi"]
        if not univariate:
            required += ["oos_lift"]
        # Correction 02: block-based OOS p-value обязателен
        required += ["oos_p_value_block"]
        ci_policy = stats["ci_policy"]
        if ci_policy.get("required_for_confirmation"):
            required += ["oos_boot_B", "oos_boot_block_dates"]
        missing = []
        for f in required:
            v_raw = r.get(f, np.nan)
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
        if missing:
            rows.append({**r.to_dict(), "val_pass": np.nan,
                         "m_hypotheses_oos_c": m_oos, "alpha": alpha,
                         "correction_method": stats["correction_method"],
                         "failed_criteria": ";".join(["missing:" + f for f in missing]),
                         "oos_point_ok": np.nan, "oos_sign_ok": np.nan,
                         "oos_ci_ok": np.nan, "oos_q_ok": np.nan,
                         "oos_agree_ok": np.nan, "ticker_scope": np.nan,
                         "verdict": "Недостаточно данных"})
            continue
        # 2) малые группы
        n_ev_oos = r["oos_n_event"]
        n_ct_oos = r["oos_n_control"]
        if n_ev_oos < stats["min_group_n_event"] or n_ct_oos < stats["min_group_n_control"]:
            rows.append({**r.to_dict(), "val_pass": np.nan,
                         "m_hypotheses_oos_c": m_oos, "alpha": alpha,
                         "correction_method": stats["correction_method"],
                         "failed_criteria": "insufficient_n",
                         "oos_point_ok": np.nan, "oos_sign_ok": np.nan,
                         "oos_ci_ok": np.nan, "oos_q_ok": np.nan,
                         "oos_agree_ok": np.nan, "ticker_scope": np.nan,
                         "verdict": "Недостаточно данных"})
            continue
        # 3) строгие критерии подтверждения
        val_pass = bool(r["val_q_value_fdr"] < alpha)
        if not val_pass:
            failed.append("val_q")
        if univariate:
            val_pass = val_pass and (np.sign(r["val_effect"]) == r["val_is_sign"]) \
                and abs(r["val_effect"]) >= stats["min_abs_delta"]
        else:
            val_pass = val_pass and (r["val_lift"] > 1.0) \
                and (r["val_lift_ci_low"] > 1.0) \
                and (np.sign(r["val_lift"] - 1.0) == r["val_is_sign"])
        oos_effect = r["oos_effect"] if univariate else r["oos_lift"]
        null = 0.0 if univariate else 1.0
        point_ok = (abs(oos_effect) >= stats["min_abs_delta"]) if univariate \
            else (oos_effect >= stats["confirm_lift_point"])
        if not point_ok:
            failed.append("point_effect")
        dir_sign, sign_ok, sign_flip = _candidate_sign_chain(r, univariate)
        if not sign_ok:
            failed.append("sign_chain")
        q_ok = bool(r["oos_q_value_fdr"] < alpha)  # ДЕФЕКТ №1 исправлен
        if not q_ok:
            failed.append("oos_q>=alpha")
        # ДЕФЕКТ №2 исправлен: реальный bootstrap CI; инвертированные
        # границы (lo > hi) невалидны и подтверждение запрещают
        ci_ok = bool(r["oos_boot_lo"] <= r["oos_boot_hi"]
                     and ((r["oos_boot_lo"] > null and r["oos_boot_hi"] > null)
                          or (r["oos_boot_lo"] < null and r["oos_boot_hi"] < null)))
        if not ci_ok:
            failed.append("ci_includes_null" if r["oos_boot_lo"] <= r["oos_boot_hi"]
                          else "ci_inverted")
        agree_ok = bool(r["oos_tickers_agree"] >= stats["min_tickers_agree"])
        if not agree_ok:
            failed.append("tickers_agree<4")
        n_same = int(r.get("oos_tickers_agree", np.nan))
        scope = ("universal_5of5" if n_same == 5
                 else ("multi_4of5" if n_same == 4 else "single_ticker"))
        if val_pass and q_ok and point_ok and sign_ok and ci_ok and agree_ok:
            verdict = "Подтверждённая"
        elif (not agree_ok) or sign_flip:
            verdict = "Нестабильная закономерность"
        else:
            if univariate:
                stage_point_ok = (abs(r["val_is_effect"]) >= stats["min_abs_delta"]
                                  and abs(r["val_effect"]) >= stats["min_abs_delta"])
            else:
                stage_point_ok = (r["val_is_effect"] >= stats["confirm_lift_point"]
                                  and r["val_lift"] >= stats["confirm_lift_point"])
            verdict = "Перспективная гипотеза" if (val_pass and stage_point_ok) \
                else "Не подтверждено"
        rows.append({**r.to_dict(), "val_pass": val_pass,
                     "m_hypotheses_oos_c": m_oos, "alpha": alpha,
                     "correction_method": stats["correction_method"],
                     "failed_criteria": ";".join(failed) if failed else "",
                     "oos_point_ok": point_ok, "oos_sign_ok": sign_ok,
                     "oos_ci_ok": ci_ok, "oos_q_ok": q_ok,
                     "oos_agree_ok": agree_ok, "ticker_scope": scope,
                     "verdict": verdict})
    return pd.DataFrame(rows)


def wild_test_contributions(sub: pd.DataFrame, cand_row, cut) -> tuple:
    """Вклады наблюдений и наблюдаемая статистика для wild cluster bootstrap.

    Тестируемая статистика (H0: сдвига распределения нет):
      univariate: разность средних признака event − control;
      tercile/sequence: prop_diff = p_group − p_base (эквивалент H0 lift=1).
    Возвращает (contrib, t_obs, units) — единицы = (тикер, дата, block_id).
    """
    h_c = int(cand_row["horizon"])
    thr_label = str(float(cand_row["threshold_atr"])).replace(".", "_")
    event, control = _event_masks(sub, thr_label, cand_row["direction"])
    units, _, _ = date_units(sub["ticker"].to_numpy(),
                             pd.to_datetime(sub["timestamp"]),
                             sub["block_id"].astype(str).to_numpy()
                             if "block_id" in sub else None)
    if cand_row["family"] == "univariate":
        x = sub[cand_row["feature"]].to_numpy(float)
        fin = np.isfinite(x)
        m_ev = event & fin
        m_ct = control & fin
        n_ev, n_ct = int(m_ev.sum()), int(m_ct.sum())
        if n_ev == 0 or n_ct == 0:
            return None, float("nan"), units
        t_obs = float(np.mean(x[m_ev]) - np.mean(x[m_ct]))
        contrib = np.where(m_ev, x / n_ev, 0.0) - np.where(m_ct, x / n_ct, 0.0)
        return contrib, t_obs, units
    grp, contrast = _group_masks(sub, cand_row, cut)
    if cand_row["family"] == "tercile":
        denom = int(np.isfinite(sub[cand_row["feature"]].to_numpy(float)).sum())
    else:
        denom = int(sub[cand_row["feature"]].notna().sum())
    n_g = int(grp.sum())
    if n_g == 0 or denom == 0:
        return None, float("nan"), units
    e = event.astype(float)
    contrib = e * (grp.astype(float) / n_g - 1.0 / denom)
    t_obs = float(n_eg := (event & grp).sum()) / n_g - float(event.sum()) / denom
    return contrib, t_obs, units


def bootstrap_oos_candidates(bars, tgt, cand: pd.DataFrame, cuts: TercileCuts,
                             freeze: str) -> pd.DataFrame:
    """Bootstrap CI для ВСЕХ кандидатов на OOS (Correction 01, лимит снят).

    Primary: B=2000, блок 5 торговых дат; чувствительность: блок 2 и 10
    (config5 ci_policy.sensitivity_block_dates). Сид каждого кандидата
    детерминирован (candidate_seed).
    """
    ci = config5.STATS["ci_policy"]
    oos_matrix = _feature_matrix(bars, tgt, "oos")
    out = []
    for _, c in cand.iterrows():
        row = {k: c[k] for k in ("family", "feature", "side", "horizon",
                                 "threshold_atr", "direction")}
        rng = np.random.default_rng(bootstrap_seed(freeze, c,
                                                   method="ci_primary",
                                                   block_dates=ci["block_dates"]))
        primary = bootstrap_effect_ci(bars, tgt, "oos", c, oos_matrix, cuts,
                                      ci["n_replicates"], ci["block_dates"], rng)
        # Correction 02: OOS p-value — wild cluster bootstrap (даты = кластеры)
        h_c = int(c["horizon"])
        sub_f = oos_matrix[oos_matrix["horizon"] == h_c]
        sub_t = sub_f[_thin_mask(sub_f, h_c)]
        cut = cuts.get((c["feature"], h_c), (np.nan, np.nan))
        contrib, t_w, units_w = wild_test_contributions(sub_t, c, cut)
        B_w = ci["n_replicates"]
        seed_w = bootstrap_seed(freeze, c, method="oos_wild",
                                block_dates=ci["block_dates"])
        if contrib is None or not np.isfinite(t_w):
            p_val, n_units = float("nan"), int(len(set(units_w.tolist())))
        else:
            p_val, n_units, _ = wild_cluster_pvalue(contrib, units_w, B_w,
                                                    seed_w, t_w)
        row.update({"boot_lo": primary["boot_lo"], "boot_hi": primary["boot_hi"],
                    "boot_empty": primary["boot_empty"],
                    "boot_B": ci["n_replicates"],
                    "boot_block_dates": ci["block_dates"],
                    "boot_null": 0.0 if c["family"] == "univariate" else 1.0,
                    "t_obs": primary["t_obs"],
                    "p_value_block": p_val,
                    "p_n_units": n_units,
                    "p_method": ci["p_method"],
                    "p_B": B_w,
                    "p_block_dates": ci["block_dates"],
                    "p_seed": f"{seed_w:x}",
                    "p_stat_wild": t_w,
                    "p_status": ("ok" if n_units >= ci["min_distinct_dates"]
                                 and np.isfinite(p_val)
                                 else "insufficient_blocks")})
        for b in ci["sensitivity_block_dates"]:
            if b == ci["block_dates"]:
                continue
            rng_b = np.random.default_rng(bootstrap_seed(freeze, c,
                                                         method="ci_sens",
                                                         block_dates=b))
            res_b = bootstrap_effect_ci(bars, tgt, "oos", c, oos_matrix, cuts,
                                        ci["n_replicates"], b, rng_b)
            row[f"boot_lo_b{b}"] = res_b["boot_lo"]
            row[f"boot_hi_b{b}"] = res_b["boot_hi"]
        out.append(row)
    return pd.DataFrame(out)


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
