#!/usr/bin/env python3
"""Stage 5 Correction 06: MC-валидация статистического вывода (ТЗ §2/§3/§4/§7).

RESEARCH ONLY · без сети. Команды:
  calibrate --split 0:2 --out-dir DIR   калибровка 171 ячейки (сплит A/B)
  fdr        --out-dir DIR              family-level FDR MC (BY/BH, 7 конф.)
  perm       --out-dir DIR              диагностика обменяемости (perm vs MW)
  power      --out-dir DIR              power/MDE трёх семейств estimand'ов

Принцип: симулятор воспроизводит ПРОИЗВОДСТВЕННЫЙ механизм — панель цен/
объёмов -> признаки по формулам config5 (ret_1, vol_burst_3, бинарный
объёмный шаблон) -> ATR14 Wilder -> r_atr(t) = (close[t+h]-close[t])/atr[t],
h=6 -> event = r_atr >= +1.5 ATR -> control |r_atr| < 1.5 -> прореживание
stride=h -> те же contribution-функции и panel_permutation_pvalue, что в
production. Нулевой признак — ОБЪЁМНЫЙ (строго независим от будущих
доходностей при любой структуре зависимости доходностей => H0 истинна по
построению; поправка нулевого дизайна №2 METHOD_SPEC §3: множители режимов
действуют ТОЛЬКО на доходности, объём независим).

Детерминированные сиды (зафиксированы ДО прогона):
  панель (scenario, s): default_rng(600000 + 197*s + hash0(scenario))
  перестановка (family_index): seed = 91 + s + 797*family_index
Панель (scenario, s) — общая для всех 9 ячеек (3 семейства x 3 alpha).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from research.pattern_discovery.stats_tools import (
    benjamini_yekutieli, bh_strict, cliff_delta_contributions,
    mann_whitney_u, panel_permutation_pvalue, prop_diff_contributions)

# ------------------------------------------------------------- константы
N_DATES = 40          # календарные даты панели сценария
N_TICKERS = 5         # GAZP, LKOH, ROSN, SBER, VTBR
BARS_PER_DAY = 24     # 5-минутные бары
HORIZON = 6           # h для r_atr (production-горизонт)
ATR_PERIOD = 14       # Wilder
STRIDE = 6            # прореживание неперекрывающихся окон = h

SIGMA = 0.008         # базовая дневная волатильность бара
BASE_P_UP = 0.152     # p_up@h6 = 0.152 по base_rates прогона C05

SCENARIOS = [
    "iid", "ar1_03", "ar1_06", "ar1_09", "ar1_095", "factor",
    "corr_tickers", "intraday_clustering", "bar_clustering", "overlapping",
    "heterosked_dates", "unequal_vol", "rare_events", "imbalance",
    "missing_obs", "calendar_gaps", "structural_break", "regime_switch",
    "missing_tickers",
]
SPLIT_SCENARIOS = {
    0: ["iid", "imbalance", "bar_clustering", "unequal_vol", "corr_tickers",
        "missing_obs", "heterosked_dates", "regime_switch",
        "intraday_clustering", "overlapping"],
    1: ["ar1_03", "ar1_06", "ar1_09", "ar1_095", "factor", "rare_events",
        "calendar_gaps", "missing_tickers", "structural_break"],
}
# порядок семейств и family_index для перестановочного seed
# (фиксирован: порядок вывода mc-логов калибровки)
FAMILIES = ["sequence", "tercile", "univariate"]
FAMILY_INDEX = {f: i for i, f in enumerate(FAMILIES)}

ALPHAS = [0.01, 0.05, 0.10]
TOLERANCE = {0.01: 0.02, 0.05: 0.075, 0.10: 0.15}   # допуски Wilson upper

PILOT_N, PILOT_B = 250, 200
EXT_N, EXT_B = 700, 600
CONFIRM_N = {0.01: 1500, 0.05: 1000, 0.10: 1000}
CONFIRM_B = 1000
STAGES = [("pilot", PILOT_N, PILOT_B, 0),
          ("extended", EXT_N, EXT_B, 1),
          ("confirm", None, CONFIRM_B, 2)]   # N confirm по alpha

SEED_BASE, SEED_STRIDE = 600000, 197
PERM_SEED_BASE, PERM_SEED_STRIDE = 91, 797

MIN_EVENT, MIN_CONTROL = 50, 200
MIN_DATES, MIN_EVENT_DATES, MIN_CONTROL_DATES = 30, 10, 10

Z90 = 1.2815515655446004   # верхняя граница одностороннего 90% CI


def hash0(name: str) -> int:
    """Стабильный хэш строки (без builtin hash()) — детерминизм сидов."""
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)


# ------------------------------------------------------------- симулятор

def simulate_market(rng: np.random.Generator, scenario: str
                    ) -> Dict[str, np.ndarray]:
    """Панель (N_DATES x N_TICKERS x BARS_PER_DAY): цены/объёмы.

    Возвращает dict: close, high, low, open, volume (массивы
    [n_tickers, n_dates*bars]); бары идут подряд (даты конкатенированы).
    Доходности — по СЦЕНАРИЮ зависимости; ОБЪЁМ всегда независим от
    доходностей (поправка №2): лог-объём AR(0.6) + свой шум.
    """
    total = N_DATES * BARS_PER_DAY
    tick_sig = SIGMA * np.array([1.0, 0.9, 1.1, 1.0, 0.85])
    # --- рыночный фактор и структура корреляций доходностей
    market = rng.normal(0.0, 1.0, total)
    # per-ticker нагрузка на фактор (corr_tickers/factor усиливают)
    eps = rng.normal(0.0, 1.0, (N_TICKERS, total))
    r = np.zeros((N_TICKERS, total))
    rho_bar = {"ar1_03": 0.3, "ar1_06": 0.6, "ar1_09": 0.9,
               "ar1_095": 0.95}.get(scenario, 0.0)
    for t in range(N_TICKERS):
        if scenario == "factor":
            r[t] = 0.45 * market * tick_sig[t] + 0.89 * eps[t] * tick_sig[t]
        elif scenario == "corr_tickers":
            r[t] = 0.6 * market * tick_sig[t] + 0.8 * eps[t] * tick_sig[t]
        else:
            r[t] = eps[t] * tick_sig[t]
        if rho_bar > 0:  # AR(1) по барам
            ar = np.empty(total)
            ar[0] = r[t, 0]
            noise = rng.normal(0.0, 1.0, total)
            for i in range(1, total):
                ar[i] = rho_bar * ar[i - 1] + np.sqrt(1 - rho_bar ** 2) \
                    * noise[i]
            r[t] = ar * tick_sig[t]
    # --- режимы волатильности ДАТ (ТОЛЬКО доходности, не объём!)
    day_mult = np.ones(N_DATES)
    if scenario == "heterosked_dates":
        day_mult = np.exp(rng.normal(0.0, 0.5, N_DATES))
    elif scenario == "regime_switch":
        cur = 1.0
        for d in range(N_DATES):
            if d and rng.random() < 0.2:
                cur = 2.2 if cur == 1.0 else 1.0
            day_mult[d] = cur
    elif scenario == "structural_break":
        day_mult[20:] = 2.5
    if scenario in ("heterosked_dates", "regime_switch", "structural_break"):
        r *= np.repeat(day_mult, BARS_PER_DAY)[None, :]
    # --- внутридневная волатильность (кластеризация по барам дня)
    if scenario == "intraday_clustering":
        bar_mult = 1.0 + 1.5 * (np.arange(BARS_PER_DAY) / (BARS_PER_DAY - 1))
        r *= np.tile(bar_mult, N_DATES)[None, :]
    # --- редкие события: прыжки
    if scenario == "rare_events":
        jumps = (rng.random((N_TICKERS, total)) < 0.02) \
            * rng.normal(0.0, 4.5, (N_TICKERS, total))
        r += jumps * SIGMA * 3.0
    # --- дисбаланс групп: дрейф +/- по половине дат
    if scenario == "imbalance":
        drift = np.where(rng.random(N_DATES) < 0.5, 0.35, -0.35)
        r += np.repeat(drift, BARS_PER_DAY)[None, :] * SIGMA * 0.5
    # --- цены
    close = 100.0 * np.exp(np.cumsum(r, axis=1))
    body = np.abs(r)
    wick = body * rng.random((N_TICKERS, total)) * 0.5
    high = close * np.exp(wick)
    low = close * np.exp(-wick)
    open_ = np.empty_like(close)
    open_[:, 0] = 100.0
    open_[:, 1:] = close[:, :-1]
    # --- объём: СТРОГО независим от доходностей (поправка №2)
    log_v = np.zeros((N_TICKERS, total))
    nv = rng.normal(0.0, 1.0, (N_TICKERS, total))
    for t in range(N_TICKERS):
        v = np.empty(total)
        v[0] = nv[t, 0]
        for i in range(1, total):
            v[i] = 0.6 * v[i - 1] + np.sqrt(1 - 0.36) * nv[t, i]
        log_v[t] = v
    volume = np.exp(10.0 + 0.5 * log_v)
    if scenario == "unequal_vol":  # различие уровней объёма тикеров
        volume *= np.array([0.4, 0.7, 1.0, 1.6, 2.5])[:, None]
    if scenario == "bar_clustering":  # всплески объёма последовательными барами
        bursts = (rng.random((N_TICKERS, N_DATES)) < 0.3)
        bumps = np.repeat(bursts, BARS_PER_DAY, axis=1)
        mult = np.ones_like(volume)
        mult[bumps] = np.exp(rng.normal(1.6, 0.3, int(bumps.sum())))
        volume *= mult
    # --- пропуски данных (ТОЛЬКО данные, не генераторы)
    nan_mask = np.zeros((N_TICKERS, total), dtype=bool)
    if scenario == "missing_obs":  # 10% баров с NaN
        nan_mask = rng.random((N_TICKERS, total)) < 0.10
    if scenario == "missing_tickers":  # тикер отсутствует в ~20% дат
        d_idx = np.arange(N_DATES)
        for t in range(N_TICKERS):
            days_off = (d_idx + t) % 5 == 0
            mask = np.repeat(days_off, BARS_PER_DAY)
            nan_mask[t] = mask
    for arr in (close, high, low, open_, volume):
        arr[nan_mask] = np.nan
    return {"close": close, "high": high, "low": low, "open": open_,
            "volume": volume}


def production_features(sim: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Признаки по формулам config5 на панели симулятора.

    ret_1 = close/close.shift(1) - 1; vol_burst_3 = v / mean(v, t-3..t-1)
    (сдвиг на 1); rel_volume = v / mean(v, t-24..t-1) (сдвиг на 1);
    vol_pattern = rel_volume >= 2.0; ATR14 Wilder;
    r_atr_h6 = (close[t+6] - close[t]) / atr[t].
    """
    close = sim["close"]
    vol = sim["volume"]
    n_t, total = close.shape
    ret_1 = np.full_like(close, np.nan)
    ret_1[:, 1:] = close[:, 1:] / close[:, :-1] - 1.0
    # объёмные признаки: окна только из ПРОШЛЫХ баров (сдвиг на 1)
    v = pd.DataFrame(vol.T)
    mean3 = v.rolling(3).mean().shift(1).to_numpy().T
    mean24 = v.rolling(24).mean().shift(1).to_numpy().T
    vol_burst_3 = vol / mean3
    rel_volume = vol / mean24
    # ATR14 Wilder по тикеру
    high, low, open_ = sim["high"], sim["low"], sim["open"]
    pc = np.full_like(close, np.nan)
    pc[:, 1:] = close[:, :-1]
    tr = np.maximum(high - low, np.maximum(np.abs(high - pc),
                                           np.abs(low - pc)))
    tr_df = pd.DataFrame(tr.T)
    atr = tr_df.ewm(alpha=1.0 / ATR_PERIOD, adjust=False,
                    min_periods=ATR_PERIOD).mean().to_numpy().T
    with np.errstate(divide="ignore", invalid="ignore"):
        r_atr = np.full_like(close, np.nan)
        r_atr[:, :-HORIZON] = (close[:, HORIZON:] - close[:, :-HORIZON]) / atr[:, :-HORIZON]
    return {"ret_1": ret_1, "vol_burst_3": vol_burst_3,
            "rel_volume": rel_volume, "atr": atr, "r_atr": r_atr}


def build_observations(feat: Dict[str, np.ndarray], scenario: str
                       ) -> pd.DataFrame:
    """Наблюдения после прореживания stride=HORIZON (или stride=1 для
    overlapping: перекрывающиеся окна — зависимость между obs).

    event = r_atr >= +1.5 ATR; dn = r_atr <= -1.5; control = |r_atr| < 1.5;
    excluded = dn & ~event — НЕ контроль (production-определение).
    target sequence-семейства — бинарный объёмный шаблон vol_pattern.
    """
    stride = 1 if scenario == "overlapping" else STRIDE
    r_atr = feat["r_atr"]
    vb = feat["vol_burst_3"]
    rv = feat["rel_volume"]
    rows = []
    day, bar, tk, ev, dn, ct, x, tgt = [], [], [], [], [], [], [], []
    for t in range(N_TICKERS):
        for d in range(N_DATES):
            base = d * BARS_PER_DAY
            for b in range(0, BARS_PER_DAY - HORIZON + 1, stride):
                if b % stride:
                    continue
                i = base + b
                ra = r_atr[t, i]
                if not np.isfinite(ra):
                    continue
                xv = vb[t, i]
                if not np.isfinite(xv):
                    continue
                rvv = rv[t, i]
                e = bool(ra >= 1.5)
                dnm = bool(ra <= -1.5)
                c = bool(-1.5 < ra < 1.5)
                day.append(d)
                bar.append(i)
                tk.append(t)
                ev.append(e)
                dn.append(dnm)
                ct.append(c)
                x.append(float(xv))
                tgt.append(bool(np.isfinite(rvv) and rvv >= 2.0))
    obs = pd.DataFrame({"date": day, "bar": bar, "ticker": tk,
                        "event": ev, "dn": dn, "control": ct,
                        "x": x, "vol_pattern": tgt})
    obs["date_idx"] = obs["date"].astype(int)
    return obs


def family_masks(obs: pd.DataFrame, family: str) -> Tuple[np.ndarray, ...]:
    """Маски семейства: (event, grp, contrast, x, excluded).

    univariate: grp = None (event vs neutral control по x = vol_burst_3);
    tercile:    grp/contrast = high/low+mid контраст верхняя треть vs mid;
                контраст по x на ВАЛИДНЫХ x (как production: терцили по IS —
                в симуляции точки разбиения по всей панели — аналог IS);
    sequence:   grp/contrast = vol_pattern True/False.
    """
    ev = obs["event"].to_numpy(bool)
    dn = obs["dn"].to_numpy(bool)
    ct = obs["control"].to_numpy(bool)
    x = obs["x"].to_numpy(float)
    excluded = dn & ~ev
    if family == "univariate":
        return ev, None, ct.astype(bool), x, excluded
    if family == "tercile":
        fin = np.isfinite(x)
        q1, q2 = np.quantile(x[fin], [2 / 3, 5 / 6])  # верхняя треть vs mid
        # точки разбиения как production: 1/3 и 2/3 квантили
        q1, q2 = np.quantile(x[fin], [1 / 3, 2 / 3])
        low = fin & (x <= q1)
        mid = fin & (x > q1) & (x <= q2)
        high = fin & (x > q2)
        return ev, high, mid, x, excluded
    # sequence: бинарный объёмный всплеск
    vp = obs["vol_pattern"].to_numpy(bool)
    return ev, vp, ~vp, x, excluded


def production_gates(obs: pd.DataFrame, family: str,
                     masks: Tuple[np.ndarray, ...]) -> Tuple[bool, str]:
    """Гейт валидности симуляции = производственные условия подтверждения:
    n_event>=50, n_control>=200, >=30 календарных дат, >=10 event-дат,
    >=10 control-дат (для prop_diff-семейств control = contrast-группа).
    """
    ev, grp, contrast, x, _ = masks
    n_ev = int(ev.sum())
    n_ct = int(contrast.sum()) if contrast is not None else 0
    dates = obs["date_idx"].nunique()
    ev_dates = int(obs.loc[ev, "date_idx"].nunique()) if n_ev else 0
    ct_mask = contrast if contrast is not None else np.zeros(len(obs), bool)
    ct_dates = int(obs.loc[ct_mask, "date_idx"].nunique()) if n_ct else 0
    reasons = []
    if n_ev < MIN_EVENT:
        reasons.append(f"n_event={n_ev}<{MIN_EVENT}")
    if n_ct < MIN_CONTROL:
        reasons.append(f"n_control={n_ct}<{MIN_CONTROL}")
    if dates < MIN_DATES:
        reasons.append(f"calendar_dates={dates}<{MIN_DATES}")
    if ev_dates < MIN_EVENT_DATES:
        reasons.append(f"event_dates={ev_dates}<{MIN_EVENT_DATES}")
    if ct_dates < MIN_CONTROL_DATES:
        reasons.append(f"control_dates={ct_dates}<{MIN_CONTROL_DATES}")
    return (len(reasons) == 0), ";".join(reasons)


def estimand_state(obs: pd.DataFrame, masks: Tuple[np.ndarray, ...],
                   family: str) -> dict:
    """Contribution-функции: ТЕ ЖЕ, что в production (stats_tools).

    date_idx — общая календарная шкала панели симуляции (синхронные даты
    всех тикеров; разрезы не моделируются — сценарий подачи данных).
    """
    _, grp, contrast, x, _ = masks
    date_idx = obs["date_idx"].to_numpy(int)
    if family == "univariate":
        # Correction 07: per-ticker стандартизация отклонена экспериментом
        # (fp unequal_vol 0.0600 -> 0.0650, не решает) — estimand исходный
        st = cliff_delta_contributions(x, masks[0], contrast, date_idx)
        st["estimand"] = "cliffs_delta"
    else:
        st = prop_diff_contributions(masks[0].astype(float), grp, contrast,
                                     date_idx)
        st["estimand"] = ("prop_diff_vs_mid" if family == "tercile"
                          else "prop_diff_vs_not_pattern")
    return st


def wilson_upper_90(k: int, n: int) -> Tuple[float, float]:
    """Верхняя/нижняя граница Wilson CI для доли k/n.

    Correction 06: единая функция с production — stats_tools.wilson_ci
    (z = 1.959963985, конвенция Correction 05, под которой выполнена
    сохранённая калибровка: 0/250 -> upper 0.015133). Колонки CSV
    сохраняют имена ci90_lo/ci90_hi.
    """
    from research.pattern_discovery.stats_tools import wilson_ci
    return wilson_ci(k, n)


def _alt_inject(obs: pd.DataFrame, rng: np.random.Generator, family: str,
                effect: float) -> pd.DataFrame:
    """Инъекция альтернативы (power-ветка; калибровка — effect=0).

    univariate: сдвиг значений признака event-группы вверх (цель —
    положительный Cliff's delta масштаба effect);
    tercile/sequence: механика долей p0+effect/2 vs p0-effect/2 — часть
    event-меток группы поднимается, часть меток контраста снимается,
    ожидаемая prop_diff ~ effect.
    """
    obs = obs.copy()
    if family == "univariate":
        ev = obs["event"].to_numpy(bool)
        x = obs["x"].to_numpy(float)
        scale = float(np.nanstd(x)) or 1.0
        x[ev] = x[ev] + effect * 1.2 * scale
        obs["x"] = x
        return obs
    ev = obs["event"].to_numpy(bool)
    grp_m, contrast_m = family_masks(obs, family)[1:3]
    if grp_m is None:
        return obs
    half = effect / 2.0
    g_idx = np.where(grp_m & ~ev)[0]
    k_g = int(round(half * len(g_idx)))
    if k_g and len(g_idx):
        pick = rng.choice(g_idx, size=min(k_g, len(g_idx)), replace=False)
        obs.loc[obs.index[pick], "event"] = True
        ev = obs["event"].to_numpy(bool)
    c_idx = np.where(contrast_m & ev)[0]
    k_c = int(round(half * len(c_idx)))
    if k_c and len(c_idx):
        pick = rng.choice(c_idx, size=min(k_c, len(c_idx)), replace=False)
        obs.loc[obs.index[pick], "event"] = False
    return obs


def run_sim_once(scenario: str, s: int, family: str, effect: float,
                 B: int, perm_gate_n_ct_univariate: bool = True
                 ) -> Tuple[bool, float, float]:
    """Одна MC-симуляция ячейки -> (valid, point, p).

    valid — прошёл ли гейт данных (production-условия подтверждения);
    для POWER univariate — дополнительный гейт n_ct>=30 (фикс Correction 06:
    только univariate, т.к. vp-инъекция покрывает все наблюдения группой и
    control обнуляется; tercile/sequence control не входит в estimand).
    """
    rng = np.random.default_rng(SEED_BASE + SEED_STRIDE * s + hash0(scenario))
    sim = simulate_market(rng, scenario)
    feat = production_features(sim)
    obs = build_observations(feat, scenario)
    # Correction 07 (поправка №5): прореживание перекрывающихся окон
    # ТОТ ЖЕ, что в production (_thin_mask: stride = horizon, фаза 0 от
    # начала непрерывного блока тикера). В симуляции разрезов нет — блок
    # есть весь ряд тикера; сетка синхронная (bar = 24·d + b, 24 % 6 == 0),
    # поэтому фаза (bar % HORIZON == 0) одинакова для всех тикеров.
    # Для неперекрывающихся сценариев (stride=HORIZON) прореживание
    # идемпотентно — сохраняет все строки и сиды неизменными.
    obs = obs[obs["bar"] % HORIZON == 0].reset_index(drop=True)
    if effect > 0:
        obs = _alt_inject(obs, rng, family, effect)
    masks = family_masks(obs, family)
    ok, _ = production_gates(obs, family, masks)
    if ok and perm_gate_n_ct_univariate and family == "univariate":
        # power-специфичный гейт (фикс Correction 06): контроль должен
        # содержать >= 30 наблюдений для осмысленной дельты
        n_ct = int(masks[2].sum())
        if n_ct < 30:
            ok = False
    if not ok:
        return False, float("nan"), float("nan")
    st = estimand_state(obs, masks, family)
    if not st.get("valid"):
        return False, float("nan"), float("nan")
    perm_seed = PERM_SEED_BASE + s + PERM_SEED_STRIDE * FAMILY_INDEX[family]
    p, _ = panel_permutation_pvalue(st, B, perm_seed)
    return True, float(st["point"]), float(p)


# ------------------------------------------------------------ калибровка

def _cell_states(scenarios: List[str]) -> Dict:
    """Состояния 9*n ячеек: (scenario, family, alpha) -> dict(n, rej,
    point_sum, stage_idx, done, final_stage)."""
    cells = {}
    for sc in scenarios:
        for fam in FAMILIES:
            for a in ALPHAS:
                cells[(sc, fam, a)] = {"n": 0, "rej": 0, "point_sum": 0.0,
                                       "stage_idx": 0, "done": False,
                                       "final": ""}
    return cells


def _stage_targets(alpha: float) -> List[Tuple[str, int, int]]:
    st = [("pilot", PILOT_N, PILOT_B),
          ("extended", EXT_N, EXT_B),
          ("confirm", CONFIRM_N[alpha], CONFIRM_B)]
    return st


def cmd_calibrate(split: str, out_dir: Path,
                  families: List[str] = None,
                  scenarios: List[str] = None,
                  ck_name: str = "calibration_correction06.csv") -> int:
    """Correction 07: families/scenarios — фильтры пересимуляции
    затронутых поправками №4/№5 ячеек (None = полный сплит как в C06);
    ck_name — имя чекпоинта/результата (c07: calibration_correction07.csv).

    Протокол C06: pilot -> extended -> confirm; панель (scenario, s) —
    общая для всех ячеек; симуляции накапливаются кумулятивно по этапам;
    продолжение к следующему этапу — только при wilson_upper > 0.8*допуска;
    вердикт ячейки — по последнему выполненному этапу. Resume: строки
    чекпоинта по завершённым этапам скипаются.
    """
    families = list(FAMILIES) if families is None else list(families)
    full_scenarios = sorted(SCENARIOS)
    idx = int(split.split(":")[0])
    if scenarios is None:
        scenarios = full_scenarios[idx::2]
    else:
        scenarios = [sc for sc in full_scenarios
                     if sc in scenarios and sc in full_scenarios[idx::2]]
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / ck_name
    done_keys: Dict[Tuple[str, str, float], Dict] = {}
    if ck_path.exists():
        ck = pd.read_csv(ck_path)
        for _, r in ck.iterrows():
            done_keys.setdefault((r["scenario"], r["family"],
                                  float(r["alpha"])), {})[str(r["stage"])] = r
    print(f"сплит {idx}:2: сценарии {scenarios} "
          f"семейства {families}", flush=True)
    started = time.time()
    ck_rows = []
    for sc in scenarios:
        cells = _cell_states([sc])
        # Correction 07: в пересимуляцию попадают только затронутые
        # семейства (фикс №4/№5), остальные ячейки сохраняются из C06
        for key in list(cells):
            if key[1] not in families:
                del cells[key]
        # восстановление из чекпоинта: перенести кумулятивы последнего
        # завершённого этапа; resume-добор консервативен (invalid-счётчик
        # не сохраняется — идёт заново от восстановленного n)
        for key in list(cells):
            sc_k, fam, a = key
            stages = done_keys.get((sc_k, fam, float(a)), {})
            for st_name, st_n, _st_b in [("pilot", PILOT_N, PILOT_B),
                                         ("extended", EXT_N, EXT_B),
                                         ("confirm", CONFIRM_N[a],
                                          CONFIRM_B)]:
                if st_name not in stages:
                    continue
                row = stages[st_name]
                cells[key]["n"] = int(row["n"])
                cells[key]["rej"] = int(row["rej"])
                cells[key]["point_sum"] = float(row["mean_effect"]) \
                    * int(row["n"])
                cells[key]["stage_idx"] = {"pilot": 0, "extended": 1,
                                           "confirm": 2}[st_name]
                cells[key]["s_start"] = int(row["n"])
                cells[key]["final"] = st_name
                hi = float(row["ci90_hi"])
                if st_name == "confirm" or hi <= 0.8 * TOLERANCE[a]:
                    cells[key]["done"] = True
        max_n = max(CONFIRM_N.values())
        for s in range(max_n):
            # панель и obs считаются ЛЕНИВО: только если хоть одна ячейка
            # ещё требует симуляций на этом s
            if all(c["done"] for c in cells.values()):
                break
            rng = np.random.default_rng(SEED_BASE + SEED_STRIDE * s
                                        + hash0(sc))
            sim = simulate_market(rng, sc)
            feat = production_features(sim)
            obs = build_observations(feat, sc)
            # Correction 07 (поправка №5): production-прореживание
            # (stride=horizon, фаза 0 от начала блока тикера) единообразно
            # во всех путях MC; для неперекрывающихся сценариев
            # идемпотентно (byte-проверено на iid/tercile pilot@0.05)
            obs = obs[obs["bar"] % HORIZON == 0].reset_index(drop=True)
            for fam in families:
                a_list = [a for a in ALPHAS
                          if not cells[(sc, fam, a)]["done"]
                          and s >= cells[(sc, fam, a)].get("s_start", 0)
                          and s < _stage_targets(a)[cells[(sc, fam, a)]
                                                   ["stage_idx"]][1]]
                if not a_list:
                    continue
                masks = family_masks(obs, fam)
                ok, gate_reason = production_gates(obs, fam, masks)
                for a in a_list:
                    cell = cells[(sc, fam, a)]
                    st_t = _stage_targets(a)[cell["stage_idx"]]
                    st_name, st_n, st_B = st_t
                    if not ok:
                        cell["n_total"] = cell.get("n_total", 0) + 1
                        continue
                    st = estimand_state(obs, masks, fam)
                    if not st.get("valid"):
                        cell["n_total"] = cell.get("n_total", 0) + 1
                        continue
                    perm_seed = PERM_SEED_BASE + s \
                        + PERM_SEED_STRIDE * FAMILY_INDEX[fam]
                    p, _ = panel_permutation_pvalue(st, st_B, perm_seed)
                    cell["n"] += 1
                    cell["point_sum"] += float(st["point"])
                    if np.isfinite(p) and p < a:
                        cell["rej"] += 1
            # завершение этапов: ячейки, достигшие N текущего этапа
            for fam in families:
                for a in ALPHAS:
                    cell = cells[(sc, fam, a)]
                    if cell["done"]:
                        continue
                    st_t = _stage_targets(a)[cell["stage_idx"]]
                    st_name, st_n, st_B = st_t
                    # этап завершён, когда (валидных + невалидных) >= N этапа
                    total_sim = cell["n"] + cell.get("n_total", 0)
                    if total_sim < st_n:
                        continue
                    lo, hi = wilson_upper_90(cell["rej"], cell["n"])
                    fp = cell["rej"] / cell["n"] if cell["n"] else float("nan")
                    tol = TOLERANCE[a]
                    verdict = "PASS" if hi <= tol else "FAIL"
                    mean_eff = cell["point_sum"] / cell["n"] if cell["n"] \
                        else float("nan")
                    print(f"  [{st_name}] {sc:20s} {fam:11s} a={a:.2f} "
                          f"{cell['rej']}/{cell['n']}  fp={fp:.4f} "
                          f"upper={hi:.4f} tol={tol:.3f} {verdict}",
                          flush=True)
                    ck_rows.append({
                        "scenario": sc, "family": fam, "alpha": a,
                        "stage": st_name, "n": cell["n"], "rej": cell["rej"],
                        "fp": round(fp, 6), "ci90_lo": round(lo, 6),
                        "ci90_hi": round(hi, 6), "tol": tol,
                        "mean_effect": round(mean_eff, 6), "B": st_B,
                        "ord": cell["stage_idx"]})
                    cell["final"] = st_name
                    if st_name == "confirm":
                        cell["done"] = True
                    elif hi <= 0.8 * tol:
                        # досрочный PASS: следующий этап не требуется
                        cell["done"] = True
                    else:
                        cell["stage_idx"] += 1
            # периодический чекпоинт после каждого сценария (вне петли s)
        # --- чекпоинт сценария
        if ck_rows:
            df_rows = pd.DataFrame(ck_rows)
            if ck_path.exists():
                old = pd.read_csv(ck_path)
                df_rows = pd.concat([old, df_rows], ignore_index=True)
            df_rows.to_csv(ck_path, index=False,
                           float_format="%.10g", lineterminator="\n")
            ck_rows = []
        print(f"  сценарий {sc}: {time.time() - started:.0f}s elapsed",
              flush=True)
    return 0


# ------------------------------------------------------ family-level FDR

FDR_CONFIGS = [
    ("all_null_indep", 1.0, 0.0),
    ("all_null_rho05", 1.0, 0.5),
    ("all_null_rho09", 1.0, 0.9),
    ("pct10_alt_indep", 0.9, 0.0),
    ("pct10_alt_rho09", 0.9, 0.9),
    ("updown_pairs_null", 1.0, None),
    ("overlap_blocks_null", 1.0, None),
]


def _fdr_family_once(cfg: str, pi0: float, rho, m: int, alpha: float,
                     rng: np.random.Generator) -> Tuple[float, float]:
    """Одна симуляция семейства m гипотез -> V/R по BY/BH:
    (V_BY, V_BH, R_BY, R_BH): V — число ЛОЖНЫХ отвержений (среди
    null-гипотез), R — все отвержения. Идеальные up/down-пары —
    статистики с противоположными знаками; блоки общих статистик —
    группы из 5 гипотез с ОДНОЙ базовой p (аналог перекрывающихся
    горизонтов)."""
    n_alt = int(round((1.0 - pi0) * m))
    alt_idx = np.array([], dtype=int)
    if cfg.startswith("updown"):      # пары (up_i, down_i) с p_up = p_dn
        p_base = rng.random(m // 2)
        p = np.concatenate([p_base, p_base])
        rng.shuffle(p)
    elif cfg.startswith("overlap"):   # блоки: 5 гипотез делят одну p
        nb = m // 5
        p_block = rng.random(nb)
        p = np.repeat(p_block, 5)
    else:                             # эквикорреляция через общий фактор
        if rho is None:
            rho = 0.0
        f = rng.normal(0.0, 1.0, m)
        u = rng.normal(0.0, 1.0, m)
        z = np.sqrt(rho) * f + np.sqrt(1 - rho) * u
        p = 2.0 * _sf_normal_abs(z)
    if n_alt:                          # альтернативы: маленькие p
        alt_idx = rng.choice(m, n_alt, replace=False)
        p[alt_idx] = rng.random(n_alt) * 0.02
    is_null = np.ones(m, dtype=bool)
    is_null[alt_idx] = False
    q_by = np.asarray(benjamini_yekutieli(p))
    q_bh = np.asarray(bh_strict(list(p)))
    rej_by = np.isfinite(q_by) & (q_by < alpha)
    rej_bh = np.isfinite(q_bh) & (q_bh < alpha)
    # V — ложные отвержения: только среди null-гипотез (отвержение
    # истинной альтернативы не входит в FDR)
    v_by = int(np.sum(rej_by & is_null))
    v_bh = int(np.sum(rej_bh & is_null))
    return float(v_by), float(v_bh), float(rej_by.sum()), float(rej_bh.sum())


def _sf_normal_abs(z: np.ndarray) -> np.ndarray:
    import math
    return np.array([math.erfc(abs(v) / np.sqrt(2.0)) for v in z])


def cmd_fdr(out_dir: Path, sims: int = 1500, m: int = 200,
            alpha: float = 0.05) -> int:
    """Family-level MC: эмпирический FDR BY/BH + Wilson 90% CI; гейт:
    верхний CI эмпирического FDR BY <= 0.05 во всех конфигурациях (ТЗ §4)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for cfg, pi0, rho in FDR_CONFIGS:
        v_by_sum = v_bh_sum = r_by_sum = r_bh_sum = 0
        fdr_num_by = fdr_num_bh = 0
        for s in range(sims):
            rng = np.random.default_rng(900000 + s + hash0(cfg))
            v_by, v_bh, r_by, r_bh = _fdr_family_once(cfg, pi0, rho, m,
                                                      alpha, rng)
            r_by_sum += r_by
            r_bh_sum += r_bh
            # эмпирический FDR = E[V/R | R>0] (отвержения альтернатив
            # не считаются ложными)
            if r_by:
                fdr_num_by += v_by / r_by
            if r_bh:
                fdr_num_bh += v_bh / r_bh
        fdr_by = fdr_num_by / sims
        fdr_bh = fdr_num_bh / sims
        lo, hi = wilson_upper_90(int(round(fdr_by * sims)), sims)
        mean_R_by = r_by_sum / sims
        rows.append({"config": cfg, "m": m, "pi0": pi0, "alpha": alpha,
                     "fdr_BY": round(fdr_by, 5),
                     "fdr_BY_ci90_hi": round(hi, 5),
                     "fdr_BH": round(fdr_bh, 5),
                     "mean_R_BY": round(mean_R_by, 2), "sims": sims,
                     "BY_gate_pass": bool(hi <= 0.05)})
        print(f"  [fdr] {cfg:22s} BY={fdr_by:.5f} hi={hi:.5f} "
              f"BH={fdr_bh:.5f} pass={hi <= 0.05}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fdr_family_correction06.csv", index=False,
              float_format="%.10g", lineterminator="\n")
    all_pass = bool(df["BY_gate_pass"].all())
    print(f"FDR family MC: {df['BY_gate_pass'].sum()}/{len(df)} PASS "
          f"(гейт BY upper <= 0.05)", flush=True)
    return 0


# --------------------------------------------------------- perm study

PERM_SCENARIOS = ["iid", "ar1_09", "overlapping", "rare_events",
                  "regime_switch", "factor"]


def _runs_z(obs: pd.DataFrame) -> float:
    """Средний по датам z статистики серий меток (кластеризация меток
    внутри дат на stride-прореженных панелях)."""
    zs = []
    ev = obs["event"].to_numpy(bool)
    d = obs["date_idx"].to_numpy(int)
    for date in np.unique(d):
        seq = ev[d == date].astype(int)
        n1 = int(seq.sum())
        n0 = len(seq) - n1
        if n1 < 2 or n0 < 2:
            continue
        runs = 1 + int((seq[1:] != seq[:-1]).sum())
        mu = 2.0 * n1 * n0 / len(seq) + 1.0
        var = 2.0 * n1 * n0 * (2.0 * n1 * n0 - len(seq)) \
            / (len(seq) ** 2 * (len(seq) - 1.0))
        if var > 0:
            zs.append((runs - mu) / np.sqrt(var))
    return float(np.mean(zs)) if zs else float("nan")


def cmd_perm(out_dir: Path, sims: int = 300, B: int = 400) -> int:
    """Диагностика обменяемости (ТЗ §2): перестановочный p vs наивный
    Mann-Whitney p на ОДНИХ панелях; runs_z измеряет кластеризацию меток."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sc in PERM_SCENARIOS:
        n_rej_perm_05 = n_rej_mw_05 = n_rej_perm_01 = n_rej_mw_01 = 0
        z_sum, z_n = 0.0, 0
        n_valid = 0
        for s in range(sims):
            rng = np.random.default_rng(SEED_BASE + SEED_STRIDE * s
                                        + hash0(sc))
            sim = simulate_market(rng, sc)
            feat = production_features(sim)
            obs = build_observations(feat, sc)
            masks = family_masks(obs, "univariate")
            # диагностическая проверка p-value: production-гейты данных НЕ
            # применяются (в past perm-study ar1_09 был валиден: sims=300);
            # отсекается только невалидный estimand
            st = estimand_state(obs, masks, "univariate")
            if not st.get("valid"):
                continue
            n_valid += 1
            z = _runs_z(obs)
            if np.isfinite(z):
                z_sum += z
                z_n += 1
            p_perm, _ = panel_permutation_pvalue(st, B,
                                                 PERM_SEED_BASE + s)
            x = obs["x"].to_numpy(float)
            ev, ct = masks[0], masks[2]
            _, p_mw = mann_whitney_u(x[ev], x[ct])
            if np.isfinite(p_perm):
                if p_perm < 0.05:
                    n_rej_perm_05 += 1
                if p_perm < 0.01:
                    n_rej_perm_01 += 1
            if np.isfinite(p_mw):
                if p_mw < 0.05:
                    n_rej_mw_05 += 1
                if p_mw < 0.01:
                    n_rej_mw_01 += 1
        rows.append({"scenario": sc, "sims": n_valid,
                     "fp_perm_05": n_rej_perm_05 / max(n_valid, 1),
                     "fp_naive_05": n_rej_mw_05 / max(n_valid, 1),
                     "fp_perm_01": n_rej_perm_01 / max(n_valid, 1),
                     "fp_naive_01": n_rej_mw_01 / max(n_valid, 1),
                     "mean_runs_z": round(z_sum / z_n, 6) if z_n else ""})
        print(f"  [perm] {sc:20s} sims={n_valid} "
              f"fp_perm={rows[-1]['fp_perm_05']:.3f} "
              f"fp_naive={rows[-1]['fp_naive_05']:.3f} "
              f"runs_z={rows[-1]['mean_runs_z']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "permutation_study_correction06.csv", index=False,
              float_format="%.10g", lineterminator="\n")
    return 0


# ------------------------------------------------------------- power

POWER_DATES = [30, 40, 60, 90, 120, 180]
POWER_EFFECTS = [0.05, 0.10, 0.20, 0.30, 0.50]
POWER_SIMS = 400
POWER_B = 1000


def cmd_power(out_dir: Path) -> int:
    """Power/MDE трёх семейств estimand'ов (ТЗ §7).

    power = доля отвержений p < 0.05 при ИСТИННОЙ альтернативе (инъекция
    эффекта); meas — средний измеренный эффект по валидным симуляциям.
    Гейт n_ct>=30 — ТОЛЬКО для univariate (фикс Correction 06).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for fam in FAMILIES:
        for D in POWER_DATES:
            for eff in POWER_EFFECTS:
                global N_DATES
                old_d = N_DATES
                N_DATES = D
                try:
                    n_rej = n_valid = 0
                    pt_sum = 0.0
                    for s in range(POWER_SIMS):
                        ok, pt, p = run_sim_once(fam, s, fam, eff, POWER_B)
                        if not ok:
                            continue
                        n_valid += 1
                        pt_sum += abs(pt)
                        if np.isfinite(p) and p < 0.05:
                            n_rej += 1
                finally:
                    N_DATES = old_d
                power = n_rej / n_valid if n_valid else float("nan")
                meas = pt_sum / n_valid if n_valid else float("nan")
                print(f"  POW {fam:11s} D={D:4d} eff={eff:.2f} "
                      f"meas={meas:.4f} power={power:.3f} n={n_valid}",
                      flush=True)
                rows.append({"family": fam, "n_dates": D, "effect": eff,
                             "measured": round(meas, 4), "power": power,
                             "n_valid": n_valid, "sims": POWER_SIMS,
                             "B": POWER_B})
                # промежуточный чекпоинт (процесс может умереть при обрыве)
                pd.DataFrame(rows).to_csv(
                    out_dir / "power_analysis_correction06.csv", index=False,
                    float_format="%.10g", lineterminator="\n")
    # MDE: минимальный эффект сетки с power >= 0.8 на каждую D
    mde_rows = []
    for fam in FAMILIES:
        frows = [r for r in rows if r["family"] == fam]
        for D in POWER_DATES:
            drows = sorted([r for r in frows if r["n_dates"] == D],
                           key=lambda r: r["effect"])
            mde = next((r["effect"] for r in drows
                        if r["power"] >= 0.8), None)
            mde_rows.append({"family": fam, "n_dates": D,
                             "mde": mde if mde is not None else ">0.50"})
    pd.DataFrame(mde_rows).to_csv(
        out_dir / "power_mde_correction06.csv", index=False,
        float_format="%.10g", lineterminator="\n")
    print("power/MDE ГОТОВО", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Stage 5 Correction 06: MC-валидация вывода (RESEARCH ONLY)")
    sub = p.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("calibrate", help="калибровка 171 ячейки")
    pc.add_argument("--split", required=True, help="0:2 или 1:2")
    pc.add_argument("--out-dir", required=True)
    # Correction 07: пересимуляция затронутых поправками №4/№5 ячеек
    pc.add_argument("--families", default=None,
                    help="фильтр семейств, напр. univariate")
    pc.add_argument("--scenarios", default=None,
                    help="фильтр сценариев через запятую")
    pc.add_argument("--checkpoint", default="calibration_correction06.csv")
    pf = sub.add_parser("fdr", help="family-level FDR MC")
    pf.add_argument("--out-dir", required=True)
    pf.add_argument("--sims", type=int, default=1500)
    pp = sub.add_parser("perm", help="диагностика обменяемости")
    pp.add_argument("--out-dir", required=True)
    pp.add_argument("--sims", type=int, default=300)
    pw = sub.add_parser("power", help="power/MDE трёх семейств")
    pw.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.cmd == "calibrate":
        fams = args.families.split(",") if args.families else None
        scs = args.scenarios.split(",") if args.scenarios else None
        return cmd_calibrate(args.split, out_dir, families=fams,
                             scenarios=scs, ck_name=args.checkpoint)
    if args.cmd == "fdr":
        return cmd_fdr(out_dir, sims=args.sims)
    if args.cmd == "perm":
        return cmd_perm(out_dir, sims=args.sims)
    if args.cmd == "power":
        return cmd_power(out_dir)
    return 2


if __name__ == "__main__":
    sys.exit(main())
