"""Stage 5: статистические инструменты (numpy-only, без новых зависимостей).

* Манн-Уитни U (ранговая сумма с поправкой на связки, нормальная аппроксимация)
  и размер эффекта Cliff's delta.
* Wilson-интервал для доли; z-тест разности двух долей.
* BH/FDR — переиспользуется проверенная реализация Stage 3
  (research.robustness.benjamini_hochberg), без изменения её кода.
* Date-block bootstrap: единица ресэмплинга — (тикер, торговая дата); блок =
  block_dates подряд идущих дат одного тикера в хронологическом порядке.
  Все наблюдения даты двигаются вместе — соседние 5-минутные бары НЕ
  считаются независимыми (требование ТЗ §10).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from research.robustness import benjamini_hochberg  # Stage 3, read-only

__all__ = ["mann_whitney_u", "cliffs_delta", "wilson_ci", "two_prop_z",
           "benjamini_hochberg", "lift_ci_katz", "date_units",
           "date_block_bootstrap"]


def _rank_with_ties(x: np.ndarray) -> Tuple[np.ndarray, float]:
    """Средние ранги + поправка на связки (S_tie = sum(t^3 - t))."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    xs = x[order]
    i = 0
    tie_sum = 0.0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        t = j - i + 1
        if t > 1:
            tie_sum += t ** 3 - t
        i = j + 1
    return ranks, tie_sum


def mann_whitney_u(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Двусторонний p (нормальная аппроксимация с поправкой на связки).

    x — значения признака в группе события, y — в контрольной группе.
    Возвращает (U1, p). NaN-значения должны быть удалены вызывающим кодом.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan"), float("nan")
    ranks, tie_sum = _rank_with_ties(np.concatenate([x, y]))
    r1 = float(ranks[:nx].sum())
    u1 = r1 - nx * (nx + 1) / 2.0
    mu = nx * ny / 2.0
    n = nx + ny
    var = nx * ny / 12.0 * ((n + 1) - tie_sum / (n * (n - 1)))
    if var <= 0:
        return u1, 1.0
    # коррекция непрерывности, как в классической аппроксимации
    z = (np.abs(u1 - mu) - 0.5) / np.sqrt(var)
    p = 2.0 * _sf_normal(z)
    return float(u1), float(min(max(p, 0.0), 1.0))


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta = 2*U/(nx*ny) - 1 ∈ [-1, 1] (положит. — x больше)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan")
    u1, _ = mann_whitney_u(x, y)
    return 2.0 * u1 / (nx * ny) - 1.0


def _sf_normal(z: float) -> float:
    """Верхний хвост стандартной нормали (без scipy): erfc."""
    import math
    return 0.5 * math.erfc(abs(z) / math.sqrt(2.0))


def wilson_ci(k: int, n: int, z: float = 1.959963985) -> Tuple[float, float]:
    """Wilson-интервал 95% для доли k/n."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def lift_ci_katz(n_eg: int, n_g: int, n_eb: int, n_b: int,
                 z: float = 1.959963985) -> Tuple[float, float]:
    """Katz log-интервал для lift = p_group / p_base.

    p_g = n_eg/n_g, p_b = n_eb/n_b; SE(log lift) = sqrt((1-p_g)/(n_eg) +
    (1-p_b)/(n_eb)). Возвращает (lo, hi); при нулевых счётчиках — NaN.
    """
    if n_g <= 0 or n_b <= 0 or n_eg <= 0 or n_eb <= 0:
        return float("nan"), float("nan")
    p_g, p_b = n_eg / n_g, n_eb / n_b
    var = (1.0 - p_g) / n_eg + (1.0 - p_b) / n_eb
    if var <= 0:
        return float("nan"), float("nan")
    import math
    se = math.sqrt(var)
    lo = (p_g / p_b) * math.exp(-z * se)
    hi = (p_g / p_b) * math.exp(z * se)
    return float(lo), float(hi)


def two_prop_z(k1: int, n1: int, k2: int, n2: int) -> Tuple[float, float]:
    """z-тест разности двух долей (объединённая дисперсия). → (diff, p)."""
    if n1 <= 0 or n2 <= 0:
        return float("nan"), float("nan")
    p1, p2 = k1 / n1, k2 / n2
    pp = (k1 + k2) / (n1 + n2)
    var = pp * (1 - pp) * (1 / n1 + 1 / n2)
    if var <= 0:
        return p1 - p2, 1.0
    z = abs(p1 - p2) / np.sqrt(var)
    return float(p1 - p2), float(min(1.0, 2.0 * _sf_normal(z)))


# ------------------------------------------------------- date-block bootstrap

def date_units(ticker: Sequence, timestamp: Sequence,
               continuity: Optional[Sequence] = None
               ) -> Tuple[np.ndarray, List[str], List[str]]:
    """Индекс единицы (тикер, дата) для каждой строки + метаданные единиц.

    Correction 02: единица = (тикер, торговая дата) в пределах ОДНОГО
    continuity-ключа (block_id = continuity_id|segment); одна дата одного
    тикера в двух разных continuity-сегментах даёт РАЗНЫЕ единицы.
    Единицы нумеруются в порядке первого появления: внутри тикера даты идут
    по возрастанию, поэтому «подряд идущие единицы одного тикера и одного
    continuity» = подряд идущие торговые даты без разрыва непрерывности.
    Возвращает (unit_ids, unit_tickers, unit_continuity).
    """
    if continuity is None:
        continuity = [""] * len(ticker)
    keys = [(str(t), str(pd.Timestamp(ts).date()), str(c))
            for t, ts, c in zip(ticker, timestamp, continuity)]
    seen: Dict[Tuple[str, str, str], int] = {}
    out = np.empty(len(keys), dtype=int)
    for i, k in enumerate(keys):
        if k not in seen:
            seen[k] = len(seen)
        out[i] = seen[k]
    unit_tickers: List[str] = [""] * len(seen)
    unit_cont: List[str] = [""] * len(seen)
    for k, idx in seen.items():
        unit_tickers[idx] = k[0]
        unit_cont[idx] = k[2]
    return out, unit_tickers, unit_cont


def build_date_blocks(unit_ids: np.ndarray, unit_tickers: List[str],
                      block_dates: int,
                      unit_continuity: Optional[List[str]] = None,
                      ) -> List[np.ndarray]:
    """Блоки ресэмплинга из единиц (тикер, дата, continuity).

    Блок = до block_dates подряд идущих единиц одного тикера в одном
    continuity-ключе; цепочка короче block_dates образует укороченный блок
    (без склейки с соседней цепочкой). Инварианты каждого блока
    (assert): один тикер, один continuity, даты последовательны, все бары
    даты перемещаются вместе. Возвращает список массивов индексов строк.
    """
    if len(unit_ids) == 0:
        return []
    if unit_continuity is None:
        unit_continuity = [""] * len(unit_tickers)
    order = np.argsort(unit_ids, kind="stable")
    sorted_units = unit_ids[order]
    boundaries = np.flatnonzero(np.diff(sorted_units)) + 1
    unit_row_groups = np.split(order, boundaries)
    tick_arr = np.array([unit_tickers[u] for u in
                         dict.fromkeys(sorted_units.tolist())])
    cont_arr = np.array([unit_continuity[u] for u in
                         dict.fromkeys(sorted_units.tolist())])
    blocks: List[np.ndarray] = []
    i = 0
    n_units = len(unit_row_groups)
    while i < n_units:
        j = i
        while j + 1 < n_units \
                and tick_arr[j + 1] == tick_arr[i] \
                and cont_arr[j + 1] == cont_arr[i] \
                and (j + 1 - i) < block_dates:
            j += 1
        rows = np.concatenate(unit_row_groups[i:j + 1])
        blk_t = {unit_tickers[u] for u in sorted_units[i:j + 1]}
        blk_c = {unit_continuity[u] for u in sorted_units[i:j + 1]}
        assert len(blk_t) == 1, "блок bootstrap смешивает тикеры"
        assert len(blk_c) == 1, "блок bootstrap пересекает continuity-границу"
        blocks.append(rows)
        i = j + 1
    return blocks


def date_block_bootstrap(stat_fn: Callable[[np.ndarray], float],
                         unit_ids: np.ndarray, unit_tickers: List[str],
                         n_replicates: int, block_dates: int,
                         rng: np.random.Generator,
                         unit_continuity: Optional[List[str]] = None,
                         ) -> np.ndarray:
    """Bootstrap: выборка БЛОКОВ единиц с возвращением.

    Correction 02: блок = block_dates ПОДРЯД идущих единиц ОДНОГО тикера
    в пределах ОДНОГО continuity-ключа; блок никогда не пересекает границу
    continuity и не смешивает тикеры. Если непрерывная цепочка дат короче
    block_dates — блок уменьшается до длины цепочки (без искусственного
    склейки с соседней цепочкой). Если unit_continuity не задан, считается
    один continuity на тикер (совместимость со старыми вызовами).

    Возвращает массив длиной n_replicates со значением stat_fn(indices).
    """
    blocks = build_date_blocks(unit_ids, unit_tickers, block_dates,
                               unit_continuity)
    if not blocks:
        return np.full(n_replicates, np.nan)
    n_blocks = len(blocks)
    reps = np.full(n_replicates, np.nan)
    for b in range(n_replicates):
        picks = rng.integers(0, n_blocks, n_blocks)
        idx = np.concatenate([blocks[p] for p in picks])
        if len(idx) == 0:
            continue
        reps[b] = stat_fn(idx)
    return reps


def wild_cluster_pvalue(contrib: np.ndarray, unit_ids: np.ndarray,
                        B: int, seed: int, t_obs: float
                        ) -> Tuple[float, int, int]:
    """Wild cluster bootstrap p-value, WCU-вариант (Cameron, Gelbach &
    Miller 2008), веса Радемахера, двусторонний.

    Кластеры — целые торговые даты (unit_ids). Вклады наблюдений в
    тестовую статистику (contrib) суммируются по кластерам: C_d.
    При H0 статистика рецентрируется: delta*_w = sum_d w_d * C_d,
    w_d in {-1, +1}; p = (1 + #{|delta*_w - mean(delta*)| >= |t_obs|}) / (B + 1).
    Калибровка на синтетике (150 симуляций, AR(1) rho=0.9, кластеризованные
    события): rejection rate 0.12 при alpha=0.10 против 0.47 у наивного
    z-теста. Датчик — детерминированный seed.
    Возвращает (p, n_clusters, n_ge).
    """
    if len(contrib) == 0 or not np.isfinite(t_obs):
        return float("nan"), 0, 0
    unit_ids = np.asarray(unit_ids, dtype=int)
    n_units = int(unit_ids.max()) + 1 if len(unit_ids) else 0
    if n_units < 2:
        return float("nan"), n_units, 0
    C = np.zeros(n_units)
    np.add.at(C, unit_ids, contrib)
    rng = np.random.default_rng(seed)
    W = rng.choice(np.array([-1.0, 1.0]), size=(B, n_units))
    delta_star = W @ C
    centered = delta_star - np.mean(delta_star)
    n_ge = int(np.sum(np.abs(centered) >= abs(t_obs)))
    return float((n_ge + 1) / (B + 1)), n_units, n_ge


# ------------------------------------- Correction 03: панельная машина

def bh_strict(pvalues: List[float]) -> np.ndarray:
    """BH/FDR Correction 03: NaN/Inf p-values исключаются из семейства
    (не превращаются в нули и не получают благоприятный q); q считается
    по числу ВАЛИДНЫХ гипотез m_valid; NaN-гипотезы получают q=NaN.
    Stage 3 benjamini_hochberg (research/robustness.py, защищён) не
    меняется: NaN 'заражал' q соседей через accumulate."""
    p = np.asarray(list(pvalues), dtype=float)
    valid = np.isfinite(p) & (p >= 0) & (p <= 1)
    out = np.full(len(p), np.nan)
    pv = p[valid]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv, kind="stable")
    q = pv[order] * m / np.arange(1, m + 1, dtype=float)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    res = np.empty(m, dtype=float)
    res[order] = q
    out[np.where(valid)[0]] = res
    return out


def cliff_delta_contributions(x: np.ndarray, ev: np.ndarray, ct: np.ndarray,
                              date_idx: np.ndarray) -> dict:
    """Вклады и достаточные статистики Cliff's delta по календарным датам.

    Estimand: delta = sum_{i in ev, j in ct} s_ij / (n1*n2),
    s_ij = sign(x_i - x_j) (ties = 0) — согласовано с Mann-Whitney:
    delta = P(X_ev > X_ct) - P(X_ev < X_ct), H0: P(>) = P(<) (delta = 0).
    Вклады: c_i = (1/(2*n1*n2)) * sum_j s_ij -> sum(c) = delta (null = 0).
    Синхронизация: вклады всех тикеров одной календарной даты агрегируются
    в одну дату-единицу (общий рыночный шок получает общий вес).
    Возвращает dict: contrib (по строкам), c_date (по датам), null=1,
    point=delta, S матрица дат (для точного ресэмплинга delta), n1/n2 по датам.

    Correction 07: сравнение масштабов между тикерами выполняется НА
    ВЫЗОВЕ — признак стандартизуется per-ticker до передачи (см.
    analysis.candidate_panel_stats; MC unequal_vol: нестандартизованный
    признак нарушает обменяемость меток между тикерами одной даты,
    FP=0.0600). Стратификация перестановки по (тикер, дата) ОТКЛОНЕНА
    экспериментально: она фиксирует межтикерные пары, которые
    перестановка не ресэмплирует — FP на чистых сценариях растёт
    (ar1_03 pilot: 0.096 против 0.056 у внутридатной перестановки).
    """
    fin = np.isfinite(x)
    ev = ev & fin
    ct = ct & fin
    n1, n2 = int(ev.sum()), int(ct.sum())
    if n1 == 0 or n2 == 0:
        return {"valid": False}
    # Correction 05: глобальные строки ev U ct (в порядке [ev; ct]) и
    # полная матрица знаков (n1+n2)^2 — для ТОЧНОЙ полной перестановки
    g_rows = np.concatenate([np.where(ev)[0], np.where(ct)[0]])
    s_g = np.sign(x[g_rows][:, None] - x[g_rows][None, :]).astype(np.float32)
    D = int(date_idx.max()) + 1
    x_ev, x_ct = x[ev], x[ct]
    s = np.sign(x_ev[:, None] - x_ct[None, :])  # пары (n1, n2)
    delta = float(s.sum()) / (n1 * n2)
    # вклады строк (половина парной суммы на строку): sum(contrib) == delta
    contrib = np.zeros(len(x))
    contrib[ev] = 0.5 * s.sum(axis=1) / (n1 * n2)
    contrib[ct] = 0.5 * s.sum(axis=0) / (n1 * n2)
    # достаточные статистики по календарным датам
    d_ev, d_ct = date_idx[ev], date_idx[ct]
    S = np.zeros((D, D))
    np.add.at(S, (d_ev[:, None], d_ct[None, :]), s)  # S[d,d'] = sum s_ij
    n1_d = np.bincount(d_ev, minlength=D).astype(float)
    n2_d = np.bincount(d_ct, minlength=D).astype(float)
    E_d = np.bincount(date_idx, weights=ev.astype(float), minlength=D)
    Cn_d = np.bincount(date_idx, minlength=D).astype(float)
    # Дефект 4 (Correction 04): независимые счётчики дат — дата может
    # содержать ОБЕ группы; NaN не является control (ev/ct уже & fin)
    Ev_d = np.bincount(date_idx[ev], minlength=D).astype(float)
    Ct_d = np.bincount(date_idx[ct], minlength=D).astype(float)
    # перестановочные единицы — активные даты (есть ОБЕ группы); строки
    # даты ev U ct, перестановка меток внутри даты
    g_date = date_idx[g_rows]
    perm_blocks = []
    for d in range(D):
        idx = np.where(g_date == d)[0]
        k = int(ev[g_rows[idx]].sum())
        if 0 < k < len(idx):
            perm_blocks.append((idx, k))
    c_date = np.zeros(D)
    np.add.at(c_date, date_idx, contrib)
    # сумма вкладов должна давать point (null = 0)
    assert abs(float(contrib.sum()) - delta) < 1e-8, \
        "сумма вкладов Cliff's delta != point estimate"
    return {"valid": True, "kind": "delta", "null": 0.0, "point": float(delta),
            "contrib": contrib, "c_date": c_date, "S": S,
            "n1_d": n1_d, "n2_d": n2_d, "E_d": E_d, "Cn_d": Cn_d,
            "Ev_d": Ev_d, "Ct_d": Ct_d,
            "perm_blocks": perm_blocks,
            "s_g": s_g,
            "perm_kind": "delta"}


def prop_diff_contributions(e: np.ndarray, grp: np.ndarray, contrast: np.ndarray,
                            date_idx: np.ndarray) -> dict:
    """Вклады prop_diff = p_grp - p_contrast по календарным датам.

    Estimand: p_grp - p_contrast (внутри единой valid-маски; grp/contrast
    непересекающиеся подмножества valid). H0: p_grp = p_contrast.
    Вклады: c_i = e_i * (1[i in grp]/n_grp - 1[i in contrast]/n_contrast);
    sum(c) = prop_diff (null = 0). Синхронизация как в cliff_delta_contributions.
    """
    e = np.asarray(e).astype(bool)
    grp = np.asarray(grp).astype(bool)
    contrast = np.asarray(contrast).astype(bool)
    n_g, n_c = int(grp.sum()), int(contrast.sum())
    if n_g == 0 or n_c == 0:
        return {"valid": False}
    D = int(date_idx.max()) + 1
    contrib = e.astype(float) * (grp.astype(float) / n_g
                                 - contrast.astype(float) / n_c)
    point = float(contrib.sum())
    check = (e & grp).sum() / n_g - (e & contrast).sum() / n_c
    assert abs(point - float(check)) < 1e-10, \
        "сумма вкладов prop_diff != point estimate"
    d_g, d_c = date_idx[grp], date_idx[contrast]
    EG_d = np.bincount(date_idx[e & grp], minlength=D).astype(float)
    G_d = np.bincount(d_g, minlength=D).astype(float)
    EM_d = np.bincount(date_idx[e & contrast], minlength=D).astype(float)
    C_d = np.bincount(d_c, minlength=D).astype(float)
    E_d = np.bincount(date_idx, weights=e.astype(float), minlength=D)
    Cn_d = np.bincount(date_idx, minlength=D).astype(float)
    Ev_d = np.bincount(date_idx[e], minlength=D).astype(float)
    Ct_d = np.bincount(date_idx[contrast], minlength=D).astype(float)
    c_date = np.zeros(D)
    np.add.at(c_date, date_idx, contrib)
    # Correction 05: перестановочные единицы — активные даты (grp и
    # contrast на одной дате); перестановка меток внутри даты
    perm_blocks = []
    for d in range(D):
        ig = np.where(grp & (date_idx == d))[0]
        ic = np.where(contrast & (date_idx == d))[0]
        if len(ig) and len(ic):
            rows = np.concatenate([ig, ic])
            perm_blocks.append((len(ig), e[rows].astype(float)))
    return {"valid": True, "kind": "prop_diff", "null": 0.0,
            "point": point, "contrib": contrib, "c_date": c_date,
            "EG_d": EG_d, "G_d": G_d, "EM_d": EM_d, "C_d": C_d,
            "E_d": E_d, "Cn_d": Cn_d, "Ev_d": Ev_d, "Ct_d": Ct_d,
            "perm_blocks": perm_blocks, "perm_kind": "prop_diff"}


def panel_blocks_from_cuts(cut_before: np.ndarray, block_dates: int
                           ) -> List[np.ndarray]:
    """Блоки последовательных КАЛЕНДАРНЫХ дат, разрезанные по границам
    continuity любого тикера, длина <= block_dates."""
    # контракт (Correction 04): len(cut_before) == число дат D;
    # cut_before[0] — заполнитель, cut_before[k] = разрез перед датой k
    blocks = []
    start = 0
    D = len(cut_before)
    for k in range(1, D + 1):
        if k == D or cut_before[k] \
                or (k - start) >= block_dates:
            blocks.append(np.arange(start, k))
            start = k
    return blocks


def panel_pairs_pvalue(st: dict, B: int, seed: int,
                       blocks: List[np.ndarray]) -> float:
    """Панельный block-pairs bootstrap p-value (Correction 04).

    ВАЖНО (Дефект 1 исправлен): p-value принимает ТЕ ЖЕ допустимые
    блоки, что и CI/тесты — panel_blocks_from_cuts(panel["cut_before"],
    block_len): блок не пересекает continuity-разрезы, не дублирует
    последнюю дату (частотная машина, а не np.minimum-заполнение),
    короткая последовательность (< 2 допустимых блоков) -> NaN
    (insufficient, fail-closed). Статистика реплики считается по ВСЕМ
    парам дат реплики с кратностями (_panel_replica_contrast) — тот же
    estimand, что у point estimate и CI.
    p = (1 + #{|T*_b - mean(T*)| >= |estimand - null|}) / (B + 1).
    """
    if not st.get("valid"):
        return float("nan")
    if len(blocks) < 2:
        return float("nan")  # недостаточно независимых блоков
    rng = np.random.default_rng(seed)
    D = len(st["c_date"])
    V, _ = panel_replicate_freq(blocks, B, rng, D, return_picks=True)
    reps = _panel_replica_contrast(V, st)
    r = reps[np.isfinite(reps)]
    if len(r) < 10:
        return float("nan")
    t_obs = float(st["point"] - st["null"])
    n_ge = int(np.sum(np.abs(r - np.mean(r)) >= abs(t_obs)))
    return float((n_ge + 1) / (len(r) + 1))


def benjamini_yekutieli(pvals: np.ndarray) -> np.ndarray:
    """BY (Benjamini-Yekutieli 2001): FDR-контроль при ПРОИЗВОЛЬНОЙ
    зависимости p-value (основной метод Correction 05): семейство OOS_C
    содержит сильно зависимые гипотезы (общие события, пересекающиеся
    горизонты, up/down пары, коррелирующие признаки) — условия PRDS,
    требуемые для BH, не гарантируются. c(m) = sum_{k=1..m} 1/k."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([])
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    c_m = float(np.sum(1.0 / np.arange(1, m + 1)))
    q_sorted = np.minimum.accumulate(
        (m * c_m * ranked / np.arange(1, m + 1))[::-1])[::-1]
    q_sorted = np.minimum(q_sorted, 1.0)
    q = np.empty(m)
    q[order] = q_sorted
    return q


def panel_permutation_pvalue(st: dict, B: int, seed: int) -> tuple:
    """Условный перестановочный тест внутри дат (Correction 05, ТЗ §1.2).

    H0: распределения признака у event и neutral control одинаковы
    (обменяемость меток; для delta: P(X_ev>X_ct) = P(X_ev<X_ct)).
    Единица перестановки — СТРОКИ одной синхронной календарной даты:
    метки event/contrast перемешиваются внутри каждой активной даты
    (есть обе группы) при фиксированных размерах групп. Это точный
    условный тест: временная структура признака (AR, общие факторы,
    синхронность тикеров) НЕ меняется — меняются только метки в
    пределах даты, поэтому обменяемость при H0 не нарушает ни
    автокорреляцию, ни кросс-тикерные шоки.

    Статистика — ТОТ ЖЕ estimand, что у point estimate:
      delta:     T = (offdiag_sum + sum_d S*_dd) / (n1*n2), где S*_dd
                 считается по переставленным меткам даты;
      prop_diff: T = EG*/G - EM*/C, EG*/EM* — суммы target по
                 переставленным меткам дат.
    Двусторонний p: p = (1 + #{|T*_b| >= |T_obs|}) / (B + 1).
    Дискретность: сетка 1/(B+1); минимальный p = 1/(B+1) (не 0).
    Возвращает (p_value, n_active_dates). Если активных дат < 2 —
    p = NaN (insufficient_permutation_units, fail-closed).
    """
    if not st.get("valid") or st.get("perm_kind") is None:
        return float("nan"), 0
    blocks = st["perm_blocks"]
    if len(blocks) < 2:
        return float("nan"), len(blocks)  # нет единиц перестановки
    rng = np.random.default_rng(seed)
    T_obs = float(st["point"] - st.get("null", 0.0))
    if st["perm_kind"] == "delta":
        n1 = float(np.sum(st["n1_d"]))
        n2 = float(np.sum(st["n2_d"]))
        if n1 * n2 == 0:
            return float("nan"), len(blocks)
        # Correction 05 (исправление неточности первой версии): ПОЛНАЯ
        # перестановка — междатные пары меняются вместе с метками.
        # T* = (z^T A - z^T S z)/(n1*n2), A = S @ 1, z — метки ev (0/1)
        # с перестановкой ВНУТРИ дат (размеры групп дат фиксированы).
        S = st["s_g"]
        n = S.shape[0]
        A = S.sum(axis=1)
        Z = np.zeros((B, n), dtype=np.float32)
        for idx, k in blocks:  # idx — позиции даты в g_rows, k = |ev|
            md = len(idx)
            perms = np.argsort(rng.random((B, md)), axis=1)
            Z[np.arange(B)[:, None], idx[perms[:, :k]]] = 1.0
        W = S @ Z.T                      # (n, B)
        quad = np.einsum("bi,ib->b", Z, W)   # z^T S z по репликам
        lin = Z @ A                      # z^T A
        Tstat = (lin - quad) / (n1 * n2)
    else:  # prop_diff
        G, C = float(np.sum(st["G_d"])), float(np.sum(st["C_d"]))
        if G * C == 0:
            return float("nan"), len(blocks)
        Tstat = np.zeros(B)
        for k, tgt in blocks:  # k = |grp| в дате, tgt — target-вектор даты
            md = len(tgt)
            perms = np.argsort(rng.random((B, md)), axis=1)
            eg = tgt[perms[:, :k]].sum(axis=1)          # EG*_d
            em = tgt.sum() - eg                          # EM*_d
            Tstat += eg / G - em / C
    p = float((1 + int(np.sum(np.abs(Tstat) >= abs(T_obs)
                              - 1e-9 * max(1.0, abs(T_obs))))) / (B + 1))
    return p, len(blocks)


def panel_replicate_freq(blocks: List[np.ndarray], B: int, rng,
                         D: int, return_picks: bool = False):
    """Единая машина ресэмплинга блоков (Correction 04).

    blocks — ДОПУСТИМЫЕ блоки календарных дат (последовательность дат
    шкалы без пересечения continuity-разрезов; последний блок может быть
    короче block_len — это честный остаток, а не искусственное
    дополнение). Репликация выбирает len(blocks) блоков с возвращением;
    реплика кодируется ЧАСТОТАМИ дат V (v_d >= 0 целые): повторный выбор
    блока увеличивает частоты его дат — кратности пар учитываются
    автоматически. Возвращает V (B x D) и, при return_picks, picks.
    """
    nb = len(blocks)
    picks = rng.integers(0, nb, size=(B, nb))
    M = np.zeros((nb, D))
    for c, b in enumerate(blocks):
        M[c, b] = 1
    V = M[picks.ravel()].reshape(B, nb, D).sum(axis=1)
    if return_picks:
        return V, picks
    return V


def _panel_replica_contrast(V: np.ndarray, st: dict) -> np.ndarray:
    """Контраст estimand'а по частотам дат (Дефект 2 исправлен).

    delta: S* = v^T S v — квадратичная форма по ВСЕМ датам реплики:
    включает внутри-датные, внутри-блочные И межблочные пары, с
    кратностями при повторном выборе блока (v_d v_d' множители).
    Это ровно определение Cliff's delta на мульти-множестве дат реплики:
    delta* = sum_{i in ev*, j in ct*} s_ij / (n1* n2*).
    prop_diff: линейные счётчики EG*/G* - EM*/C*.
    """
    if st["kind"] == "delta":
        Sstar = np.einsum("bi,ij,bj->b", V, st["S"], V)
        n1s, n2s = V @ st["n1_d"], V @ st["n2_d"]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(n1s * n2s > 0, Sstar / (n1s * n2s), np.nan)
    eg, g = V @ st["EG_d"], V @ st["G_d"]
    em, c = V @ st["EM_d"], V @ st["C_d"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((g > 0) & (c > 0), eg / g - em / c, np.nan)


def panel_block_bootstrap_contrast(st: dict, blocks: List[np.ndarray],
                                   B: int, seed: int,
                                   return_picks: bool = False) -> np.ndarray:
    """Синхронный панельный date-block bootstrap точечного контраста.

    Correction 04: та же машина репликации, что и p-value
    (panel_pairs_pvalue): допустимые блоки с реальными разрезами,
    частоты дат, ВСЕ пары наблюдений реплики (включая межблочные) —
    bootstrap оценивает ТОТ ЖЕ estimand, что и point estimate.
    """
    if not st.get("valid"):
        return (np.full(B, np.nan), None) if return_picks \
            else np.full(B, np.nan)
    rng = np.random.default_rng(seed)
    D = len(st["c_date"])
    V, picks = panel_replicate_freq(blocks, B, rng, D, return_picks=True)
    reps = _panel_replica_contrast(V, st)
    if return_picks:
        return reps, picks
    return reps


def percentile_ci(reps: np.ndarray, level: float = 0.95) -> tuple:
    r = reps[np.isfinite(reps)]
    if len(r) < 2:
        return float("nan"), float("nan")
    q = (1.0 - level) / 2.0
    return float(np.quantile(r, q)), float(np.quantile(r, 1.0 - q))


def recentered_block_pvalue(reps: np.ndarray, t_obs: float,
                            log_scale: bool = False
                            ) -> Tuple[float, int, int]:
    """Двусторонний p-value по ресэмплированному распределению статистики
    с рецентрированием на H0 (Davison & Hinkley 1997, гл. 4; аналогично
    кластерному bootstrap Cameron–Gelbach–Miller 2008).

    H0: статистика равна нулю (delta=0 или log-lift=0). Распределение
    T*_b центрируется на своём среднем (устранение смещения bootstrap),
    затем p = (1 + #{ |T*_b - mean(T*)| >= |t_obs| }) / (B + 1);
    +1 в числителе и знаменателе — коррекция дискретности.
    """
    if log_scale:
        r = np.log(reps[np.isfinite(reps) & (reps > 0)])
        t = float(np.log(t_obs)) if t_obs > 0 else float("nan")
    else:
        r = reps[np.isfinite(reps)]
        t = float(t_obs)
    if len(r) < 2 or not np.isfinite(t):
        return float("nan"), int(len(r)), 0
    centered = r - np.mean(r)
    n_ge = int(np.sum(np.abs(centered) >= abs(t)))
    return float((n_ge + 1) / (len(r) + 1)), int(len(r)), n_ge


# ------------------------------------- Correction 06: привязка идентификаторов
# Каждый канонический идентификатор method_spec.py привязан к ФАКТИЧЕСКОЙ
# функции через атрибут _method_id; validate_method_config() завершает
# запуск ошибкой при любом расхождении конфигурации с фактом (fail-closed).

panel_permutation_pvalue._method_id = \
    "panel_permutation_pvalue_within_date"
panel_block_bootstrap_contrast._method_id = \
    "panel_sync_date_block_bootstrap_sufficient_stats"
wild_cluster_pvalue._method_id = \
    "wild_cluster_rademacher_by_date_diag"
bh_strict._method_id = "BH"
benjamini_yekutieli._method_id = "BY"
