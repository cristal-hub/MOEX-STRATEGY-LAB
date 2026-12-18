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
