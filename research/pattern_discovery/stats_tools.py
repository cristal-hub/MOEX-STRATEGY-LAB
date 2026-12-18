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

def date_units(ticker: Sequence, timestamp: Sequence
               ) -> Tuple[np.ndarray, List[str]]:
    """Индекс единицы (тикер, дата) для каждой строки + тикер каждой единицы.

    Единицы нумеруются в порядке первого появления: внутри тикера даты идут
    по возрастанию (данные отсортированы по времени), поэтому «подряд идущие
    единицы одного тикера» = подряд идущие торговые даты.
    """
    keys = [(str(t), str(pd.Timestamp(ts).date())) for t, ts in zip(ticker, timestamp)]
    seen: Dict[Tuple[str, str], int] = {}
    out = np.empty(len(keys), dtype=int)
    for i, k in enumerate(keys):
        if k not in seen:
            seen[k] = len(seen)
        out[i] = seen[k]
    unit_tickers: List[str] = [""] * len(seen)
    for k, idx in seen.items():
        unit_tickers[idx] = k[0]
    return out, unit_tickers


def date_block_bootstrap(stat_fn: Callable[[np.ndarray], float],
                         unit_ids: np.ndarray, unit_tickers: List[str],
                         n_replicates: int, block_dates: int,
                         rng: np.random.Generator) -> np.ndarray:
    """Bootstrap: выборка БЛОКОВ единиц с возвращением.

    unit_ids — индекс единицы каждой строки; unit_tickers — тикер каждой
    единицы; блок = block_dates подряд идущих единиц ОДНОГО тикера.
    Возвращает массив длиной n_replicates со значением stat_fn(indices) на
    ресэмплированных строках.
    """
    if len(unit_ids) == 0:
        return np.full(n_replicates, np.nan)
    order = np.argsort(unit_ids, kind="stable")
    sorted_units = unit_ids[order]
    boundaries = np.flatnonzero(np.diff(sorted_units)) + 1
    unit_row_groups = np.split(order, boundaries)
    tick_arr = np.array([unit_tickers[u] for u in
                         dict.fromkeys(sorted_units.tolist())])
    blocks: List[np.ndarray] = []
    i = 0
    n_units = len(unit_row_groups)
    while i < n_units:
        j = i
        while j + 1 < n_units and tick_arr[j + 1] == tick_arr[i] \
                and (j + 1 - i) < block_dates:
            j += 1
        blocks.append(np.concatenate(unit_row_groups[i:j + 1]))
        i = j + 1
    n_blocks = len(blocks)
    reps = np.full(n_replicates, np.nan)
    for b in range(n_replicates):
        picks = rng.integers(0, n_blocks, n_blocks)
        idx = np.concatenate([blocks[p] for p in picks])
        if len(idx) == 0:
            continue
        reps[b] = stat_fn(idx)
    return reps
