"""Stage 4: фиксированные сетки экспериментов A/B/C/D.

Сетки зафиксированы ТЗ и НЕ расширяются по результатам прогонов:
  A — Baseline Stop Loss: SL 1.0/1.5/2.0/2.5 ATR; без BE; без Trailing;
  B — Breakeven: та же сетка SL; порог 0.5R/1.0R/1.5R; без Trailing;
  C — Trailing: та же сетка SL; активация 1.0R/1.5R/2.0R; дистанция
      1.0/1.5/2.0 ATR; без BE;
  D — Breakeven + Trailing: полное пересечение фиксированных сеток B и C
      (12 x 9 = 108 комбинаций), без автоматического поиска.

Порядок --all: A -> B -> C -> D. Все идентификаторы комбинаций детерминированы.
"""
from __future__ import annotations

from typing import Dict, List

from .models import Combo, TradeMechanicsError

ATR_MULTIPLIERS = [1.0, 1.5, 2.0, 2.5]
BREAKEVEN_TRIGGERS_R = [0.5, 1.0, 1.5]
TRAIL_ACTIVATIONS_R = [1.0, 1.5, 2.0]
TRAIL_DISTANCES_ATR = [1.0, 1.5, 2.0]

EXPERIMENT_ORDER = ["A", "B", "C", "D"]
EXPERIMENT_TITLES = {
    "A": "Baseline Stop Loss (Next Bar Open, ATR(14), без BE/Trailing)",
    "B": "Breakeven (та же сетка SL; порог 0.5R/1.0R/1.5R; без Trailing)",
    "C": "Trailing Stop (та же сетка SL; активация 1.0R/1.5R/2.0R; дистанция 1.0/1.5/2.0 ATR)",
    "D": "Breakeven + Trailing (фиксированное пересечение сеток B и C)",
}


def _fmt(x: float) -> str:
    s = f"{x:g}"
    return s


def _combo_id(prefix: str, sl: float, be=None, act=None, dist=None) -> str:
    parts = [f"{prefix}_sl{_fmt(sl)}"]
    if be is not None:
        parts.append(f"be{_fmt(be)}R")
    if act is not None:
        parts.append(f"act{_fmt(act)}R")
    if dist is not None:
        parts.append(f"d{_fmt(dist)}atr")
    return "_".join(parts)


def experiment_combos(letter: str) -> List[Combo]:
    """Фиксированный список комбинаций эксперимента (детерминированный порядок)."""
    letter = str(letter).upper()
    if letter == "A":
        return [Combo(_combo_id("A", sl), sl_mult=sl) for sl in ATR_MULTIPLIERS]
    if letter == "B":
        return [Combo(_combo_id("B", sl, be=be), sl_mult=sl, be_trigger_r=be)
                for sl in ATR_MULTIPLIERS for be in BREAKEVEN_TRIGGERS_R]
    if letter == "C":
        return [Combo(_combo_id("C", sl, act=act, dist=dist), sl_mult=sl,
                      trail_activation_r=act, trail_atr=dist)
                for sl in ATR_MULTIPLIERS
                for act in TRAIL_ACTIVATIONS_R
                for dist in TRAIL_DISTANCES_ATR]
    if letter == "D":
        return [Combo(_combo_id("D", sl, be=be, act=act, dist=dist),
                      sl_mult=sl, be_trigger_r=be,
                      trail_activation_r=act, trail_atr=dist)
                for sl in ATR_MULTIPLIERS for be in BREAKEVEN_TRIGGERS_R
                for act in TRAIL_ACTIVATIONS_R for dist in TRAIL_DISTANCES_ATR]
    raise TradeMechanicsError(
        f"неизвестный эксперимент {letter!r}; допустимо: A, B, C, D")


def expected_combo_counts() -> Dict[str, int]:
    return {"A": 4, "B": 12, "C": 36, "D": 108}


def verify_grids() -> None:
    """Самопроверка сеток против зафиксированных значений ТЗ (fail loud)."""
    if ATR_MULTIPLIERS != [1.0, 1.5, 2.0, 2.5]:
        raise TradeMechanicsError("сетка ATR_MULTIPLIERS отличается от ТЗ")
    if BREAKEVEN_TRIGGERS_R != [0.5, 1.0, 1.5]:
        raise TradeMechanicsError("сетка BREAKEVEN_TRIGGERS_R отличается от ТЗ")
    if TRAIL_ACTIVATIONS_R != [1.0, 1.5, 2.0]:
        raise TradeMechanicsError("сетка TRAIL_ACTIVATIONS_R отличается от ТЗ")
    if TRAIL_DISTANCES_ATR != [1.0, 1.5, 2.0]:
        raise TradeMechanicsError("сетка TRAIL_DISTANCES_ATR отличается от ТЗ")
    for letter, expected in expected_combo_counts().items():
        got = len(experiment_combos(letter))
        if got != expected:
            raise TradeMechanicsError(
                f"эксперимент {letter}: ожидалось {expected} комбинаций, получено {got}")
