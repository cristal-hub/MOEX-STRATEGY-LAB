"""Stage 4: риск-механики — ATR, начальный Stop Loss, Breakeven, Trailing.

Все функции ЧИСТЫЕ и каузальные: используют только доступные к моменту
решения значения. Стоп может двигаться ТОЛЬКО в сторону уменьшения риска
(для long — вверх, для short — вниз); удалить стоп или отодвинуть его дальше
от цены невозможно по построению (monotonic tightening).

ATR: reиспользуется ATR Stage 2 (features.wilder_atr, период
features.atr_period = 14 завершённых 5m-баров, метод wilder) — тот же атрибут,
по которому детекторы Stage 2 детектировали события. Для обновления трейлинга
внутри бара используется ATR ПОСЛЕДНЕГО ЗАВЕРШЁННОГО бара (atr_prev): текущий
бар ещё не завершён, его ATR недоступен (каузальность).
"""
from __future__ import annotations

from typing import Optional, Tuple

from .models import LONG, RULE_BREAKEVEN, RULE_INITIAL_SL, RULE_TRAILING, SHORT


def initial_stop(entry_price: float, atr: float, multiplier: float,
                 direction: str) -> Tuple[float, float]:
    """Начальный SL и начальный риск R (цена за единицу).

    LONG:  SL = entry - atr * multiplier;  R = entry - SL
    SHORT: SL = entry + atr * multiplier;  R = SL - entry
    """
    dist = float(atr) * float(multiplier)
    if direction == LONG:
        return entry_price - dist, dist
    if direction == SHORT:
        return entry_price + dist, dist
    raise ValueError(f"недопустимое направление: {direction!r}")


def _tighten(direction: str, current: float, proposed: float) -> float:
    """Стоп двигается только в сторону уменьшения риска (monotonic)."""
    if direction == LONG:
        return max(current, proposed)
    if direction == SHORT:
        return min(current, proposed)
    raise ValueError(f"недопустимое направление: {direction!r}")


def breakeven_update(direction: str, entry_price: float, current_stop: float,
                     trigger_r: float, risk_dist: float, bar_high: float,
                     bar_low: float) -> Tuple[Optional[float], bool]:
    """Порог перевода стопа в безубыток.

    Активация — только если экстремум ТЕКУЩЕГО бара достиг entry ± trigger_r * R
    (в худшем для позиции порядке это всё равно даёт более ранний перенос, чем
    «активация на следующем баре»: правило консервативно, см. execution).
    Возвращает (новый_стоп | None, активация_произошла).
    Новый стоп = цена входа; перенос возможен только если он уменьшает риск.
    """
    if trigger_r <= 0 or risk_dist <= 0:
        return None, False
    threshold = entry_price + trigger_r * risk_dist if direction == LONG \
        else entry_price - trigger_r * risk_dist
    extreme = bar_high if direction == LONG else bar_low
    reached = extreme >= threshold if direction == LONG else extreme <= threshold
    if not reached:
        return None, False
    proposed = _tighten(direction, current_stop, entry_price)
    activated = proposed != current_stop  # стоп реально сдвинулся к входу
    return proposed, activated


def trailing_update(direction: str, current_stop: float,
                    extreme_since_activation: float, atr_prev: float,
                    trail_atr: float) -> Tuple[Optional[float], bool]:
    """Обновление трейлинг-стопа по экстремуму с момента активации.

    LONG:  new = extreme_high - trail_atr * atr_prev
    SHORT: new = extreme_low  + trail_atr * atr_prev
    atr_prev — ATR последнего ЗАВЕРШЁННОГО бара (текущий бар не завершён);
    если atr_prev не рассчитан (NaN/<=0) — обновления нет (каузальность).
    Стоп не двигается в сторону увеличения риска.
    """
    if trail_atr <= 0 or atr_prev is None or not float(atr_prev) > 0:
        return None, False
    dist = float(trail_atr) * float(atr_prev)
    if direction == LONG:
        proposed = extreme_since_activation - dist
        if proposed <= current_stop:
            return None, False
        return proposed, True
    if direction == SHORT:
        proposed = extreme_since_activation + dist
        if proposed >= current_stop:
            return None, False
        return proposed, True
    raise ValueError(f"недопустимое направление: {direction!r}")


def trail_activation_reached(direction: str, entry_price: float,
                             activation_r: float, risk_dist: float,
                             bar_high: float, bar_low: float) -> bool:
    """Активация трейлинга: экстремум бара достиг entry ± activation_r * R."""
    if activation_r <= 0 or risk_dist <= 0:
        return False
    threshold = entry_price + activation_r * risk_dist if direction == LONG \
        else entry_price - activation_r * risk_dist
    extreme = bar_high if direction == LONG else bar_low
    return bool(extreme >= threshold if direction == LONG else extreme <= threshold)


def stop_rule_of(level: float, entry_price: float, sl_initial: float,
                 be_level: Optional[float]) -> str:
    """Атрибуция уровня стопа механизму (для exit_rule отчёта).

    be_level — текущий уровень безубытка (цена входа), если BE активирован.
    Уровень, равный BE-цене (с допуском на float), приписывается breakeven,
    уровень, отличный от начального SL и от BE, мог быть установлен только
    трейлингом.
    """
    tol = max(abs(entry_price), abs(sl_initial)) * 1e-12 + 1e-12
    if be_level is not None and abs(level - be_level) <= tol:
        return RULE_BREAKEVEN
    if abs(level - sl_initial) <= tol:
        return RULE_INITIAL_SL
    return RULE_TRAILING
