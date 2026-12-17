"""Stage 4: консервативное исполнение по OHLC-барам и модель издержек.

Принципы (зафиксированы ТЗ Stage 4, раздел 7):
  * внутрибарная траектория неизвестна — используются только OHLC бара;
  * если Open следующего бара уже за стопом (гэп), исполнение по Open
    (хуже стопа), а не по уровню стопа;
  * если Low/High бара пересекает стоп, исполнение по уровню стопа с
    неблагоприятным проскальзыванием;
  * порядок нескольких событий внутри бара не восстанавливается: если бар
    и обновляет стоп (Breakeven/Trailing), и достигает стопа, выбирается
    ХУДШИЙ для позиции допустимый сценарий (консервативное правило, см.
    _process_bar: hit на уровне стопа начала бара приоритетен; иначе
    «обновление -> достижение нового стопа» = выход внутри этого же бара);
  * сделки не переносятся через границу блока (continuity_id + segment);
    на конце блока позиция принудительно закрывается по Close последнего
    бара с отдельной причиной (forced_end_of_segment / forced_end_of_data);
  * никакая идеальная цена, которую нельзя было получить, не моделируется.

Модель издержек (сценарные параметры конфигурации, НЕ фактические данные):
  * commission_bps — комиссия, bps от цены заполнения, за каждое заполнение;
  * slippage_bps — неблагоприятное проскальзывание, bps от цены заполнения;
  * spread_mode: 'zero' — нулевой спред (изолированное сравнение механик);
    'fixed_half_bps' — сценарный спред: half_spread_bps добавляется
    неблагоприятно к каждому заполнению. Данные не содержат bid/ask,
    поэтому спред ЯВНО сценарный и не выдаётся за фактический.

Издержки применяются к ЦЕНЕ ЗАПОЛНЕНИЯ неблагоприятно:
  * покупка (вход long / выход short): fill = price * (1 + bps/1e4);
  * продажа (вход short / выход long): fill = price * (1 - bps/1e4).
Комиссия отдельной величиной: commission_cost = сумма bps-долей заполнений
(в цене за единицу); pnl_net = pnl_gross - commission_cost. Проскальзывание
и спред уже включены в fill (и учитываются отдельно как slippage_cost /
spread_cost для диагностики).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .models import (Diagnostics, EXIT_FORCED_DATA,
                     EXIT_FORCED_SEGMENT, EXIT_STOP_GAP_OPEN, EXIT_STOP_HIT,
                     LONG, RULE_BREAKEVEN, RULE_INITIAL_SL, RULE_TRAILING,
                     SHORT)
from .risk import (breakeven_update, initial_stop, trail_activation_reached,
                   trailing_update)


@dataclass
class CostModel:
    commission_bps: float = 0.0
    slippage_bps: float = 0.0
    spread_mode: str = "zero"            # 'zero' | 'fixed_half_bps'
    spread_half_bps: float = 0.0

    def validate(self) -> None:
        for name in ("commission_bps", "slippage_bps", "spread_half_bps"):
            v = float(getattr(self, name))
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"costs.{name} должен быть конечным числом >= 0")
        if self.spread_mode not in ("zero", "fixed_half_bps"):
            raise ValueError("costs.spread_mode: допустимо 'zero' или 'fixed_half_bps'")
        if self.spread_mode == "zero" and self.spread_half_bps:
            raise ValueError("costs: spread_mode='zero' требует spread_half_bps=0 "
                             "(сценарный спред задаётся через 'fixed_half_bps')")

    def adverse_bps(self, side: str) -> float:
        """Суммарные неблагоприятные bps для стороны заполнения."""
        spread = self.spread_half_bps if self.spread_mode == "fixed_half_bps" else 0.0
        return float(self.slippage_bps) + spread

    def fill(self, price: float, side: str) -> Tuple[float, float, Tuple[float, float]]:
        """Цена заполнения с неблагоприятным сдвигом + (commission, (slip, spread)).

        side: 'buy' (платим больше) или 'sell' (получаем меньше).
        commission — bps от цены заполнения; slip/spread — разложение суммарного
        неблагоприятного сдвига цены на проскальзывание и спред (для диагностики).
        """
        total_bps = self.adverse_bps(side)
        bps = total_bps / 1e4
        if side == "buy":
            fill = price * (1.0 + bps)
        elif side == "sell":
            fill = price * (1.0 - bps)
        else:
            raise ValueError(f"недопустимая сторона заполнения: {side!r}")
        adverse = abs(fill - price)
        if total_bps > 0:
            slip = adverse * (self.slippage_bps / total_bps)
            spread_part = adverse - slip
        else:
            slip = spread_part = 0.0
        commission = fill * float(self.commission_bps) / 1e4
        return float(fill), commission, (slip, spread_part)

    def entry_side(self, direction: str) -> str:
        return "buy" if direction == LONG else "sell"

    def exit_side(self, direction: str) -> str:
        return "sell" if direction == LONG else "buy"


@dataclass
class PositionState:
    """Состояние открытой позиции внутри одного бара (вход/выход state machine)."""
    direction: str
    entry_price: float          # сырая цена входа (Open бара входа)
    entry_fill: float           # фактическая цена входа (с издержками)
    sl_initial: float
    risk_dist: float
    stop: float                 # ТЕКУЩИЙ уровень стопа
    stop_rule: str              # RULE_* — какой механизм установил текущий стоп
    be_active: bool = False
    trail_active: bool = False
    trail_extreme: Optional[float] = None   # max(high) для long / min(low) для short
    be_trigger_r: Optional[float] = None
    trail_activation_r: Optional[float] = None
    trail_atr: Optional[float] = None
    be_level: Optional[float] = None        # уровень безубытка (= entry_price) при активации


@dataclass
class BarOutcome:
    """Результат обработки одного бара по позиции."""
    exited: bool = False
    exit_price_raw: Optional[float] = None  # сырая цена выхода (до издержек)
    exit_reason: Optional[str] = None
    exit_rule: Optional[str] = None
    gap_open: bool = False
    ambiguous_same_bar: bool = False
    be_activated: bool = False
    trail_activated: bool = False
    trail_updated: bool = False


def open_position(plan, direction: str, combo, costs: CostModel) -> Tuple[PositionState, float, float, Tuple[float, float]]:
    """Открытие позиции по Next Bar Open: state + (entry_fill, commission, (slip, spread))."""
    entry_fill, commission, (slip, spread) = costs.fill(
        plan.entry_price, costs.entry_side(direction))
    sl_initial, risk_dist = initial_stop(plan.entry_price, plan.atr_signal,
                                         combo.sl_mult, direction)
    state = PositionState(
        direction=direction, entry_price=plan.entry_price, entry_fill=entry_fill,
        sl_initial=sl_initial, risk_dist=risk_dist, stop=sl_initial,
        stop_rule=RULE_INITIAL_SL, be_trigger_r=combo.be_trigger_r,
        trail_activation_r=combo.trail_activation_r, trail_atr=combo.trail_atr,
        be_level=plan.entry_price if combo.be_trigger_r is not None else None)
    return state, entry_fill, commission, (slip, spread)


def _process_bar(state: PositionState, o: float, h: float, l: float, c: float,
                 atr_prev: Optional[float], diag: Diagnostics) -> BarOutcome:
    """Консервативная обработка ОДНОГО бара по открытой позиции.

    LONG-логика (SHORT зеркально):
      1. Гэп: если Open уже <= стопа (для short: Open >= стопа) — выход по Open
         (хуже стопа), reason=stop_gap_open. Обновления стопа этим баром не
         применяются (позиция закрыта на открытии).
      2. hit_at_start = Low <= стоп начала бара (short: High >= стоп).
      3. Кандидаты обновления стопа этим баром: Breakeven (High >= entry +
         trigger_r*R) и Trailing (активация/продвижение по High, ATR —
         последнего завершённого бара).
      4. Если hit_at_start — выход по стопу НАЧАЛА бара (худший допустимый
         сценарий: попадание в стоп могло произойти до любого улучшения).
         Причина = stop_hit, правило = механизм, установивший уровень НАЧАЛА бара.
      5. Иначе — применяем обновление стопа (monotonic); если после обновления
         Low <= новый стоп (short: High >= новый стоп) — выход по НОВОМУ стопу
         внутри того же бара: консервативное разрешение неоднозначности
         «обновили и достигли» (сценарий up-и-вниз допустим данными, выходим,
         а не удерживаем оптимистично). Счётчик ambiguous_same_bar_update_exits.
      6. Иначе позиция продолжает жить с обновлённым стопом.
    """
    out = BarOutcome()
    d = state.direction
    if d == LONG:
        gap_hit, hit_probe, extreme = o <= state.stop, l, h
    else:
        gap_hit, hit_probe, extreme = o >= state.stop, h, l

    # --- 1. гэп через стоп на открытии бара --------------------------------
    if gap_hit:
        out.exited = True
        out.exit_price_raw = float(o)
        out.exit_reason = EXIT_STOP_GAP_OPEN
        out.exit_rule = state.stop_rule
        out.gap_open = True
        return out

    hit_at_start = bool(hit_probe <= state.stop) if d == LONG else bool(hit_probe >= state.stop)

    # --- 3. кандидаты обновления стопа этим баром --------------------------
    update_rule = None
    new_stop = state.stop
    if state.be_trigger_r is not None and not state.be_active:
        proposed, activated = breakeven_update(
            d, state.entry_price, state.stop, state.be_trigger_r, state.risk_dist, h, l)
        if activated:
            new_stop = proposed
            update_rule = RULE_BREAKEVEN
            out.be_activated = True
            diag.be_activations += 1
    if state.trail_atr is not None and state.trail_activation_r is not None:
        if not state.trail_active:
            if trail_activation_reached(d, state.entry_price, state.trail_activation_r,
                                        state.risk_dist, h, l):
                state.trail_active = True
                state.trail_extreme = extreme
                out.trail_activated = True
                diag.trail_activations += 1
        if state.trail_active:
            extreme_now = max(state.trail_extreme, extreme) if d == LONG \
                else min(state.trail_extreme, extreme)
            proposed, updated = trailing_update(
                d, new_stop if update_rule else state.stop,
                extreme_now, atr_prev, state.trail_atr)
            if updated:
                new_stop = proposed
                update_rule = RULE_TRAILING
                state.trail_extreme = extreme_now
                out.trail_updated = True
                diag.trail_updates += 1

    # --- 4/5. порядок событий внутри бара: худший допустимый сценарий ------
    if hit_at_start:
        out.exited = True
        out.exit_price_raw = float(state.stop)   # стоп начала бара
        out.exit_reason = EXIT_STOP_HIT
        out.exit_rule = state.stop_rule
        diag.ambiguous_same_bar_update_exits += int(out.be_activated or out.trail_updated)
        return out

    if update_rule is not None:
        # обновление применимо (стоп начала бара не задет); фиксируем новый стоп
        state.stop = new_stop
        state.stop_rule = update_rule
        if update_rule == RULE_BREAKEVEN:
            state.be_active = True
        if d == LONG:
            after_update_hit = l <= state.stop
        else:
            after_update_hit = h >= state.stop
        if after_update_hit:
            # «обновили стоп и в этом же баре его достигли»: консервативный выход
            out.exited = True
            out.exit_price_raw = float(state.stop)
            out.exit_reason = EXIT_STOP_HIT
            out.exit_rule = update_rule
            out.ambiguous_same_bar = True
            diag.ambiguous_same_bar_update_exits += 1
            return out

    # --- 6. позиция живёт; продвигаем экстремум трейлинга ------------------
    if state.trail_active:
        state.trail_extreme = (max(state.trail_extreme, extreme) if d == LONG
                               else min(state.trail_extreme, extreme))
    return out


def close_forced(state: PositionState, last_close: float,
                 reason: str) -> BarOutcome:
    """Принудительное закрытие на конце блока/данных по Close последнего бара."""
    out = BarOutcome(exited=True, exit_price_raw=float(last_close),
                     exit_reason=reason, exit_rule="forced")
    return out


def run_trade_loop(state: PositionState, ticker_bars, entry_idx: int,
                   block_end: int, atr_values, diag: Diagnostics,
                   costs: CostModel) -> Tuple[BarOutcome, int]:
    """Прогон позиции по барам блока до стопа или конца блока/данных.

    Возвращает (итоговый BarOutcome, индекс бара выхода). atr_values — ATR
    фрейма тикера; для обновления трейлинга внутри бара используется
    ATR предыдущего завершённого бара (atr_values[i-1]).
    """
    frame = ticker_bars.frame
    n = len(frame)
    last_i = block_end - 1
    for i in range(entry_idx, last_i + 1):
        o = float(frame["open"].iloc[i]); h = float(frame["high"].iloc[i])
        l = float(frame["low"].iloc[i]); c = float(frame["close"].iloc[i])
        atr_prev = float(atr_values[i - 1]) if i - 1 >= 0 else float("nan")
        out = _process_bar(state, o, h, l, c, atr_prev, diag)
        if out.exited:
            if out.exit_reason == EXIT_STOP_GAP_OPEN:
                diag.stop_gap_open_exits += 1
            else:
                diag.stop_hit_exits += 1
            return out, i
    # конец блока: конец данных или граница continuity/segment
    reason = EXIT_FORCED_DATA if last_i >= n - 1 else EXIT_FORCED_SEGMENT
    out = close_forced(state, float(frame["close"].iloc[last_i]), reason)
    if reason == EXIT_FORCED_SEGMENT:
        diag.forced_segment_exits += 1
    else:
        diag.forced_data_exits += 1
    return out, last_i
