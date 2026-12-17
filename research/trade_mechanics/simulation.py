"""Stage 4: жизненный цикл сделки и прогон комбинаций параметров.

Прогон одной комбинации для тикера — один детерминированный проход по
событиям тикера в хронологическом порядке. Пока позиция открыта, события
пропускаются с явной причиной (event_policy.when_position_open='skip').
Позиция считается открытой на сигнальном баре события, если сигнальный бар
СТРОГО РАНЬШЕ бара выхода предыдущей сделки; событие на самом баре выхода
допускает новый вход (позиция к моменту решения уже закрыта, новый вход —
по Open следующего бара, пересечений нет).

MAE/MFE (консервативные соглашения, зафиксированы в STAGE4_METHODLOGY.md):
  * бар входа: полный диапазон High/Low учитывается и в MAE, и в MFE — вход
    по Open бара, путь цены начинается с цены входа, предвходовой части нет;
  * бары удержания: полный диапазон;
  * бар выхода: в MAE диапазон учитывается (худший допустимый сценарий —
    неблагоприятный экстремум до момента выхода); в MFE не учитывается,
    кроме выхода в конце бара (forced_*): там позиция держалась до Close и
    бар учитывается целиком. Для stop_gap_open поза закрыта на Open бара
    выхода: учитывается только точка заполнения.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .entry import resolve_direction, resolve_entry
from .execution import (EXIT_FORCED_DATA, EXIT_FORCED_SEGMENT, EXIT_STOP_GAP_OPEN,
                        EXIT_STOP_HIT, CostModel, open_position, run_trade_loop)
from .experiments import Combo
from .models import (EX_POSITION_OPEN, EX_UNKNOWN_EVENT, Diagnostics,
                     ExclusionRecord, TradeMechanicsError, LONG, SHORT, TradeRecord)


def simulate_trade(combo: Combo, plan, direction: str, ticker_bars,
                   event_meta: Dict[str, Any], diag: Diagnostics,
                   costs: CostModel) -> TradeRecord:
    """Полный жизненный цикл одной сделки: вход, сопровождение, выход, запись."""
    frame = ticker_bars.frame
    state, entry_fill, commission_entry, (slip_e, spread_e) = open_position(
        plan, direction, combo, costs)
    diag.fills += 1
    if costs.slippage_bps:
        diag.slippage_fills += 1

    block_end = ticker_bars.block_of(plan.entry_bar_idx)[1]
    out, exit_idx = run_trade_loop(state, ticker_bars, plan.entry_bar_idx,
                                   block_end, frame["atr"].to_numpy(float),
                                   diag, costs)
    exit_fill_raw = float(out.exit_price_raw)
    exit_fill, commission_exit, (slip_x, spread_x) = costs.fill(
        exit_fill_raw, costs.exit_side(direction))
    diag.fills += 1
    if costs.slippage_bps:
        diag.slippage_fills += 1

    # ---- MAE/MFE по консервативным соглашениям (см. докстринг модуля) ----
    entry_i = plan.entry_bar_idx
    worst = frame["low"].to_numpy(float) if direction == LONG else frame["high"].to_numpy(float)
    best = frame["high"].to_numpy(float) if direction == LONG else frame["low"].to_numpy(float)
    # бары входа..бара выхода-1: позиция точно держалась в них весь бар
    adverse = _dir_price(worst[entry_i:exit_idx] - state.entry_price, direction)
    favorable = _dir_price(best[entry_i:exit_idx] - state.entry_price, direction)
    if out.exit_reason == EXIT_STOP_GAP_OPEN:
        # позиция закрыта на открытии бара выхода: благоприятные экстремумы
        # бара выхода недостижимы, неблагоприятная точка — цена заполнения
        adverse = np.append(adverse, [_dir_price(exit_fill_raw - state.entry_price,
                                                 direction)])
    elif out.exit_reason in (EXIT_FORCED_SEGMENT, EXIT_FORCED_DATA):
        # позиция держалась до Close последнего бара: бар выхода целиком
        adverse = _dir_price(worst[entry_i:exit_idx + 1] - state.entry_price, direction)
        favorable = _dir_price(best[entry_i:exit_idx + 1] - state.entry_price, direction)
    else:  # stop_hit внутри бара выхода
        # MAE — весь диапазон бара выхода (худший допустимый сценарий);
        # MFE — без бара выхода (благоприятный экстремум мог случиться
        # после закрытия позиции)
        adverse = _dir_price(worst[entry_i:exit_idx + 1] - state.entry_price, direction)
    mae_r = float(min(adverse.min() / state.risk_dist, 0.0)) if adverse.size else 0.0
    mfe_r = float(max(favorable.max() / state.risk_dist, 0.0)) if favorable.size else 0.0

    # ---- финансовый результат -------------------------------------------
    # pnl_net считается по ФАКТИЧЕСКИМ заполнениям (fills уже содержат
    # неблагоприятные проскальзывание/спред) минус комиссия; pnl_gross — по
    # сырым ценам OHLC. Расхождение gross-net = slippage_cost + spread_cost
    # + commission_cost (разложение проверяется тестами).
    if direction == LONG:
        pnl_gross = exit_fill_raw - state.entry_price
        pnl_fills = exit_fill - state.entry_fill
    else:
        pnl_gross = state.entry_price - exit_fill_raw
        pnl_fills = state.entry_fill - exit_fill
    commission = commission_entry + commission_exit
    slippage_cost = slip_e + slip_x
    spread_cost = spread_e + spread_x
    pnl_net = pnl_fills - commission
    risk = state.risk_dist
    entry_ts = pd.Timestamp(frame["timestamp"].iloc[entry_i])
    exit_ts = pd.Timestamp(frame["timestamp"].iloc[exit_idx])
    holding_min = (exit_ts - entry_ts).total_seconds() / 60.0

    diag.total_commission += commission
    diag.total_slippage_cost += slippage_cost
    diag.total_spread_cost += spread_cost
    # счётчики активаций/обновлений инкрементируются в _process_bar по ходу
    # прогона баров (финальный BarOutcome относится только к бару выхода)

    return TradeRecord(
        combo_id=combo.combo_id, ticker=ticker_bars.ticker,
        event_type=str(event_meta["event_type"]), direction=direction,
        segment=str(event_meta["segment"]), continuity_id=str(frame["continuity_id"].iloc[entry_i]),
        event_ts=pd.Timestamp(event_meta["event_ts"]),
        signal_bar_ts=pd.Timestamp(event_meta["event_ts"]),
        entry_bar_ts=entry_ts, entry_price=state.entry_price, entry_fill=entry_fill,
        sl_initial=state.sl_initial, atr=plan.atr_signal, risk_dist=risk,
        exit_bar_ts=exit_ts, exit_fill=exit_fill, exit_reason=out.exit_reason,
        exit_rule=out.exit_rule, bars_held=exit_idx - entry_i + 1,
        holding_minutes=holding_min,
        pnl_gross=pnl_gross, pnl_net=pnl_net,
        return_pct_gross=100.0 * pnl_gross / state.entry_price,
        return_pct_net=100.0 * pnl_net / state.entry_price,
        r_gross=pnl_gross / risk, r_net=pnl_net / risk,
        mae_r=mae_r, mfe_r=mfe_r,
        commission_cost=commission, slippage_cost=slippage_cost,
        spread_cost=spread_cost)


def _dir_price(delta: np.ndarray, direction: str) -> np.ndarray:
    """Изменение цены в единицах позиции (long: как есть, short: обратный знак)."""
    return delta if direction == LONG else -np.asarray(delta, dtype=float)


def run_combo_on_ticker(combo: Combo, ticker: str, ticker_bars,
                        events_sub: pd.DataFrame, costs: CostModel,
                        diag: Optional[Diagnostics] = None
                        ) -> Tuple[List[TradeRecord], List[ExclusionRecord], Diagnostics]:
    """Прогон одной комбинации по событиям одного тикера.

    Возвращает (сделки, исключения, диагностика). Диагностика может быть
    передана извне (per combo x segment) — счётчики консервативного исполнения
    инкрементируются в неё. Исключения combo-независимых причин (нет бара/ATR/
    neutral/не найден бар) повторяются для каждой комбинации — они
    агрегируются при записи отчёта.
    """
    frame = ticker_bars.frame
    ts_index: Dict[pd.Timestamp, int] = {
        pd.Timestamp(t): i for i, t in enumerate(frame["timestamp"])}
    if diag is None:
        diag = Diagnostics()
    trades: List[TradeRecord] = []
    exclusions: List[ExclusionRecord] = []
    position_open_until: int = -1  # индекс бара выхода последней открытой сделки

    for _, ev in events_sub.iterrows():
        meta = {"event_type": ev["event_type"], "direction": ev["direction"],
                "segment": ev["segment"], "event_ts": ev["timestamp"]}
        signal_ts = pd.Timestamp(ev["timestamp"])
        direction = resolve_direction(ev["direction"])
        if direction is None:
            exclusions.append(ExclusionRecord(
                combo_id=combo.combo_id, ticker=ticker,
                event_type=str(ev["event_type"]), direction=str(ev["direction"]),
                segment=str(ev["segment"]), event_ts=signal_ts,
                reason_code="neutral_not_traded",
                detail="базовый режим Stage 4.1: neutral не открывается"))
            continue
        signal_idx = ts_index.get(signal_ts)
        if signal_idx is None:
            exclusions.append(ExclusionRecord(
                combo_id=combo.combo_id, ticker=ticker,
                event_type=str(ev["event_type"]), direction=str(ev["direction"]),
                segment=str(ev["segment"]), event_ts=signal_ts,
                reason_code=EX_UNKNOWN_EVENT,
                detail="сигнальный бар не найден в подготовленных барах (громкая фиксация)"))
            continue
        if signal_idx < position_open_until:
            exclusions.append(ExclusionRecord(
                combo_id=combo.combo_id, ticker=ticker,
                event_type=str(ev["event_type"]), direction=str(ev["direction"]),
                segment=str(ev["segment"]), event_ts=signal_ts,
                reason_code=EX_POSITION_OPEN,
                detail="позиция по тикеру открыта до бара выхода предыдущей сделки"))
            continue
        atr_signal = float(frame["atr"].iloc[signal_idx])
        plan, reason = resolve_entry(ticker_bars, signal_idx, direction, atr_signal)
        if plan is None:
            exclusions.append(ExclusionRecord(
                combo_id=combo.combo_id, ticker=ticker,
                event_type=str(ev["event_type"]), direction=str(ev["direction"]),
                segment=str(ev["segment"]), event_ts=signal_ts,
                reason_code=reason, detail=""))
            continue
        trade = simulate_trade(combo, plan, direction, ticker_bars, meta, diag, costs)
        trades.append(trade)
        position_open_until = ts_index[trade.exit_bar_ts]

    return trades, exclusions, diag


def verify_diagnostics_consistency(trades: List[TradeRecord],
                                   diagnostics: Dict[Tuple[str, str], Diagnostics]
                                   ) -> None:
    """CORRECTION 02: структурные тождества диагностик (fail closed).

    Каждая завершённая сделка = ровно два исполнения (вход + выход) и ровно
    один выход одной из четырёх категорий (stop_hit / stop_gap_open /
    forced_segment / forced_data; принудительное закрытие на конце блока или
    данных — тоже выход с заполнением). Поэтому для каждой комбинации и
    сегмента обязаны выполняться:
      fills == 2 * n_trades
      stop_hit_exits + stop_gap_open_exits + forced_segment_exits
        + forced_data_exits == n_trades
    Остальные счётчики (ambiguous_same_bar_update_exits, be_activations,
    trail_activations, trail_updates) — маркеры, пересекающиеся с категориями
    выходов, в тождество не входят. Аварийное прерывание прогона не попадает
    в отчёт (fail closed до создания каталога результатов), поэтому исключений
    из правила нет.
    """
    n_trades: Dict[Tuple[str, str], int] = {}
    for t in trades:
        key = (t.combo_id, t.segment)
        n_trades[key] = n_trades.get(key, 0) + 1
    errors: List[str] = []
    for key in sorted(set(n_trades) | set(diagnostics)):
        d = diagnostics.get(key)
        if d is None:
            errors.append(f"{key[0]}/{key[1]}: отсутствует запись diagnostics")
            continue
        n = n_trades.get(key, 0)
        if d.fills != 2 * n:
            errors.append(f"{key[0]}/{key[1]}: fills={d.fills} != 2*n_trades={2 * n}")
        exits = (d.stop_hit_exits + d.stop_gap_open_exits
                 + d.forced_segment_exits + d.forced_data_exits)
        if exits != n:
            errors.append(f"{key[0]}/{key[1]}: сумма выходов={exits} != n_trades={n}")
    if errors:
        raise TradeMechanicsError(
            "несогласованность execution diagnostics (fail closed): "
            + " | ".join(errors))


def run_experiment(letter: str, ctx, cfg: Dict[str, Any]
                   ) -> Dict[str, Any]:
    """Прогон одного эксперимента: все комбинации x тикеры x сегменты.

    Домены сделок — блоки (continuity_id, segment), поэтому прогон по каждому
    сегменту независим: позиции не пересекают границы сегментов по построению,
    а учёт открытой позиции ведётся отдельно в каждом сегменте.
    Возвращает {letter, combos, trades, exclusions, diagnostics}.
    """
    from .experiments import experiment_combos
    from .execution import CostModel

    combos = experiment_combos(letter)
    costs = CostModel(
        commission_bps=cfg["costs"]["commission_bps"],
        slippage_bps=cfg["costs"]["slippage_bps"],
        spread_mode=cfg["costs"]["spread_mode"],
        spread_half_bps=cfg["costs"]["spread_half_bps"])
    costs.validate()
    if str(cfg.get("entry", {}).get("on_position_open", "skip")) != "skip":
        raise TradeMechanicsError(
            "entry.on_position_open: в v1.0.0 поддерживается только 'skip'")

    trades: List[TradeRecord] = []
    exclusions: List[ExclusionRecord] = []
    diagnostics: Dict[Tuple[str, str], Diagnostics] = {}
    segments = ("is", "val", "oos")
    for combo in combos:
        for ticker in sorted(ctx.bars):
            ticker_bars = ctx.bars[ticker]
            ev_t = ctx.events[ctx.events["ticker"] == ticker]
            for seg in segments:
                ev_ts = ev_t[ev_t["segment"] == seg]
                # CORRECTION 02: одна diagnostics на (combo, seg), НАКАПЛИВАЕТСЯ
                # по всем тикерам (ранее пересоздавалась на каждом тикере и
                # перезаписывала словарь — выживали счётчики только последнего
                # тикера, fills не соответствовали 2*n_trades).
                diag = diagnostics.setdefault((combo.combo_id, seg), Diagnostics())
                if len(ev_ts) == 0:
                    continue
                t, e, _ = run_combo_on_ticker(combo, ticker, ticker_bars,
                                              ev_ts, costs, diag)
                trades.extend(t)
                exclusions.extend(e)
    verify_diagnostics_consistency(trades, diagnostics)
    return {"letter": str(letter).upper(), "combos": combos,
            "trades": trades, "exclusions": exclusions,
            "diagnostics": diagnostics}
