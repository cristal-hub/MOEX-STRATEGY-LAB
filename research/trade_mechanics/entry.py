"""Stage 4: модель входа Next Bar Open.

Правила (зафиксированы ТЗ Stage 4):
  * событие фиксируется после закрытия сигнального 5m-бара;
  * вход — по Open СЛЕДУЮЩЕГО бара; сигнальный бар не может быть баром входа;
  * будущие значения OHLCV при решении о входе не используются;
  * up -> long, down -> short, neutral -> не открывается (базовый режим);
  * вход запрещён, если следующего бара нет, он в другом continuity_id,
    другом сегменте IS/VAL/OOS или вне временной политики (бары вне политики
    отфильтрованы на этапе подготовки, поэтому «вне политики» = «нет бара»);
  * вторая позиция по тикеру, пока первая открыта, не открывается
    (политика event_policy.when_position_open — только 'skip' в v1.0.0).

Следующий бар = следующая СТРОКА подготовленного фрейма внутри того же блока
(continuity_id + segment). Ближайший следующий торговый 5m-бар: если прямой
следующий 5-минутный слот отсутствует в данных (реальный пропуск внутри
сессии <= порога политики), вход выполняется по ближайшему доступному бару
того же блока — так же, как Stage 2 определяет окно t+1 для событий.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from .models import (DIRECTION_BY_EVENT, EX_INSUFFICIENT_ATR, EX_NEUTRAL,
                     EX_NO_NEXT_BAR, EX_OTHER_CONTINUITY, EX_OTHER_SEGMENT,
                     LONG, SHORT)


@dataclass
class EntryPlan:
    """Успешный план входа (без цены исполнения — цену даёт execution)."""
    entry_bar_idx: int          # индекс бара входа в фрейме тикера
    signal_bar_idx: int
    entry_price: float          # Open бара входа (сырая цена OHLC)
    entry_bar_ts: pd.Timestamp
    atr_signal: float           # ATR на сигнальном баре (только прошлые данные)


def resolve_direction(event_direction: str) -> Optional[str]:
    """up/down -> long/short; neutral -> None (не сделка в базовом режиме)."""
    return DIRECTION_BY_EVENT.get(str(event_direction).lower())


def resolve_entry(ticker_bars, signal_bar_idx: int, direction: str,
                  atr_value: Optional[float]) -> tuple[Optional[EntryPlan], Optional[str]]:
    """Вход Next Bar Open или явная причина исключения.

    ticker_bars — TickerBars; signal_bar_idx — индекс сигнального бара;
    direction — long/short. Возвращает (EntryPlan, None) или (None, причина).
    Вход только внутри блока (continuity_id, segment) сигнального бара.
    """
    frame = ticker_bars.frame
    n = len(frame)
    if signal_bar_idx < 0 or signal_bar_idx >= n:
        return None, EX_NO_NEXT_BAR
    if direction not in (LONG, SHORT):
        # нейтральное направление не открывается в базовом эксперименте
        return None, EX_NEUTRAL
    if atr_value is None or not pd.notna(atr_value) or atr_value <= 0:
        return None, EX_INSUFFICIENT_ATR

    block = ticker_bars.block_of(signal_bar_idx)
    if block is None:
        return None, EX_NO_NEXT_BAR
    block_start, block_end = block
    entry_idx = signal_bar_idx + 1
    if entry_idx >= block_end:
        # следующего бара внутри блока нет; диагностируем точную причину по
        # полному фрейму (конец данных / смена continuity / смена сегмента)
        if entry_idx >= n:
            return None, EX_NO_NEXT_BAR
        cid_same = frame["continuity_id"].iloc[entry_idx] == frame["continuity_id"].iloc[signal_bar_idx]
        if not cid_same:
            return None, EX_OTHER_CONTINUITY
        return None, EX_OTHER_SEGMENT
    if entry_idx <= signal_bar_idx:  # инвариант: вход строго после сигнала
        return None, EX_NO_NEXT_BAR
    entry_price = float(frame["open"].iloc[entry_idx])
    if not pd.notna(entry_price) or entry_price <= 0:
        # битая цена входа невозможна (строки с ошибками удалены на подготовке),
        # но fail closed вместо молчаливого пропуска
        return None, EX_NO_NEXT_BAR
    return EntryPlan(entry_bar_idx=entry_idx, signal_bar_idx=signal_bar_idx,
                     entry_price=entry_price,
                     entry_bar_ts=pd.Timestamp(frame["timestamp"].iloc[entry_idx]),
                     atr_signal=float(atr_value)), None
