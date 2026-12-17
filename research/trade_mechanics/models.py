"""Stage 4: модели данных, константы и ошибки.

Все записи сделок и исключений сериализуются в CSV одной функцией to_row();
единицы измерения зафиксированы в докстрингах и отчёте:
  * цены и дистанции — единицы цены инструмента (price units);
  * доходность сделки — проценты относительно цены входа (percent of entry);
  * R — множитель начального риска (риск = |вход − начальный SL| в цене);
  * издержки — доля цены за заполнение (bps of fill price, 1 bps = 0.01%).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

LONG = "long"
SHORT = "short"
DIRECTIONS = (LONG, SHORT)
DIRECTION_BY_EVENT = {"up": LONG, "down": SHORT}  # neutral — не сделка (базовый режим)


class TradeMechanicsError(RuntimeError):
    """Fail-closed ошибка Stage 4 (некорректный вход, конфигурация или инвариант)."""


# ------------------------------------------------------------- коды выхода
EXIT_STOP_HIT = "stop_hit"              # стоп достигнут внутри бара
EXIT_STOP_GAP_OPEN = "stop_gap_open"    # открытие бара уже за стопом -> по Open
EXIT_FORCED_SEGMENT = "forced_end_of_segment"    # конец блока continuity_id+segment
EXIT_FORCED_DATA = "forced_end_of_data"          # конец данных тикера

# Какой механизм держал стоп в момент выхода (атрибуция уровня стопа)
RULE_INITIAL_SL = "initial_sl"
RULE_BREAKEVEN = "breakeven"
RULE_TRAILING = "trailing"

# --------------------------------------------------------- коды исключений
EX_NO_NEXT_BAR = "no_next_bar"                      # следующего бара нет (конец данных)
EX_OTHER_CONTINUITY = "next_bar_other_continuity"   # следующий бар в другом continuity
EX_OTHER_SEGMENT = "next_bar_other_segment"         # следующий бар в другом сегменте IS/VAL/OOS
EX_INSUFFICIENT_ATR = "insufficient_atr_history"    # ATR на сигнальном баре не рассчитан
EX_NEUTRAL = "neutral_not_traded"                   # neutral не открывается в базовом режиме
EX_POSITION_OPEN = "event_skipped_position_open"    # позиция по тикеру уже открыта
EX_UNKNOWN_EVENT = "event_not_in_market_data"       # событие не найдено в подготовленных барах

REASON_LABELS = {
    EX_NO_NEXT_BAR: "нет следующего бара (конец данных)",
    EX_OTHER_CONTINUITY: "следующий бар в другом continuity_id (разрыв сессии/данных)",
    EX_OTHER_SEGMENT: "следующий бар в другом сегменте IS/VAL/OOS",
    EX_INSUFFICIENT_ATR: "недостаточно истории для ATR(14) на сигнальном баре",
    EX_NEUTRAL: "direction=neutral — направленная сделка не открывается",
    EX_POSITION_OPEN: "позиция по тикеру уже открыта (event_policy.when_position_open=skip)",
    EX_UNKNOWN_EVENT: "событие не сопоставлено с барами подготовленных данных",
}


@dataclass
class Combo:
    """Фиксированная комбинация параметров одного эксперимента.

    sl_mult — множитель ATR начального стопа; be_trigger_r — порог перевода в
    безубыток в R (None = без breakeven); trail_activation_r / trail_atr —
    активация и дистанция трейлинга (None = без trailing).
    """
    combo_id: str
    sl_mult: float
    be_trigger_r: Optional[float] = None
    trail_activation_r: Optional[float] = None
    trail_atr: Optional[float] = None

    def params(self) -> Dict[str, Any]:
        return {
            "sl_atr_mult": self.sl_mult,
            "breakeven_trigger_r": self.be_trigger_r,
            "trailing_activation_r": self.trail_activation_r,
            "trailing_distance_atr": self.trail_atr,
        }


@dataclass
class TradeRecord:
    """Одна смоделированная сделка (единица измерения — одна акция/лот)."""
    combo_id: str
    ticker: str
    event_type: str
    direction: str                 # long / short
    segment: str                   # is / val / oos
    continuity_id: str
    event_ts: pd.Timestamp
    signal_bar_ts: pd.Timestamp
    entry_bar_ts: pd.Timestamp
    entry_price: float             # Open бара входа (сырая цена)
    entry_fill: float              # цена входа с учётом неблагоприятных издержек
    sl_initial: float
    atr: float
    risk_dist: float               # |entry_price - sl_initial| (цена)
    exit_bar_ts: pd.Timestamp
    exit_fill: float
    exit_reason: str               # EXIT_* константа
    exit_rule: str                 # RULE_* атрибуция стопа (для forced — 'forced')
    bars_held: int
    holding_minutes: float
    pnl_gross: float               # цена за единицу, БЕЗ издержек (направление учтено)
    pnl_net: float                 # цена за единицу, после всех издержек
    return_pct_gross: float        # % от entry_price, до издержек
    return_pct_net: float          # % от entry_price, после издержек
    r_gross: float                 # pnl_gross / risk_dist
    r_net: float                   # pnl_net / risk_dist
    mae_r: float                   # максимум неблагоприятного экскурса, в R (<=0)
    mfe_r: float                   # максимум благоприятного экскурса, в R (>=0)
    commission_cost: float         # суммарная комиссия (цена за единицу)
    slippage_cost: float           # суммарное неблагоприятное проскальзывание (цена)
    spread_cost: float             # суммарная стоимость половины спреда (цена)

    def to_row(self) -> Dict[str, Any]:
        d = self.__dict__.copy()
        for k in ("event_ts", "signal_bar_ts", "entry_bar_ts", "exit_bar_ts"):
            d[k] = pd.Timestamp(d[k]).isoformat()
        return d

    TRADE_COLUMNS = ["combo_id", "ticker", "event_type", "direction", "segment",
                     "continuity_id", "event_ts", "signal_bar_ts", "entry_bar_ts",
                     "entry_price", "entry_fill", "sl_initial", "atr", "risk_dist",
                     "exit_bar_ts", "exit_fill", "exit_reason", "exit_rule",
                     "bars_held", "holding_minutes", "pnl_gross", "pnl_net",
                     "return_pct_gross", "return_pct_net", "r_gross", "r_net",
                     "mae_r", "mfe_r", "commission_cost", "slippage_cost",
                     "spread_cost"]


@dataclass
class ExclusionRecord:
    """Исключённое событие (сделка не открыта) с явной причиной."""
    combo_id: str
    ticker: str
    event_type: str
    direction: str
    segment: str
    event_ts: pd.Timestamp
    reason_code: str
    detail: str = ""
    count: int = 1                 # >1 для агрегированных причин (per-combo)

    def to_row(self) -> Dict[str, Any]:
        d = self.__dict__.copy()
        d["event_ts"] = pd.Timestamp(d["event_ts"]).isoformat() if d["event_ts"] is not None else ""
        return d

    EXCLUSION_COLUMNS = ["combo_id", "ticker", "event_type", "direction", "segment",
                         "event_ts", "reason_code", "reason_label", "detail", "count"]


@dataclass
class Diagnostics:
    """Счётчики консервативного исполнения для одной комбинации и сегмента."""
    fills: int = 0
    stop_hit_exits: int = 0
    stop_gap_open_exits: int = 0
    forced_segment_exits: int = 0
    forced_data_exits: int = 0
    ambiguous_same_bar_update_exits: int = 0   # «обновили стоп и тут же достигли» — конс. выход
    be_activations: int = 0
    trail_activations: int = 0
    trail_updates: int = 0
    slippage_fills: int = 0
    total_slippage_cost: float = 0.0
    total_spread_cost: float = 0.0
    total_commission: float = 0.0

    def to_row(self, combo_id: str, segment: str) -> Dict[str, Any]:
        d = {"combo_id": combo_id, "segment": segment}
        d.update(self.__dict__)
        return d

    DIAG_COLUMNS = ["combo_id", "segment", "fills", "stop_hit_exits",
                    "stop_gap_open_exits", "forced_segment_exits",
                    "forced_data_exits", "ambiguous_same_bar_update_exits",
                    "be_activations", "trail_activations", "trail_updates",
                    "slippage_fills", "total_slippage_cost", "total_spread_cost",
                    "total_commission"]
