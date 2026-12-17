"""Stage 4: метрики сделок (до и после транзакционных издержек).

Единицы (зафиксированы в STAGE4_METHODLOGY.md):
  * return_pct — проценты цены входа за сделку (% of entry price);
  * R — множитель начального риска;
  * drawdown — процентные пункты кумулятивной кривой сложением return_pct
    сделок по порядку закрытия (без компаундинга; не кривая капитала);
  * Profit Factor — сумма прибылей / |сумма убытков| (net, по pnl за единицу);
    если убыточных сделок нет — NaN (не 0) с пометкой в отчёте;
  * отсутствующие значения не заменяются нулями (NaN -> пустая ячейка CSV).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .models import TradeRecord

METRIC_COLUMNS = [
    "n_trades", "n_excluded", "win_rate_net", "mean_return_net_pct",
    "median_return_net_pct", "mean_return_gross_pct", "median_return_gross_pct",
    "avg_win_net_pct", "avg_loss_net_pct", "profit_factor_net",
    "max_drawdown_pct", "max_losing_streak", "mean_r_net", "median_r_net",
    "expectancy_r_net", "mean_mae_r", "mean_mfe_r",
    "avg_holding_minutes", "median_holding_minutes",
    "exit_stop_hit", "exit_stop_gap_open", "exit_breakeven_rule",
    "exit_trailing_rule", "exit_initial_sl_rule", "exit_forced_segment",
    "exit_forced_data", "long_trades", "short_trades",
    "total_commission_price_units", "total_slippage_price_units",
    "total_spread_price_units", "commission_bps_of_turnover",
]


def compute_metrics(trades: List[TradeRecord], n_excluded: int) -> Dict[str, Any]:
    """Все метрики раздела 10 ТЗ для списка сделок (может быть пустым)."""
    m: Dict[str, Any] = {k: np.nan for k in METRIC_COLUMNS}
    m["n_trades"] = int(len(trades))
    m["n_excluded"] = int(n_excluded)
    if not trades:
        return m
    ret_net = np.array([t.return_pct_net for t in trades], dtype=float)
    ret_gross = np.array([t.return_pct_gross for t in trades], dtype=float)
    r_net = np.array([t.r_net for t in trades], dtype=float)
    pnl_net = np.array([t.pnl_net for t in trades], dtype=float)
    holding = np.array([t.holding_minutes for t in trades], dtype=float)

    wins = pnl_net > 0
    losses = pnl_net < 0
    m["win_rate_net"] = float(wins.mean())
    m["mean_return_net_pct"] = float(ret_net.mean())
    m["median_return_net_pct"] = float(np.median(ret_net))
    m["mean_return_gross_pct"] = float(ret_gross.mean())
    m["median_return_gross_pct"] = float(np.median(ret_gross))
    m["avg_win_net_pct"] = float(ret_net[wins].mean()) if wins.any() else np.nan
    m["avg_loss_net_pct"] = float(ret_net[losses].mean()) if losses.any() else np.nan
    gains = pnl_net[wins].sum() if wins.any() else 0.0
    drains = pnl_net[losses].sum() if losses.any() else 0.0
    m["profit_factor_net"] = float(gains / abs(drains)) if drains < 0 else np.nan

    # просадка кумулятивной кривой (сложение return_pct, без компаундинга)
    equity = np.cumsum(ret_net)
    peak = np.maximum.accumulate(np.concatenate(([0.0], equity)))[1:]
    m["max_drawdown_pct"] = float(np.max(peak - equity)) if len(equity) else 0.0

    streak = best = 0
    for v in pnl_net:
        if v < 0:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    m["max_losing_streak"] = int(best)

    m["mean_r_net"] = float(r_net.mean())
    m["median_r_net"] = float(np.median(r_net))
    m["expectancy_r_net"] = float(r_net.mean())
    m["mean_mae_r"] = float(np.mean([t.mae_r for t in trades]))
    m["mean_mfe_r"] = float(np.mean([t.mfe_r for t in trades]))
    m["avg_holding_minutes"] = float(holding.mean())
    m["median_holding_minutes"] = float(np.median(holding))

    reasons = pd.Series([t.exit_reason for t in trades]).value_counts().to_dict()
    rules = pd.Series([t.exit_rule for t in trades]).value_counts().to_dict()
    m["exit_stop_hit"] = int(reasons.get("stop_hit", 0))
    m["exit_stop_gap_open"] = int(reasons.get("stop_gap_open", 0))
    m["exit_forced_segment"] = int(reasons.get("forced_end_of_segment", 0))
    m["exit_forced_data"] = int(reasons.get("forced_end_of_data", 0))
    m["exit_breakeven_rule"] = int(rules.get("breakeven", 0))
    m["exit_trailing_rule"] = int(rules.get("trailing", 0))
    m["exit_initial_sl_rule"] = int(rules.get("initial_sl", 0))
    m["long_trades"] = int(sum(1 for t in trades if t.direction == "long"))
    m["short_trades"] = int(sum(1 for t in trades if t.direction == "short"))
    m["total_commission_price_units"] = float(sum(t.commission_cost for t in trades))
    m["total_slippage_price_units"] = float(sum(t.slippage_cost for t in trades))
    m["total_spread_price_units"] = float(sum(t.spread_cost for t in trades))
    turnover = float(sum(t.entry_fill + t.exit_fill for t in trades))
    m["commission_bps_of_turnover"] = (float(sum(t.commission_cost for t in trades)
                                             / turnover * 1e4) if turnover > 0 else np.nan)
    return m
