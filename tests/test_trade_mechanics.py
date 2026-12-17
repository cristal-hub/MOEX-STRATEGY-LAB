"""Тесты Stage 4: механика сделки (модульные + интеграционные).

Модульные тесты используют ручные бары с заранее посчитанными ожиданиями
(tests/trade_mechanics_fixtures.py); интеграционные — настоящий конвейер
Stage 2 на синтетических CSV. Все тесты локальны (без сети), данные во
временных каталогах pytest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest

from research.trade_mechanics.entry import (resolve_direction, resolve_entry)
from research.trade_mechanics.execution import (EXIT_FORCED_DATA,
                                                EXIT_FORCED_SEGMENT,
                                                EXIT_STOP_GAP_OPEN,
                                                EXIT_STOP_HIT, CostModel,
                                                open_position, run_trade_loop)
from research.trade_mechanics.experiments import (ATR_MULTIPLIERS,
                                                  BREAKEVEN_TRIGGERS_R,
                                                  EXPERIMENT_ORDER,
                                                  TRAIL_ACTIVATIONS_R,
                                                  TRAIL_DISTANCES_ATR,
                                                  experiment_combos,
                                                  expected_combo_counts,
                                                  verify_grids)
from research.trade_mechanics.metrics import compute_metrics
from research.trade_mechanics.models import (Combo, Diagnostics,
                                             ExclusionRecord,
                                             TradeMechanicsError,
                                             TradeRecord, LONG, SHORT,
                                             RULE_BREAKEVEN, RULE_INITIAL_SL,
                                             RULE_TRAILING)
from research.trade_mechanics.risk import (breakeven_update,
                                           initial_stop, trailing_update)
from research.trade_mechanics.simulation import (run_combo_on_ticker,
                                                 simulate_trade)
from research.trade_mechanics.validation import (load_stage4_settings,
                                                 validate_stage4_config)

import trade_mechanics_fixtures as fx

D0 = "2026-03-02"  # понедельник, без праздников


def _b(hhmm, o, h, l, c, cid="T_d1", seg="is", v=1000.0):
    return {"day": D0, "hhmm": hhmm, "o": o, "h": h, "l": l, "c": c,
            "cid": cid, "seg": seg, "v": v}


def _run_one_trade(rows, combo, direction="up", atr_values=None, costs=None,
                   event=None):
    """Одно событие -> одна сделка (модульный сценарий)."""
    bars = fx.fake_bars(rows, atr_values=atr_values)
    events = fx.events_frame([event or fx.event_row(D0, "10:00", direction)])
    costs = costs or CostModel()
    trades, exclusions, diag = run_combo_on_ticker(combo, "TEST", bars,
                                                   events, costs)
    return trades, exclusions, diag


def _ts(hhmm):
    return fx.ts(D0, hhmm)


ZERO = CostModel()


# ---------------------------------------------------------------- данные

class TestMarketDataValidation:
    """Валидация данных на уровне Stage 4 (подготовка баров, fail closed)."""

    def _prepare(self, tmp_path, rows_by_ticker):
        from research.trade_mechanics.market_data import (load_stage2_report,
                                                          prepare_market_data)
        report = fx.build_stage2_report(tmp_path, rows_by_ticker)
        stage2 = load_stage2_report(report)
        return prepare_market_data(tmp_path / "raw", stage2), stage2

    def test_conflicting_duplicates_fail_closed(self, tmp_path):
        rows = fx.generate_week("TEST")
        # конфликтующий дубликат: тот же timestamp, другие OHLC (fail closed)
        conflicting = dict(rows[0])
        conflicting.update({"o": 111.0, "h": 112.0, "l": 110.0, "c": 111.5, "v": 5})
        rows.append(conflicting)
        with pytest.raises(TradeMechanicsError):
            self._prepare(tmp_path, {"TEST": rows})

    def test_exact_duplicates_dropped_loudly(self, tmp_path):
        rows = fx.generate_week("TEST")
        rows.append(dict(rows[0]))  # полная копия первой строки
        (bars, ctx), _ = self._prepare(tmp_path, {"TEST": rows})
        msgs = " | ".join(l["message"] for l in ctx.load_log)
        assert "дубликат" in msgs.lower()

    def test_error_rows_dropped_loudly(self, tmp_path):
        rows = fx.generate_week("TEST")
        bad = {"day": D0, "hhmm": "12:00", "o": "nan", "h": "nan", "l": "nan",
               "c": "nan", "v": 0}
        rows.insert(40, bad)
        (bars, ctx), _ = self._prepare(tmp_path, {"TEST": rows})
        msgs = " | ".join(l["message"] for l in ctx.load_log)
        assert "строк с ошибками" in msgs

    def test_wrong_time_order_sorted(self, tmp_path):
        rows = fx.generate_week("TEST")
        rows[10], rows[12] = rows[12], rows[10]  # перестановка двух строк
        (bars, ctx), _ = self._prepare(tmp_path, {"TEST": rows})
        f = bars["TEST"].frame
        assert f["timestamp"].is_monotonic_increasing

    def test_event_segments_verified(self, tmp_path):
        (bars, ctx), stage2 = self._prepare(tmp_path, {"TEST": fx.generate_week("TEST")})
        # границы восстановлены и согласованы с outcomes.csv: событие с меткой
        # segment='oos' обязано быть >= val_end
        ev = ctx.events
        assert len(ev) > 0
        assert ((ev["segment"] == "is") == (ev["timestamp"] < ctx.is_end)).all()
        assert ((ev["segment"] == "oos") == (ev["timestamp"] >= ctx.val_end)).all()

    def test_tampered_segment_fractions_fail_closed(self, tmp_path):
        rows = fx.generate_week("TEST")
        report = fx.build_stage2_report(tmp_path, {"TEST": rows})
        # подмена долей сегментов в снимке Stage 2 -> границы «поплывут» ->
        # fail closed (сверка с метками segment outcomes.csv)
        snap = json.loads((report / "config_snapshot.json").read_text(encoding="utf-8"))
        snap["settings"]["segments"] = {"is": 0.5, "val": 0.25, "oos": 0.25}
        (report / "config_snapshot.json").write_text(json.dumps(snap, ensure_ascii=False),
                                                     encoding="utf-8")
        from research.trade_mechanics.market_data import (load_stage2_report,
                                                          prepare_market_data)
        stage2 = load_stage2_report(report)
        with pytest.raises(TradeMechanicsError, match="fail closed|segment"):
            prepare_market_data(tmp_path / "raw", stage2)


# ------------------------------------------------------------------ вход

class TestEntry:
    def test_entry_only_at_next_bar_open(self):
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.1, 100.3, 98.8, 99.0)]
        combo = Combo("T", sl_mult=1.0)
        trades, _, _ = _run_one_trade(rows, combo)
        assert len(trades) == 1
        t = trades[0]
        assert t.entry_price == pytest.approx(100.2)  # Open следующего бара
        assert t.entry_bar_ts == _ts("10:05")
        assert t.signal_bar_ts == _ts("10:00")        # сигнальный бар != бар входа
        assert t.bars_held >= 1

    def test_no_lookahead_entry_and_stop(self):
        """Будущие бары (после выхода) не влияют на вход/SL/ATR."""
        base = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.1, 100.3, 98.8, 99.0)]
        combo = Combo("T", sl_mult=1.0)
        t1 = _run_one_trade(base, combo)[0][0]
        future_a = base + [_b("10:15", 90.0, 90.5, 89.5, 90.0)]
        future_b = base + [_b("10:15", 150.0, 150.5, 149.5, 150.0)]
        t2 = _run_one_trade(future_a, combo)[0][0]
        t3 = _run_one_trade(future_b, combo)[0][0]
        for t in (t2, t3):
            assert (t.entry_price, t.sl_initial, t.atr, t.exit_fill) == \
                   (t1.entry_price, t1.sl_initial, t1.atr, t1.exit_fill)

    def test_long_short_directions(self):
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.1, 100.3, 98.8, 99.0)]
        long_t, _, _ = _run_one_trade(rows, Combo("T", sl_mult=1.0), direction="up")
        assert long_t[0].direction == LONG
        assert long_t[0].pnl_gross == pytest.approx(-1.0)
        rows_short = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                      _b("10:05", 100.2, 100.4, 99.9, 100.2),   # вход short: SL=101.2
                      _b("10:10", 100.3, 100.7, 100.0, 100.4),  # h < 101.2: живём
                      _b("10:15", 99.8, 100.4, 99.5, 99.8)]     # конец данных: forced
        short_t, _, _ = _run_one_trade(rows_short, Combo("T", sl_mult=1.0),
                                       direction="down")
        assert short_t[0].direction == SHORT
        assert short_t[0].exit_reason == EXIT_FORCED_DATA
        assert short_t[0].pnl_gross == pytest.approx(100.2 - 99.8)  # short на снижении в плюс

    def test_neutral_not_traded(self):
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4)]
        _, excl, _ = _run_one_trade(rows, Combo("T", sl_mult=1.0), direction="neutral")
        assert len(excl) == 1
        assert excl[0].reason_code == "neutral_not_traded"

    def test_second_position_skipped_until_exit(self):
        bars = fx.fake_bars([
            _b("10:00", 100.0, 100.5, 99.5, 100.0),
            _b("10:05", 100.2, 100.6, 99.9, 100.4),   # вход t1
            _b("10:10", 100.3, 100.5, 99.8, 100.0),   # e2: позиция открыта -> skip
            _b("10:15", 99.4, 100.0, 98.9, 99.3),     # t1: стоп (l=98.9 <= 99.2), fill 99.2
            _b("10:20", 99.5, 100.0, 99.0, 99.8),     # e3: после выхода t1 -> сделка
            _b("10:25", 99.9, 100.3, 99.6, 100.1),    # вход t2
            _b("10:30", 100.0, 100.2, 99.7, 99.9),
        ])
        events = fx.events_frame([fx.event_row(D0, "10:00"), fx.event_row(D0, "10:10"),
                                  fx.event_row(D0, "10:20")])
        trades, excl, _ = run_combo_on_ticker(Combo("T", sl_mult=1.0), "TEST",
                                              bars, events, ZERO)
        assert len(trades) == 2
        assert trades[0].entry_bar_ts == _ts("10:05")
        assert trades[1].entry_bar_ts == _ts("10:25")
        assert [e.reason_code for e in excl] == ["event_skipped_position_open"]
        assert excl[0].event_ts == _ts("10:10")

    def test_entry_block_reasons(self):
        # смена continuity: сигнальный бар последний в блоке
        bars = fx.fake_bars([
            _b("10:00", 100.0, 100.5, 99.5, 100.0, cid="A"),
            _b("10:05", 100.2, 100.6, 99.9, 100.4, cid="B"),
        ])
        trades, excl, _ = run_combo_on_ticker(Combo("T", sl_mult=1.0), "TEST",
                                              bars, fx.events_frame(
            [fx.event_row(D0, "10:00")]), ZERO)
        assert not trades and excl[0].reason_code == "next_bar_other_continuity"
        # смена сегмента при том же continuity
        bars2 = fx.fake_bars([
            _b("10:00", 100.0, 100.5, 99.5, 100.0, cid="A", seg="is"),
            _b("10:05", 100.2, 100.6, 99.9, 100.4, cid="A", seg="val"),
        ])
        _, excl2, _ = run_combo_on_ticker(Combo("T", sl_mult=1.0), "TEST", bars2,
                                          fx.events_frame([fx.event_row(D0, "10:00")]),
                                          ZERO)
        assert excl2[0].reason_code == "next_bar_other_segment"
        # нет следующего бара
        bars3 = fx.fake_bars([_b("10:00", 100.0, 100.5, 99.5, 100.0)])
        _, excl3, _ = run_combo_on_ticker(Combo("T", sl_mult=1.0), "TEST", bars3,
                                          fx.events_frame([fx.event_row(D0, "10:00")]),
                                          ZERO)
        assert excl3[0].reason_code == "no_next_bar"


# ------------------------------------------------------------- stop loss

class TestStopLoss:
    def test_sl_formulas_long_short(self):
        sl, dist = initial_stop(100.0, 2.0, 1.5, LONG)
        assert sl == pytest.approx(97.0) and dist == pytest.approx(3.0)
        sl, dist = initial_stop(100.0, 2.0, 1.5, SHORT)
        assert sl == pytest.approx(103.0) and dist == pytest.approx(3.0)

    def test_atr_grid(self):
        assert ATR_MULTIPLIERS == [1.0, 1.5, 2.0, 2.5]

    def test_insufficient_atr_history_excluded(self):
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4)]
        _, excl, _ = _run_one_trade(rows, Combo("T", sl_mult=1.0),
                                    atr_values=[None, 1.0])
        assert excl[0].reason_code == "insufficient_atr_history"

    def test_stop_hit_fill_at_stop_level(self):
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.1, 100.3, 98.8, 99.0)]
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0))
        t = trades[0]
        assert t.exit_fill == pytest.approx(99.2)          # уровень стопа
        assert t.exit_reason == EXIT_STOP_HIT
        assert t.exit_rule == RULE_INITIAL_SL
        assert t.sl_initial == pytest.approx(99.2)
        assert t.risk_dist == pytest.approx(1.0)

    def test_risk_never_expands_end_to_end(self):
        """BE/Trailing не двигают стоп в сторону увеличения риска."""
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.4, 100.8, 100.3, 100.6),
                _b("10:15", 100.5, 100.9, 100.4, 100.8),
                _b("10:20", 100.6, 100.7, 100.0, 100.2),
                _b("10:25", 100.2, 100.4, 100.0, 100.1)]
        combo = Combo("T", sl_mult=1.0, be_trigger_r=0.5,
                      trail_activation_r=1.0, trail_atr=1.0)
        trades, _, diag = _run_one_trade(rows, combo)
        t = trades[0]
        # стопы монотонны: начальный 99.2 -> BE 100.2; выход не ниже начального SL
        assert t.exit_fill >= t.sl_initial - 1e-9
        assert t.exit_fill == pytest.approx(100.2)  # выход по уровню безубытка
        assert t.exit_rule == RULE_BREAKEVEN


# -------------------------------------------------------------- breakeven

class TestBreakeven:
    def _be_rows(self):
        return [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),   # h<100.7: BE не активен
                _b("10:10", 100.4, 100.8, 100.3, 100.6),  # BE активен, стоп=100.2
                _b("10:15", 100.5, 100.7, 100.1, 100.3),  # выход по BE
                _b("10:20", 100.3, 100.5, 99.8, 100.0)]

    def test_be_activates_only_after_threshold(self):
        trades, _, diag = _run_one_trade(self._be_rows(),
                                         Combo("T", sl_mult=1.0, be_trigger_r=0.5))
        t = trades[0]
        assert t.exit_fill == pytest.approx(100.2)  # уровень входа
        assert t.exit_rule == RULE_BREAKEVEN
        assert diag.be_activations == 1
        assert diag.ambiguous_same_bar_update_exits == 0
        # активация именно на баре 10:10 (первое достижение 0.5R)
        assert t.exit_bar_ts == _ts("10:15")

    def test_be_threshold_not_reached_no_activation(self):
        # максимум +0.4R < порога 0.5R: выход по начальному SL, не по BE
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.4, 100.6, 98.9, 99.2)]  # low <= 99.2, high < 100.7
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0, be_trigger_r=0.5))
        assert trades[0].exit_rule == RULE_INITIAL_SL
        assert trades[0].exit_fill == pytest.approx(99.2)
        assert diag.be_activations == 0

    def test_be_never_moves_back(self):
        # после активации стоп остаётся на входе при новых меньших экстремумах
        state_bars = self._be_rows()
        trades, _, _ = _run_one_trade(state_bars,
                                      Combo("T", sl_mult=1.0, be_trigger_r=0.5))
        assert trades[0].exit_fill == pytest.approx(100.2)
        # юнит: перенос назад невозможен
        new_stop, activated = breakeven_update(LONG, 100.2, 100.2, 0.5, 1.0,
                                               bar_high=101.0, bar_low=99.0)
        assert activated is False and new_stop == 100.2

    def test_be_exit_with_costs_not_zero_pnl(self):
        """Выход по цене входа при ненулевой комиссии — НЕ нулевой результат."""
        costs = CostModel(commission_bps=10.0)
        trades, _, _ = _run_one_trade(self._be_rows(),
                                      Combo("T", sl_mult=1.0, be_trigger_r=0.5),
                                      costs=costs)
        t = trades[0]
        assert t.pnl_gross == pytest.approx(0.0)
        assert t.pnl_net < 0
        assert t.commission_cost == pytest.approx(
            t.entry_fill * 10.0 / 1e4 + t.exit_fill * 10.0 / 1e4)

    def test_be_no_lookahead(self):
        """Порог активации проверяется только по барам удержания (без будущего)."""
        rows = self._be_rows()
        combo = Combo("T", sl_mult=1.0, be_trigger_r=0.5)
        t1 = _run_one_trade(rows, combo)[0][0]
        rows_after_change = rows[:-1] + [_b("10:20", 200.0, 200.5, 199.5, 200.0)]
        t2 = _run_one_trade(rows_after_change, combo)[0][0]
        assert (t1.entry_price, t1.exit_fill, t1.exit_rule) == \
               (t2.entry_price, t2.exit_fill, t2.exit_rule)

    def test_be_and_sl_same_bar_worst_case(self):
        """Бар достигает и порога BE, и исходного SL: выход по ИСХОДНОМУ SL."""
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.4, 99.9, 100.2),
                _b("10:10", 100.2, 100.8, 99.0, 99.5)]  # h>=100.7 (BE) и l<=99.2 (SL)
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0, be_trigger_r=0.5))
        t = trades[0]
        assert t.exit_fill == pytest.approx(99.2)     # худший допустимый сценарий
        assert t.exit_rule == RULE_INITIAL_SL
        assert diag.ambiguous_same_bar_update_exits == 1


# ------------------------------------------------------------ trailing

class TestTrailing:
    def _trail_rows(self):
        return [_b("10:00", 100.0, 100.5, 99.5, 100.0),   # atr=1.0
                _b("10:05", 100.2, 101.3, 100.4, 101.0),  # активация: стоп 100.3
                _b("10:10", 101.0, 101.5, 100.6, 101.2),  # стоп 100.5
                _b("10:15", 101.2, 101.4, 100.4, 100.8),  # выход по 100.5
                _b("10:20", 100.8, 101.0, 100.3, 100.5)]

    def test_trail_long_update_math(self):
        trades, _, diag = _run_one_trade(self._trail_rows(),
                                         Combo("T", sl_mult=1.0,
                                               trail_activation_r=1.0, trail_atr=1.0))
        t = trades[0]
        assert t.exit_fill == pytest.approx(100.5)   # 101.5 - 1.0*ATR
        assert t.exit_rule == RULE_TRAILING
        assert diag.trail_activations == 1
        assert diag.trail_updates == 2  # i1: 99.2->100.3 (при активации), i2: ->100.5
        assert t.pnl_gross == pytest.approx(100.5 - 100.2)
        assert t.mfe_r == pytest.approx((101.5 - 100.2) / 1.0)

    def test_trail_short_update_math(self):
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 99.8, 99.9, 98.9, 99.2),      # вход short 99.8, SL 100.8;
                                                          # акт.: l=98.9 <= 98.8? нет ->
                                                          # порог 1.0R = 98.8; l=98.9
                                                          # не активирует!
                _b("10:10", 99.2, 99.6, 98.7, 99.0),      # l=98.7 <= 98.8: акт.,
                                                          # стоп = 98.7+1.0 = 99.7;
                                                          # h=99.6 < 99.7: живём
                _b("10:15", 99.1, 99.8, 98.8, 99.4)]      # h=99.8 >= 99.7: выход 99.7
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0,
                                                     trail_activation_r=1.0,
                                                     trail_atr=1.0), direction="down")
        t = trades[0]
        assert t.exit_fill == pytest.approx(99.7)
        assert t.exit_rule == RULE_TRAILING
        assert diag.trail_activations == 1
        assert t.pnl_gross == pytest.approx(99.8 - 99.7)

    def test_trail_activation_threshold_not_reached(self):
        # максимум +0.9R < порога 1.0R: трейлинг не активируется, выход по SL
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 101.1, 99.9, 100.8),
                _b("10:10", 100.8, 101.0, 98.9, 99.2)]   # low <= 99.2 -> SL
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0,
                                                     trail_activation_r=1.0,
                                                     trail_atr=1.0))
        assert trades[0].exit_rule == RULE_INITIAL_SL
        assert trades[0].exit_fill == pytest.approx(99.2)
        assert diag.trail_activations == 0

    def test_trail_monotonic_no_risk_expansion(self):
        # предложенный стоп ниже текущего (для long) игнорируется
        new_stop, updated = trailing_update(LONG, 100.5, 101.0, atr_prev=1.0,
                                            trail_atr=1.0)
        assert updated is False and new_stop is None  # 101.0-1.0=100.0 < 100.5
        new_stop, updated = trailing_update(SHORT, 99.0, 99.5, atr_prev=1.0,
                                            trail_atr=1.0)
        assert updated is False and new_stop is None  # 99.5+1.0=100.5 > 99.0

    def test_trail_no_future_extremes(self):
        """Экстремум трейлинга не берётся из будущих баров."""
        t1 = _run_one_trade(self._trail_rows(),
                            Combo("T", sl_mult=1.0, trail_activation_r=1.0,
                                  trail_atr=1.0))[0][0]
        # будущий бар с огромным high не меняет траекторию стопа до выхода
        rows_changed = self._trail_rows()[:-1] + [_b("10:20", 200.0, 250.0, 199.0, 200.0)]
        t2 = _run_one_trade(rows_changed,
                            Combo("T", sl_mult=1.0, trail_activation_r=1.0,
                                  trail_atr=1.0))[0][0]
        assert (t1.exit_fill, t1.exit_rule, t1.exit_bar_ts) == \
               (t2.exit_fill, t2.exit_rule, t2.exit_bar_ts)

    def test_trail_ambiguous_same_bar_conservative(self):
        """Активация и достижение нового стопа в одном баре -> выход этим баром."""
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 101.3, 100.0, 101.0)]  # h>=101.2 (акт.),
                                                          # l=100.0 <= 100.3
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0,
                                                     trail_activation_r=1.0,
                                                     trail_atr=1.0))
        t = trades[0]
        assert t.exit_fill == pytest.approx(100.3)
        assert t.exit_rule == RULE_TRAILING
        assert t.exit_bar_ts == _ts("10:05")
        assert diag.ambiguous_same_bar_update_exits == 1

    def test_trail_atr_prev_only_completed_bars(self):
        """ATR обновления = ATR последнего ЗАВЕРШЁННОГО бара (atr_prev)."""
        # atr[i]=2.0 для сигнального бара; на баре активации стоп = high - 1.0*atr[i0]
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 102.5, 99.0, 101.0)]
        trades, _, _ = _run_one_trade(rows, Combo("T", sl_mult=1.0,
                                                  trail_activation_r=1.0,
                                                  trail_atr=1.0),
                                      atr_values=[2.0, 2.0])
        # risk_dist = atr*mult = 2.0; SL = 98.2 не задет (l=99.0);
        # порог активации = 100.2 + 2.0 = 102.2 (h=102.5 достигает);
        # стоп = 102.5 - 1.0*atr_prev(=atr[i0]=2.0) = 100.5; l=99.0 <= 100.5
        # -> консервативный выход этим же баром по новому стопу
        assert trades[0].exit_fill == pytest.approx(102.5 - 2.0)
        assert trades[0].sl_initial == pytest.approx(98.2)


# ------------------------------------------------------------ исполнение

class TestExecution:
    def test_gap_through_stop_fills_at_open(self):
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 98.0, 98.5, 97.5, 98.2)]   # open уже за стопом
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0))
        t = trades[0]
        assert t.exit_reason == EXIT_STOP_GAP_OPEN
        assert t.exit_fill == pytest.approx(98.0 * (1 - 0.0))  # zero costs: Open
        assert t.pnl_gross == pytest.approx(98.0 - 100.2)
        assert diag.stop_gap_open_exits == 1
        # MFE не включает бар выхода; MAE включает точку заполнения
        assert t.mfe_r == pytest.approx(100.6 - 100.2)
        assert t.mae_r == pytest.approx(98.0 - 100.2)

    def test_intrabar_cross_fills_at_stop_with_slippage(self):
        costs = CostModel(slippage_bps=10.0)
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.1, 100.3, 98.8, 99.0)]  # low <= 99.2
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0), costs=costs)
        t = trades[0]
        assert t.exit_fill == pytest.approx(99.2 * 0.999)  # стоп минус проскальзывание
        assert t.entry_fill == pytest.approx(100.2 * 1.001)
        assert t.pnl_gross == pytest.approx(99.2 - 100.2)
        assert t.pnl_net == pytest.approx(t.exit_fill - t.entry_fill)
        assert t.slippage_cost == pytest.approx(100.2 * 0.001 + 99.2 * 0.001)
        assert diag.slippage_fills == 2

    def test_commission_accounting(self):
        costs = CostModel(commission_bps=5.0)
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.1, 100.3, 98.8, 99.0)]
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0), costs=costs)
        t = trades[0]
        expected_commission = t.entry_fill * 5.0 / 1e4 + t.exit_fill * 5.0 / 1e4
        assert t.commission_cost == pytest.approx(expected_commission)
        assert t.pnl_net == pytest.approx(t.pnl_gross - expected_commission)
        assert diag.total_commission == pytest.approx(expected_commission)

    def test_spread_scenario_mode(self):
        costs = CostModel(spread_mode="fixed_half_bps", spread_half_bps=5.0)
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.1, 100.3, 98.8, 99.0)]
        trades, _, _ = _run_one_trade(rows, Combo("T", sl_mult=1.0), costs=costs)
        t = trades[0]
        assert t.entry_fill == pytest.approx(100.2 * (1 + 5.0 / 1e4))
        assert t.exit_fill == pytest.approx(99.2 * (1 - 5.0 / 1e4))
        assert t.spread_cost == pytest.approx(100.2 * 5e-4 + 99.2 * 5e-4)
        assert t.slippage_cost == pytest.approx(0.0)

    def test_zero_spread_mode_rejects_half_bps(self):
        with pytest.raises(ValueError):
            CostModel(spread_mode="zero", spread_half_bps=5.0).validate()

    def test_forced_close_at_block_end(self):
        """Конец блока continuity: принудительное закрытие по Close, без переноса."""
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.4, 100.0, 100.3),
                _b("10:10", 100.3, 100.5, 100.1, 100.4),
                _b("10:15", 100.4, 100.6, 100.2, 100.5, cid="T_d2"),  # новый день
                _b("10:20", 100.5, 100.7, 100.3, 100.6, cid="T_d2")]
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0))
        t = trades[0]
        assert t.exit_reason == EXIT_FORCED_SEGMENT
        assert t.exit_fill == pytest.approx(100.4)   # Close последнего бара блока
        assert t.exit_bar_ts == _ts("10:10")
        assert t.exit_rule == "forced"
        assert diag.forced_segment_exits == 1

    def test_forced_close_at_end_of_data(self):
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.4, 100.0, 100.3),
                _b("10:10", 100.3, 100.5, 100.1, 100.4)]  # последний бар фрейма
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0))
        assert trades[0].exit_reason == EXIT_FORCED_DATA
        assert trades[0].exit_fill == pytest.approx(100.4)
        assert diag.forced_data_exits == 1

    def test_conservative_order_same_bar_multiple_levels(self):
        """Бар задевает SL и порог BE: консервативный порядок (выход по SL)."""
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.4, 99.9, 100.2),
                _b("10:10", 100.2, 100.8, 99.0, 99.4)]  # l<=99.2 и h>=100.7
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0,
                                                     be_trigger_r=0.5))
        assert trades[0].exit_fill == pytest.approx(99.2)
        assert trades[0].exit_rule == RULE_INITIAL_SL
        assert diag.ambiguous_same_bar_update_exits == 1


# --------------------------------------------------------------- метрики

def _trade(**kwargs) -> TradeRecord:
    base = dict(combo_id="T", ticker="TEST", event_type="impulse_up",
                direction=LONG, segment="is", continuity_id="T_d1",
                event_ts=fx.ts(D0, "10:00"), signal_bar_ts=fx.ts(D0, "10:00"),
                entry_bar_ts=fx.ts(D0, "10:05"), entry_price=100.0,
                entry_fill=100.0, sl_initial=99.0, atr=1.0, risk_dist=1.0,
                exit_bar_ts=fx.ts(D0, "10:10"), exit_fill=100.0,
                exit_reason=EXIT_STOP_HIT, exit_rule=RULE_INITIAL_SL,
                bars_held=2, holding_minutes=10.0, pnl_gross=0.0, pnl_net=0.0,
                return_pct_gross=0.0, return_pct_net=0.0, r_gross=0.0, r_net=0.0,
                mae_r=0.0, mfe_r=0.0, commission_cost=0.0, slippage_cost=0.0,
                spread_cost=0.0)
    base.update(kwargs)
    # производные величины, если не заданы явно: R и % выводятся из pnl/risk
    if "r_gross" not in kwargs:
        base["r_gross"] = base["pnl_gross"] / base["risk_dist"]
    if "r_net" not in kwargs:
        base["r_net"] = base["pnl_net"] / base["risk_dist"]
    if "return_pct_net" not in kwargs:
        base["return_pct_net"] = 100.0 * base["pnl_net"] / base["entry_price"]
    if "return_pct_gross" not in kwargs:
        base["return_pct_gross"] = 100.0 * base["pnl_gross"] / base["entry_price"]
    return TradeRecord(**base)


class TestMetrics:
    def test_r_and_return_correctness(self):
        t = _trade(pnl_gross=-1.5, pnl_net=-1.7, risk_dist=1.0, entry_price=100.0)
        assert t.r_gross == pytest.approx(-1.5)
        m = compute_metrics([t], 0)
        assert m["mean_r_net"] == pytest.approx(-1.7)
        assert m["expectancy_r_net"] == pytest.approx(-1.7)
        assert m["mean_return_net_pct"] == pytest.approx(-1.7)

    def test_long_short_return_direction(self):
        # short: вход 100, выход 99 -> прибыль
        t = _trade(direction=SHORT, entry_price=100.0, exit_fill=99.0,
                   pnl_gross=1.0, pnl_net=1.0, return_pct_net=1.0, risk_dist=1.0)
        assert t.pnl_gross == pytest.approx(1.0)
        m = compute_metrics([t], 0)
        assert m["mean_return_net_pct"] == pytest.approx(1.0)

    def test_pf_expectancy_drawdown_streak(self):
        trades = [
            _trade(pnl_net=1.0, return_pct_net=1.0, r_net=1.0),
            _trade(pnl_net=-2.0, return_pct_net=-2.0, r_net=-2.0),
            _trade(pnl_net=-1.0, return_pct_net=-1.0, r_net=-1.0),
            _trade(pnl_net=3.0, return_pct_net=3.0, r_net=3.0),
        ]
        m = compute_metrics(trades, 5)
        assert m["profit_factor_net"] == pytest.approx(4.0 / 3.0)
        assert m["expectancy_r_net"] == pytest.approx(0.25)
        assert m["max_drawdown_pct"] == pytest.approx(3.0)   # 1.0 -> -2.0
        assert m["max_losing_streak"] == 2
        assert m["win_rate_net"] == pytest.approx(0.5)
        assert m["avg_win_net_pct"] == pytest.approx(2.0)
        assert m["avg_loss_net_pct"] == pytest.approx(-1.5)
        assert m["n_trades"] == 4 and m["n_excluded"] == 5

    def test_pf_nan_when_no_losses(self):
        trades = [_trade(pnl_net=1.0, return_pct_net=1.0, r_net=1.0),
                  _trade(pnl_net=2.0, return_pct_net=2.0, r_net=2.0)]
        m = compute_metrics(trades, 0)
        assert np.isnan(m["profit_factor_net"])  # не 0: отсутствие убытков != PF=0

    def test_empty_trades_no_zero_substitution(self):
        m = compute_metrics([], 7)
        assert m["n_trades"] == 0 and m["n_excluded"] == 7
        assert np.isnan(m["win_rate_net"])
        assert np.isnan(m["mean_return_net_pct"])

    def test_mae_mfe_hand_computed(self):
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.1, 100.3, 98.8, 99.0)]
        t, _, _ = _run_one_trade(rows, Combo("T", sl_mult=1.0))
        assert t[0].mae_r == pytest.approx((98.8 - 100.2) / 1.0)
        assert t[0].mfe_r == pytest.approx((100.6 - 100.2) / 1.0)

    def test_exit_counts_by_rule(self):
        trades = [_trade(exit_rule=RULE_BREAKEVEN),
                  _trade(exit_rule=RULE_TRAILING),
                  _trade(exit_rule=RULE_INITIAL_SL, exit_reason=EXIT_STOP_HIT),
                  _trade(exit_rule="forced", exit_reason=EXIT_FORCED_SEGMENT)]
        m = compute_metrics(trades, 0)
        assert m["exit_breakeven_rule"] == 1
        assert m["exit_trailing_rule"] == 1
        assert m["exit_initial_sl_rule"] == 1
        assert m["exit_forced_segment"] == 1
        assert m["exit_stop_hit"] == 3  # BE и TRAILING выходы тоже stop_hit

    def test_segment_separation_in_metrics(self):
        trades = [_trade(segment="is", r_net=1.0, return_pct_net=1.0, pnl_net=1.0),
                  _trade(segment="oos", r_net=-1.0, return_pct_net=-1.0, pnl_net=-1.0)]
        m_is = compute_metrics([t for t in trades if t.segment == "is"], 0)
        m_oos = compute_metrics([t for t in trades if t.segment == "oos"], 0)
        assert m_is["expectancy_r_net"] == pytest.approx(1.0)
        assert m_oos["expectancy_r_net"] == pytest.approx(-1.0)


# ------------------------------------------------------------ эксперименты

class TestExperimentsGrid:
    def test_fixed_grids_match_spec(self):
        verify_grids()  # не бросает исключений
        assert experiment_combos("A")[0].combo_id == "A_sl1"
        assert len(experiment_combos("B")) == 12
        assert len(experiment_combos("C")) == 36
        assert len(experiment_combos("D")) == 108
        assert expected_combo_counts() == {"A": 4, "B": 12, "C": 36, "D": 108}
        b = experiment_combos("B")[0]
        assert b.sl_mult == 1.0 and b.be_trigger_r == 0.5
        assert b.trail_activation_r is None and b.trail_atr is None
        d = experiment_combos("D")[-1]
        assert (d.sl_mult, d.be_trigger_r, d.trail_activation_r,
                d.trail_atr) == (2.5, 1.5, 2.0, 2.0)

    def test_invalid_experiment_fails_loud(self):
        with pytest.raises(TradeMechanicsError):
            experiment_combos("E")

    def test_config_validation(self, tmp_path):
        cfg = load_stage4_settings(tmp_path / "missing.json")  # defaults
        assert cfg["entry"]["model"] == "next_bar_open"
        assert validate_stage4_config(cfg) is None
        bad = json.loads(json.dumps(cfg))
        bad["costs"] = {"commission_bps": -1.0, "slippage_bps": 0.0,
                        "spread_mode": "zero", "spread_half_bps": 0.0}
        with pytest.raises((TradeMechanicsError, ValueError)):
            validate_stage4_config(bad)
        bad2 = json.loads(json.dumps(cfg))
        bad2["entry"]["model"] = "market_order"
        with pytest.raises(TradeMechanicsError):
            validate_stage4_config(bad2)
        bad3 = json.loads(json.dumps(cfg))
        bad3["experiments_order"] = ["D", "C", "B", "A"]
        with pytest.raises(TradeMechanicsError):
            validate_stage4_config(bad3)


# --------------------------------------------------- интеграция со Stage 2

class TestIntegration:
    """Синтетические CSV -> настоящий Stage 2 -> Stage 4 (end-to-end)."""

    def _report_and_ctx(self, tmp_path):
        from research.trade_mechanics.market_data import (load_stage2_report,
                                                          prepare_market_data)
        report = fx.build_stage2_report(tmp_path, {"TEST": fx.generate_week("TEST")})
        stage2 = load_stage2_report(report)
        bars, ctx = prepare_market_data(tmp_path / "raw", stage2)
        return report, stage2, bars, ctx

    def test_end_to_end_experiments_ab(self, tmp_path):
        from research.trade_mechanics.reporting import run_and_report
        from research.trade_mechanics.simulation import run_experiment
        from research.trade_mechanics.validation import load_stage4_settings

        report, stage2, bars, ctx = self._report_and_ctx(tmp_path)
        assert len(ctx.events) > 0
        cfg = load_stage4_settings(tmp_path / "absent.json")
        started = __import__("time").time()
        raw_hashes = {"TEST_5m.csv": "synthetic"}
        results = {}
        for letter in ("A", "B"):
            res = run_experiment(letter, ctx, cfg)
            results[letter] = res
            target = run_and_report(letter, ctx, cfg, res, started, raw_hashes,
                                    tmp_path / "tm_reports")
            files = ["trade_mechanics_report.md", "trade_results.csv",
                     "experiment_summary.csv", "parameter_comparison.csv",
                     "segment_comparison.csv", "exclusions.csv",
                     "execution_diagnostics.csv", "trade_mechanics_metadata.json",
                     "config_snapshot.json", "input_hashes.json"]
            for f in files:
                assert (target / f).exists(), f
            tr = pd.read_csv(target / "trade_results.csv")
            assert len(tr) > 0
            assert set(tr["segment"]).issubset({"is", "val", "oos"})
            assert tr["atr"].gt(0).all() and tr["risk_dist"].gt(0).all()
            assert (tr["entry_bar_ts"] < tr["exit_bar_ts"]).all()
            assert set(tr["exit_reason"]).issubset(
                {"stop_hit", "stop_gap_open", "forced_end_of_segment",
                 "forced_end_of_data"})
            meta = json.loads((target / "trade_mechanics_metadata.json")
                              .read_text(encoding="utf-8"))
            assert meta["trades_simulated"] == len(tr)
            assert meta["segments"]["verified_against_stage2_labels"] is True
            snap = json.loads((target / "config_snapshot.json").read_text(
                encoding="utf-8"))
            assert len(snap["combos"]) == (4 if letter == "A" else 12)
        # B имеет breakeven-выходы на этих данных (импульсы достигают порогов)
        assert any(t.exit_rule == RULE_BREAKEVEN for t in results["B"]["trades"])

    def test_all_experiments_order_via_cli(self, tmp_path, capsys):
        import run_trade_mechanics as cli
        report, _, _, _ = self._report_and_ctx(tmp_path)
        report_root = tmp_path / "tm_cli"
        rc = cli.main(["run", "--all", "--report-dir", str(report),
                       "--data-dir", str(tmp_path / "raw"),
                       "--report-root", str(report_root)])
        assert rc == 0
        dirs = sorted(p.name for p in report_root.iterdir())
        assert [d.split("_")[1] for d in dirs] == ["A", "B", "C", "D"]
        out = capsys.readouterr().out
        assert "не являются утверждением о прибыльности" in out

    def test_cli_validate_and_invalid_experiment(self, tmp_path, capsys):
        import run_trade_mechanics as cli
        report, _, _, _ = self._report_and_ctx(tmp_path)
        rc = cli.main(["validate", "--report-dir", str(report),
                       "--data-dir", str(tmp_path / "raw")])
        assert rc == 0
        assert "validate OK" in capsys.readouterr().out
        # неизвестный эксперимент: fail closed, код возврата 1
        rc = cli.main(["run", "--experiment", "E", "--report-dir", str(report)])
        assert rc == 1
        assert "fail closed" in capsys.readouterr().err
        # нет ни --experiment, ни --all: fail closed
        rc = cli.main(["run", "--report-dir", str(report)])
        assert rc == 1
        capsys.readouterr()

    def test_inputs_not_modified_by_stage4(self, tmp_path):
        """Прогон Stage 4 не изменяет ни один входной файл (SHA256 до/после)."""
        import run_trade_mechanics as cli
        report, _, _, _ = self._report_and_ctx(tmp_path)
        watched = sorted((tmp_path / "raw").glob("*.csv")) + \
                  sorted(report.glob("*"))
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in watched}
        rc = cli.main(["run", "--experiment", "A", "--report-dir", str(report),
                       "--data-dir", str(tmp_path / "raw"),
                       "--report-root", str(tmp_path / "tm")])
        assert rc == 0
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in watched}
        assert before == after

    def test_rerun_creates_new_dir_no_overwrite(self, tmp_path):
        import run_trade_mechanics as cli
        report, _, _, _ = self._report_and_ctx(tmp_path)
        report_root = tmp_path / "tm"
        assert cli.main(["run", "--experiment", "A", "--report-dir", str(report),
                         "--data-dir", str(tmp_path / "raw"),
                         "--report-root", str(report_root)]) == 0
        assert cli.main(["run", "--experiment", "A", "--report-dir", str(report),
                         "--data-dir", str(tmp_path / "raw"),
                         "--report-root", str(report_root)]) == 0
        dirs = sorted(p.name for p in report_root.iterdir())
        assert len(dirs) == 2 and dirs[1].endswith("-2")  # защита от перезаписи

    def test_oos_trades_present_and_separated(self, tmp_path):
        """Сделки присутствуют во всех сегментах и не пересекают их границы."""
        from research.trade_mechanics.validation import load_stage4_settings
        from research.trade_mechanics.simulation import run_experiment
        report, _, _, ctx = self._report_and_ctx(tmp_path)
        cfg = load_stage4_settings(tmp_path / "x.json")
        res = run_experiment("A", ctx, cfg)
        by_seg = {}
        for t in res["trades"]:
            by_seg.setdefault(t.segment, []).append(t)
        assert set(by_seg) == {"is", "val", "oos"}
        # сделка не выходит за пределы своего сегмента по времени
        for t in res["trades"]:
            if t.segment == "is":
                assert t.exit_bar_ts < ctx.is_end
            elif t.segment == "val":
                assert ctx.is_end <= t.exit_bar_ts < ctx.val_end
            else:
                assert t.exit_bar_ts >= ctx.val_end


class TestSafety:
    def test_no_network_or_broker_imports(self):
        """Stage 4 не содержит сетевых/брокерских импортов (статическая проверка)."""
        banned = ("socket", "urllib", "requests", "http.client", "httpx",
                  "websocket", "ccxt", "ftx", "binance", "aiohttp", "ftplib",
                  "telnetlib", "smtplib", "asyncio")
        roots = [Path("research/trade_mechanics"), Path("run_trade_mechanics.py")]
        found = []
        for root in roots:
            files = sorted(root.rglob("*.py")) if root.is_dir() else [root]
            for f in files:
                for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                    s = line.strip()
                    if s.startswith(("import ", "from ")) and \
                            any(b in s for b in banned):
                        found.append(f"{f}:{i}: {s}")
        assert not found, found

    def test_no_real_order_functions(self):
        """В Stage 4 нет функций исполнения реальных ордеров."""
        for f in Path("research/trade_mechanics").rglob("*.py"):
            text = f.read_text(encoding="utf-8").lower()
            for token in ("place_order", "submit_order", "create_order",
                          "broker", "api_key", "access_token"):
                assert token not in text, f"{f}: {token}"

    def test_version_and_docstring(self):
        from research.trade_mechanics import __version__
        assert __version__.startswith("stage4-")


class TestFailClosedRobustness:
    """Приёмка v1.0.0: шум проигнорированных демо-файлов не блокирует прогон,
    а потеря тикера из событий Stage 2 — блокирует (fail closed)."""

    def _report(self, tmp_path, tickers=("TEST",)):
        rows = {t: fx.generate_week(t) for t in tickers}
        return fx.build_stage2_report(tmp_path, rows)

    def test_ignored_demo_file_warnings_not_fatal(self, tmp_path):
        """Грязный демо-файл в каталоге данных не блокирует Stage 4 (демо
        игнорируются политикой приоритета реальных данных Stage 2)."""
        from research.trade_mechanics.validation import (load_stage4_settings,
                                                         validate_inputs)
        report = self._report(tmp_path)
        demo_rows = fx.generate_week("TEST")[:30]
        demo_rows[5] = {"day": demo_rows[5]["day"], "hhmm": demo_rows[5]["hhmm"],
                        "o": "garbage", "h": "x", "l": "y", "c": "z", "v": 0}
        fx.write_5m_csv(tmp_path / "raw" / "TEST_dirty_demo_5m.csv", demo_rows)
        cfg = load_stage4_settings(tmp_path / "cfg.json")
        summary = validate_inputs(report, tmp_path / "raw", cfg)  # не бросает
        assert summary["data_origin"]["TEST"] == "real"

    def test_missing_ticker_events_fail_closed(self, tmp_path):
        """Тикер есть в событиях Stage 2, но его CSV отсутствует в каталоге
        данных (например, данные заменили после прогона Stage 2) -> fail closed:
        молча терять события запрещено."""
        import os
        from research.trade_mechanics.validation import (load_stage4_settings,
                                                         validate_inputs)
        from research.trade_mechanics.models import TradeMechanicsError
        report = self._report(tmp_path, tickers=("AAA", "BBB"))
        os.remove(tmp_path / "raw" / "BBB_5m.csv")
        cfg = load_stage4_settings(tmp_path / "cfg.json")
        with pytest.raises(TradeMechanicsError, match="BBB"):
            validate_inputs(report, tmp_path / "raw", cfg)


# --------------------------------------- CORRECTION 01: защита исходных данных

class TestSourceProtectionSHA256:
    """CORRECTION 01 №1: сверка SHA256 фактически выбранных CSV с manifest
    Stage 2 (input_hashes.json). Fail closed до экспериментов и до создания
    каталога результатов."""

    def _report(self, tmp_path, tickers=("TEST",)):
        rows = {t: fx.generate_week(t) for t in tickers}
        return fx.build_stage2_report(tmp_path, rows)

    def _validate(self, tmp_path, report):
        from research.trade_mechanics.validation import (load_stage4_settings,
                                                         validate_inputs)
        cfg = load_stage4_settings(tmp_path / "cfg.json")
        return validate_inputs(report, tmp_path / "raw", cfg)

    def test_matching_sha256_passes(self, tmp_path):
        """Правильный CSV с совпадающим SHA256 — PASS."""
        report = self._report(tmp_path)
        summary = self._validate(tmp_path, report)
        assert summary["source_protection"]["sha256_against_stage2_manifest"] is True
        verified = summary["source_protection"]["verified_files"]
        assert len(verified) == 1 and verified[0]["ticker"] == "TEST"
        assert len(verified[0]["sha256"]) == 64

    def test_modified_csv_fails_with_hashes(self, tmp_path):
        """Изменённый CSV -> отказ с ожидаемым и фактическим SHA256."""
        from research.trade_mechanics.models import TradeMechanicsError
        report = self._report(tmp_path)
        rows = fx.generate_week("TEST")
        rows.append({"day": "2026-02-20", "hhmm": "19:25", "o": 100.0, "h": 100.5,
                     "l": 99.5, "c": 100.0, "v": 1000})
        fx.write_5m_csv(tmp_path / "raw" / "TEST_5m.csv", rows)  # байты изменены
        with pytest.raises(TradeMechanicsError) as exc:
            self._validate(tmp_path, report)
        msg = str(exc.value)
        assert "SHA256" in msg and "ожидалось" in msg and "фактически" in msg
        assert "TEST" in msg and "TEST_5m.csv" in msg

    def test_file_missing_from_manifest_fails(self, tmp_path):
        """Отсутствующая запись manifest — отказ (не допускается)."""
        import json as _json
        from research.trade_mechanics.models import TradeMechanicsError
        report = self._report(tmp_path)
        manifest_path = report / "input_hashes.json"
        manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
        # файл TEST_5m.csv исчезает из manifest, секция 'files' остаётся непустой
        manifest["files"] = {("raw/OTHER_5m.csv" if k.endswith("TEST_5m.csv") else k): v
                             for k, v in manifest["files"].items()}
        manifest_path.write_text(_json.dumps(manifest), encoding="utf-8")
        with pytest.raises(TradeMechanicsError, match="отсутствует в manifest"):
            self._validate(tmp_path, report)

    def test_ambiguous_manifest_entries_fail(self, tmp_path):
        """Дублирующиеся записи manifest (один basename) — отказ."""
        import json as _json
        from research.trade_mechanics.models import TradeMechanicsError
        report = self._report(tmp_path)
        manifest_path = report / "input_hashes.json"
        manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = next(v for k, v in manifest["files"].items()
                     if k.endswith("TEST_5m.csv"))
        manifest["files"]["raw/backup/TEST_5m.csv"] = entry  # второй ключ
        manifest_path.write_text(_json.dumps(manifest), encoding="utf-8")
        with pytest.raises(TradeMechanicsError, match="неоднозначн"):
            self._validate(tmp_path, report)

    def test_missing_manifest_fails(self, tmp_path):
        """Отсутствующий input_hashes.json Stage 2 — отказ (fail closed)."""
        import os
        from research.trade_mechanics.models import TradeMechanicsError
        report = self._report(tmp_path)
        os.remove(report / "input_hashes.json")
        with pytest.raises(TradeMechanicsError):
            self._validate(tmp_path, report)

    def test_no_partial_results_on_sha_fail(self, tmp_path, capsys):
        """При ошибке SHA256 не создаётся каталог с частичным отчётом."""
        import run_trade_mechanics as cli
        report = self._report(tmp_path)
        rows = fx.generate_week("TEST")
        rows.append({"day": "2026-02-20", "hhmm": "19:30", "o": 100.0, "h": 100.5,
                     "l": 99.5, "c": 100.0, "v": 1000})
        fx.write_5m_csv(tmp_path / "raw" / "TEST_5m.csv", rows)
        report_root = tmp_path / "tm"
        rc = cli.main(["run", "--experiment", "A", "--report-dir", str(report),
                       "--data-dir", str(tmp_path / "raw"),
                       "--report-root", str(report_root)])
        assert rc == 1
        assert not report_root.exists()
        assert "fail closed" in capsys.readouterr().err


class TestSourceProtectionDataOrigin:
    """CORRECTION 01 №2: фактический источник обязан быть data_origin='real'."""

    def _report(self, tmp_path, tickers=("TEST",)):
        rows = {t: fx.generate_week(t) for t in tickers}
        return fx.build_stage2_report(tmp_path, rows)

    def test_origin_real_passes(self, tmp_path):
        from research.trade_mechanics.validation import (load_stage4_settings,
                                                         validate_inputs)
        report = self._report(tmp_path)
        cfg = load_stage4_settings(tmp_path / "cfg.json")
        summary = validate_inputs(report, tmp_path / "raw", cfg)
        assert summary["data_origin"]["TEST"] == "real"

    def test_origin_demo_fails(self, tmp_path):
        """Единственный файл тикера — demo -> отказ с тикером, файлом, значением."""
        import os
        from research.trade_mechanics.models import TradeMechanicsError
        from research.trade_mechanics.validation import (load_stage4_settings,
                                                         validate_inputs)
        report = self._report(tmp_path)
        # заменяем real-файл demo-файлом с теми же данными
        rows = fx.generate_week("TEST")
        os.remove(tmp_path / "raw" / "TEST_5m.csv")
        fx.write_5m_csv(tmp_path / "raw" / "TEST_demo_5m.csv", rows)
        cfg = load_stage4_settings(tmp_path / "cfg.json")
        with pytest.raises(TradeMechanicsError) as exc:
            validate_inputs(report, tmp_path / "raw", cfg)
        msg = str(exc.value)
        assert "data_origin='demo'" in msg and "TEST_demo_5m.csv" in msg and "TEST" in msg

    def _unit_stage2(self):
        return {"hashes": {"files": {"raw/TEST_5m.csv": "a" * 64}}}

    def _unit_frame(self, origin):
        f = pd.DataFrame({"timestamp": [pd.Timestamp("2026-03-02 10:00")],
                          "open": [100.0], "high": [100.5], "low": [99.5],
                          "close": [100.0], "volume": [1000]})
        if origin is not None:
            f.attrs["data_origin"] = origin
        f.attrs["source_file"] = "TEST_5m.csv"
        return {"TEST": f}

    def test_origin_synthetic_fails(self, tmp_path):
        from research.trade_mechanics.market_data import verify_source_protection
        from research.trade_mechanics.models import TradeMechanicsError
        with pytest.raises(TradeMechanicsError, match="'synthetic'"):
            verify_source_protection(self._unit_stage2(),
                                     self._unit_frame("synthetic"),
                                     tmp_path / "raw")

    def test_origin_missing_fails(self, tmp_path):
        from research.trade_mechanics.market_data import verify_source_protection
        from research.trade_mechanics.models import TradeMechanicsError
        with pytest.raises(TradeMechanicsError, match="data_origin=None"):
            verify_source_protection(self._unit_stage2(),
                                     self._unit_frame(None),
                                     tmp_path / "raw")

    def test_origin_unknown_fails(self, tmp_path):
        from research.trade_mechanics.market_data import verify_source_protection
        from research.trade_mechanics.models import TradeMechanicsError
        with pytest.raises(TradeMechanicsError, match="'unknown_origin'"):
            verify_source_protection(self._unit_stage2(),
                                     self._unit_frame("unknown_origin"),
                                     tmp_path / "raw")

    def test_unused_demo_file_does_not_block(self, tmp_path):
        """Неиспользуемый demo-файл рядом с выбранным real CSV не мешает запуску."""
        from research.trade_mechanics.validation import (load_stage4_settings,
                                                         validate_inputs)
        report = self._report(tmp_path)
        demo_rows = fx.generate_week("TEST")[:30]
        fx.write_5m_csv(tmp_path / "raw" / "TEST_synthetic_demo_5m.csv", demo_rows)
        cfg = load_stage4_settings(tmp_path / "cfg.json")
        summary = validate_inputs(report, tmp_path / "raw", cfg)  # не бросает
        assert summary["data_origin"]["TEST"] == "real"
        assert summary["source_protection"]["sha256_against_stage2_manifest"] is True


# ------------------------------- CORRECTION 02: согласованность diagnostics

class TestDiagnosticsConsistency:
    """CORRECTION 02: execution diagnostics согласованы с фактическими сделками.

    Первопричина бага: в run_experiment (simulation.py) счётчики Diagnostics
    пересоздавались и перезаписывали словарь на каждом тикере — выживали
    счётчики только последнего тикера (fills == 2*n_trades последнего тикера
    вместо суммы по всем). Тесты проверяют реальные функции проекта:
    run_combo_on_ticker, run_experiment, verify_diagnostics_consistency,
    run_and_report (CSV на диске).
    """

    def _ctx_multi(self, tmp_path, rows_by_ticker):
        from research.trade_mechanics.market_data import (load_stage2_report,
                                                          prepare_market_data)
        report = fx.build_stage2_report(tmp_path, rows_by_ticker)
        stage2 = load_stage2_report(report)
        bars, ctx = prepare_market_data(tmp_path / "raw", stage2)
        return stage2, bars, ctx

    def _solo_diag(self, combo, ctx, ticker, seg, letter="A"):
        """Прогон одного тикера тем же кодом run_combo_on_ticker (как в run_experiment)."""
        from research.trade_mechanics.execution import CostModel
        from research.trade_mechanics.simulation import run_combo_on_ticker
        ev = ctx.events[ctx.events["ticker"] == ticker]
        ev_ts = ev[ev["segment"] == seg]
        diag = Diagnostics()
        if len(ev_ts) == 0:
            return diag
        _, _, d = run_combo_on_ticker(combo, ticker, ctx.bars[ticker],
                                      ev_ts, CostModel(), diag)
        return d

    def test_single_trade_two_fills(self):
        """Одна завершённая сделка -> ровно два заполнения (вход + выход)."""
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.1, 100.3, 98.8, 99.0)]
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0))
        assert len(trades) == 1
        assert diag.fills == 2  # открытие + закрытие
        exits = (diag.stop_hit_exits + diag.stop_gap_open_exits
                 + diag.forced_segment_exits + diag.forced_data_exits)
        assert exits == 1  # ровно один выход

    def test_fills_two_times_trades_per_combo_segment(self, tmp_path):
        """Несколько сделок в одной комбинации и сегменте: fills == 2*n_trades."""
        _, _, ctx = self._ctx_multi(tmp_path, {"TEST": fx.generate_week("TEST")})
        cfg = load_stage4_settings(tmp_path / "absent.json")
        from research.trade_mechanics.simulation import run_experiment
        res = run_experiment("A", ctx, cfg)
        n_by = {}
        for t in res["trades"]:
            n_by[(t.combo_id, t.segment)] = n_by.get((t.combo_id, t.segment), 0) + 1
        assert len(n_by) > 0
        for (cid, seg), d in res["diagnostics"].items():
            n = n_by.get((cid, seg), 0)
            assert d.fills == 2 * n, (cid, seg, d.fills, n)
            assert (d.stop_hit_exits + d.stop_gap_open_exits
                    + d.forced_segment_exits + d.forced_data_exits) == n

    def test_multiple_segments_isolated(self, tmp_path):
        """Сегменты независимы: счётчики per (combo, segment) раздельны."""
        _, _, ctx = self._ctx_multi(tmp_path, {"TEST": fx.generate_week("TEST")})
        from research.trade_mechanics.simulation import run_experiment
        res = run_experiment("A", ctx, load_stage4_settings(tmp_path / "a.json"))
        trades_by_seg = {}
        for t in res["trades"]:
            trades_by_seg.setdefault((t.combo_id, t.segment), 0)
            trades_by_seg[(t.combo_id, t.segment)] += 1
        segs_with_trades = {seg for (_, seg) in trades_by_seg}
        assert segs_with_trades == {"is", "val", "oos"}
        for (cid, seg), d in res["diagnostics"].items():
            n = trades_by_seg.get((cid, seg), 0)
            assert d.fills == 2 * n, (cid, seg)

    def test_multiple_combos_consistent(self, tmp_path):
        """Несколько комбинаций: тождество для всех комбинаций A и B."""
        _, _, ctx = self._ctx_multi(tmp_path, {"TEST": fx.generate_week("TEST")})
        from research.trade_mechanics.simulation import run_experiment
        cfg = load_stage4_settings(tmp_path / "a.json")
        n_a = len(experiment_combos("A"))
        n_b = len(experiment_combos("B"))
        assert n_a == 4 and n_b == 12  # A: 4 SL; B: 4 SL x 3 BE/trail
        for letter in ("A", "B"):
            res = run_experiment(letter, ctx, cfg)
            n_by = {}
            for t in res["trades"]:
                n_by[(t.combo_id, t.segment)] = \
                    n_by.get((t.combo_id, t.segment), 0) + 1
            assert set(res["diagnostics"]) >= set(n_by)
            for (cid, seg), d in res["diagnostics"].items():
                n = n_by.get((cid, seg), 0)
                assert d.fills == 2 * n, (letter, cid, seg, d.fills, n)
                assert (d.stop_hit_exits + d.stop_gap_open_exits
                        + d.forced_segment_exits + d.forced_data_exits) == n

    def test_multi_ticker_aggregation_equals_sum(self, tmp_path):
        """Агрегация по тикерам = сумма solo-прогонов (ничего не потеряно)."""
        rows_by = {t: fx.generate_week(t) for t in ("AAA", "BBB", "CCC")}
        _, _, ctx = self._ctx_multi(tmp_path, rows_by)
        from research.trade_mechanics.simulation import run_experiment
        res = run_experiment("A", ctx, load_stage4_settings(tmp_path / "a.json"))
        tickers = sorted(ctx.bars)
        assert tickers == ["AAA", "BBB", "CCC"]
        for combo in experiment_combos("A"):
            for seg in ("is", "val", "oos"):
                solos = [self._solo_diag(combo, ctx, t, seg) for t in tickers]
                d = res["diagnostics"][(combo.combo_id, seg)]
                for field in ("fills", "stop_hit_exits", "stop_gap_open_exits",
                              "forced_segment_exits", "forced_data_exits",
                              "be_activations", "trail_activations",
                              "trail_updates", "ambiguous_same_bar_update_exits",
                              "slippage_fills"):
                    assert getattr(d, field) == sum(getattr(s, field) for s in solos), \
                        (combo.combo_id, seg, field)
                for field in ("total_commission", "total_slippage_cost",
                              "total_spread_cost"):
                    assert getattr(d, field) == pytest.approx(
                        sum(getattr(s, field) for s in solos), abs=1e-12)

    def test_no_last_ticker_overwrite(self, tmp_path):
        """Счётчики не перезаписываются при переходе между тикерами.

        Регрессионный страж бага v1.0.x: ранее выживали счётчики только
        последнего тикера. Если у последнего тикера (CCC) меньше сделок, чем
        в сумме, старый код дал бы fills = 2*n(CCC) < 2*n(total).
        """
        rows_by = {t: fx.generate_week(t) for t in ("AAA", "BBB", "CCC")}
        _, _, ctx = self._ctx_multi(tmp_path, rows_by)
        from research.trade_mechanics.simulation import run_experiment
        res = run_experiment("A", ctx, load_stage4_settings(tmp_path / "a.json"))
        n_by_ticker = {}
        for t in res["trades"]:
            n_by_ticker[t.ticker] = n_by_ticker.get(t.ticker, 0) + 1
        for t in sorted(ctx.bars):
            assert n_by_ticker.get(t, 0) > 0, f"{t}: нет сделок в фикстуре"
        total_by = {}
        for t in res["trades"]:
            total_by[(t.combo_id, t.segment)] = \
                total_by.get((t.combo_id, t.segment), 0) + 1
        checked = 0
        for (cid, seg), d in res["diagnostics"].items():
            n = total_by.get((cid, seg), 0)
            if n == 0:
                continue
            last_solo = self._solo_diag(experiment_combos("A")[0], ctx,
                                        "CCC", seg)
            # solo последнего тикера строго меньше суммы (>=2 тикера торгуют)
            solo_same_combo = None
            for combo in experiment_combos("A"):
                if combo.combo_id == cid:
                    solo_same_combo = self._solo_diag(combo, ctx, "CCC", seg)
            if solo_same_combo is not None and solo_same_combo.fills < 2 * n:
                assert d.fills != solo_same_combo.fills  # старый баг дал бы это
            assert d.fills == 2 * n
            checked += 1
        assert checked > 0

    def test_diagnostics_csv_matches_trade_results_csv(self, tmp_path):
        """execution_diagnostics.csv согласован с trade_results.csv на диске."""
        from research.trade_mechanics.market_data import (load_stage2_report,
                                                          prepare_market_data)
        from research.trade_mechanics.reporting import run_and_report
        from research.trade_mechanics.simulation import run_experiment
        report = fx.build_stage2_report(tmp_path, {"TEST": fx.generate_week("TEST")})
        stage2 = load_stage2_report(report)
        bars, ctx = prepare_market_data(tmp_path / "raw", stage2)
        cfg = load_stage4_settings(tmp_path / "a.json")
        res = run_experiment("A", ctx, cfg)
        target = run_and_report("A", ctx, cfg, res, 0.0,
                                {"TEST_5m.csv": "synthetic"},
                                tmp_path / "tm_reports")
        import csv as _csv
        tr = list(_csv.DictReader(open(target / "trade_results.csv",
                                       encoding="utf-8")))
        dg = list(_csv.DictReader(open(target / "execution_diagnostics.csv",
                                       encoding="utf-8")))
        n_by = {}
        for r in tr:
            n_by[(r["combo_id"], r["segment"])] = \
                n_by.get((r["combo_id"], r["segment"]), 0) + 1
        assert len(tr) > 0 and len(dg) == 12  # 4 combos x 3 segments
        for r in dg:
            key = (r["combo_id"], r["segment"])
            n = n_by.get(key, 0)
            assert int(r["fills"]) == 2 * n, (key, r["fills"], n)
            assert (int(r["stop_hit_exits"]) + int(r["stop_gap_open_exits"])
                    + int(r["forced_segment_exits"])
                    + int(r["forced_data_exits"])) == n

    def test_summary_matches_trade_rows(self, tmp_path):
        """experiment_summary.csv: n_trades == числу строк trade_results."""
        from research.trade_mechanics.market_data import (load_stage2_report,
                                                          prepare_market_data)
        from research.trade_mechanics.reporting import run_and_report
        from research.trade_mechanics.simulation import run_experiment
        report = fx.build_stage2_report(tmp_path, {"TEST": fx.generate_week("TEST")})
        stage2 = load_stage2_report(report)
        bars, ctx = prepare_market_data(tmp_path / "raw", stage2)
        cfg = load_stage4_settings(tmp_path / "a.json")
        res = run_experiment("A", ctx, cfg)
        target = run_and_report("A", ctx, cfg, res, 0.0,
                                {"TEST_5m.csv": "synthetic"},
                                tmp_path / "tm_reports")
        import csv as _csv
        tr = list(_csv.DictReader(open(target / "trade_results.csv",
                                       encoding="utf-8")))
        sm = list(_csv.DictReader(open(target / "experiment_summary.csv",
                                       encoding="utf-8")))
        n_by = {}
        exit_by = {}
        for r in tr:
            key = (r["combo_id"], r["segment"])
            n_by[key] = n_by.get(key, 0) + 1
            e = exit_by.setdefault(key, {"exit_stop_hit": 0,
                                         "exit_stop_gap_open": 0,
                                         "exit_forced_segment": 0,
                                         "exit_forced_data": 0})
            reason = {"stop_hit": "exit_stop_hit",
                      "stop_gap_open": "exit_stop_gap_open",
                      "forced_end_of_segment": "exit_forced_segment",
                      "forced_end_of_data": "exit_forced_data"}[r["exit_reason"]]
            e[reason] += 1
        assert len(sm) == 12
        for r in sm:
            key = (r["combo_id"], r["segment"])
            assert int(r["n_trades"]) == n_by.get(key, 0), key
            for col, cnt in exit_by.get(key, {}).items():
                assert int(r[col]) == cnt, (key, col)

    def test_consistency_guard_fail_closed(self):
        """verify_diagnostics_consistency: расхождение -> fail closed."""
        from research.trade_mechanics.simulation import verify_diagnostics_consistency
        rows = [_b("10:00", 100.0, 100.5, 99.5, 100.0),
                _b("10:05", 100.2, 100.6, 99.9, 100.4),
                _b("10:10", 100.1, 100.3, 98.8, 99.0)]
        trades, _, diag = _run_one_trade(rows, Combo("T", sl_mult=1.0))
        # корректные счётчики -> без исключения
        verify_diagnostics_consistency(trades, {("T", "is"): diag})
        # сломанный fills -> отказ с указанием комбинации и сегмента
        broken = Diagnostics(fills=diag.fills - 1, stop_hit_exits=diag.stop_hit_exits)
        with pytest.raises(TradeMechanicsError, match="T/is"):
            verify_diagnostics_consistency(trades, {("T", "is"): broken})
        # сломанная сумма выходов -> отказ
        broken2 = Diagnostics(fills=2, stop_hit_exits=0)
        with pytest.raises(TradeMechanicsError, match="сумма выходов"):
            verify_diagnostics_consistency(trades, {("T", "is"): broken2})
        # отсутствующая запись -> отказ
        with pytest.raises(TradeMechanicsError, match="отсутствует запись"):
            verify_diagnostics_consistency(trades, {})
