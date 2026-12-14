"""Тесты детекторов рыночных ситуаций на искусственных сериях с ручным разбором."""
import numpy as np
import pandas as pd

from research import features as ft
from research import market_events as me
from conftest import bar_series, fast_settings


def features_of(closes, volumes=None, cfg=None):
    cfg = cfg or fast_settings()
    df = bar_series(closes, volume=1000 if volumes is None else 1000)
    if volumes is not None:
        df["volume"] = volumes
    f = ft.add_features(df, cfg["features"], extra_ret_horizons=[1])
    return f, cfg


def events_of(closes, volumes=None, cfg=None):
    f, cfg = features_of(closes, volumes, cfg)
    ev = me.detect_events(f, "TEST", cfg["detectors"])
    return ev


def types_at(ev, idx):
    sub = ev[ev["bar_index"] == idx]
    return dict(zip(sub["event_type"], sub["direction"]))


def test_impulse_up_and_down():
    ev = events_of([100.0] * 10 + [110.0] + [110.0] * 4)
    up = ev[ev["event_type"] == "impulse_up"]
    assert up["bar_index"].tolist() == [10]
    assert up["direction"].iloc[0] == "up"

    ev2 = events_of([110.0] * 10 + [100.0] + [100.0] * 4)
    dn = ev2[ev2["event_type"] == "impulse_down"]
    assert dn["bar_index"].tolist() == [10]
    assert dn["direction"].iloc[0] == "down"


def test_impulse_threshold_from_config():
    cfg = fast_settings()
    cfg["detectors"]["impulse"]["atr_mult"] = 0.1  # почти любое движение — импульс
    ev = events_of([100.0, 100.0, 100.0, 100.0, 100.5, 100.5, 100.5, 100.5], cfg=cfg)
    assert (ev["event_type"] == "impulse_up").sum() >= 1


def test_breakout_crossing_without_refire():
    ev = events_of([100.0] * 12 + [111.0, 112.0, 100.0, 100.0])
    bo = ev[ev["event_type"] == "breakout_local_high"]
    assert bo["bar_index"].tolist() == [12]  # пересечение, без повторов при движении выше


def test_breakout_local_low():
    ev = events_of([100.0] * 12 + [89.0, 88.0, 100.0, 100.0])
    bo = ev[ev["event_type"] == "breakout_local_low"]
    assert bo["bar_index"].tolist() == [12]


def test_directional_sequence_fires_at_completion():
    ev = events_of([100.0, 100.0, 100.0, 101.0, 102.0, 103.0, 103.0, 103.0, 102.0, 101.0])
    seq = ev[ev["event_type"] == "directional_sequence"]
    assert seq["bar_index"].tolist() == [5]
    assert seq["direction"].iloc[0] == "up"


def test_high_relative_volume():
    volumes = [1000.0] * 10 + [5000.0] + [1000.0] * 4
    ev = events_of([100.0] * 15, volumes=volumes)
    hv = ev[ev["event_type"] == "high_relative_volume"]
    assert hv["bar_index"].tolist() == [10]
    assert hv["direction"].iloc[0] == "neutral"


def test_volatility_squeeze_flat_series():
    ev = events_of([100.0] * 10)
    sq = ev[ev["event_type"] == "volatility_squeeze"]
    # на плоской серии rank=0 <= 0.2 → события с конца разогрева окна (5 баров)
    assert sq["bar_index"].tolist() == [5, 6, 7, 8, 9]


def test_volatility_expansion_after_jump():
    ev = events_of([100.0] * 10 + [105.0] + [105.0] * 4)
    ex = ev[ev["event_type"] == "volatility_expansion"]
    assert 10 in ex["bar_index"].tolist()


def test_pullback_after_up_impulse():
    ev = events_of([100.0] * 12 + [110.0, 108.0, 108.0, 108.0])
    pb = ev[ev["event_type"] == "pullback_after_up_impulse"]
    assert pb["bar_index"].tolist() == [13]  # импульс на баре 12, откат на баре 13
    assert pb["direction"].iloc[0] == "down"
    # и сам импульс был отмечен
    assert (ev["event_type"] == "impulse_up").sum() == 1


def test_return_to_local_range():
    ev = events_of([100.0] * 12 + [111.0, 109.0, 109.0, 109.0])
    rt = ev[ev["event_type"] == "return_to_local_range_from_above"]
    assert rt["bar_index"].tolist() == [13]
    assert rt["direction"].iloc[0] == "down"


def test_cooldown_respected():
    cfg = fast_settings()
    cfg["detectors"]["volatility_squeeze"]["cooldown_bars"] = 3
    ev = events_of([100.0] * 15, cfg=cfg)
    sq = ev[ev["event_type"] == "volatility_squeeze"]
    assert sq["bar_index"].tolist() == [5, 9, 13]


def test_no_lookahead_in_detectors():
    rng = np.random.default_rng(11)
    closes = list(np.round(100 + np.cumsum(rng.normal(0, 0.8, 50)), 2))
    volumes = list(rng.integers(800, 3000, 50).astype(float))
    ev_full = events_of(closes, volumes=volumes)
    ev_part = events_of(closes[:40], volumes=volumes[:40])
    a = set(zip(ev_full[ev_full["bar_index"] < 40]["event_type"],
                ev_full[ev_full["bar_index"] < 40]["direction"],
                ev_full[ev_full["bar_index"] < 40]["bar_index"]))
    b = set(zip(ev_part["event_type"], ev_part["direction"], ev_part["bar_index"]))
    assert a == b, "детекторы заглядывают в будущее"


def test_events_have_context_and_price():
    ev = events_of([100.0] * 10 + [110.0] + [110.0] * 4)
    for col in ("ticker", "timestamp", "bar_index", "event_type", "direction", "price",
                "atr", "atr_frac", "rel_volume", "ret_1", "bar_direction"):
        assert col in ev.columns
    imp = ev[ev["event_type"] == "impulse_up"].iloc[0]
    assert imp["ticker"] == "TEST"
    assert imp["price"] == 110.0
    assert imp["bar_direction"] == 1.0
