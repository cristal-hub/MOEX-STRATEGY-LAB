import numpy as np
import pytest

from research.pattern_discovery.analysis import _valid_event_baseline


def test_baseline_excludes_events_with_missing_feature():
    event = np.array([True, True, False, True])
    valid = np.array([True, False, True, False])
    assert _valid_event_baseline(event, valid) == (1, 2)


def test_ticker_baseline_uses_same_valid_universe():
    event = np.array([True, True, False, True])
    valid = np.array([True, False, True, True])
    ticker = np.array([True, True, True, False])
    assert _valid_event_baseline(event, valid & ticker) == (1, 2)


def test_empty_and_mismatched_masks():
    assert _valid_event_baseline(np.array([True]), np.array([False])) == (0, 0)
    with pytest.raises(ValueError):
        _valid_event_baseline(np.array([True]), np.array([True, False]))
