"""Тесты конфигурации: значения по умолчанию, валидация, эксперименты."""
import json

import pytest

from research.config import (ConfigError, deep_merge, load_experiment,
                             load_instruments, load_research_settings)


def test_deep_merge_nested():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    out = deep_merge(base, {"a": {"b": 10}})
    assert out == {"a": {"b": 10, "c": 2}, "d": 3}
    assert base["a"]["b"] == 1  # base не изменён


def test_default_settings_are_valid():
    s = load_research_settings(__import__("pathlib").Path("nonexistent_dir_does_not_exist"))
    assert s["event_study"]["primary_horizon"] in s["event_study"]["horizons"]
    assert abs(sum(s["segments"].values()) - 1.0) < 1e-9


def test_settings_invalid_segments(tmp_path):
    (tmp_path / "research_settings.json").write_text(
        json.dumps({"segments": {"is": 0.5, "val": 0.2, "oos": 0.2}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="давать 1.0"):
        load_research_settings(tmp_path)


def test_settings_primary_horizon_must_be_in_horizons(tmp_path):
    (tmp_path / "research_settings.json").write_text(
        json.dumps({"event_study": {"primary_horizon": 7}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="primary_horizon"):
        load_research_settings(tmp_path)


def test_settings_percentile_bounds(tmp_path):
    (tmp_path / "research_settings.json").write_text(
        json.dumps({"detectors": {"volatility_squeeze": {"percentile": 1.2}}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="percentile"):
        load_research_settings(tmp_path)


def test_instruments_uppercase_and_duplicate(tmp_path):
    (tmp_path / "instruments.json").write_text(json.dumps(
        {"instruments": [{"ticker": "sber"}, {"ticker": "SBER"}]}), encoding="utf-8")
    with pytest.raises(ConfigError, match="дважды"):
        load_instruments(tmp_path)


def test_instruments_normal(tmp_path):
    (tmp_path / "instruments.json").write_text(json.dumps(
        {"instruments": [{"ticker": "sber", "name": "Сбербанк"}]}), encoding="utf-8")
    inst = load_instruments(tmp_path)
    assert inst[0]["ticker"] == "SBER" and inst[0]["name"] == "Сбербанк"


def test_experiment_overrides(tmp_path):
    exp_dir = tmp_path / "experiments"
    exp_dir.mkdir()
    (exp_dir / "demo.json").write_text(json.dumps(
        {"note": "тест", "overrides": {"statistics": {"min_sample_size": 10}}}),
        encoding="utf-8")
    from research.config import PROJECT_ROOT
    import research.config as cfg
    old = cfg.PROJECT_ROOT
    cfg.PROJECT_ROOT = tmp_path
    try:
        exp = load_experiment("demo")
        assert exp["note"] == "тест"
        s = load_research_settings(tmp_path, overrides=exp["overrides"])
        assert s["statistics"]["min_sample_size"] == 10
    finally:
        cfg.PROJECT_ROOT = old
