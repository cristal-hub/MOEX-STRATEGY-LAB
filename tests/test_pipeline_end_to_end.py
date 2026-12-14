"""Сквозные тесты конвейера: демо-данные → отчёты → GLM-пакет → детерминизм.

В тестах используется синтетический генератор проекта (детерминированный seed).
Ожидаемые значения не берутся из реального рынка.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest

from conftest import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "tools"))
import generate_synthetic_data as gen  # noqa: E402

from research.config import load_instruments, load_research_settings  # noqa: E402
from research.glm_export import export_glm_package  # noqa: E402
from research.pipeline import run_pipeline  # noqa: E402
from research.reporting import resolve_experiment_dir, write_reports  # noqa: E402


def _make_data(raw_dir: Path, dirty: bool = False):
    days = pd.bdate_range("2025-06-02", periods=12)
    for k, (ticker, price) in enumerate(gen.DEFAULT_TICKERS):
        df = gen.generate_ticker(ticker, price, days, seed=42 + 1000 * k)
        if dirty and ticker == "LKOH":
            df = gen.make_dirty(df, seed=42)
        suffix = "_dirty_demo" if (dirty and ticker == "LKOH") else "_synthetic_demo"
        df.to_csv(raw_dir / f"{ticker}{suffix}_5m.csv", index=False, lineterminator="\n")


def _hash_tree(root: Path):
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


@pytest.fixture()
def lab(tmp_path):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    _make_data(raw_dir, dirty=True)
    settings = load_research_settings(PROJECT_ROOT / "config")
    instruments = load_instruments(PROJECT_ROOT / "config")
    return tmp_path, settings, instruments


def test_full_pipeline_on_synthetic_demo(lab):
    tmp_path, settings, instruments = lab
    before = _hash_tree(tmp_path / "data" / "raw")
    res = run_pipeline(settings, instruments, PROJECT_ROOT / "config",
                       project_root=tmp_path, stage="full")
    after = _hash_tree(tmp_path / "data" / "raw")
    assert before == after, "исходные файлы изменились"

    assert res["status"] == "ok"
    # LKOH исключён из-за конфликтующих дубликатов (демо "грязных" данных)
    assert set(res["analysis_frames"]) == {"SBER", "GAZP"}
    assert any("LKOH" in w["message"] and "конфликт" in w["message"]
               for w in res["warnings"])
    assert len(res["events"]) > 0
    assert len(res["stats_horizon"]) > 0 and len(res["stats_excursion"]) > 0
    assert set(res["outcomes"]["segment"].unique()) <= {"is", "val", "oos", "ALL"}
    # выборка рядом с каждым результатом
    assert "n" in res["stats_horizon"].columns
    assert "n_complete" in res["stats_excursion"].columns


def test_reports_and_glm_package_written(lab):
    tmp_path, settings, instruments = lab
    res = run_pipeline(settings, instruments, PROJECT_ROOT / "config",
                       project_root=tmp_path, stage="full")
    rep_dir = write_reports(res, Path(settings["data"]["reports_dir"]), "test",
                            "", False, tmp_path)
    expected = ["run_metadata.json", "input_hashes.json", "config_snapshot.json",
                "data_quality.json", "data_quality.md", "events.csv",
                "event_counts.csv", "stats_by_horizon.csv", "excursion_stats.csv",
                "instrument_comparison.csv", "segment_comparison.csv",
                "warnings.md", "analysis_report.md", "features_summary.csv"]
    for name in expected:
        assert (rep_dir / name).exists(), name
    glm_dir = export_glm_package(res, Path(settings["data"]["glm_reports_dir"]),
                                 False, tmp_path)
    for name in ["00_OVERVIEW.md", "instruments.csv", "instruments.json",
                 "data_quality.json", "features_summary.csv", "events.csv",
                 "stats_by_horizon.csv", "excursion_stats.csv",
                 "instrument_comparison.csv", "segment_comparison.csv",
                 "limitations_and_warnings.md"]:
        assert (glm_dir / name).exists(), name
    overview = (glm_dir / "00_OVERVIEW.md").read_text(encoding="utf-8")
    assert "RESEARCH ONLY" in overview
    assert "SBER" in overview
    # качество данных в пакете
    dq = (glm_dir / "data_quality.json").read_text(encoding="utf-8")
    assert "OHLC_VIOLATION" in dq  # dirty-LKOH найден валидатором


def test_experiment_id_and_deterministic_export(lab):
    tmp_path, settings, instruments = lab
    res1 = run_pipeline(settings, instruments, PROJECT_ROOT / "config",
                        project_root=tmp_path, stage="full")
    res2 = run_pipeline(settings, instruments, PROJECT_ROOT / "config",
                        project_root=tmp_path, stage="full")
    assert res1["experiment_id"] == res2["experiment_id"]

    d1 = export_glm_package(res1, tmp_path / "glm1", False, tmp_path)
    d2 = export_glm_package(res2, tmp_path / "glm2", False, tmp_path)
    t1, t2 = _hash_tree(d1), _hash_tree(d2)
    assert set(t1) == set(t2)
    for name in t1:
        assert t1[name] == t2[name], f"экспорт недетерминирован: {name}"


def test_reports_not_overwritten_without_flag(lab):
    tmp_path, settings, instruments = lab
    res = run_pipeline(settings, instruments, PROJECT_ROOT / "config",
                       project_root=tmp_path, stage="validate")
    base = tmp_path / "reports"
    d1 = resolve_experiment_dir(base, res["experiment_id"], False)
    d2 = resolve_experiment_dir(base, res["experiment_id"], False)
    assert d1 != d2 and d2.name.endswith("-2")
    d3 = resolve_experiment_dir(base, res["experiment_id"], True)
    assert d3 == d1


def test_validate_stage_skips_event_study(lab):
    tmp_path, settings, instruments = lab
    res = run_pipeline(settings, instruments, PROJECT_ROOT / "config",
                       project_root=tmp_path, stage="validate")
    assert res["status"] == "ok"
    assert "events" not in res
    assert res["quality_summary"]["status_errors"] == 1  # LKOH dirty
