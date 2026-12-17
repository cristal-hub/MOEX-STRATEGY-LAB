import csv
from pathlib import Path

import verify_correction02


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _make_report(
    directory: Path,
    *,
    diagnostics_rows: list[dict] | None = None,
    summary_rows: list[dict] | None = None,
    trade_rows: list[dict] | None = None,
) -> Path:
    directory.mkdir()
    _write_csv(
        directory / "trade_results.csv",
        ["combo_id", "segment", "exit_reason"],
        trade_rows if trade_rows is not None else [
            {"combo_id": "A_sl1", "segment": "is", "exit_reason": "stop_hit"},
            {"combo_id": "A_sl1", "segment": "is", "exit_reason": "stop_gap_open"},
        ],
    )
    _write_csv(
        directory / "execution_diagnostics.csv",
        [
            "combo_id", "segment", "fills", "stop_hit_exits",
            "stop_gap_open_exits", "forced_segment_exits", "forced_data_exits",
        ],
        diagnostics_rows if diagnostics_rows is not None else [
            {
                "combo_id": "A_sl1", "segment": "is", "fills": 4,
                "stop_hit_exits": 1, "stop_gap_open_exits": 1,
                "forced_segment_exits": 0, "forced_data_exits": 0,
            },
            {
                "combo_id": "A_sl1", "segment": "oos", "fills": 0,
                "stop_hit_exits": 0, "stop_gap_open_exits": 0,
                "forced_segment_exits": 0, "forced_data_exits": 0,
            },
        ],
    )
    _write_csv(
        directory / "experiment_summary.csv",
        [
            "combo_id", "segment", "n_trades", "exit_stop_hit",
            "exit_stop_gap_open", "exit_forced_segment", "exit_forced_data",
        ],
        summary_rows if summary_rows is not None else [
            {
                "combo_id": "A_sl1", "segment": "is", "n_trades": 2,
                "exit_stop_hit": 1, "exit_stop_gap_open": 1,
                "exit_forced_segment": 0, "exit_forced_data": 0,
            },
            {
                "combo_id": "A_sl1", "segment": "oos", "n_trades": 0,
                "exit_stop_hit": 0, "exit_stop_gap_open": 0,
                "exit_forced_segment": 0, "exit_forced_data": 0,
            },
        ],
    )
    return directory


def test_verifier_passes_complete_groups_including_zero_trade_group(tmp_path):
    report = _make_report(tmp_path / "report")
    assert verify_correction02.verify(report)


def test_verifier_fails_when_diagnostics_group_is_missing(tmp_path):
    report = _make_report(
        tmp_path / "report",
        diagnostics_rows=[{
            "combo_id": "A_sl1", "segment": "is", "fills": 4,
            "stop_hit_exits": 1, "stop_gap_open_exits": 1,
            "forced_segment_exits": 0, "forced_data_exits": 0,
        }],
    )
    assert not verify_correction02.verify(report)


def test_verifier_fails_when_summary_group_is_missing(tmp_path):
    report = _make_report(
        tmp_path / "report",
        summary_rows=[{
            "combo_id": "A_sl1", "segment": "is", "n_trades": 2,
            "exit_stop_hit": 1, "exit_stop_gap_open": 1,
            "exit_forced_segment": 0, "exit_forced_data": 0,
        }],
    )
    assert not verify_correction02.verify(report)


def test_verifier_fails_on_duplicate_group_key(tmp_path):
    report = _make_report(tmp_path / "report")
    duplicate = {
        "combo_id": "A_sl1", "segment": "is", "fills": 4,
        "stop_hit_exits": 1, "stop_gap_open_exits": 1,
        "forced_segment_exits": 0, "forced_data_exits": 0,
    }
    diagnostics = [
        duplicate,
        {
            "combo_id": "A_sl1", "segment": "is", "fills": 4,
            "stop_hit_exits": 1, "stop_gap_open_exits": 1,
            "forced_segment_exits": 0, "forced_data_exits": 0,
        },
        {
            "combo_id": "A_sl1", "segment": "oos", "fills": 0,
            "stop_hit_exits": 0, "stop_gap_open_exits": 0,
            "forced_segment_exits": 0, "forced_data_exits": 0,
        },
    ]
    _write_csv(
        report / "execution_diagnostics.csv",
        [
            "combo_id", "segment", "fills", "stop_hit_exits",
            "stop_gap_open_exits", "forced_segment_exits", "forced_data_exits",
        ],
        diagnostics,
    )
    assert not verify_correction02.verify(report)


def test_verifier_fails_on_unknown_exit_reason(tmp_path):
    report = _make_report(
        tmp_path / "report",
        trade_rows=[{
            "combo_id": "A_sl1", "segment": "is", "exit_reason": "unknown_exit",
        }],
    )
    assert not verify_correction02.verify(report)


def test_verifier_fails_when_trade_group_has_no_aggregate_rows(tmp_path):
    report = _make_report(
        tmp_path / "report",
        trade_rows=[
            {"combo_id": "A_sl1", "segment": "is", "exit_reason": "stop_hit"},
            {"combo_id": "B_sl2", "segment": "oos", "exit_reason": "stop_hit"},
        ],
    )
    assert not verify_correction02.verify(report)
