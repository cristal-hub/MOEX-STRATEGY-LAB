#!/usr/bin/env python3
r"""CORRECTION 02: автономная проверка полноты и согласованности diagnostics.

READ ONLY. Stdlib only. Без сети. Проверяет полный набор ключей
(combo_id, segment), а не только строки, которые случайно остались в CSV.

Условия:
  1. execution_diagnostics.csv и experiment_summary.csv имеют одинаковый,
     непустой и уникальный набор ключей (combo_id, segment).
  2. Каждый ключ из trade_results.csv присутствует в обоих агрегатах.
     Агрегаты могут содержать дополнительные ключи с нулём сделок.
  3. Для каждого ключа:
       fills == 2 * n_trades;
       stop_hit_exits + stop_gap_open_exits
         + forced_segment_exits + forced_data_exits == n_trades;
       summary.n_trades == число сделок;
       exit_* в summary == фактическому распределению exit_reason.
  4. Неизвестные exit_reason, дубликаты ключей, пропущенные строки,
     отсутствующие колонки и некорректные счётчики приводят к FAIL.

Запуск (Windows / PowerShell):
    py -3.11 verify_correction02.py trade_mechanics_reports\TM_A_f34e52ec9562
Проверить несколько отчётов:
    py -3.11 verify_correction02.py <путь-к-A> <путь-к-B> <путь-к-C> <путь-к-D>

Код возврата 0 — всё согласовано; 1 — найдены расхождения.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

EXIT_MAP = {
    "stop_hit": "exit_stop_hit",
    "stop_gap_open": "exit_stop_gap_open",
    "forced_end_of_segment": "exit_forced_segment",
    "forced_end_of_data": "exit_forced_data",
}
EXIT_KEYS = (
    "exit_stop_hit",
    "exit_stop_gap_open",
    "exit_forced_segment",
    "exit_forced_data",
)
DIAG_EXIT_KEYS = (
    "stop_hit_exits",
    "stop_gap_open_exits",
    "forced_segment_exits",
    "forced_data_exits",
)
KEY_COLUMNS = ("combo_id", "segment")
REQUIRED_COLUMNS = {
    "trade_results.csv": set(KEY_COLUMNS) | {"exit_reason"},
    "execution_diagnostics.csv": set(KEY_COLUMNS) | {"fills"} | set(DIAG_EXIT_KEYS),
    "experiment_summary.csv": set(KEY_COLUMNS) | {"n_trades"} | set(EXIT_KEYS),
}


def _read_csv(path: Path, required_columns: set[str]):
    if not path.is_file():
        raise ValueError(f"отсутствует обязательный файл: {path.name}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path.name}: отсутствует заголовок CSV")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path.name}: дублирующиеся имена колонок в заголовке")
        missing = required_columns - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"{path.name}: отсутствуют обязательные колонки: {sorted(missing)}"
            )
        rows = list(reader)
    return rows


def _key(row: dict, filename: str, row_number: int):
    values = tuple((row.get(column) or "").strip() for column in KEY_COLUMNS)
    if not all(values):
        raise ValueError(
            f"{filename}, строка {row_number}: пустой combo_id или segment"
        )
    return values


def _integer(row: dict, column: str, filename: str, row_number: int) -> int:
    raw = (row.get(column) or "").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{filename}, строка {row_number}: {column}={raw!r} не является целым числом"
        ) from exc
    if value < 0:
        raise ValueError(
            f"{filename}, строка {row_number}: {column} не может быть отрицательным"
        )
    return value


def _index_unique(rows: list[dict], filename: str):
    indexed = {}
    for row_number, row in enumerate(rows, start=2):
        key = _key(row, filename, row_number)
        if key in indexed:
            raise ValueError(
                f"{filename}: дублирующийся ключ {key[0]}/{key[1]} "
                f"(строка {row_number})"
            )
        indexed[key] = row
    return indexed


def verify(report_dir: Path) -> bool:
    report_dir = Path(report_dir)
    try:
        trades = _read_csv(
            report_dir / "trade_results.csv", REQUIRED_COLUMNS["trade_results.csv"]
        )
        diags = _read_csv(
            report_dir / "execution_diagnostics.csv",
            REQUIRED_COLUMNS["execution_diagnostics.csv"],
        )
        summaries = _read_csv(
            report_dir / "experiment_summary.csv",
            REQUIRED_COLUMNS["experiment_summary.csv"],
        )
        diag_by = _index_unique(diags, "execution_diagnostics.csv")
        summary_by = _index_unique(summaries, "experiment_summary.csv")

        n_by = defaultdict(int)
        exits_by = defaultdict(lambda: {column: 0 for column in EXIT_KEYS})
        for row_number, trade in enumerate(trades, start=2):
            key = _key(trade, "trade_results.csv", row_number)
            n_by[key] += 1
            reason = (trade.get("exit_reason") or "").strip()
            if reason not in EXIT_MAP:
                raise ValueError(
                    f"trade_results.csv, строка {row_number}: "
                    f"неизвестный exit_reason={reason!r}"
                )
            exits_by[key][EXIT_MAP[reason]] += 1

        diag_keys = set(diag_by)
        summary_keys = set(summary_by)
        trade_keys = set(n_by)
        diag_row_numbers = {id(row): number for number, row in enumerate(diags, start=2)}
        summary_row_numbers = {
            id(row): number for number, row in enumerate(summaries, start=2)
        }
        errors = []

        missing_summary = diag_keys - summary_keys
        missing_diagnostics = summary_keys - diag_keys
        if missing_summary:
            errors.append(
                "в experiment_summary.csv отсутствуют ключи: "
                + _format_keys(missing_summary)
            )
        if missing_diagnostics:
            errors.append(
                "в execution_diagnostics.csv отсутствуют ключи: "
                + _format_keys(missing_diagnostics)
            )

        missing_aggregates = trade_keys - (diag_keys & summary_keys)
        if missing_aggregates:
            errors.append(
                "ключи из trade_results.csv отсутствуют в агрегатах: "
                + _format_keys(missing_aggregates)
            )

        checked_keys = diag_keys | summary_keys | trade_keys
        for key in sorted(checked_keys):
            n = n_by.get(key, 0)
            diag = diag_by.get(key)
            summary = summary_by.get(key)

            if diag is not None:
                fills = _integer(
                    diag, "fills", "execution_diagnostics.csv",
                    diag_row_numbers[id(diag)]
                )
                if fills != 2 * n:
                    errors.append(
                        f"{key[0]}/{key[1]}: fills={fills} != 2*n_trades={2*n}"
                    )
                exit_total = sum(
                    _integer(
                        diag, column, "execution_diagnostics.csv",
                        diag_row_numbers[id(diag)]
                    )
                    for column in DIAG_EXIT_KEYS
                )
                if exit_total != n:
                    errors.append(
                        f"{key[0]}/{key[1]}: сумма четырёх категорий выходов="
                        f"{exit_total} != n_trades={n}"
                    )

            if summary is not None:
                row_number = summary_row_numbers[id(summary)]
                summary_n = _integer(
                    summary, "n_trades", "experiment_summary.csv", row_number
                )
                if summary_n != n:
                    errors.append(
                        f"summary {key[0]}/{key[1]}: n_trades={summary_n} "
                        f"!= строк сделок={n}"
                    )
                for column in EXIT_KEYS:
                    actual = _integer(
                        summary, column, "experiment_summary.csv", row_number
                    )
                    expected = exits_by.get(key, {name: 0 for name in EXIT_KEYS})[column]
                    if actual != expected:
                        errors.append(
                            f"summary {key[0]}/{key[1]}: {column}={actual} "
                            f"!= фактических {expected}"
                        )

        print(
            f"[{report_dir.name}] сделок: {len(trades)}; "
            f"строк diagnostics: {len(diags)}; строк summary: {len(summaries)}"
        )
        if errors:
            for error in errors:
                print(f"  ✗ {error}")
            print("  FAIL — полнота или согласованность CSV нарушена")
            return False

        print(
            "  ✓ наборы ключей полны и уникальны; diagnostics, summary "
            "и trade_results.csv согласованы"
        )
        return True

    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        print(f"[{report_dir.name}] ✗ ошибка проверки: {exc}")
        return False


def _format_keys(keys):
    return ", ".join(f"{combo}/{segment}" for combo, segment in sorted(keys))


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    ok = True
    for argument in argv[1:]:
        ok = verify(Path(argument)) and ok
    print(
        "ИТОГ:",
        "PASS — полнота и диагностические счётчики согласованы"
        if ok else "FAIL — найдены расхождения",
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
