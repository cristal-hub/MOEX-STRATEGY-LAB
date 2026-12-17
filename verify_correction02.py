#!/usr/bin/env python3
r"""CORRECTION 02: автономная проверка согласованности execution diagnostics.

READ ONLY. Stdlib only. Без сети. Проверяет для каталога отчёта Stage 4:

  1. execution_diagnostics.csv: для каждой строки (combo_id, segment)
       fills == 2 * n_trades,
       stop_hit_exits + stop_gap_open_exits + forced_segment_exits
         + forced_data_exits == n_trades,
       где n_trades — число строк trade_results.csv с теми же (combo_id, segment).
  2. experiment_summary.csv: n_trades == числу строк trade_results;
     exit_stop_hit/exit_stop_gap_open/exit_forced_segment/exit_forced_data
     совпадают с фактическим распределением exit_reason по сделкам.
  3. Обе записи Stage 4 (диагностики и сводка) согласованы между собой.

Запуск (Windows / PowerShell):
    py -3.11 verify_correction02.py trade_mechanics_reports\TM_A_f34e52ec9562
Проверить все эксперименты:
    py -3.11 verify_correction02.py trade_mechanics_reports\TM_A_f34e52ec9562 trade_mechanics_reports\TM_B_f34e52ec9562 trade_mechanics_reports\TM_C_f34e52ec9562 trade_mechanics_reports\TM_D_f34e52ec9562

Код возврата 0 — всё согласовано; 1 — найдены расхождения (печатаются).
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

EXIT_MAP = {"stop_hit": "exit_stop_hit",
            "stop_gap_open": "exit_stop_gap_open",
            "forced_end_of_segment": "exit_forced_segment",
            "forced_end_of_data": "exit_forced_data"}
EXIT_KEYS = ("exit_stop_hit", "exit_stop_gap_open",
             "exit_forced_segment", "exit_forced_data")


def verify(report_dir: Path) -> bool:
    ok = True
    trades = list(csv.DictReader(
        open(report_dir / "trade_results.csv", encoding="utf-8")))
    diags = list(csv.DictReader(
        open(report_dir / "execution_diagnostics.csv", encoding="utf-8")))
    summary = list(csv.DictReader(
        open(report_dir / "experiment_summary.csv", encoding="utf-8")))

    n_by = defaultdict(int)
    exits_by = defaultdict(lambda: {k: 0 for k in EXIT_KEYS})
    for t in trades:
        key = (t["combo_id"], t["segment"])
        n_by[key] += 1
        if t["exit_reason"] in EXIT_MAP:
            exits_by[key][EXIT_MAP[t["exit_reason"]]] += 1

    print(f"[{report_dir.name}] сделок: {len(trades)}; "
          f"строк diagnostics: {len(diags)}; строк summary: {len(summary)}")

    bad_fills = bad_exits = 0
    for d in diags:
        key = (d["combo_id"], d["segment"])
        n = n_by.get(key, 0)
        if int(d["fills"]) != 2 * n:
            print(f"  ✗ {key[0]}/{key[1]}: fills={d['fills']} != 2*n_trades={2 * n}")
            bad_fills += 1
        s = sum(int(d[k]) for k in
                ("stop_hit_exits", "stop_gap_open_exits",
                 "forced_segment_exits", "forced_data_exits"))
        if s != n:
            print(f"  ✗ {key[0]}/{key[1]}: сумма выходов={s} != n_trades={n}")
            bad_exits += 1
    if bad_fills == 0 and bad_exits == 0:
        print("  ✓ execution_diagnostics.csv согласован с trade_results.csv "
              "(fills == 2*n_trades; сумма выходов == n_trades)")
    else:
        ok = False

    bad_sum = 0
    for s in summary:
        key = (s["combo_id"], s["segment"])
        n = n_by.get(key, 0)
        if int(s["n_trades"]) != n:
            print(f"  ✗ summary {key[0]}/{key[1]}: n_trades={s['n_trades']} != "
                  f"строк сделок={n}")
            bad_sum += 1
        for k in EXIT_KEYS:
            if int(s[k]) != exits_by.get(key, {k: 0})[k]:
                print(f"  ✗ summary {key[0]}/{key[1]}: {s[k]} "
                      f"!= фактических {exits_by.get(key, {k: 0})[k]} ({k})")
                bad_sum += 1
    if bad_sum == 0:
        print("  ✓ experiment_summary.csv согласован с trade_results.csv")
    else:
        ok = False
    return ok


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    ok = True
    for arg in argv[1:]:
        p = Path(arg)
        if not (p / "trade_results.csv").exists():
            print(f"[{p}] нет trade_results.csv — проверка пропущена")
            ok = False
            continue
        ok = verify(p) and ok
    print("ИТОГ:", "PASS — диагностические счетчики согласованы" if ok
          else "FAIL — найдены расхождения")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
