#!/usr/bin/env python3
"""Stage 5 runner: RESEARCH ONLY, read-only данные, без сети.

Примеры:
    python run_stage5.py --data-dir data/raw                 # все тикеры
    python run_stage5.py --data-dir data/raw --ticker SBER   # один тикер
    python run_stage5.py --data-dir data/raw --ticker GAZP --ticker SBER

Результаты: reports/stage5/S5_<snapshot_id>/ (CSV/JSON + manifest).
Методика зафиксирована в research/pattern_discovery/config5.py; снимок
запуска (snapshot.json) содержит freeze_sha256 и SHA256 входных CSV.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from research.pattern_discovery import config5
from research.pattern_discovery.analysis import (
    ScreenResult, classify_verdicts, evaluate_candidate, screen_sequence,
    screen_tercile, screen_univariate, select_candidates,
    bootstrap_effect_ci)
from research.pattern_discovery.frame import Stage5Error, build_frames
from research.pattern_discovery.reporting5 import (run_manifest, sha256_file,
                                                   write_csv, write_json)
from research.pattern_discovery.targets import base_rates, build_targets_with_meta


def _peak_mem_mb() -> float:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return float("nan")


def _val_survivors(val_res: pd.DataFrame) -> pd.DataFrame:
    stats = config5.STATS
    if not len(val_res):
        return val_res
    keep = []
    for _, r in val_res.iterrows():
        if r["q_value_fdr"] >= stats["fdr_q"]:
            continue
        if r["family"] == "univariate":
            ok = (np.sign(r["effect"]) == r["is_sign"]
                  and abs(r["effect"]) >= stats["min_abs_delta"])
        else:
            ok = (r["lift"] > 1.0 and r["lift_ci_low"] > 1.0
                  and np.sign(r["lift"] - 1.0) == r["is_sign"])
        if ok:
            keep.append(r)
    return pd.DataFrame(keep, columns=val_res.columns) if keep else val_res.iloc[0:0]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Stage 5: pattern discovery (RESEARCH ONLY)")
    p.add_argument("--config-dir", default="config")
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--out-root", default="reports/stage5")
    p.add_argument("--ticker", action="append", default=None,
                   help="ограничить тикером (можно несколько)")
    p.add_argument("--note", default="")
    args = p.parse_args(argv)

    started = time.time()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print("Stage 5: загрузка данных (конвейер Stage 1/2, read-only)...")
    frame = build_frames(args.config_dir, args.data_dir)
    tickers = sorted(frame.bars)
    if args.ticker:
        requested = sorted(set(t.upper() for t in args.ticker))
        unknown = set(requested) - set(tickers)
        if unknown:
            raise Stage5Error(f"неизвестные тикеры {sorted(unknown)}; "
                              f"доступны {tickers} (fail closed)")
        tickers = requested
        frame.bars = {t: frame.bars[t] for t in tickers}
    n_bars = int(sum(len(f) for f in frame.bars.values()))
    print(f"  тикеры: {tickers}; баров: {n_bars}; период "
          f"{frame.period[0]} .. {frame.period[1]}")

    tgt, meta = build_targets_with_meta(frame.bars)
    if not len(tgt):
        raise Stage5Error("нет наблюдений с валидной целевой переменной (fail closed)")
    print(f"  наблюдений: {meta['n_observations']}; исключено окон с пересечением "
          f"границы блока: {meta['bars_crossing_block']}")

    # ---- IS разведка (все семейства)
    print("Stage 5: IS разведка (univariate / tercile / sequence)...")
    from research.pattern_discovery.analysis import _feature_matrix
    is_res = ScreenResult()
    is_matrix = _feature_matrix(frame.bars, tgt, "is")
    is_res.univariate = screen_univariate(is_matrix, "is")
    is_res.tercile, cuts = screen_tercile(is_matrix, "is", None)
    is_res.sequence = screen_sequence(is_matrix, "is")
    del is_matrix

    print("Stage 5: отбор кандидатов на IS...")
    cand = select_candidates(is_res)
    print(f"  кандидатов (IS): {len(cand)}")

    # ---- VAL подтверждение
    val_res, pt_val = (pd.DataFrame(), pd.DataFrame())
    if len(cand):
        print("Stage 5: VAL подтверждение кандидатов...")
        val_res, pt_val = evaluate_candidate(frame.bars, tgt, "val", cand,
                                             cuts, "val")
        survivors = _val_survivors(val_res)
        print(f"  кандидатов прошло VAL: {len(survivors)} из {len(val_res)}")
    else:
        survivors = val_res

    # ---- OOS финал (без пересмотра правил)
    oos_res, pt_oos = (pd.DataFrame(), pd.DataFrame())
    if len(survivors):
        survivors_eval = survivors[[c for c in cand.columns]]
        print("Stage 5: OOS финальная проверка...")
        oos_res, pt_oos = evaluate_candidate(frame.bars, tgt, "oos",
                                             survivors_eval, cuts, "oos")
    verdicts = pd.DataFrame()
    if len(survivors) and len(oos_res):
        verdicts = classify_verdicts(val_res, oos_res, config5.STATS)

    # ---- bootstrap CI для финалистов (OOS), детерминированный сид
    snap = config5.frozen_copy()
    freeze = config5.freeze_sha()
    rng = np.random.default_rng(int(freeze[:16], 16))
    boot_rows = []
    if len(verdicts):
        stats = config5.STATS
        finalists = verdicts[verdicts["verdict"].isin(
            ["Подтверждённая", "Перспективная гипотеза"])]
        if len(finalists) > 40:
            print(f"  (!) финалистов {len(finalists)} — bootstrap для первых 40 "
                  f"(ограничение времени, отмечено в manifest)")
            finalists = finalists.head(40)
        key_cols = ["family", "feature", "side", "horizon", "threshold_atr",
                    "direction"]
        for _, r in finalists.iterrows():
            cand_row = {k: r[k] for k in key_cols}
            cand_row["is_effect"] = r["val_is_effect"] if "val_is_effect" in r else np.nan
            boot = bootstrap_effect_ci(frame.bars, tgt, "oos", cand_row,
                                       cuts, stats["bootstrap"]["n_replicates"],
                                       stats["bootstrap"]["block_dates"], rng)
            boot_rows.append({**cand_row, **boot})
    boot_df = pd.DataFrame(boot_rows)

    # ---- запись результатов
    input_hashes = {}
    from research.data_loader import discover_csv_files
    for f in discover_csv_files(Path(args.data_dir)):
        input_hashes[f.name] = sha256_file(f)
    import hashlib
    basis = (freeze + "".join(input_hashes[k] for k in sorted(input_hashes))
             + ",".join(tickers)).encode("utf-8")
    snapshot_id = "S5_" + hashlib.sha256(basis).hexdigest()[:12]
    out_dir = out_root / snapshot_id
    if out_dir.exists():
        raise Stage5Error(f"каталог результатов уже существует: {out_dir} "
                          f"(результаты не перезаписываются)")
    out_dir.mkdir(parents=True)

    write_json({**snap, "freeze_sha256": freeze, "note": args.note,
                "tickers": tickers, "period": list(frame.period),
                "input_hashes": input_hashes,
                "is_end": str(frame.is_end), "val_end": str(frame.val_end)},
               out_dir / "snapshot.json")
    write_json(meta, out_dir / "targets_meta.json")
    write_csv(base_rates(tgt), out_dir / "base_rates.csv")
    write_csv(is_res.univariate, out_dir / "screen_univariate_is.csv")
    write_csv(is_res.tercile, out_dir / "screen_tercile_is.csv")
    write_csv(is_res.sequence, out_dir / "screen_sequence_is.csv")
    write_csv(cand, out_dir / "candidates_is.csv")
    write_csv(val_res, out_dir / "candidates_val.csv")
    write_csv(oos_res, out_dir / "candidates_oos.csv")
    write_csv(pt_val, out_dir / "candidates_val_per_ticker.csv")
    write_csv(pt_oos, out_dir / "candidates_oos_per_ticker.csv")
    write_csv(boot_df, out_dir / "finalists_bootstrap_oos.csv")
    if len(verdicts):
        write_csv(verdicts, out_dir / "verdicts.csv")
    write_json({"verdicts": verdicts.to_dict("records")} if len(verdicts)
               else {"verdicts": []}, out_dir / "verdicts.json")
    write_json({"reports": frame.reports, "n_hypotheses": config5.N_HYPOTHESES},
               out_dir / "pipeline_reports.json")
    elapsed = time.time() - started
    write_json(run_manifest(out_dir, snapshot_id, snap, freeze, input_hashes,
                            elapsed, _peak_mem_mb(), len(tickers), n_bars,
                            int(meta["n_observations"])),
               out_dir / "run_manifest.json")
    print(f"Stage 5 ГОТОВО за {elapsed:.1f} с -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
