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
from research.pattern_discovery.method_spec import validate_method_config, \
    method_spec_dict
from research.pattern_discovery.stats_tools import (benjamini_yekutieli,
                                                   bh_strict)
from research.pattern_discovery.analysis import (
    ScreenResult, bootstrap_oos_candidates, classify_verdicts,
    evaluate_candidate, per_ticker_bootstrap_ci, screen_sequence,
    screen_tercile, screen_univariate, select_candidates,
                                                   per_ticker_aggregates,
                                                   validate_stage5_inputs)
from research.pattern_discovery.frame import Stage5Error, build_frames
from research.pattern_discovery.reporting5 import (run_manifest, sha256_file,
                                                   write_csv,
                                                   write_json_strict)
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
    p.add_argument("--compare-dir", default=None,
                   help="каталог исторического прогона для сравнения verdicts")
    args = p.parse_args(argv)

    started = time.time()
    # Correction 06 (ТЗ §1.10): fail-closed сверка конфигурации метода с
    # фактическими реализациями ДО любых расчётов
    validate_method_config(config5.STATS)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print("Stage 5: загрузка данных (конвейер Stage 1/2, read-only)...")
    frame = build_frames(args.config_dir, args.data_dir)
    # Correction 05 (ТЗ §7): fail-closed аудит входных данных ДО расчётов
    quality = validate_stage5_inputs(frame.bars, frame.period)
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
        if len(oos_res) != len(survivors):
            raise Stage5Error(f"полнота OOS: оценено {len(oos_res)} из "
                              f"{len(survivors)} выживших VAL (fail closed)")
    # ---- Correction 01: bootstrap CI для ВСЕХ OOS-кандидатов (лимит снят);
    # CI участвует в вердикте, поэтому считается ДО классификации.
    snap = config5.frozen_copy()
    freeze = config5.freeze_sha()
    boot_df = pd.DataFrame()
    if len(survivors) and len(oos_res):
        print("Stage 5 Correction 05: панельная синхронная машина — permutation p-value + block bootstrap CI "
              "(B=2000, календарные даты, синхронные тикеры)...")
        boot_df, cal_diag = bootstrap_oos_candidates(frame.bars, tgt,
                                                     survivors_eval, cuts,
                                                     freeze)
        key_cols = ["family", "feature", "side", "horizon", "threshold_atr",
                    "direction"]
        p_cols = ["boot_lo", "boot_hi", "boot_empty", "boot_B",
                  "boot_block_dates", "boot_null", "t_obs", "p_value_block",
                  "p_n_calendar_dates", "p_n_event_dates",
                  "p_n_control_dates", "p_n_both_dates",
                  "p_n_neither_dates", "p_n_permutation_units",
                  "n_mask_event", "n_mask_control", "n_mask_excluded",
                  "n_mask_excluded_invalid", "n_mask_neutral_invalid",
                  "n_mask_event_invalid", "n_mask_total",
                  "n_blocks_primary", "n_blocks_b2", "n_blocks_b5",
                  "n_blocks_b10", "p_method", "p_B",
                  "p_block_dates", "p_seed", "p_estimand", "p_comparison",
                  "p_wild_diag", "p_status", "p_gate_reasons"]
        oos_res = oos_res.merge(boot_df[key_cols + p_cols],
                                on=key_cols, how="left")
        # Correction 05, ТЗ §3: ОСНОВНОЙ метод FDR — BY (контроль при
        # произвольной зависимости; семейство OOS_C содержит общие события,
        # пересекающиеся горизонты, up/down пары, коррелирующие признаки —
        # условия PRDS для BH не гарантируются). BH (strict) сохраняется
        # для сравнения. Подтверждение — по q_by (строже).
        # Имя колонки q_value_fdr сохраняем: classify_verdicts читает oos_.
        oos_res["q_value_fdr_naive"] = oos_res["q_value_fdr"]
        oos_res["q_value_bh"] = bh_strict(oos_res["p_value_block"].tolist())
        # Correction 06: сравнительный BH — отдельная колонка
        # q_value_fdr_bh (classify_verdicts проверяет её наличие и
        # fail-closed пересчитывает обе колонки из p_value_block)
        oos_res["q_value_fdr_bh"] = oos_res["q_value_bh"]
        oos_res["q_value_fdr"] = benjamini_yekutieli(
            oos_res["p_value_block"].tolist())
        verdicts = classify_verdicts(val_res, oos_res, pt_oos, freeze)
    else:
        verdicts = pd.DataFrame()

    # per-ticker CI (отчётный уровень, ТЗ §6) для финалистов
    pt_boot = pd.DataFrame()
    if len(verdicts):
        finalists = verdicts[verdicts["verdict"].isin(
            ["Подтверждённая", "Перспективная гипотеза"])]
        if len(finalists):
            print(f"  per-ticker bootstrap CI для {len(finalists)} финалистов...")
            pt_boot = per_ticker_bootstrap_ci(frame.bars, tgt, finalists,
                                              cuts, freeze)
    # Correction 05 (ТЗ §6): межтикерный аудит — panel effect /
    # cross-ticker consistency / universality (не взаимозаменяемы)
    pt_agg = pd.DataFrame()
    if len(pt_boot):
        pt_agg = per_ticker_aggregates(pt_boot)
        key_cols = ["family", "feature", "side", "horizon",
                    "threshold_atr", "direction"]
        verdicts = verdicts.merge(pt_agg, on=key_cols, how="left")
        for col in ("pt_n_pos", "pt_n_neg", "pt_n_significant"):
            verdicts[col] = verdicts[col].fillna(-1).astype(int)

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

    write_json_strict({**snap, "freeze_sha256": freeze, "note": args.note,
                       "tickers": tickers, "period": list(frame.period),
                       "input_hashes": input_hashes,
                       "is_end": str(frame.is_end), "val_end": str(frame.val_end)},
                      out_dir / "snapshot.json")
    write_json_strict(meta, out_dir / "targets_meta.json")
    # Correction 03: диагностика календаря (ТЗ §3.4)
    write_csv(pd.DataFrame([cal_diag]), out_dir / "calendar_diagnostics.csv")
    # Correction 03: машинно-читаемая спецификация гипотез (ТЗ §4.6)
    ci = config5.STATS["ci_policy"]
    alpha = config5.STATS["alpha_oos_confirmation"]   # порог OOS_C = 0.05
    alpha_screen = config5.STATS["alpha_screen"]      # порог IS/VAL = 0.10
    spec_rows = []
    for i, (_, r) in enumerate(oos_res.iterrows(), 1):
        _ok = str(r.get("p_status", "")) == "ok" and \
            float(r.get("p_n_calendar_dates", np.nan)) >= ci["min_calendar_dates"]
        status = "ok" if _ok else "insufficient_data"
        spec_rows.append({
            "hypothesis_id": f"H{i:03d}",
            "family": r["family"], "feature": r["feature"],
            "side": "" if pd.isna(r["side"]) else r["side"],
            "horizon": int(r["horizon"]),
            "threshold": float(r["threshold_atr"]),
            "direction": r["direction"],
            "comparison": r.get("comparison", r.get("p_comparison", "")),
            "ticker": "PANEL(5)",
            "event_definition": (
                f"strong {r['direction']} move (thr={r['threshold_atr']} ATR, "
                f"h={int(r['horizon'])})" if r["family"] == "univariate"
                else f"group={r.get('side', '')} tercile; event=strong "
                     f"{r['direction']} move"),
            "control_definition": (
                "no strong move up or down (~up & ~dn), finite feature"
                if r["family"] == "univariate"
                else ("mid tercile" if r["family"] == "tercile"
                      else "not pattern, valid feature")),
            "excluded_definition": (
                f"opposite strong move (strong "
                f"{'down' if r['direction'] == 'up' else 'up'}) — не контроль"
                if r["family"] == "univariate" else "NaN feature rows"),
            "estimand": r.get("estimand", r.get("p_estimand", "")),
            "null_hypothesis": ("Cliffs_delta=0 (P(X_ev>X_ct)=P(X_ev<X_ct))"
                                if r["family"] == "univariate"
                                else "prop_diff_vs_contrast=0"),
            "effect_measure": ("cliffs_delta" if r["family"] == "univariate"
                               else r.get("estimand", "prop_diff")),
            "inference_method": ci["p_method"],
            "bootstrap_method": ci["ci_method"],
            "fdr_method": "BY",
            "fdr_method_comparative": "BH",
            "block_definition": (
                "blocks = panel_blocks_from_cuts(cut_before, "
                f"{int(ci['block_dates'])}): последовательные общие "
                "календарные даты без пересечения continuity-разрезов; "
                "хвостовой блок короче — честный остаток; одна машина "
                "репликации для CI и p-value"),
            "block_length": int(ci["block_dates"]),
            "seed": str(r.get("p_seed", "")),
            "alpha": alpha,
            "alpha_screen": alpha_screen,
            "alpha_oos_confirmation": alpha,
            "fdr_family": "OOS_C",
            "family_size": int(len(oos_res)),
            "minimum_data_requirements": f">= {ci['min_calendar_dates']} "
                                         f"unique calendar dates; "
                                         f"n_event>={config5.STATS['min_group_n_event']}",
            "validity_status": status})
    write_csv(pd.DataFrame(spec_rows), out_dir / "hypothesis_specification.csv")
    write_csv(base_rates(tgt), out_dir / "base_rates.csv")
    write_csv(is_res.univariate, out_dir / "screen_univariate_is.csv")
    write_csv(is_res.tercile, out_dir / "screen_tercile_is.csv")
    write_csv(is_res.sequence, out_dir / "screen_sequence_is.csv")
    write_csv(cand, out_dir / "candidates_is.csv")
    write_csv(val_res, out_dir / "candidates_val.csv")
    write_csv(oos_res, out_dir / "candidates_oos.csv")
    write_csv(pt_val, out_dir / "candidates_val_per_ticker.csv")
    write_csv(pt_oos, out_dir / "candidates_oos_per_ticker.csv")
    write_csv(boot_df, out_dir / "all_candidates_bootstrap_oos.csv")
    write_csv(pt_boot, out_dir / "finalists_per_ticker_bootstrap_oos.csv")
    if len(verdicts):
        write_csv(verdicts, out_dir / "verdicts.csv")
    # Correction 06 (ТЗ §5): data_sufficiency_diagnostics.csv — для КАЖДОЙ
    # гипотезы явный список несработавших гейтов данных (машино-читаемый,
    # без «молчаливых» Недостаточно данных); пустая причина = гейты пройдены
    if len(verdicts):
        diag_cols = ["family", "feature", "side", "horizon",
                     "threshold_atr", "direction", "verdict",
                     "failed_criteria", "data_gate_reasons",
                     "n_event", "n_control", "oos_p_n_calendar_dates",
                     "oos_p_n_event_dates", "oos_p_n_control_dates",
                     "oos_p_n_permutation_units", "oos_p_status",
                     "oos_p_gate_reasons",
                     "oos_p_method", "alpha", "alpha_screen",
                     "correction_method"]
        diag = verdicts[[c for c in diag_cols if c in verdicts.columns]].copy()
        if "data_gate_reasons" in diag.columns:
            diag["data_gate_reasons"] = diag["data_gate_reasons"].fillna("")
        write_csv(diag, out_dir / "data_sufficiency_diagnostics.csv")
    write_json_strict({"verdicts": verdicts.replace({np.nan: None}).to_dict("records")}
                      if len(verdicts) else {"verdicts": []},
                      out_dir / "verdicts.json")
    # сравнение с историческим прогоном (Correction 01 §8)
    if args.compare_dir:
        comparison = build_comparison(Path(args.compare_dir), verdicts)
        write_csv(comparison, out_dir / "verdicts_comparison_vs_history.csv")
        print(f"  сравнение с {args.compare_dir}: "
              f"{int((comparison['old_verdict'] != comparison['new_verdict']).sum())} "
              f"из {len(comparison)} вердиктов изменились")
        pt_cmp = build_per_ticker_comparison(Path(args.compare_dir), pt_boot)
        if len(pt_cmp):
            write_csv(pt_cmp, out_dir / "per_ticker_ci_comparison_vs_history.csv")
            print(f"  per-ticker CI сравнение: {len(pt_cmp)} строк, "
                  f"изменилось: {int(pt_cmp['ci_changed'].sum())}")
    write_json_strict({"reports": frame.reports, "n_hypotheses": config5.N_HYPOTHESES,
                       "hypothesis_families": config5.STATS["hypothesis_families"],
                       "method_spec": method_spec_dict()},
                      out_dir / "pipeline_reports.json")
    elapsed = time.time() - started
    quality.to_csv(out_dir / "data_quality_report.csv", index=False)
    write_json_strict(run_manifest(out_dir, snapshot_id, snap, freeze, input_hashes,
                                   elapsed, _peak_mem_mb(), len(tickers), n_bars,
                                   int(meta["n_observations"])),
                      out_dir / "run_manifest.json")
    print(f"Stage 5 ГОТОВО за {elapsed:.1f} с -> {out_dir}")
    return 0


def build_per_ticker_comparison(old_dir: Path,
                                pt_boot: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker bootstrap CI: Correction 01 vs Correction 02 (ТЗ §8)."""
    op = old_dir / "finalists_per_ticker_bootstrap_oos.csv"
    if not op.exists() or not len(pt_boot):
        return pd.DataFrame()
    old = pd.read_csv(op)
    old["side"] = old["side"].fillna("")
    new = pt_boot.copy()
    new["side"] = new["side"].fillna("")
    key = ["family", "feature", "side", "horizon", "threshold_atr",
           "direction", "ticker"]
    m = old.set_index(key).join(new.set_index(key), how="outer",
                                lsuffix="_c01", rsuffix="_c02")
    m = m.reset_index()
    m["ci_changed"] = ((m["boot_lo_c01"] != m["boot_lo_c02"])
                       | (m["boot_hi_c01"] != m["boot_hi_c02"]))
    return m[[*key, "boot_lo_c01", "boot_hi_c01", "boot_lo_c02",
              "boot_hi_c02", "ci_changed"]]


def build_comparison(old_dir: Path, verdicts: pd.DataFrame) -> pd.DataFrame:
    """Сравнение старых и новых verdicts (Correction 01 §8)."""
    old = pd.read_csv(old_dir / "verdicts.csv")
    old["side"] = old["side"].fillna("")   # NaN side у univariate ломал join
    old_key = old.set_index(["family", "feature", "side", "horizon",
                             "threshold_atr", "direction"])
    old_boot = pd.DataFrame()
    bp = old_dir / "finalists_bootstrap_oos.csv"
    if bp.exists():
        old_boot = pd.read_csv(bp).set_index(["family", "feature", "side",
                                              "horizon", "threshold_atr",
                                              "direction"])
    new_keys = set()
    rows = []
    for _, r in verdicts.iterrows():
        side = "" if pd.isna(r.get("side", "")) else r.get("side", "")
        k = (r["family"], r["feature"], side, r["horizon"],
             r["threshold_atr"], r["direction"])
        new_keys.add(k)
        prev = old_key.loc[k] if k in old_key.index else None
        prev_boot = old_boot.loc[k] if k in old_boot.index else None
        rows.append({
            "family": r["family"], "feature": r["feature"], "side": side,
            "horizon": r["horizon"], "threshold_atr": r["threshold_atr"],
            "direction": r["direction"],
            "old_verdict": prev["verdict"] if prev is not None else None,
            "new_verdict": r["verdict"],
            "verdict_changed": bool(prev is not None and prev["verdict"] != r["verdict"]),
            "old_oos_q": prev["oos_q_value_fdr"] if prev is not None else None,
            "new_oos_q": r["oos_q_value_fdr"],
            "old_effect": prev["oos_effect"] if prev is not None else None,
            "new_effect": r["oos_effect"],
            "old_boot_lo": prev_boot["boot_lo"] if prev_boot is not None else None,
            "old_boot_hi": prev_boot["boot_hi"] if prev_boot is not None else None,
            "new_boot_lo": r["oos_boot_lo"], "new_boot_hi": r["oos_boot_hi"],
            "old_oos_q_method": "naive_mw_z_bh" if prev is not None else None,
            "new_oos_q_method": r.get("oos_p_method", ""),
            "old_p_value": prev["oos_p_value"] if prev is not None and "oos_p_value" in prev.index else None,
            "new_p_value_block": r.get("oos_p_value_block"),
            "new_p_status": r.get("oos_p_status", ""),
            "new_failed_criteria": r.get("failed_criteria", ""),
            "reason": ("нет в старом прогоне" if prev is None
                       else ("verdict совпал" if prev["verdict"] == r["verdict"]
                             else "см. failed_criteria и новые oos_q/CI")),
        })
    # старые кандидаты, которых нет в новом прогоне (изменился набор после
    # исправления терцилей) — включаются, ничего не скрывается (§8)
    for k, prev in old_key.iterrows():
        if k in new_keys:
            continue
        pb = old_boot.loc[k] if (len(old_boot) and k in old_boot.index) else None
        rows.append({
            "family": k[0], "feature": k[1], "side": k[2], "horizon": k[3],
            "threshold_atr": k[4], "direction": k[5],
            "old_verdict": prev["verdict"], "new_verdict": "нет в новом прогоне",
            "verdict_changed": True,
            "old_oos_q": prev["oos_q_value_fdr"], "new_oos_q": None,
            "old_effect": prev["oos_effect"], "new_effect": None,
            "old_boot_lo": pb["boot_lo"] if pb is not None else None,
            "old_boot_hi": pb["boot_hi"] if pb is not None else None,
            "new_boot_lo": None, "new_boot_hi": None,
            "new_failed_criteria": "",
            "reason": "кандидат не отобран на IS/VAL после исправления "
                      "терцильных групп (набор гипотез изменился)",
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sys.exit(main())
