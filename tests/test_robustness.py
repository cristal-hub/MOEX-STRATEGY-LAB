"""Тесты Stage 3: устойчивость событий (MBB, BH FDR, отчёты).

Все тесты — небольшие синтетические данные во временных каталогах;
двухлетние CSV и реальные отчёты Stage 2 не читаются.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research import robustness


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _cfg(**over):
    cfg = dict(robustness.DEFAULT_CONFIG)
    cfg.update(over)
    return cfg


# ------------------------------------------------- синтетический отчёт Stage 2

def _synth_report(tmp_path: Path, tickers=("AAA", "BBB"), oos_days=20,
                  insufficient_ticker=None, experiment_id="testexp"):
    """Синтетический отчёт формата Stage 2: outcomes.csv + три JSON-снимка.

    Для каждого тикера/события/направления/сегмента: по одному событию на
    торговую дату (20 дат OOS, 20 IS, 20 Val). Значения детерминированы.
    """
    rows = []
    base = pd.Timestamp("2025-01-06 10:05:00+03:00")
    day = 0
    segments = (("is", 20), ("val", 20), ("oos", oos_days))
    tickers_all = list(tickers) + ([insufficient_ticker] if insufficient_ticker else [])
    for ticker in tickers_all:
        # одна неполная свеча на тикер: проверка фильтра window_complete
        rows.append({
            "timestamp": f"{(base + pd.Timedelta(days=day)).date()} 09:59:00+03:00",
            "ticker": ticker, "event_type": "impulse_up", "direction": "up",
            "segment": "oos", "window_complete_h10": "false",
            "fwd_ret_h10": "", "extra_col_noise": "x",
        })
        day += 1
        for seg, n_days in segments:
            for d in range(n_days):
                date = (base + pd.Timedelta(days=day)).date()
                day += 1
                if ticker == insufficient_ticker:
                    continue  # недостаточный тикер: только 3 события ниже
                for event_type, direction in (("impulse_up", "up"),
                                              ("impulse_down", "down"),
                                              ("volatility_squeeze", "neutral")):
                    fwd = round(0.001 * ((day % 7) - 3) * (1 if ticker == "AAA" else -1),
                                6)
                    rows.append({
                        "timestamp": f"{date} 10:05:00+03:00",
                        "ticker": ticker, "event_type": event_type,
                        "direction": direction, "segment": seg,
                        "window_complete_h10": "true",
                        "fwd_ret_h10": fwd, "extra_col_noise": "x",
                    })
    if insufficient_ticker:
        for d in range(3):  # 3 события / 3 даты -> недостаточно
            date = (base + pd.Timedelta(days=100 + d)).date()
            rows.append({
                "timestamp": f"{date} 10:05:00+03:00",
                "ticker": insufficient_ticker, "event_type": "impulse_up",
                "direction": "up", "segment": "oos",
                "window_complete_h10": "true", "fwd_ret_h10": "0.01",
                "extra_col_noise": "x",
            })
    report = tmp_path / "reports" / experiment_id
    report.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(report / "outcomes.csv", index=False,
                              lineterminator="\n")
    (report / "config_snapshot.json").write_text(json.dumps({
        "settings": {"event_study": {"horizons": [1, 2, 3, 5, 10, 20],
                                     "primary_horizon": 10}}}), encoding="utf-8")
    (report / "run_metadata.json").write_text(json.dumps({
        "experiment_id": experiment_id, "command": "analyze",
        "note": "synthetic", "python": "3.11", "numpy": "x", "pandas": "x",
        "platform": "test", "run_utc": "2026-01-01T00:00:00Z",
        "stage": "full", "lab_version": "test",
    }), encoding="utf-8")
    (report / "input_hashes.json").write_text(json.dumps({"code": {}}), encoding="utf-8")
    return report


def _per_date_const(n_dates: int, value_fn) -> "dict":
    dates = [pd.Timestamp("2025-01-06").date() + pd.Timedelta(days=i)
             for i in range(n_dates)]
    return {d: np.full(3, value_fn(i), dtype=float) for i, d in enumerate(dates)}


# ---------------------------------------------- 1. детерминированность bootstrap

def test_bootstrap_deterministic_same_seed():
    data = _per_date_const(25, lambda i: 0.001 * (i % 9))
    m1 = robustness.mbb_bootstrap_means(
        data, 5, 500, np.random.default_rng([42, 0]))
    m2 = robustness.mbb_bootstrap_means(
        data, 5, 500, np.random.default_rng([42, 0]))
    assert np.array_equal(m1, m2)
    # и полный прогон группы воспроизводим
    b1 = robustness.bootstrap_group(data, 0.002, _cfg(), 3)
    b2 = robustness.bootstrap_group(data, 0.002, _cfg(), 3)
    assert np.array_equal(b1["replicate_means"], b2["replicate_means"])


# -------------------- 2/3. корректность MBB: блоки из последовательных дат,
# события даты переносятся вместе и не перемешиваются

def test_mbb_blocks_consecutive_and_dates_intact():
    n_dates, block = 21, 5
    # каждой дате — свой различимый набор значений
    data = {pd.Timestamp("2025-01-06").date() + pd.Timedelta(days=i):
            np.array([1000.0 + i * 10 + k for k in range(4)])  # 4 события/дату
            for i in range(n_dates)}
    values = np.concatenate(list(data.values()))
    counts = np.array([4] * n_dates)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    means, picked = robustness.mbb_bootstrap_means(
        data, block, 300, np.random.default_rng([42, 0]), return_indices=True)
    for rep_i, idx in enumerate(picked[:50]):
        assert idx.min() >= 0 and idx.max() < n_dates
        # блоки: подряд идущие индексы длины block (последний может быть обрезан)
        n_blocks = int(np.ceil(n_dates / block))
        starts = idx[: (n_blocks - 1) * block].reshape(n_blocks - 1, block)
        assert np.all(starts[:, :-1] + 1 == starts[:, 1:])  # непрерывность внутри блока
        tail = idx[(n_blocks - 1) * block:]
        if len(tail) == block:
            assert np.all(np.diff(tail) == 1)
        # восстановленные значения репликации == конкатенация ПОЛНЫХ массивов дат
        rebuilt = np.concatenate([values[offsets[i]:offsets[i + 1]] for i in idx])
        rep_mean = rebuilt.mean()
        # независимый пересчёт среднего
        per_date_vals = np.concatenate([data[
            pd.Timestamp("2025-01-06").date() + pd.Timedelta(days=int(i))] for i in idx])
        assert np.isclose(rep_mean, per_date_vals.mean())
        assert np.isclose(means[rep_i], rep_mean)
    # порядок внутри даты сохранён (значения даты идут своим исходным порядком)
    idx = picked[0]
    seg = values[offsets[idx[3]]:offsets[idx[3]] + 4]
    assert np.array_equal(seg, data[pd.Timestamp("2025-01-06").date()
                                    + pd.Timedelta(days=int(idx[3]))])


def test_mbb_known_structure_constant_dates():
    # все даты имеют одинаковую константу -> все репликации равны этой константе
    data = _per_date_const(20, lambda i: 0.004)
    means = robustness.mbb_bootstrap_means(
        data, 5, 100, np.random.default_rng([42, 0]))
    assert np.allclose(means, 0.004)
    ci = robustness.percentile_ci(means, 0.95)
    assert ci == pytest.approx((0.004, 0.004))
    p = robustness.bootstrap_pvalue(means, 0.004)
    assert p == pytest.approx(2.0 / 101)  # минимальный p при B=100 (add-one)


# --------------------------- 4. запрет пересечения IS/Validation/OOS в bootstrap

def test_bootstrap_does_not_cross_segment_boundaries(tmp_path_factory):
    report = _synth_report(tmp_path_factory.mktemp("seg"))
    cfg = _cfg(bootstrap_replicates=100)
    events, meta = robustness.load_stage2_inputs(report, cfg)
    complete = events[events[meta["win_col"]] & events["study_return"].notna()]
    oos_dates = set(complete[complete["segment"] == "oos"]["trade_date"])
    is_dates = set(complete[complete["segment"] == "is"]["trade_date"])
    assert not (oos_dates & is_dates)  # сегменты не пересекаются в данных
    sub = complete[(complete["ticker"] == "AAA")
                   & (complete["event_type"] == "impulse_up")
                   & (complete["direction"] == "up")
                   & (complete["segment"] == "oos")]
    per_date = {d: g["study_return"].to_numpy(dtype=float)
                for d, g in sub.groupby("trade_date", sort=True)}
    _, picked = robustness.mbb_bootstrap_means(
        per_date, cfg["block_length_days"], 100,
        np.random.default_rng([cfg["random_seed"], 0]), return_indices=True)
    date_list = list(per_date.keys())
    for idx in picked:
        used = {date_list[i] for i in idx}
        assert used <= oos_dates          # только даты своего сегмента
        assert not (used & is_dates)      # чужих дат нет


# ------------------------------------------- 5. корректность signed return

def test_signed_returns_up_down_neutral(tmp_path_factory):
    report = _synth_report(tmp_path_factory.mktemp("signed"))
    events, meta = robustness.load_stage2_inputs(report, _cfg())
    fwd = events["fwd_ret_h10"].astype(float)
    complete = events[events[meta["win_col"]]]
    fwd_c = complete["fwd_ret_h10"].astype(float)
    up = complete["direction"] == "up"
    down = complete["direction"] == "down"
    neutral = complete["direction"] == "neutral"
    assert np.allclose(complete.loc[up, "study_return"], fwd_c[up])
    assert np.allclose(complete.loc[down, "study_return"], -fwd_c[down])
    assert np.allclose(complete.loc[neutral, "study_return"], fwd_c[neutral])
    # неполные окна: 2 строки (по одной на тикер), study_return NaN
    complete_mask = events[meta["win_col"]]
    assert int((~complete_mask).sum()) == 2
    assert events.loc[~complete_mask, "study_return"].isna().all()


# ---------------------------------- 6. отдельная обработка neutral

def test_neutral_separate_no_continuation_rates(tmp_path_factory):
    report = _synth_report(tmp_path_factory.mktemp("neutral"))
    res = robustness.analyze_report(report, cfg=_cfg(bootstrap_replicates=100))
    be = res["by_event"]
    neu = be[(be["direction"] == "neutral") & (be["segment"] == "oos")]
    dir_rows = be[(be["direction"] != "neutral") & (be["segment"] == "oos")]
    assert len(neu) and len(dir_rows)
    assert neu["continuation_rate"].isna().all()
    assert neu["reversal_rate"].isna().all()
    assert dir_rows["continuation_rate"].notna().all()
    assert dir_rows["reversal_rate"].notna().all()
    # neutral имеет собственные гипотезы в семействе FDR
    fdr = res["fdr"]
    assert (fdr["direction"] == "neutral").any()


# ------------------------------------------- 7. корректность BH FDR

def test_bh_fdr_known_values():
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216,
         0.222, 0.251, 0.269, 0.275, 0.34, 0.341, 0.384, 0.569, 0.643, 0.877]
    q = robustness.benjamini_hochberg(p)
    m = len(p)
    expect_first = [0.02, 0.08]
    assert np.allclose(q[:2], expect_first)
    assert q[4] == pytest.approx(0.168)          # 20*0.042/5, протянут влево
    assert q[6] == pytest.approx(20 * 0.074 / 7)
    assert q[13] == pytest.approx(20 * 0.275 / 14)  # минимум справа
    assert q[18] == pytest.approx(20 * 0.643 / 19)
    assert q[19] == pytest.approx(0.877)
    assert np.all(np.diff(q) >= -1e-12)          # монотонность
    assert np.all(q >= np.array(p))              # q >= p
    assert np.all(q <= 1.0)
    # ручные случаи: при m=1 q совпадает с p; при больших p q обрезается до 1
    assert np.allclose(robustness.benjamini_hochberg([0.5]), [0.5])
    assert np.allclose(robustness.benjamini_hochberg([0.8, 0.9, 1.0]),
                       [1.0, 1.0, 1.0])
    assert np.allclose(robustness.benjamini_hochberg([0.01, 0.02]), [0.02, 0.02])
    assert len(robustness.benjamini_hochberg([])) == 0


# ----------------------------- 8. исключение недостаточных групп

def test_insufficient_groups_excluded_from_family(tmp_path_factory):
    report = _synth_report(tmp_path_factory.mktemp("insuf"),
                           insufficient_ticker="CCC")
    res = robustness.analyze_report(report, cfg=_cfg(bootstrap_replicates=100))
    be = res["by_event"]
    ins = be[(be["ticker"] == "CCC") & (be["segment"] == "oos")]
    assert (ins["status"] == "INSUFFICIENT_DATA").all()
    assert (ins["sufficiency_status"] == "INSUFFICIENT_DATA").all()
    assert ins["p_value"].isna().all()
    fdr = res["fdr"]
    exc = fdr[(fdr["ticker"] == "CCC") & (~fdr["included"])]
    assert len(exc) == 1
    assert exc["exclusion_reason"].iloc[0].startswith("events<10")
    assert not fdr[(fdr["ticker"] == "CCC")]["fdr_passed"].any()
    # причина видна в warnings.md
    warn = (res["output_dir"] / "warnings.md").read_text(encoding="utf-8")
    assert "CCC / impulse_up / up" in warn
    # описание всё равно рассчитано (не IID-замена, но цифры есть)
    assert ins["n_events"].iloc[0] == 3
    assert np.isfinite(ins["mean_study_return"].iloc[0])


# ------------------------------------- 9. корректность доверительных интервалов

def test_confidence_interval_properties():
    # вырожденный случай: константа -> CI вырожден в точке
    data = _per_date_const(20, lambda i: 0.004)
    bs = robustness.bootstrap_group(data, 0.004, _cfg(), 0)
    assert bs["ci_low"] == pytest.approx(0.004)
    assert bs["ci_high"] == pytest.approx(0.004)
    # varied данные: CI содержит наблюдаемое среднее, ширина > 0, уровень 95%
    data2 = _per_date_const(40, lambda i: 0.002 * ((i * 7) % 11) - 0.008)
    obs = float(np.concatenate(list(data2.values())).mean())
    bs2 = robustness.bootstrap_group(data2, obs, _cfg(), 1)
    assert bs2["ci_low"] < obs < bs2["ci_high"]
    assert bs2["ci_high"] - bs2["ci_low"] > 0
    assert bs2["replicates"] == 2000
    # перцентили соответствуют уровню: доля репликаций вне CI ~ 5%
    outside = np.mean((bs2["replicate_means"] < bs2["ci_low"])
                      | (bs2["replicate_means"] > bs2["ci_high"]))
    assert outside < 0.07


def test_pvalue_symmetric_for_negative_effects():
    """Регрессия: при r_hat < 0 p-значение должно быть малым для CI<0.

    Прежняя формула двустороннего p считала оба хвоста относительно r_hat
    со знаком и давала p=1.0 для заведомо значимых отрицательных эффектов.
    """
    data_neg = _per_date_const(40, lambda i: 0.002 * ((i * 7) % 11) - 0.012)
    obs_neg = float(np.concatenate(list(data_neg.values())).mean())
    bs = robustness.bootstrap_group(data_neg, obs_neg, _cfg(), 2)
    assert bs["ci_high"] < 0            # CI целиком отрицательный
    assert bs["p_value"] <= 0.05        # и p мал (раньше был 1.0)
    data_pos = _per_date_const(40, lambda i: 0.012 - 0.002 * ((i * 7) % 11))
    obs_pos = float(np.concatenate(list(data_pos.values())).mean())
    assert obs_pos == pytest.approx(-obs_neg)
    bs_pos = robustness.bootstrap_group(data_pos, obs_pos, _cfg(), 3)
    assert bs_pos["ci_low"] > 0
    assert bs_pos["p_value"] <= 0.05
    # вырожденный константный случай: минимальный p = 2/(B+1) для любого знака
    neg_c = _per_date_const(20, lambda i: -0.004)
    bs_c = robustness.bootstrap_group(neg_c, -0.004, _cfg(), 4)
    assert bs_c["p_value"] == pytest.approx(2.0 / 2001)
    pos_c = _per_date_const(20, lambda i: 0.004)
    assert robustness.bootstrap_group(pos_c, 0.004, _cfg(), 4)["p_value"] \
        == pytest.approx(2.0 / 2001)


# -------------------- 10/11. исходные файлы Stage 2 не изменяются

def test_stage2_files_unchanged(tmp_path):
    report = _synth_report(tmp_path)
    before = {p.name: _sha(p) for p in sorted(report.iterdir())}
    robustness.analyze_report(report, cfg=_cfg(bootstrap_replicates=100),
                              output_root=tmp_path / "rb")
    after = {p.name: _sha(p) for p in sorted(report.iterdir())}
    assert before == after
    assert set(after) == {"outcomes.csv", "config_snapshot.json",
                          "run_metadata.json", "input_hashes.json"}


# ----------- 12. без сети, брокеров, API и торговых объектов

def test_no_network_broker_trading_objects():
    src_files = [Path(robustness.__file__), 
                 Path(robustness.__file__).parent.parent / "run_robustness.py"]
    banned = ("requests", "urllib", "httpx", "aiohttp", "websocket", "socket",
              "smtplib", "ftplib", "telnetlib", "ccxt", "api_key", "access_token",
              "place_order", "order_send", "broker", "finam", "tinkoff", "alor")
    for path in src_files:
        text = path.read_text(encoding="utf-8").lower()
        for token in banned:
            assert token not in text, f"{path.name}: найден запрещённый токен {token}"
    # модуль не тянет Stage 2 pipeline и загрузку OHLCV
    rtext = Path(robustness.__file__).read_text(encoding="utf-8")
    assert "research.pipeline" not in rtext
    assert "run_pipeline" not in rtext
    # Stage 3.2 reads only source CSV timestamps/rows for a read-only calendar;
    # it never invokes the Stage 2 feature/event pipeline.
    assert "data_loader.load_all_raw" in rtext
    # импорт модуля не добавляет сетевые модули в sys.modules
    before = set(sys.modules)
    import importlib
    importlib.reload(robustness)
    new_modules = set(sys.modules) - before
    assert not (new_modules & {"socket", "ssl", "requests", "urllib.request"})


# --------------- 13. повторный запуск не перезаписывает результат

def test_rerun_does_not_overwrite(tmp_path):
    report = _synth_report(tmp_path)
    cfg = _cfg(bootstrap_replicates=50)
    r1 = robustness.analyze_report(report, cfg=cfg, output_root=tmp_path / "rb")
    assert r1["output_dir"].name == "testexp"
    first_hashes = {p.name: _sha(p) for p in sorted(r1["output_dir"].iterdir())}
    r2 = robustness.analyze_report(report, cfg=cfg, output_root=tmp_path / "rb")
    assert r2["output_dir"].name == "testexp_r2"
    second_hashes = {p.name: _sha(p) for p in sorted(r1["output_dir"].iterdir())}
    assert first_hashes == second_hashes  # первый запуск не тронут
    r3 = robustness.analyze_report(report, cfg=cfg, output_root=tmp_path / "rb")
    assert r3["output_dir"].name == "testexp_r3"
    # явная перезапись (overwrite=True) пишет в <exp_id> по прямому указанию
    r4 = robustness.analyze_report(report, cfg=cfg, output_root=tmp_path / "rb",
                                   overwrite=True)
    assert r4["output_dir"].name == "testexp"


# ------------------- 14. независимость расчётов по тикерам

def test_per_ticker_independence(tmp_path):
    cfg = _cfg(bootstrap_replicates=100)
    report_a = _synth_report(tmp_path / "a")
    res_a = robustness.analyze_report(report_a, cfg=cfg,
                                      output_root=tmp_path / "rb_a")
    # меняем данные тикера AAA (данные BBB не трогаем)
    report_b = _synth_report(tmp_path / "b")
    oc = report_b / "outcomes.csv"
    df = pd.read_csv(oc, dtype=str)
    mask = df["ticker"] == "AAA"
    df.loc[mask, "fwd_ret_h10"] = "0.05"
    df.to_csv(oc, index=False, lineterminator="\n")
    res_b = robustness.analyze_report(report_b, cfg=cfg,
                                      output_root=tmp_path / "rb_b")
    boot_cols = ["ticker", "event_type", "direction", "segment", "n_events",
                 "n_dates", "mean_study_return", "ci_low", "ci_high",
                 "p_value", "replicates", "block_length_days"]
    bb_a = res_a["bootstrap"][res_a["bootstrap"]["ticker"] == "BBB"][boot_cols] \
        .sort_values(["event_type", "direction"]).reset_index(drop=True)
    bb_b = res_b["bootstrap"][res_b["bootstrap"]["ticker"] == "BBB"][boot_cols] \
        .sort_values(["event_type", "direction"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(bb_a, bb_b)


# ------------- 15. воспроизводимость отчёта при одинаковом входе

def test_report_reproducible(tmp_path):
    cfg = _cfg(bootstrap_replicates=100)
    report = _synth_report(tmp_path)
    r1 = robustness.analyze_report(report, cfg=cfg, output_root=tmp_path / "rb")
    r2 = robustness.analyze_report(report, cfg=cfg, output_root=tmp_path / "rb")
    files = ["robustness_report.md", "robustness_by_event.csv",
             "bootstrap_results.csv", "fdr_results.csv",
             "cross_instrument_stability.csv", "temporal_stability.csv",
             "warnings.md"]
    for name in files:
        assert _sha(r1["output_dir"] / name) == _sha(r2["output_dir"] / name), name
    m1 = json.loads((r1["output_dir"] / "robustness_metadata.json").read_text(encoding="utf-8"))
    m2 = json.loads((r2["output_dir"] / "robustness_metadata.json").read_text(encoding="utf-8"))
    for key in ("generated_utc", "runtime_seconds", "output_dir", "notices"):
        m1.pop(key), m2.pop(key)
    assert m1 == m2


# -------------------------------------- дополнительные проверки контракта

def test_config_defaults_and_validation(tmp_path):
    cfg = robustness.load_robustness_config(
        Path(robustness.__file__).parent.parent / "config" / "robustness_settings.json")
    assert cfg["bootstrap_replicates"] == 2000
    assert cfg["block_length_days"] == 5
    assert cfg["random_seed"] == 42
    assert cfg["confidence_level"] == 0.95
    assert cfg["fdr_level"] == 0.05
    with pytest.raises(robustness.RobustnessError, match="не найден"):
        robustness.load_robustness_config(tmp_path / "nonexistent.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"bootstrap_replicates": 0}), encoding="utf-8")
    with pytest.raises(robustness.RobustnessError):
        robustness.load_robustness_config(bad)
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"no_such_key": 1}), encoding="utf-8")
    with pytest.raises(robustness.RobustnessError, match="неизвестные ключи"):
        robustness.load_robustness_config(unknown)


def test_report_contains_required_summary(tmp_path):
    report = _synth_report(tmp_path, insufficient_ticker="CCC")
    res = robustness.analyze_report(report, cfg=_cfg(bootstrap_replicates=100))
    md = (res["output_dir"] / "robustness_report.md").read_text(encoding="utf-8")
    assert "testexp" in md                       # исходный experiment_id
    assert "H10" in md                           # горизонт
    assert "RESEARCH ONLY" in md
    assert "торговые сигналы" in md
    n_ins = res["n_insufficient"]
    assert str(n_ins) in md                      # число недостаточных групп
    meta = json.loads((res["output_dir"] / "robustness_metadata.json")
                      .read_text(encoding="utf-8"))
    for key in ("stage3_version", "source_experiment_id", "horizon", "config",
                "python", "numpy", "pandas", "platform", "input_sha256"):
        assert key in meta
    assert set(meta["input_sha256"]) == {"outcomes.csv", "config_snapshot.json",
                                         "run_metadata.json", "input_hashes.json"}
    # восемь выходных файлов
    expected = {"robustness_report.md", "robustness_by_event.csv",
                "bootstrap_results.csv", "fdr_results.csv",
                "cross_instrument_stability.csv", "temporal_stability.csv",
                "robustness_metadata.json", "warnings.md"}
    assert {p.name for p in res["output_dir"].iterdir()} == expected


def test_missing_report_files_raise(tmp_path):
    with pytest.raises(robustness.RobustnessError, match="нет файлов отчёта"):
        robustness.load_stage2_inputs(tmp_path / "nope", _cfg())
    report = _synth_report(tmp_path)
    (report / "outcomes.csv").unlink()
    with pytest.raises(robustness.RobustnessError, match="нет файлов отчёта"):
        robustness.load_stage2_inputs(report, _cfg())


# ============ v1.1.0: MBB на ПОЛНОМ торговом календаре ticker x segment ====

_D = [pd.Timestamp("2025-01-06").date() + pd.Timedelta(days=i) for i in range(24)]


def _ev(ticker: str, segment: str, day: int, study: float,
        event_type: str = "impulse_up") -> dict:
    """Строка events-DataFrame с уже посчитанными study_return/trade_date."""
    return {"ticker": ticker, "segment": segment, "event_type": event_type,
            "direction": "up" if study is not None else "up",
            "trade_date": _D[day], "study_return": study}


def _calendar_events():
    """Мини-набор строк outcomes: календарь тикера = объединение дат ЛЮБЫХ событий.

    AAA/oos: impulse_up — дни 2 и 4; volatility_squeeze (нейтрал) — день 7;
    неполное окно (другой тип) — день 9. AAA/is — день 0. BBB/oos — день 2.
    """
    rows = [
        _ev("AAA", "oos", 2, 0.010, "impulse_up"),
        _ev("AAA", "oos", 4, -0.005, "impulse_up"),
        _ev("AAA", "oos", 7, 0.003, "volatility_squeeze"),
        _ev("AAA", "oos", 9, None, "high_relative_volume"),  # неполное окно
        _ev("AAA", "is", 0, 0.002, "impulse_up"),
        _ev("BBB", "oos", 2, 0.007, "impulse_up"),
    ]
    return pd.DataFrame(rows)


def test_calendar_built_from_all_rows_and_segments():
    """Календарь тикера/сегмента — объединение дат ВСЕХ строк, по сегментам отдельно."""
    events = _calendar_events()
    calendars, notes = robustness.build_segment_calendars(events)
    assert notes == []
    assert calendars[("AAA", "oos")] == [_D[2], _D[4], _D[7], _D[9]]
    assert calendars[("AAA", "is")] == [_D[0]]
    assert calendars[("BBB", "oos")] == [_D[2]]
    # сегменты не смешиваются: календарь oos не содержит дат is и наоборот
    assert _D[0] not in calendars[("AAA", "oos")]
    assert _D[2] not in calendars[("AAA", "is")]
    # дат конкретной группы в календаре больше, чем дат её событий
    assert len(calendars[("AAA", "oos")]) == 4


def test_per_date_keeps_dates_missing_for_group():
    """Даты без событий группы остаются в per_date как ПУСТЫЕ массивы."""
    events = _calendar_events()
    calendars, _ = robustness.build_segment_calendars(events)
    group = events[(events["ticker"] == "AAA")
                   & (events["event_type"] == "impulse_up")
                   & (events["segment"] == "oos")]
    per_date = robustness.per_date_for_group(calendars[("AAA", "oos")], group)
    # хронологический порядок календаря сохранён
    assert list(per_date.keys()) == calendars[("AAA", "oos")]
    assert np.array_equal(per_date[_D[2]], [0.010])
    assert np.array_equal(per_date[_D[4]], [-0.005])
    # день 7 (другое событие) и день 9 (неполное окно) — пустые, но ПРИСУТСТВУЮТ
    assert per_date[_D[7]].size == 0
    assert per_date[_D[9]].size == 0
    assert set(per_date) == {d for d in per_date if True}  # 4 даты календаря
    assert len(per_date) == 4


def test_mbb_blocks_consecutive_on_full_calendar_with_empties():
    """Блоки = последовательные элементы ПОЛНОГО календаря; пустые даты не теряются."""
    events = _calendar_events()
    calendars, _ = robustness.build_segment_calendars(events)
    group = events[(events["ticker"] == "AAA")
                   & (events["event_type"] == "impulse_up")
                   & (events["segment"] == "oos")]
    # расширенный календарь на 24 даты: события группы только на 2
    calendar24 = _D
    per_date = robustness.per_date_for_group(calendar24, group)
    assert len(per_date) == 24
    assert sum(a.size for a in per_date.values()) == 2
    means, picked = robustness.mbb_bootstrap_means(
        per_date, 5, 60, np.random.default_rng([42, 0]), return_indices=True)
    block = 5
    n_blocks = int(np.ceil(24 / block))
    empty_picks = 0
    for rep_i, idx in enumerate(picked):
        assert idx.min() >= 0 and idx.max() < 24
        assert len(idx) == 24
        starts = idx[: (n_blocks - 1) * block].reshape(n_blocks - 1, block)
        assert np.all(starts[:, :-1] + 1 == starts[:, 1:])  # непрерывность в блоке
        tail = idx[(n_blocks - 1) * block:]
        assert np.all(np.diff(tail) == 1)                   # обрезанный блок тоже непрерывен
        # пустые даты календаря реально попадают в выборку
        empty_picks += sum(1 for i in idx if per_date[_D[int(i)]].size == 0)
        # среднее репликации — независимый пересчёт по выбранным событиям
        manual = np.concatenate([per_date[_D[int(i)]] for i in idx])
        if manual.size:
            assert np.isclose(means[rep_i], manual.mean())
        else:
            assert np.isnan(means[rep_i])
    assert empty_picks > 0  # пустые даты не выброшены из последовательности


def test_replicate_mean_over_selected_events_only():
    """Пустые даты не входят в знаменатель: mean репликации = mean выбранных событий."""
    # все события группы +0.01; если бы пустые даты считались нулями,
    # репликация с числом дат > числа событий дала бы среднее < 0.01
    calendar = _D[:20]
    per_date = {d: np.empty(0, dtype=float) for d in calendar}
    per_date[calendar[3]] = np.full(1, 0.01)   # 1 событие
    per_date[calendar[10]] = np.full(3, 0.01)  # 3 события
    means = robustness.mbb_bootstrap_means(
        per_date, 5, 40, np.random.default_rng([42, 1]))
    finite = means[np.isfinite(means)]
    assert finite.size > 0
    assert np.allclose(finite, 0.01)  # знаменатель — только выбранные события


def test_empty_replicate_handled_explicitly():
    """Репликация без событий: явный учёт (replicates_empty), без скрытых NaN/ошибок."""
    calendar = _D[:6]
    per_date = {d: np.empty(0, dtype=float) for d in calendar}
    per_date[calendar[0]] = np.array([0.02])  # единственное событие на дате 0
    cfg = _cfg(bootstrap_replicates=50)
    bs = robustness.bootstrap_group(per_date, 0.02, cfg, 0)
    assert 1 <= bs["replicates_empty"] <= 49      # оба случая встречаются детерминированно
    assert bs["replicates_used"] == 50 - bs["replicates_empty"]
    assert int(np.isnan(bs["replicate_means"]).sum()) == bs["replicates_empty"]
    # непустые репликации: среднее ровно по единственному событию
    finite_means = bs["replicate_means"][np.isfinite(bs["replicate_means"])]
    assert np.allclose(finite_means, 0.02)
    # CI/p по непустым репликациям, без NaN; все непустые средние = 0.02,
    # центрированное распределение вырождено -> минимальный p = 2/(used+1)
    assert bs["ci_low"] == pytest.approx(0.02)
    assert bs["ci_high"] == pytest.approx(0.02)
    assert bs["p_value"] == pytest.approx(2.0 / (bs["replicates_used"] + 1))
    assert np.isfinite(bs["p_value"])
    assert bs["calendar_dates"] == 6


def test_all_empty_replicates_no_silent_error():
    """Календарь без событий группы: все репликации пусты -> явный NaN, без исключения."""
    calendar = _D[:10]
    per_date = {d: np.empty(0, dtype=float) for d in calendar}
    means = robustness.mbb_bootstrap_means(
        per_date, 5, 30, np.random.default_rng([42, 0]))
    assert np.isnan(means).all()
    bs = robustness.bootstrap_group(per_date, float("nan"), _cfg(), 0)
    assert bs["replicates_used"] == 0
    assert bs["replicates_empty"] == bs["replicates"] == 2000
    assert np.isnan(bs["ci_low"]) and np.isnan(bs["ci_high"]) and np.isnan(bs["p_value"])


def test_bootstrap_deterministic_full_calendar():
    """Детерминированность MBB на календаре с пустыми датами при одном seed."""
    events = _calendar_events()
    calendars, _ = robustness.build_segment_calendars(events)
    group = events[(events["ticker"] == "AAA")
                   & (events["event_type"] == "impulse_up")
                   & (events["segment"] == "oos")]
    per_date = robustness.per_date_for_group(_D, group)
    m1 = robustness.mbb_bootstrap_means(per_date, 5, 100,
                                        np.random.default_rng([42, 7]))
    m2 = robustness.mbb_bootstrap_means(per_date, 5, 100,
                                        np.random.default_rng([42, 7]))
    assert np.array_equal(m1, m2, equal_nan=True)
    b1 = robustness.bootstrap_group(per_date, 0.0025, _cfg(), 7)
    b2 = robustness.bootstrap_group(per_date, 0.0025, _cfg(), 7)
    assert b1["replicates_empty"] == b2["replicates_empty"]
    assert np.array_equal(b1["replicate_means"], b2["replicate_means"],
                          equal_nan=True)


def test_analyze_uses_full_calendar_end_to_end(tmp_path):
    """Сквозной прогон: calendar_dates >= n_dates; учёт пустых репликаций; версия."""
    report = _synth_report(tmp_path)
    res = robustness.analyze_report(report, cfg=_cfg(bootstrap_replicates=100))
    bs = res["bootstrap"]
    assert bool((bs["calendar_dates"] >= bs["n_dates"]).all())
    used_ok = bs["replicates_used"] == bs["replicates"] - bs["replicates_empty"]
    assert bool(used_ok.all())
    meta = json.loads((res["output_dir"] / "robustness_metadata.json")
                      .read_text(encoding="utf-8"))
    assert meta["stage3_version"] == "stage3-1.2.0"
    # оговорка о предположениях BH FDR — в отчёте и warnings
    md = (res["output_dir"] / "robustness_report.md").read_text(encoding="utf-8")
    warn = (res["output_dir"] / "warnings.md").read_text(encoding="utf-8")
    for text in (md, warn):
        assert "положительной зависимости (PRDS)" in text
        assert "при произвольной зависимости FDR НЕ гарантир" in text
    assert "календарю дат реальных исходных 5m CSV" in md or "MBB по" in md



# ============ v1.2.0: календарь по реальным исходным 5m барам ============

def test_source_calendar_includes_bar_dates_without_event_detections(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    dates = pd.bdate_range("2025-01-06", periods=20)
    rows = []
    for day in dates:
        rows.append({
            "timestamp": day.strftime("%Y-%m-%d") + " 10:05:00",
            "ticker": "AAA", "open": "100", "high": "101",
            "low": "99", "close": "100.5", "volume": "1000",
        })
    pd.DataFrame(rows).to_csv(raw_dir / "AAA_5m.csv", index=False)

    settings = {
        "time_filter": {
            "enabled": True, "tz": "Europe/Moscow",
            "naive_tz_policy": "assume_moscow",
            "aware_tz_policy": "convert",
            "start_inclusive": "10:00", "end_exclusive": "23:00",
            "evening_start": "19:00", "real_gap_threshold_minutes": 15,
            "calendar": {"name": "test", "version": "1", "source": "",
                         "holidays": []},
        },
        "segments": {"is": 0.6, "val": 0.2, "oos": 0.2},
    }
    events = pd.DataFrame([{
        "ticker": "AAA", "segment": "is", "trade_date": dates[0].date(),
        "event_type": "impulse_up", "direction": "up",
        "study_return": 0.001,
    }])

    calendars, meta, notes = robustness.build_source_segment_calendars(
        raw_dir, events, settings,
        expected_file_hashes={"data/raw/AAA_5m.csv": _sha(raw_dir / "AAA_5m.csv")})

    all_dates = [d for dates_in_segment in calendars.values()
                 for d in dates_in_segment]
    assert len(all_dates) == 20
    assert set(all_dates) == {d.date() for d in dates}
    assert len(calendars[("AAA", "is")]) > 1  # includes dates without event detections
    assert meta["source"] == "real_5m_csv_after_stage2_time_filter"
    assert meta["source_files"] == {"AAA": "AAA_5m.csv"}
    assert meta["source_sha256"]["AAA"] == _sha(raw_dir / "AAA_5m.csv")
    assert notes and "AAA_5m.csv" in notes[0]
    with pytest.raises(robustness.RobustnessError, match="SHA256"):
        robustness.build_source_segment_calendars(
            raw_dir, events, settings,
            expected_file_hashes={"data/raw/AAA_5m.csv": "0" * 64})


def test_source_calendar_rejects_demo_csv(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    rows = [{
        "timestamp": f"2025-01-{6+i:02d} 10:05:00",
        "ticker": "AAA", "open": "100", "high": "101",
        "low": "99", "close": "100.5", "volume": "1000",
    } for i in range(20)]
    pd.DataFrame(rows).to_csv(raw_dir / "AAA_synthetic_demo_5m.csv", index=False)
    settings = {
        "time_filter": {
            "enabled": True, "tz": "Europe/Moscow",
            "naive_tz_policy": "assume_moscow",
            "aware_tz_policy": "convert",
            "start_inclusive": "10:00", "end_exclusive": "23:00",
            "evening_start": "19:00", "real_gap_threshold_minutes": 15,
            "calendar": {"name": "test", "version": "1", "source": "",
                         "holidays": []},
        },
        "segments": {"is": 0.6, "val": 0.2, "oos": 0.2},
    }
    events = pd.DataFrame([{
        "ticker": "AAA", "segment": "is",
        "trade_date": pd.Timestamp("2025-01-06").date(),
    }])
    with pytest.raises(robustness.RobustnessError, match="реальных CSV|только реальные CSV|нет пригодного"):
        robustness.build_source_segment_calendars(raw_dir, events, settings)
