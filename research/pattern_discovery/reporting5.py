"""Stage 5: детерминированная запись результатов (CSV/JSON/manifest)."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """CSV с фиксированным форматом float (воспроизводимость байт-в-байт)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                               sort_keys=True, default=_json_default) + "\n",
                    encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o)
    return str(o)


def clean_nan(obj):
    """NaN/±Inf -> None (строгий JSON, ТЗ Correction 01 §7); без подмены нулями."""
    if isinstance(obj, dict):
        return {k: clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_nan(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    return obj


def write_json_strict(obj, path: Path) -> None:
    """json.dumps с allow_nan=False после clean_nan; отказ вместо NaN в файле.

    Correction 06: assert на подстроку 'NaN'/'Infinity' УБРАН — он
    ложноположителен на легитимных текстовых полях (например, описание
    гейта «NaN (insufficient_permutation_units)» в ci_policy), а защита
    от NaN-ЗНАЧЕНИЙ уже обеспечивается allow_nan=False (ValueError при
    любой float-NaN в структуре).
    """
    payload = clean_nan(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True,
                      allow_nan=False, default=_json_default)
    path.write_text(text + "\n", encoding="utf-8")


def run_manifest(out_dir: Path, snapshot_id: str, snap: Dict, freeze: str,
                 input_hashes: Dict[str, str], elapsed_s: float,
                 peak_mem_mb: float, n_tickers: int, n_bars: int,
                 n_observations: int) -> Dict:
    # Correction 06 (ТЗ §1.4): provenance.algorithms — канонические
    # идентификаторы методов из method_spec.method_spec_dict()
    from .method_spec import method_spec_dict
    # Correction 05 (ТЗ §8): git commit, формат отчётов, seed-политика
    commit = "unknown"
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parents[2]), timeout=10
        ).stdout.strip() or "unknown"
    except Exception:
        pass
    return {
        "stage5_version": snap["stage5_version"],
        "snapshot_id": snapshot_id,
        "freeze_sha256": freeze,
        "git_commit": commit,
        "report_format_version": "stage5-reports-06",
        "provenance": {"algorithms": method_spec_dict()},
        "input_hashes": input_hashes,
        "seed_policy": (
            "SHA256(freeze|candidate|method|block_dates[,ticker]) -> uint32; "
            "без builtin hash; детерминировано между процессами"),
        "elapsed_seconds": round(elapsed_s, 3),
        "peak_memory_mb": round(peak_mem_mb, 1),
        "n_tickers": n_tickers,
        "n_bars": n_bars,
        "n_observations": n_observations,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "research_only": True,
        "no_network": True,
    }
