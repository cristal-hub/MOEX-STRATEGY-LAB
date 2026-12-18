"""Stage 5 — Discovery of Recurring Market Patterns.

RESEARCH ONLY / READ ONLY DATA / CSV ONLY / NO NETWORK / NO BROKER API.
Самостоятельный исследовательский модуль поверх Stage 1–3 (read-only
импорты); Stage 1–4 не изменяются. Методика зафиксирована в config5
(pre-registration), результаты — в reports/stage5/<snapshot_id>/.
"""
from .config5 import (STAGE5_VERSION, snapshot, freeze_sha, frozen_copy,
                      HORIZONS, THRESHOLDS_ATR, FEATURES_S5, FEATURES_BINARY)

__version__ = STAGE5_VERSION
