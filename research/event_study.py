"""Event study: что происходило с ценой ПОСЛЕ найденной ситуации.

Правила отсутствия look-ahead bias:
  * текущая свеча события (t) не входит в наблюдаемое будущее — окно начинается
    с бара t+1;
  * окна ограничены доступной историей; окно, которому не хватает баров в конце
    выборки, помечается как неполное (window_complete=False) и не попадает в
    статистические распределения как "полноценное";
  * MFE/MAE измеряются от цены закрытия бара события (event close).

Непрерывность (research/session_policy):
  * если у тикера есть колонка continuity_id, окно горизонта валидно только
    ВНУТРИ одного непрерывного сегмента: окно, пересекающее границу сегмента
    (ночь, граница основной/вечерняя сессия, реальный пропуск данных),
    помечается window_complete=False и исключается из распределений;
    отдельно ставится флаг window_crosses_continuity=True (причина исключения);
  * rolling-признаки при этом не сбрасываются на границах сегментов —
    история сохраняется в соответствии с исходной математикой признаков.

Границы IS/Validation/OOS (segment_bounds=(is_end, val_end)):
  * сегмент события определяется по timestamp возникновения (statistics.
    assign_segments); окно горизонта дополнительно обязано целиком лежать
    в ТОМ ЖЕ сегменте: если последний бар окна выходит за границу сегмента
    события (is_end / val_end лежит строго между событием и концом окна),
    результат этого горизонта признаётся невалидным: window_complete=False,
    fwd_ret=NaN, флаг window_crosses_segment=True, причина в
    exclusion_reason='crosses_segment_boundary'; при наложении причин
    (continuity и граница сегмента одновременно) они объединяются:
    'crosses_continuity+crosses_segment_boundary';
  * проверка выполняется ОТДЕЛЬНО для каждого горизонта: у одного события
    h=3 может быть валиден, а h=10 — нет; само событие не удаляется и
    сохраняется в outcomes.csv со всеми признаками причин;
  * один результат не может попасть в два сегмента: окно, пересёкшее
    границу, исключено и из статистики сегмента события, и из pooled-строк
    segment=ALL (иначе оно учитывалось бы дважды);
  * без segment_bounds поведение прежнее (проверка только по данным и
    continuity_id).

Определения (см. также README, раздел 'Методики'):
  max_up_move   = max(high_{t+1..t+h}) / close_t - 1   (может быть < 0, если цена
                  ни разу не поднялась выше close_t — это информативно)
  max_down_move = 1 - min(low_{t+1..t+h}) / close_t
  fwd_ret_h     = close_{t+h} / close_t - 1            (только полные окна)
  mfe / mae     = благоприятное/неблагоприятное движение ОТНОСИТЕЛЬНО направления
                  события; для direction='neutral' mfe/mae = NaN (доступны
                  max_up_move/max_down_move для обеих сторон)
  max_drawdown  = min(low_{t+1..t+h}) / close_t - 1    (просадка ниже цены события)
  max_continuation = максимальное продолжение по CLOSE в направлении события
  outcome_class_h = 'continuation' / 'reversal' / 'flat' (fwd_ret == 0) — только
                  для полных окон направления up/down; NaN для neutral и
                  неполных окон (отсутствие наблюдения ≠ нулевое значение)
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd


def run_event_study(df: pd.DataFrame, events: pd.DataFrame,
                    horizons: List[int],
                    segment_bounds: Optional[Tuple[Any, Any]] = None) -> pd.DataFrame:
    """Для каждого события события тикера считает последующую динамику.

    df — отсортированный признаковый фрейм тикера; events — события этого тикера.
    segment_bounds — (is_end, val_end) из statistics.segment_boundaries; при
    заданных границах окна, пересекающие границу IS/Val/OOS сегмента события,
    помечаются невалидными ПО ГОРИЗОНТУ (см. докстринг модуля).
    Возвращает события + колонки результатов с суффиксом '_h{horizon}'.
    """
    out_rows: List[Dict[str, Any]] = []
    if len(events) == 0:
        return pd.DataFrame()
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    close = df["close"].to_numpy(float)
    atr_frac_all = df["atr_frac"].to_numpy(float) if "atr_frac" in df.columns \
        else np.full(len(df), np.nan)
    cid_all = df["continuity_id"].to_numpy() if "continuity_id" in df.columns else None
    ts_all = df["timestamp"].to_numpy()
    n = len(df)

    for _, ev in events.iterrows():
        i = int(ev["bar_index"])
        direction = ev["direction"]
        c0 = close[i]
        af = atr_frac_all[i] if i < n else np.nan
        ev_ts = pd.Timestamp(ev["timestamp"])
        row: Dict[str, Any] = {k: ev[k] for k in
                               ("ticker", "timestamp", "bar_index", "event_type",
                                "direction", "price") + tuple(ev.index[6:])}
        row["event_close"] = float(c0)

        for h in horizons:
            end = i + h
            complete = end <= n - 1
            last = min(end, n - 1)
            fut_high_max = fut_low_min = np.nan
            fwd_ret = np.nan
            time_up = time_dn = np.nan
            max_drawdown = np.nan
            max_cont = np.nan
            if last > i:
                seg_h = high[i + 1:last + 1]
                seg_l = low[i + 1:last + 1]
                seg_c = close[i + 1:last + 1]
                fut_high_max = float(seg_h.max())
                fut_low_min = float(seg_l.min())
                time_up = int(np.argmax(seg_h == fut_high_max)) + 1
                time_dn = int(np.argmax(seg_l == fut_low_min)) + 1
                max_drawdown = fut_low_min / c0 - 1.0
                if complete:
                    fwd_ret = close[end] / c0 - 1.0
                if direction == "up":
                    max_cont = float(seg_c.max()) / c0 - 1.0
                elif direction == "down":
                    max_cont = 1.0 - float(seg_c.min()) / c0
            max_up = fut_high_max / c0 - 1.0 if np.isfinite(fut_high_max) else np.nan
            max_dn = 1.0 - fut_low_min / c0 if np.isfinite(fut_low_min) else np.nan

            # Окно не должно пересекать границу непрерывного сегмента:
            # все бары t+1..t+h обязаны иметь тот же continuity_id, что и событие.
            crosses = False
            if cid_all is not None and complete:
                crosses = bool((cid_all[i + 1:end + 1] != cid_all[i]).any())
                if crosses:
                    fwd_ret = np.nan

            # Граница IS/Val/OOS: последний бар окна обязан остаться в сегменте
            # события (проверка по ВРЕМЕНИ, отдельно для каждого горизонта).
            # is_end/val_end лежат строго между событием и концом окна → пересечение.
            crosses_seg = False
            if segment_bounds is not None and complete:
                is_end, val_end = segment_bounds
                end_ts = pd.Timestamp(ts_all[end])
                crosses_seg = bool((ev_ts < is_end <= end_ts)
                                   or (ev_ts < val_end <= end_ts))
                if crosses_seg:
                    fwd_ret = np.nan

            invalid = crosses or crosses_seg
            if direction == "up":
                mfe, mae, tt_mfe, tt_mae = max_up, max_dn, time_up, time_dn
            elif direction == "down":
                mfe, mae, tt_mfe, tt_mae = max_dn, max_up, time_dn, time_up
            else:  # neutral: обе стороны исследуются через max_up/max_down
                mfe = mae = tt_mfe = tt_mae = np.nan

            mfe_atr = mfe / af if np.isfinite(mfe) and np.isfinite(af) and af > 0 else np.nan
            mae_atr = mae / af if np.isfinite(mae) and np.isfinite(af) and af > 0 else np.nan

            outcome_class = np.nan
            if not invalid and np.isfinite(fwd_ret):
                if direction == "up":
                    outcome_class = ("continuation" if fwd_ret > 0
                                     else "reversal" if fwd_ret < 0 else "flat")
                elif direction == "down":
                    outcome_class = ("continuation" if fwd_ret < 0
                                     else "reversal" if fwd_ret > 0 else "flat")
                # neutral: остаётся NaN — направление продолжения не определено

            row[f"max_up_move_h{h}"] = max_up
            row[f"max_down_move_h{h}"] = max_dn
            row[f"fwd_ret_h{h}"] = fwd_ret
            row[f"mfe_h{h}"] = mfe
            row[f"mae_h{h}"] = mae
            row[f"mfe_atr_h{h}"] = mfe_atr
            row[f"mae_atr_h{h}"] = mae_atr
            row[f"time_to_mfe_h{h}"] = float(tt_mfe) if tt_mfe == tt_mfe else np.nan
            row[f"time_to_mae_h{h}"] = float(tt_mae) if tt_mae == tt_mae else np.nan
            row[f"max_drawdown_h{h}"] = max_drawdown
            row[f"max_continuation_h{h}"] = max_cont
            row[f"outcome_class_h{h}"] = outcome_class
            row[f"window_complete_h{h}"] = bool(complete and last > i and not invalid)
            row[f"window_crosses_continuity_h{h}"] = bool(complete and crosses)
            row[f"window_crosses_segment_h{h}"] = bool(complete and crosses_seg)
            # границы outcome window: начало = первый бар будущего (t+1),
            # конец = последний бар окна (t+h); NaN, если баров нет в данных.
            row[f"window_start_ts_h{h}"] = pd.Timestamp(ts_all[i + 1]) if i + 1 <= n - 1 else np.nan
            row[f"window_end_ts_h{h}"] = pd.Timestamp(ts_all[end]) if complete else np.nan
            # причина исключения (для валидного окна — пусто); при наложении
            # причин строки объединяются в детерминированном порядке
            # ("crosses_continuity+crosses_segment_boundary")
            if not complete:
                row[f"exclusion_reason_h{h}"] = "partial_end_of_data"
            else:
                causes = []
                if crosses:
                    causes.append("crosses_continuity")
                if crosses_seg:
                    causes.append("crosses_segment_boundary")
                row[f"exclusion_reason_h{h}"] = "+".join(causes) if causes else np.nan
        out_rows.append(row)

    return pd.DataFrame(out_rows)


def event_counts(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Количество событий по (ticker, event_type, direction, segment)."""
    if len(outcomes) == 0:
        return pd.DataFrame(columns=["ticker", "event_type", "direction", "segment", "n"])
    grp = (outcomes.groupby(["ticker", "event_type", "direction", "segment"], sort=True)
           .size().reset_index(name="n"))
    return grp
