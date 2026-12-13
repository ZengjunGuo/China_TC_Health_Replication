#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Select station wind observations and align model times for the validation analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


ROUTINE_REPORT_TYPES = ("FM-12", "FM-15")
# ISD speed quality codes 2, 3, 6 and 7 are excluded.
VALID_WIND_SPEED_QC = frozenset({"0", "1", "4", "5", "9"})


def _parse_wnd_speed(wnd: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Extract wind speed in m/s and its quality flag from an ISD wind field."""
    parts = wnd.fillna("").astype(str).str.split(",", n=4, expand=True)
    if parts.shape[1] < 5:
        parts = parts.reindex(columns=range(5), fill_value="")
    speed_code = pd.to_numeric(parts[3], errors="coerce")
    speed = speed_code.where(speed_code != 9999) / 10.0
    return speed, parts[4].astype(str).str.strip()


def read_selected_routine_observations(
    path: str | Path,
    model_start: pd.Timestamp,
    model_end: pd.Timestamp,
) -> tuple[pd.DataFrame, str, dict[str, int]]:
    """Choose the routine report type with the most valid timestamps inside model coverage."""
    path = Path(path)
    raw = pd.read_csv(
        path,
        dtype=str,
        usecols=lambda name: name in {"DATE", "WND", "REPORT_TYPE"},
    )
    required = {"DATE", "WND", "REPORT_TYPE"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"{path} 缺少列：{', '.join(sorted(missing))}")

    raw["t"] = pd.to_datetime(raw["DATE"], errors="coerce")
    raw["ws"], raw["speed_qc"] = _parse_wnd_speed(raw["WND"])
    raw["report_type"] = raw["REPORT_TYPE"].astype(str).str.strip()
    model_start, model_end = pd.Timestamp(model_start), pd.Timestamp(model_end)
    valid = raw[
        raw["report_type"].isin(ROUTINE_REPORT_TYPES)
        & raw["t"].notna()
        & raw["ws"].notna()
        & raw["speed_qc"].isin(VALID_WIND_SPEED_QC)
        & raw["t"].between(model_start, model_end, inclusive="both")
    ].copy()
    if valid.empty:
        raise ValueError(f"{path} 在模型有效时段内没有通过质量控制的 FM-12/FM-15 风速记录")

    coverage: dict[str, int] = {
        report_type: int(group["t"].nunique())
        for report_type, group in valid.groupby("report_type", sort=True)
    }
    # Rank by valid timestamps, then time span. Break ties in favour of FM-15.
    def rank(report_type: str) -> tuple[int, pd.Timedelta, int]:
        group = valid[valid["report_type"] == report_type]
        span = group["t"].max() - group["t"].min()
        return coverage[report_type], span, int(report_type == "FM-15")

    selected_type = max(coverage, key=rank)
    selected = (
        valid[valid["report_type"] == selected_type]
        .sort_values("t", kind="stable")
        .drop_duplicates(subset="t", keep="first")
        .loc[:, ["t", "ws", "speed_qc", "report_type"]]
        .reset_index(drop=True)
    )
    return selected, selected_type, coverage


def select_peak_window(
    observations: pd.DataFrame,
    model_times: pd.DatetimeIndex | np.ndarray,
    half_window_hours: int = 54,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Select up to 54 hours either side of peak observed wind, bounded by model coverage."""
    if observations.empty:
        raise ValueError("观测序列为空")
    times = pd.DatetimeIndex(pd.to_datetime(model_times))
    if times.empty:
        raise ValueError("模型时间序列为空")
    peak_time = pd.Timestamp(observations.loc[observations["ws"].idxmax(), "t"])
    half_window = pd.Timedelta(hours=half_window_hours)
    window_start = max(peak_time - half_window, times.min())
    window_end = min(peak_time + half_window, times.max())
    selected = observations[
        observations["t"].between(window_start, window_end, inclusive="both")
    ].copy()
    if selected.empty:
        raise ValueError("峰值时间窗与模型有效覆盖域没有共同观测")
    return selected.reset_index(drop=True), peak_time, window_start, window_end


def interpolate_model_at_observations(
    model_times: pd.DatetimeIndex | np.ndarray,
    model_values: np.ndarray,
    observation_times: pd.Series | pd.DatetimeIndex | np.ndarray,
) -> np.ndarray:
    """Linearly interpolate inside the model window. Reject extrapolation."""
    times = pd.DatetimeIndex(pd.to_datetime(model_times))
    obs_times = pd.DatetimeIndex(pd.to_datetime(observation_times))
    values = np.asarray(model_values, dtype=float)
    if len(times) != len(values):
        raise ValueError("模型时间和值的长度不一致")
    if len(times) < 2 or not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError("模型时间必须至少含两个严格递增的唯一时刻")
    if len(obs_times) == 0:
        raise ValueError("观测时间序列为空")
    if obs_times.min() < times.min() or obs_times.max() > times.max():
        raise ValueError(
            f"观测时刻超出模型覆盖域 [{times.min()}, {times.max()}]，禁止端点外推"
        )
    return np.interp(obs_times.asi8, times.asi8, values)


def validation_metrics(observed: np.ndarray, simulated: np.ndarray) -> tuple[float, float]:
    """Return Pearson correlation and root mean square error."""
    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    if len(observed) != len(simulated) or len(observed) < 2:
        raise ValueError("指标计算要求观测与模拟等长且至少有两个值")
    correlation = float(pearsonr(observed, simulated)[0])
    rmse = float(np.sqrt(np.mean((simulated - observed) ** 2)))
    return correlation, rmse
