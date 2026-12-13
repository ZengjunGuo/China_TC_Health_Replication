"""Shared location-quotient classification used by historical and future analyses."""

from __future__ import annotations

import numpy as np
import pandas as pd


def lq_states(
    values: pd.Series, tolerance: float, *, supply: bool = False
) -> pd.Series:
    """Classify continuous LQs with an inclusive reference band.

    Values exactly on ``1 - tolerance`` or ``1 + tolerance`` remain in the
    reference band. Non-finite values are reported as not applicable.
    """
    if not 0 <= tolerance < 1:
        raise ValueError("location-quotient tolerance must be in [0, 1)")
    lower, upper = 1.0 - tolerance, 1.0 + tolerance
    numeric = pd.to_numeric(values, errors="coerce")
    if supply:
        states = np.where(
            numeric < lower,
            "受限",
            np.where(numeric > upper, "相对充足", "接近总体"),
        )
    else:
        states = np.where(
            numeric > upper,
            "偏高",
            np.where(numeric < lower, "偏低", "接近总体"),
        )
    out = pd.Series(states, index=values.index, dtype="object")
    out[numeric.isna() | ~np.isfinite(numeric)] = "不适用"
    return out


def add_two_stage_diagnostic(
    frame: pd.DataFrame, tolerance: float
) -> pd.DataFrame:
    """Add the registered demand/loss profile and supply-mismatch flags."""
    required = {"D_ratio", "R_ratio", "S_ratio"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(
            "two-stage diagnostic is missing columns: " + ", ".join(missing)
        )
    out = frame.copy()
    out["D_state"] = lq_states(out["D_ratio"], tolerance)
    out["R_state"] = lq_states(out["R_ratio"], tolerance)
    out["S_state"] = lq_states(
        out["S_ratio"], tolerance, supply=True
    )
    demand_high = out["D_state"].eq("偏高")
    loss_high = out["R_state"].eq("偏高")
    out["pressure_profile"] = np.select(
        [
            demand_high & loss_high,
            demand_high & ~loss_high,
            ~demand_high & loss_high,
        ],
        ["双重影响压力", "老年暴露压力", "医院资产损失压力"],
        default="无突出影响压力",
    )
    supply_limited = out["S_state"].eq("受限")
    out["exposure_support_mismatch"] = demand_high & supply_limited
    out["asset_support_mismatch"] = loss_high & supply_limited
    out["core_compound_mismatch"] = (
        demand_high & loss_high & supply_limited
    )
    out["tolerance"] = tolerance
    return out
