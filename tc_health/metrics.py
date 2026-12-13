"""Relative exposure, asset loss and physician supply across a set of cities."""

import numpy as np
import pandas as pd


def risk_profile(frame, *, tolerance=0.05):
    """Calculate shares, location quotients and pressure categories for one population.

    Pass annual values for a single period, one row per city. The five required
    columns are population_65plus, exposed_65plus, hospital_assets_cny,
    hospital_loss_cny and physicians. Ratios are relative to the supplied rows.
    A zero exposure leaves the physician support quotient undefined.
    """
    if not np.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise ValueError("tolerance must be in [0, 1).")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Supply a nonempty DataFrame.")
    for key in ("period", "climate_model"):
        if key in frame and (frame[key].isna().any() or frame[key].nunique() != 1):
            raise ValueError(f"Select one {key} before comparing cities.")
    if "city_code" in frame and (frame.city_code.isna().any() or frame.city_code.duplicated().any()):
        raise ValueError("Expected one row per city_code.")
    out = frame.copy()
    for column, base in (("population_65plus", "population"), ("exposed_65plus", "exposure"),
                         ("hospital_assets_cny", "asset"), ("hospital_loss_cny", "loss"),
                         ("physicians", "physician")):
        if column not in out:
            raise ValueError(f"Missing column: {column}")
        v = pd.to_numeric(out[column], errors="raise").astype(float)
        if not np.isfinite(v).all() or (v < 0).any() or v.sum() <= 0:
            raise ValueError(f"{column} must be finite and nonnegative with a positive total.")
        if base in ("population", "asset") and (v == 0).any():
            raise ValueError(f"{column} must be positive in every city.")
        out[column] = v
        out[base + "_share"] = v / v.sum()
    if (out.exposed_65plus > out.population_65plus).any():
        raise ValueError("Annual exposure cannot exceed population aged 65 or older.")
    out["exposure_rate"] = out.exposed_65plus / out.population_65plus
    out["loss_rate"] = out.hospital_loss_cny / out.hospital_assets_cny
    out["exposure_lq"] = out.exposure_share / out.population_share
    out["loss_lq"] = out.loss_share / out.asset_share
    out["support_lq"] = out.physician_share / out.exposure_share.replace(0, np.nan)
    exposure = out.exposure_lq > 1 + tolerance
    loss = out.loss_lq > 1 + tolerance
    low = out.support_lq < 1 - tolerance
    out["profile"] = np.select(
        [~(exposure | loss), out.support_lq.isna(), ~low, exposure & loss, exposure],
        ["low_pressure", "undefined_support", "supported", "compound", "exposure"],
        default="asset_loss",
    )
    return out
