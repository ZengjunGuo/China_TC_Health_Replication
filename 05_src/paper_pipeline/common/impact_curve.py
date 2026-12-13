"""Frozen identity checks for the paper's CLIMADA WP3 impact function."""

from __future__ import annotations

import hashlib

import numpy as np


WP3_IMPACT_FUNCTION_ID = 8
WP3_IMPACT_FUNCTION_NAME = "China Mainland"
WP3_INTENSITY_UNIT = "m/s"
WP3_CURVE_SHA256 = (
    "0d4fbbc8d2fbd86d5a26ce4472da0fdc7a20dea35e95faf5dda270abc005993d"
)


def impact_curve_sha256(function: object) -> str:
    """Hash intensity, mean-damage-degree and affected-fraction arrays."""
    digest = hashlib.sha256()
    for label, values in (
        ("intensity", getattr(function, "intensity")),
        ("mdd", getattr(function, "mdd")),
        ("paa", getattr(function, "paa")),
    ):
        array = np.asarray(values, dtype="<f8")
        digest.update(label.encode("ascii"))
        digest.update(np.asarray([array.size], dtype="<i8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def validate_wp3_impact_function(
    function: object, impact_function_id: int
) -> str:
    """Fail closed if the calibrated China-mainland curve has drifted."""
    observed_id = int(impact_function_id)
    function_id = int(getattr(function, "id"))
    name = str(getattr(function, "name"))
    unit = str(getattr(function, "intensity_unit"))
    checksum = impact_curve_sha256(function)
    failures: list[str] = []
    if observed_id != WP3_IMPACT_FUNCTION_ID:
        failures.append(
            f"selected id={observed_id}, expected {WP3_IMPACT_FUNCTION_ID}"
        )
    if function_id != WP3_IMPACT_FUNCTION_ID:
        failures.append(
            f"function.id={function_id}, expected {WP3_IMPACT_FUNCTION_ID}"
        )
    if name not in (WP3_IMPACT_FUNCTION_NAME, "China Mainland (WP3)"):
        failures.append(
            f"name={name!r}, expected China Mainland or China Mainland (WP3)"
        )
    if unit != WP3_INTENSITY_UNIT:
        failures.append(
            f"intensity_unit={unit!r}, expected {WP3_INTENSITY_UNIT!r}"
        )
    if checksum != WP3_CURVE_SHA256:
        failures.append(
            f"curve_sha256={checksum}, expected {WP3_CURVE_SHA256}"
        )
    if failures:
        raise RuntimeError("WP3 impact-function identity check failed: " + "; ".join(failures))
    return checksum
