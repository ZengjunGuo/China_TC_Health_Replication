"""Event statistics for the same wind matrix used in impact calculations."""

from pathlib import Path

import numpy as np
import pandas as pd


def event_wind(
    hazard, events: pd.DataFrame, overlay: Path | None = None
) -> pd.DataFrame:
    ids = pd.Index(hazard.event_name, dtype=str, name="sid")
    source = events.set_index("sid", verify_integrity=True)
    if not ids.is_unique or len(ids) != hazard.intensity.shape[0]:
        raise ValueError("Event identifiers do not index the wind matrix")
    if len(source) != len(ids) or not ids.isin(source.index).all():
        raise ValueError("Track and wind event identifiers differ")
    if "name" in source and source["name"].isna().any():
        raise ValueError("Missing cyclone name in event metadata")
    if hazard.units != "m/s":
        raise ValueError("Wind speed must be in m/s")

    columns = None
    if overlay is not None:
        # Count city-cell intersections, retaining a border cell for each city it overlaps.
        cells = pd.read_csv(overlay, usecols=["centroid_id"])["centroid_id"]
        if cells.empty or not pd.api.types.is_integer_dtype(cells):
            raise ValueError("City overlay requires integer centroid IDs")
        columns = cells.to_numpy(dtype=np.int64) - 1
        if columns.min() < 0 or columns.max() >= hazard.intensity.shape[1]:
            raise ValueError("City overlay is outside the wind grid")

    rows = []
    for i in range(len(ids)):
        wind = hazard.intensity[i : i + 1].toarray().ravel()
        if not np.isfinite(wind).all() or wind.min() < 0 or wind.max() > 120:
            raise ValueError(f"Invalid wind speed for {ids[i]}")
        row = {"max_wind_mps_max": float(wind.max())}
        if columns is not None:
            coastal = wind[columns]
            for threshold, suffix in ((17.2, "17p2"), (24.5, "24p5"), (32.7, "32p7")):
                row[f"count_city_overlap_ge_{suffix}"] = int(
                    np.count_nonzero(coastal >= threshold)
                )
        rows.append(row)
    return source.loc[ids].join(pd.DataFrame(rows, index=ids)).reset_index()
