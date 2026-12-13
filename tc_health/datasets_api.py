"""Load bundled CSV tables from an installed wheel or a source checkout."""

from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
_DATA = _HERE / "datasets"
if not _DATA.is_dir():
    _DATA = _HERE.parent / "data"

PERIODS = ("historical", "baseline", "midcentury")


def _read(table):
    return pd.read_csv(_DATA / f"{table}.csv", dtype={"city_code": str},
                       float_precision="round_trip")


def cities(period="historical"):
    """Return one row per city for historical, baseline or midcentury conditions.

    The default gives annual means for 2015–2024. Baseline and midcentury
    give expectations over synthetic cyclone years. Pass None for all periods.
    """
    frame = _read("cities")
    if period is None:
        return frame
    if period not in PERIODS:
        raise ValueError(f"Use one of {PERIODS} or None.")
    return frame.loc[frame.period == period].reset_index(drop=True)


def city(name):
    """Get all three periods by full English city name or six-digit city code."""
    frame = cities(None)
    key = str(name).strip().casefold()
    rows = frame.loc[(frame.city.str.casefold() == key) | (frame.city_code == key)]
    if rows.empty:
        raise KeyError(f"Unknown city {name!r}. See cities()['city'] for valid names.")
    return rows.reset_index(drop=True)


def annual():
    """Return regional totals for each calendar year from 2015 to 2024."""
    return _read("annual")


def models():
    """Return the four separate midcentury climate projections for each city."""
    return _read("models")


def return_periods():
    """Return study-area exposure and aggregate loss return levels for 2–500 years."""
    return _read("return_periods")
