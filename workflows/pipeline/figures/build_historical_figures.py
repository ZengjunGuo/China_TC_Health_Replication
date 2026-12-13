"""Build historical annual curves and the city-level pressure and supply table."""
import argparse
from pathlib import Path
from hashlib import sha256

import h5py
import numpy as np
import pandas as pd

from build_figure7_data import classify

ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT / "data"
HISTORY = RESULT / "analysis/historical"


def storm_footprints():
    """A city can experience strong winds even when the cells affected have no older residents."""
    grid = pd.read_csv(ROOT / "03_clean/grids/city_grid_cell_overlay_52cities_0p01.csv")
    if (not pd.api.types.is_integer_dtype(grid.centroid_id) or
            grid.city_code.nunique() != 52 or grid.city_code.isna().any() or
            grid.duplicated(["city_code", "centroid_id"]).any()):
        raise ValueError("Invalid 52-city wind overlay")
    axis = grid.centroid_id.to_numpy() - 1
    cities = grid.city_code.to_numpy()
    events = pd.read_csv(
        ROOT / "03_clean/hazard/tc_events_cma_best_track_1h_2015_2024_wp.csv"
    ).set_index("sid", verify_integrity=True)
    folder = ROOT / "04_model/hazard/cma_best_track_h08_1h_maxwind_rmw/climada_hazard"
    hazard, = folder.glob("*.h5")
    rows = []
    with h5py.File(hazard) as src:
        names = src["event_name"].asstr()[:]
        if len(names) != len(events) or set(names) != set(events.index):
            raise ValueError("Storm identifiers differ between the hazard and track catalogue")
        matrix = src["intensity"]
        ptr = matrix["indptr"][:]
        count, width = matrix.attrs["shape"]
        if (src["units"].asstr()[0] != "m/s" or count != len(names)
                or len(ptr) != count + 1 or ptr[0] != 0 or np.any(ptr[1:] < ptr[:-1])
                or ptr[-1] != len(matrix["data"]) or ptr[-1] != len(matrix["indices"])
                or axis.min() < 0 or axis.max() >= width
                or set(events.season) != set(range(2015, 2025))):
            raise ValueError("Check wind units, matrix dimensions, years and city-cell mapping")
        for sid, start, end in zip(names, ptr[:-1], ptr[1:], strict=True):
            speed = matrix["data"][start:end]
            if not np.isfinite(speed).all() or (speed < 0).any():
                raise ValueError(f"Invalid wind intensity for {sid}")
            strong = matrix["indices"][start:end][speed >= 17.2]
            affected = np.unique(cities[np.isin(axis, strong)])
            rows.extend((events.at[sid, "season"], sid, city) for city in affected)
    return pd.DataFrame(rows, columns=["year", "sid", "city"]).groupby("year").nunique()


def annual():
    frame = pd.read_csv(HISTORY / "study_area_annual_impacts.csv").set_index("year")
    wind = storm_footprints().reindex(frame.index, fill_value=0)
    out = pd.DataFrame({"tc_event_count": wind.sid, "affected_city_count": wind.city})
    out["pop65_total"] = frame.older_population_65plus_persons
    out["pop65_exposed"] = frame.exposed_65plus_ge17p2_persons
    out["pop65_exposure_rate_percent"] = 100 * out.pop65_exposed / out.pop65_total
    out["loss_rmb_2020"] = frame.general_hospital_fixed_asset_potential_direct_loss_rmb_2020
    out["loss_rate_percent"] = 100 * out.loss_rmb_2020 / frame.general_hospital_fixed_asset_rmb_2020
    out["pop65_exposed_10k"] = out.pop65_exposed / 1e4
    out["loss_100m_rmb_2020"] = out.loss_rmb_2020 / 1e8
    if out.isna().any().any() or list(out.index) != list(range(2015, 2025)):
        raise ValueError("Incomplete annual series")
    return out.reset_index()


def pressure():
    city = pd.read_csv(HISTORY / "city_period_impacts_and_diagnostics.csv", dtype={"city_code": str})
    if len(city) != 52 or city.city_code.nunique() != 52:
        raise ValueError("Incomplete city sample")
    city["matching_type"] = [classify(d, r, s) for d, r, s in zip(
        city.exposure_location_quotient, city.loss_location_quotient,
        city.physician_support_location_quotient)]
    loss = "general_hospital_fixed_asset_potential_direct_loss_rmb_2020"
    city["loss_100m_rmb_2020"] = city[loss] / 1e8
    city["support_colour"] = city.physician_support_location_quotient.clip(upper=2)
    return city


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    digest = sha256(path.read_bytes()).hexdigest()
    path.with_name("SHA256SUMS.txt").write_text(f"{digest}  {path.name}\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/historical_figures")
    args = parser.parse_args()
    figures = {
        "figures/annual/annual_tc_medical_risk_2015_2024.csv": annual(),
        "figures/city_profiles/city_pressure_and_supply.csv": pressure(),
    }
    for name in figures:
        if (args.output / name).parent.exists():
            raise FileExistsError(f"Use a new output directory for {name}")
    for name, frame in figures.items():
        save(frame, args.output / name)
