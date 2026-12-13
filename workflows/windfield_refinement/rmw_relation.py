#!/usr/bin/env python3
"""Fit the log radius of maximum wind to CMA wind speed and latitude using satellite observations."""

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WINDFIELD_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_WINDFIELD_ROOT",
        ROOT / "external_data/China_TC_Health_windfield",
    )
)
SIZE_DIR = WINDFIELD_ROOT / "raw/cma_tcsize/V3.0"
OUT_PTS = WINDFIELD_ROOT / "derived/rmw_cma_tcsize_points.parquet"
OUT_REL = WINDFIELD_ROOT / "derived/rmw_relation.json"

RMW_MISSING = 9999
RMW_MIN, RMW_MAX = 1, 500   # Accept valid radii in kilometres.
_CMA_SID_PATTERN = re.compile(r"^CMA(?P<year>\d{4})(?P<sequence>\d{4})$")


def canonical_cma_sid(year: int | str, sequence: int | str) -> str:
    """Return the model SID from the CMA file year and header sequence.

    CMA satellite ``storm_id`` (header field 2) is not the sequence used by
    ``run_cma_best_track_h08_maxwind``.  In particular, it is ``0000`` for
    many storms and can otherwise be an international storm number.  The
    model SID is built from the file year and header field 4 (``sequence``).
    """
    year_text = str(year).strip()
    sequence_text = str(sequence).strip()
    if not re.fullmatch(r"\d{4}", year_text):
        raise ValueError(f"Invalid CMA year: {year!r}")
    if not re.fullmatch(r"\d{1,4}", sequence_text):
        raise ValueError(f"Invalid CMA sequence: {sequence!r}")
    return f"CMA{int(year_text):04d}{int(sequence_text):04d}"


def normalize_cma_sid(value: object) -> str:
    """Validate and canonicalize an existing ``CMAyyyyssss`` model SID."""
    text = str(value).strip().upper()
    match = _CMA_SID_PATTERN.fullmatch(text)
    if match is None:
        raise ValueError(f"Invalid CMA SID: {value!r}")
    return canonical_cma_sid(match.group("year"), match.group("sequence"))


def parse(size_dir: Path = SIZE_DIR) -> pd.DataFrame:
    rows = []
    source_files = sorted(glob.glob(str(size_dir / "*.txt")))
    if not source_files:
        raise FileNotFoundError(f"No CMA satellite-size text files under {size_dir}")
    for fp in source_files:
        year = int(Path(fp).name.split("CH")[1][:4])
        storm_id = sequence = name = None
        with open(fp, encoding="latin-1") as f:
            for ln in f:
                p = ln.split()
                if not p:
                    continue
                if p[0] == "66666":
                    storm_id = p[1] if len(p) > 1 else None
                    sequence = p[3] if len(p) > 3 else None
                    name = p[7] if len(p) > 7 else None
                    continue
                if len(p) < 11:
                    continue
                try:
                    t = p[0]; grade = int(p[1])
                    lat = int(p[2]) / 10.0; lon = int(p[3]) / 10.0
                    vmax = float(p[5]); rmw = int(p[9])
                except ValueError:
                    continue
                if rmw == RMW_MISSING or not (RMW_MIN <= rmw <= RMW_MAX):
                    continue
                if vmax <= 0:
                    continue
                if storm_id is None or sequence is None:
                    raise ValueError(f"Data row before a complete CMA header: {fp} {t}")
                rows.append(
                    (
                        year,
                        storm_id,
                        name,
                        t,
                        grade,
                        lat,
                        lon,
                        vmax,
                        rmw,
                        str(sequence).zfill(4),
                        canonical_cma_sid(year, sequence),
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "year",
            "storm_id",
            "name",
            "time",
            "grade",
            "lat",
            "lon",
            "vmax",
            "rmw",
            "cma_sequence",
            "cma_sid",
        ],
    )


def fit(df: pd.DataFrame) -> dict:
    v, la, rmw = df["vmax"].to_numpy(), df["lat"].to_numpy(), df["rmw"].to_numpy()
    y = np.log(rmw)
    X = np.column_stack([np.ones_like(v), v, la])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    r2 = 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    # Check the fit over 2015–2020.
    m = (df["year"] >= 2015) & (df["year"] <= 2020)
    val = {}
    if m.any():
        pred = np.exp(X[m.to_numpy()] @ beta); obs = rmw[m.to_numpy()]
        err = pred - obs
        val = {"n_2015_2020": int(m.sum()),
               "n_2015_2020_ge_32p7": int((m & (df["vmax"] >= 32.7)).sum()),
               "bias_km": float(err.mean()), "mae_km": float(np.abs(err).mean()),
               "rmse_km": float(np.sqrt((err ** 2).mean())),
               "corr": float(np.corrcoef(pred, obs)[0, 1])}
    return {"form": "ln(RMW_km) = a + b*Vmax_mps + c*lat_deg",
            "a": float(beta[0]), "b": float(beta[1]), "c": float(beta[2]),
            "n_fit": int(len(df)), "r2": float(r2),
            "fit_years": "1981-2020", "wind_basis": "2-min sustained (CMA)",
            "source": "CMA satellite TC size dataset V3.0 (Yu, Yang & Li 2017)",
            "self_validation": val}


def main() -> None:
    df = parse()
    OUT_PTS.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PTS, index=False)
    rel = fit(df)
    OUT_REL.write_text(json.dumps(rel, ensure_ascii=False, indent=2))

    print(f"有效 RMW 点 {len(df):,} → {OUT_PTS.name}")
    print(f"RMW(km) min{df.rmw.min():.0f} 中位{df.rmw.median():.0f} max{df.rmw.max():.0f}; "
          f"Vmax(m/s) 中位{df.vmax.median():.0f}; lat {df.lat.min():.1f}~{df.lat.max():.1f}")
    print(f"\nln(RMW) = {rel['a']:.4f} + ({rel['b']:.5f})·Vmax + ({rel['c']:.5f})·lat")
    print(f"  n={rel['n_fit']:,}  R²={rel['r2']:.3f}")
    v = rel["self_validation"]
    print(f"  2015-20 自验: n={v['n_2015_2020']:,}(≥32.7m/s {v['n_2015_2020_ge_32p7']:,}); "
          f"bias={v['bias_km']:.1f}km RMSE={v['rmse_km']:.1f}km r={v['corr']:.3f}")
    print(f"→ 关系式存档 {OUT_REL.name}")


if __name__ == "__main__":
    main()
