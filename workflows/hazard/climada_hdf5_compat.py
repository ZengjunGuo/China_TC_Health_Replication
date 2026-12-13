# -*- coding: utf-8 -*-
"""Read CLIMADA HDF5 centroid coordinates with recent versions of GeoPandas.

Reconstruct geometry from geometry.x and geometry.y before setting the CRS."""
import pandas as pd
from climada.hazard import Centroids

_orig_from_hdf5 = Centroids.from_hdf5


def _from_hdf5(file_name):
    with pd.HDFStore(file_name, mode="r") as store:
        df = store["centroids"]
        try:
            crs = store.get_storer("centroids").attrs.metadata.get("crs", "EPSG:4326")
        except Exception:
            crs = "EPSG:4326"
    if "geometry.x" in df.columns and "geometry.y" in df.columns:
        return Centroids.from_lat_lon(
            df["geometry.y"].to_numpy(float),
            df["geometry.x"].to_numpy(float),
            crs=crs,
        )
    return _orig_from_hdf5(file_name)


Centroids.from_hdf5 = staticmethod(_from_hdf5)
