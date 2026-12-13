# -*- coding: utf-8 -*-
"""
兼容补丁：本机当前 geopandas (>=1.1) 读不了既有 CLIMADA 致灾 .h5 的 centroids。
原因：该 .h5 把 centroids 几何存为 'geometry.x'/'geometry.y' 两列(无 'geometry' 列)，
而新版 geopandas 的 GeoDataFrame(df, crs=...) 不允许无 geometry 列时赋 CRS，
导致 Centroids.from_hdf5 / TropCyclone.from_hdf5 抛 ValueError。

本模块 monkeypatch Centroids.from_hdf5：直接读 'geometry.x'(经度)/'geometry.y'(纬度)
用 from_lat_lon 重建（点序与存储一致 = centroid_id 1..N，和强度矩阵列对齐）。

用法：在任何 TropCyclone.from_hdf5 / Centroids.from_hdf5 调用之前 `import climada_hdf5_compat`。
不改任何数值，仅修复读取兼容性。
"""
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
