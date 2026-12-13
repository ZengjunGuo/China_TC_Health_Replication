#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
建并列分支致灾场 .h5（RMW-only）：只补 CMA 卫星最大风半径(RMW)、**不做地表粗糙度
校准**，仍是开阔(海面)风口径——与 Eberenz WP3 损失函数的标定风口径一致。

与已归档的粗糙度敏感性分支相比，本脚本固定粗糙度因子 f ≡ 1（不乘）。
做法（复用主线 .h5 结构、仅替换强度矩阵）：
  1. 读主线 .h5 取 CLIMADA 结构(格点/事件顺序/日期/类别/频率，RMW 都不改)。
  2. 按主线 .h5 的 sid 顺序逐事件读 _rmw 足迹 parquet(已含 RMW 的开阔风)，直接组装。
  3. 替换 haz.intensity → check() → 写新 .h5 → 回读校验。

输入：
  主线 .h5  04_model/hazard/cma_best_track_h08_1h_maxwind/climada_hazard/tc_..._0p01.h5
  RMW 足迹  04_model/hazard/cma_best_track_h08_1h_maxwind_rmw/events/{sid}_maxwind_0p01.parquet
输出：
  04_model/hazard/cma_best_track_h08_1h_maxwind_rmw/climada_hazard/
    tc_cma_best_track_h08_1h_rmw_2015_2024_wp_0p01.h5  + _build_qa.csv

运行（base 环境）：python 05_src/hazard/build_rmw_only_hazard.py
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
CLIMADA_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_CLIMADA_ROOT",
        ROOT / "external_code/China_TC_Risk",
    )
)
sys.path.insert(0, str(CLIMADA_ROOT / "climada_python"))
sys.path.insert(0, str(CLIMADA_ROOT / "climada_petals"))
sys.path.insert(0, str(ROOT / "05_src/hazard"))
import climada_hdf5_compat  # noqa: E402,F401  读旧 .h5 兼容补丁(从 geometry.x/y 重建 centroids)
from climada.hazard import TropCyclone  # noqa: E402

MAIN_H5 = ROOT / "04_model/hazard/cma_best_track_h08_1h_maxwind/climada_hazard/tc_cma_best_track_h08_1h_2015_2024_wp_0p01.h5"
RMW_EVENTS = ROOT / "04_model/hazard/cma_best_track_h08_1h_maxwind_rmw/events"
OUT_DIR = ROOT / "04_model/hazard/cma_best_track_h08_1h_maxwind_rmw/climada_hazard"
OUT_H5 = OUT_DIR / "tc_cma_best_track_h08_1h_rmw_2015_2024_wp_0p01.h5"
QA_OUT = OUT_DIR / "tc_cma_best_track_h08_1h_rmw_2015_2024_wp_0p01_build_qa.csv"
N = 1_544_282
THR = (17.2, 24.5, 32.7, 41.5, 51.0)


def load_rmw_wind_parquet(path: Path, n_centroids: int) -> np.ndarray:
    """Load one footprint on an exact, unique ``centroid_id == 1..N`` axis."""
    table = pq.read_table(path, columns=["centroid_id", "max_wind_mps"])
    centroid_type = table.schema.field("centroid_id").type
    if not pa.types.is_integer(centroid_type):
        raise ValueError(
            f"{path.name}: centroid_id must have an integer Arrow type, "
            f"got {centroid_type}"
        )

    centroid_id = (
        table.column("centroid_id")
        .to_numpy(zero_copy_only=False)
        .astype(np.int64, copy=False)
    )
    wind = (
        table.column("max_wind_mps")
        .to_numpy(zero_copy_only=False)
        .astype(np.float32, copy=False)
    )
    expected = np.arange(1, n_centroids + 1, dtype=np.int64)
    order = np.argsort(centroid_id, kind="mergesort")
    sorted_id = centroid_id[order]

    issues = []
    if table.num_rows != n_centroids:
        issues.append(f"rows={table.num_rows}, expected={n_centroids}")
    if not np.array_equal(sorted_id, expected):
        unique_id, counts = np.unique(centroid_id, return_counts=True)
        duplicate = unique_id[counts > 1]
        missing = np.setdiff1d(expected, unique_id, assume_unique=True)
        unexpected = np.setdiff1d(unique_id, expected, assume_unique=True)
        if duplicate.size:
            issues.append(f"duplicate centroid_id={duplicate[:10].tolist()}")
        if missing.size:
            issues.append(f"missing centroid_id={missing[:10].tolist()}")
        if unexpected.size:
            issues.append(f"unexpected centroid_id={unexpected[:10].tolist()}")
    if issues:
        raise ValueError(f"{path.name}: invalid centroid axis: " + "; ".join(issues))
    return wind[order]


def rmw_wind(sid, events_dir: Path = RMW_EVENTS, n_centroids: int = N):
    p = events_dir / f"{sid}_maxwind_0p01.parquet"
    if not p.exists():
        raise FileNotFoundError(p)
    return load_rmw_wind_parquet(p, n_centroids)


def main():
    print("读主线 .h5 取结构(约 2 GB)…")
    haz = TropCyclone.from_hdf5(MAIN_H5)
    sids = [str(s) for s in haz.event_name]
    orig_max = float(haz.intensity.max())
    orig_ge17 = int((haz.intensity >= 17.2).sum())
    missing = [s for s in sids if not (RMW_EVENTS / f"{s}_maxwind_0p01.parquet").exists()]
    if missing:
        raise FileNotFoundError(f"缺 {len(missing)} 个 _rmw 足迹: {missing[:10]}")
    print(f"主线事件 {len(sids)} 个, _rmw 足迹齐备; 组装 _rmw(开阔风, 无×f) 强度矩阵…")

    data, indices = [], []
    indptr = np.zeros(len(sids) + 1, dtype=np.int64)
    g_max, cge = -np.inf, {t: 0 for t in THR}
    for k, sid in enumerate(sids, 1):
        wr = rmw_wind(sid)
        m = wr > 0
        data.append(wr[m].astype(np.float32))
        indices.append(np.nonzero(m)[0].astype(np.int32))
        indptr[k] = indptr[k - 1] + int(m.sum())
        g_max = max(g_max, float(wr.max()))
        for t in THR:
            cge[t] += int((wr >= t).sum())
        if k % 40 == 0 or k == len(sids):
            print(f"  {k}/{len(sids)} {sid} max={wr.max():.2f}", flush=True)
    intensity = sparse.csr_matrix((np.concatenate(data), np.concatenate(indices), indptr),
                                  shape=(len(sids), N), dtype=np.float32)
    haz.intensity = intensity
    haz.fraction = sparse.csr_matrix(intensity.shape, dtype=np.float32)
    haz.check()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    haz.write_hdf5(OUT_H5)
    rb = TropCyclone.from_hdf5(OUT_H5)
    rb.check()
    assert rb.intensity.shape == (len(sids), N), rb.intensity.shape
    rows = [("events", len(sids)), ("centroids", N), ("intensity_nnz", int(intensity.nnz)),
            ("intensity_max_mps_orig", round(orig_max, 3)), ("intensity_max_mps_rmw", round(g_max, 3)),
            ("grid_ge_17p2_orig", orig_ge17), ("grid_ge_17p2_rmw", cge[17.2]),
            ("grid_ge_32p7_rmw", cge[32.7]),
            ("note", "只补CMA卫星RMW、无地表粗糙度(开阔风口径);复用主线.h5结构,仅替换强度矩阵")]
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(QA_OUT, index=False, encoding="utf-8-sig")
    print(f"→ {OUT_H5}\n→ {QA_OUT}")
    print(f"强度峰值 主线{orig_max:.2f} → RMW-only{g_max:.2f}; ≥17.2 格点 主线{orig_ge17:,} → {cge[17.2]:,}")


if __name__ == "__main__":
    main()
