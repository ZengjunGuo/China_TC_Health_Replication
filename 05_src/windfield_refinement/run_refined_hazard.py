#!/usr/bin/env python3
"""风场精细化·带 RMW 升级的 H08 正式风场重跑

在主线 run_cma_best_track_h08_maxwind 基础上，只改一处：把轨迹 radius_max_wind
从"全 NaN（CLIMADA 全球气压自估）"换成 CMA 口径 RMW：
  2015-2020 native 点 → CMA 卫星尺度直读 RMW（同一 CMA SID 内按时间+
                        位置≤0.5° 就近匹配）；
                        缺测/未匹配点 → 关系式补；
  2021-2024 → 关系式 ln(RMW)=4.4216 − 0.02388·Vmax + 0.00688·lat（CMA 口径，已验证）。
RMW(km) → 海里(÷1.852) 后注入（CLIMADA radius_max_wind 单位=海里）。轨迹内残余缺测
点沿时间线性内插补齐。其余（解析/重采样/CLIMADA H08/输出格式）与主线逐字一致。

这是 D096 锁定的历史实证正式风场：补 CMA 卫星 RMW，保持开阔风口径，不叠加
地表粗糙度因子。脚本写入独立目录，不覆盖未补 RMW 的基础 H08 风场；粗糙度结果
只作为敏感性分析，不进入论文主结果。

输出：04_model/hazard/cma_best_track_h08_1h_maxwind_rmw/events/{sid}_maxwind_0p01.parquet
      + qa/refined_rmw_manifest.csv（逐事件 RMW 来源/范围、与原足迹峰值对比）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "05_src/hazard"))
import run_cma_best_track_h08_maxwind as M  # noqa: E402
import rmw_relation as R  # noqa: E402

WINDFIELD_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_WINDFIELD_ROOT",
        ROOT / "external_data/China_TC_Health_windfield",
    )
)
SAT_PTS = WINDFIELD_ROOT / "derived/rmw_cma_tcsize_points.parquet"
REL_JSON = WINDFIELD_ROOT / "derived/rmw_relation.json"
OUT_DIR = ROOT / "04_model/hazard/cma_best_track_h08_1h_maxwind_rmw"
ORIG_DIR = ROOT / "04_model/hazard/cma_best_track_h08_1h_maxwind/events"
KM_PER_NM = 1.852
MATCH_TOL_DEG = 0.5

# 各事件 native 点 RMW(海里) 与诊断，供 monkeypatch 查用
_RMW_NM_BY_SID: dict[str, np.ndarray | None] = {}
_DIAG_BY_SID: dict[str, dict] = {}

SATELLITE_SCIENTIFIC_COLUMNS = [
    "year",
    "storm_id",
    "name",
    "time",
    "grade",
    "lat",
    "lon",
    "vmax",
    "rmw",
]


def _attach_canonical_sid_to_legacy_parquet(
    sat: pd.DataFrame,
    size_dir: Path,
) -> pd.DataFrame:
    """Recover discarded header sequence only after exact source validation.

    The currently archived parquet predates the ``cma_sequence``/``cma_sid``
    columns.  Its ``storm_id`` cannot be substituted: in 2015--2016 it is
    commonly ``0000``, and in later years it is not the header sequence used by
    the historical hazard SID.  Reparse the preserved source files, verify every
    legacy scientific field row for row, and only then attach the canonical ID.
    """
    source = R.parse(size_dir=size_dir)
    try:
        pd.testing.assert_frame_equal(
            sat[SATELLITE_SCIENTIFIC_COLUMNS].reset_index(drop=True),
            source[SATELLITE_SCIENTIFIC_COLUMNS].reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as error:
        raise ValueError(
            "Legacy RMW parquet does not match the preserved CMA satellite "
            "source rows; refusing to infer canonical SIDs"
        ) from error
    out = sat.copy()
    out["cma_sequence"] = source["cma_sequence"].to_numpy(copy=True)
    out["cma_sid"] = source["cma_sid"].to_numpy(copy=True)
    return out


def load_sat_grouped(
    sat_path: Path = SAT_PTS,
    size_dir: Path = R.SIZE_DIR,
) -> dict[tuple[str, pd.Timestamp], np.ndarray]:
    sat = pd.read_parquet(sat_path)
    missing = sorted(set(SATELLITE_SCIENTIFIC_COLUMNS) - set(sat.columns))
    if missing:
        raise ValueError(f"RMW parquet missing required columns: {missing}")
    if "cma_sid" not in sat.columns:
        sat = _attach_canonical_sid_to_legacy_parquet(sat, size_dir)

    sat["cma_sid"] = sat["cma_sid"].map(R.normalize_cma_sid)
    year_from_sid = sat["cma_sid"].str.slice(3, 7).astype("int64")
    if not np.array_equal(year_from_sid.to_numpy(), sat["year"].astype("int64").to_numpy()):
        raise ValueError("RMW parquet cma_sid year does not match its year column")
    if "cma_sequence" in sat.columns:
        expected_sid = [
            R.canonical_cma_sid(year, sequence)
            for year, sequence in zip(
                sat["year"], sat["cma_sequence"], strict=True
            )
        ]
        if expected_sid != sat["cma_sid"].tolist():
            raise ValueError(
                "RMW parquet cma_sid does not match year + cma_sequence"
            )

    sat["time"] = pd.to_datetime(
        sat["time"], format="%Y%m%d%H", errors="raise"
    )
    if (
        sat[["lat", "lon", "rmw"]].isna().any().any()
        or not np.isfinite(sat[["lat", "lon", "rmw"]].to_numpy(float)).all()
    ):
        raise ValueError("RMW parquet contains missing or non-finite match values")

    return {
        (str(sid), pd.Timestamp(timestamp)): group[
            ["lat", "lon", "rmw"]
        ].to_numpy(float)
        for (sid, timestamp), group in sat.groupby(
            ["cma_sid", "time"], sort=False
        )
    }


def load_relation(path: Path = REL_JSON) -> tuple[float, float, float]:
    rel = json.loads(path.read_text())
    return rel["a"], rel["b"], rel["c"]


def rmw_km_to_nautical_miles(values: np.ndarray) -> np.ndarray:
    """Convert RMW from kilometres to CLIMADA's nautical-mile convention."""
    return np.asarray(values, dtype=float) / KM_PER_NM


def rmw_km_for_record(
    rec,
    satg: dict[tuple[str, pd.Timestamp], np.ndarray],
    coef: tuple[float, float, float],
):
    """返回 (rmw_km 数组 或 None, 诊断)。None 表示全缺、保持原 NaN 自估口径。"""
    df = rec.data
    canonical_sid = R.normalize_cma_sid(rec.sid)
    vmax = df["max_sustained_wind_mps"].to_numpy(float)
    lat = df["lat"].to_numpy(float)
    lon = df["lon"].to_numpy(float)
    times = list(df["time"])
    n = len(df)
    rmw = np.full(n, np.nan)
    n_sat = 0
    if rec.year <= 2020:
        for i in range(n):
            arr = satg.get((canonical_sid, pd.Timestamp(times[i])))
            if arr is None:
                continue
            d = np.abs(arr[:, 0] - lat[i]) + np.abs(arr[:, 1] - lon[i])
            j = int(np.argmin(d))
            if d[j] <= MATCH_TOL_DEG and np.isfinite(arr[j, 2]):
                rmw[i] = arr[j, 2]
                n_sat += 1
    a, b, c = coef
    need = (~np.isfinite(rmw)) & np.isfinite(vmax)
    rmw[need] = np.exp(a + b * vmax[need] + c * lat[need])
    n_rel = int(need.sum())
    # 残余缺测（vmax 也缺）沿时间内插补齐
    if np.isnan(rmw).all():
        diag = {"n_pts": n, "n_sat": 0, "n_rel": 0, "n_interp": n, "rmw_src": "all_nan_keep_estimate"}
        return None, diag
    n_nan_before = int(np.isnan(rmw).sum())
    rmw = pd.Series(rmw).interpolate(limit_direction="both").to_numpy()
    if n_sat and n_rel:
        source = "satellite+relation"
    elif n_sat:
        source = "satellite_only"
    else:
        source = "relation_only"
    diag = {
        "n_pts": n, "n_sat": n_sat, "n_rel": n_rel, "n_interp": n_nan_before,
        "rmw_km_min": float(np.nanmin(rmw)), "rmw_km_med": float(np.nanmedian(rmw)),
        "rmw_km_max": float(np.nanmax(rmw)),
        "rmw_src": source,
    }
    return rmw, diag


def make_patched_track_to_dataset(orig):
    def patched(record, args, data=None):
        ds = orig(record, args, data)
        rmw_nm = _RMW_NM_BY_SID.get(record.sid)
        if rmw_nm is not None:
            if len(rmw_nm) != ds.sizes["time"]:
                raise ValueError(f"{record.sid}: RMW 长度 {len(rmw_nm)} != 轨迹点 {ds.sizes['time']}")
            ds["radius_max_wind"] = ("time", rmw_nm)
        return ds
    return patched


def build_args(
    years,
    sids,
    limit,
    overwrite=True,
    *,
    cma_dir: Path = ROOT / "01_raw/02_hazard/cma_bst",
    centroids: Path = ROOT / "03_clean/grids/centroids_52cities_0p01.gpkg",
    overlay: Path = ROOT
    / "03_clean/grids/city_grid_cell_overlay_52cities_0p01.csv",
    output_dir: Path = OUT_DIR,
) -> Namespace:
    return Namespace(
        cma_dir=cma_dir,
        centroids=centroids,
        overlay=overlay,
        output_dir=output_dir,
        event_dir=output_dir / "events",
        event_qa=output_dir / "qa/event_qa.csv",
        manifest=output_dir / "qa/run_manifest.csv",
        track_summary=output_dir / "qa/track_summary.csv",
        season_start=2015, season_end=2024, sid=sids, year=years, pilot=0, limit=limit,
        resample_hours=1.0, resample_method="climada", model="H08",
        max_dist_eye_km=2000.0, intensity_thres=0.0, max_memory_gb=8.0,
        k_2min_to_1min=1.0, original_wind_avg="2min", hazard_wind_avg="1min",
        wind_conversion_basis="WMO/Typhoon Committee Appendix 1-A Table 1, at-sea, 120s to 60s factor = 1.00",
        overwrite=overwrite, store_track_netcdf=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sids", default=None, help="逗号分隔 sid，仅测试用")
    ap.add_argument("--year", type=int, action="append", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="跳过已存在的足迹，不重做")
    ap.add_argument("--cma-dir", type=Path, default=M.DEFAULT_CMA_DIR)
    ap.add_argument("--centroids", type=Path, default=M.DEFAULT_CENTROIDS)
    ap.add_argument("--overlay", type=Path, default=M.DEFAULT_OVERLAY)
    ap.add_argument("--sat-points", type=Path, default=SAT_PTS)
    ap.add_argument("--sat-size-dir", type=Path, default=R.SIZE_DIR)
    ap.add_argument("--relation-json", type=Path, default=REL_JSON)
    ap.add_argument("--output-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--original-event-dir", type=Path, default=ORIG_DIR)
    cli = ap.parse_args()
    sids = cli.sids.split(",") if cli.sids else None
    args = build_args(
        cli.year,
        sids,
        cli.limit,
        overwrite=not cli.resume,
        cma_dir=cli.cma_dir,
        centroids=cli.centroids,
        overlay=cli.overlay,
        output_dir=cli.output_dir,
    )

    satg = load_sat_grouped(cli.sat_points, cli.sat_size_dir)
    coef = load_relation(cli.relation_json)
    print(
        f"关系式 a={coef[0]:.4f} b={coef[1]:.5f} c={coef[2]:.5f}; "
        f"卫星 SID-时刻组 {len(satg)} 个"
    )

    # 预解析记录、算每事件 RMW(海里)
    years = sorted(set(args.year)) if args.year else list(range(2015, 2025))
    recs = M.parse_cma_files(args.cma_dir, years)
    if sids:
        recs = [r for r in recs if r.sid in set(sids)]
    if args.limit:
        recs = sorted(recs, key=lambda r: (r.year, int(r.sequence)))[:args.limit]
    for r in recs:
        rmw_km, diag = rmw_km_for_record(r, satg, coef)
        _RMW_NM_BY_SID[r.sid] = (
            None if rmw_km is None else rmw_km_to_nautical_miles(rmw_km)
        )
        _DIAG_BY_SID[r.sid] = diag

    # monkeypatch 注入 RMW
    M.track_to_dataset = make_patched_track_to_dataset(M.track_to_dataset)

    tracks, summary = M.load_tracks(args)
    M.write_csv(summary, args.track_summary)
    attrs, cent = M.load_centroids(args.centroids)
    ov = M.load_city_overlay_ids(args.overlay)

    man = []
    t0 = time.time()
    for tr in tracks.data:
        sid = str(tr.attrs["sid"])
        qa_row, m_row = M.run_event(args, tr, attrs, cent, ov)
        d = _DIAG_BY_SID.get(sid, {})
        # 与原足迹峰值对比
        peak_new = qa_row.get("max_wind_mps_max", np.nan)
        peak_old = np.nan
        op = cli.original_event_dir / f"{sid}_maxwind_0p01.parquet"
        if op.exists():
            peak_old = float(pd.read_parquet(op, columns=["max_wind_mps"])["max_wind_mps"].max())
        rmw_nm = _RMW_NM_BY_SID.get(sid)
        man.append({
            "sid": sid, "name": str(tr.attrs["name"]), "season": int(tr.attrs.get("season", 0)),
            "status": m_row["status"], **d,
            "rmw_injected": rmw_nm is not None,
            "peak_wind_new": peak_new, "peak_wind_orig": peak_old,
            "peak_delta": (peak_new - peak_old) if np.isfinite(peak_old) else np.nan,
        })
        print(json.dumps({"sid": sid, "status": m_row["status"], "rmw_src": d.get("rmw_src"),
                          "peak_new": round(peak_new, 2) if np.isfinite(peak_new) else None,
                          "peak_old": round(peak_old, 2) if np.isfinite(peak_old) else None},
                         ensure_ascii=False), flush=True)
    refined_manifest = args.output_dir / "qa/refined_rmw_manifest.csv"
    M.write_csv(pd.DataFrame(man), refined_manifest)
    print(
        f"\n完成 {len(man)} 事件，用时 {time.time()-t0:.0f}s → "
        f"{args.output_dir/'events'}"
    )
    print(f"清单 → {refined_manifest}")


if __name__ == "__main__":
    main()
