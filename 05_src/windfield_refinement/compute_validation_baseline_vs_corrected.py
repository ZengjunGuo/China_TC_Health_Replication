#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
预计算：为"未修正 vs 修正"对照校验图，逐(台风,城市)同时算两条模型曲线。
产出：06_results/windfield_refinement/cand_panels_baseline_vs_corrected.pkl
现行画图入口为 plot_validation_model_only.py。

============================ 这个脚本回答什么问题 ============================
"如果不做任何修正，模型风对气象站实测的拟合是什么样？修正把它改善了多少？"
对 6 个代表性台风(与 fig_validation_6cities 同样的 6 对)，在同一气象站处算两条：
  · sim_baseline  未修正：CLIMADA 默认 RMW(气压自估) + 海面风，不乘粗糙度 f。
                  —— 这就是主线(cma_h08_1h)用的风口径。
  · sim_corrected 已修正：注入 CMA 卫星 RMW(+关系式) + 乘当地粗糙度 f。
                  —— 与 fig_validation_6cities 红线同口径。
两条都在该城【ISD 记录最完整】的站处取逐时 10 m 风模；obs = 该站 ISD 实测持续风。

============================ 数据依赖(同 compute_validation_6cities) ============================
  · CMA 最佳路径 01_raw/02_hazard/cma_bst/CH{year}BST.txt
  · ISD 站清单 /tmp/isd_incity_stations.csv；ISD 逐时 /tmp/isd_all/{year}/{station}.csv
  · 粗糙度因子 T9/.../derived/roughness_factor_centroids.parquet(须挂载 T9)
  · 格点 03_clean/grids/centroids_52cities_0p01.gpkg
  ⚠ 单格点逐事件顺序跑(勿并行多个 CLIMADA)。

运行：python 05_src/windfield_refinement/compute_validation_baseline_vs_corrected.py
"""
import os
import sys
import pickle
from pathlib import Path
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "05_src/hazard"))
import run_cma_best_track_h08_maxwind as M          # noqa: E402
import run_refined_hazard as RR                      # noqa: E402
from validation_series import (                     # noqa: E402
    interpolate_model_at_observations,
    read_selected_routine_observations,
    select_peak_window,
    validation_metrics,
)
from climada.hazard import Centroids, TCTracks, TropCyclone  # noqa: E402

OUT = ROOT / "06_results/windfield_refinement/cand_panels_baseline_vs_corrected.pkl"
WINDFIELD_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_WINDFIELD_ROOT",
        ROOT / "external_data/China_TC_Health_windfield",
    )
)
ROUGH = WINDFIELD_ROOT / "derived/roughness_factor_centroids.parquet"
STA = Path("/tmp/isd_incity_stations.csv")
ISD = "/tmp/isd_all/{yr}/{st}.csv"
GPKG = ROOT / "03_clean/grids/centroids_52cities_0p01.gpkg"

# 与 fig_validation_6cities 一致的 6 对（英文名, 年, 中文名, 城市）
PAIRS = [("MERANTI", 2016, "莫兰蒂", "厦门市"), ("MANGKHUT", 2018, "山竹", "江门市"),
         ("LEKIMA", 2019, "利奇马", "台州市"), ("MUIFA", 2022, "梅花", "舟山市"),
         ("YAGI", 2024, "摩羯", "海口市"), ("BEBINCA", 2024, "贝碧嘉", "上海市")]


def hav(la, lo, LA, LO):
    R = 6371.0
    p1, p2 = np.radians(la), np.radians(LA)
    dp, dl = np.radians(LA - la), np.radians(LO - lo)
    return 2 * R * np.arcsin(np.sqrt(np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))


def sim_at_station(tr, slat, slon):
    """单站逐时 10 m 风模（不含粗糙度）。"""
    cent = Centroids(lat=[slat], lon=[slon], crs="EPSG:4326"); cent.gdf["dist_coast"] = 0.0
    tc = TropCyclone.from_tracks(TCTracks([tr]), centroids=cent, model="H08",
                                 store_windfields=True, intensity_thres=0.0, max_dist_eye_km=2000.0)
    n = len(pd.to_datetime(tr.time.values))
    return np.linalg.norm(tc.windfields[0].toarray().reshape(n, 1, 2), axis=2)[:, 0]


def main():
    import pyogrio
    from scipy.spatial import cKDTree
    inc = pd.read_csv(STA, dtype={"USAF": str, "WBAN": str})
    inc["station"] = inc["USAF"].str.zfill(6) + inc["WBAN"].astype(str).str.split(".").str[0].str.zfill(5)
    inc = inc[inc.CTRY.isin(["CH", "CN"])]
    SLAT = dict(zip(inc.station, inc.LAT)); SLON = dict(zip(inc.station, inc.LON))
    bycity = {}
    for _, r in inc.iterrows():
        bycity.setdefault(r.city, []).append(r.station)
    fb = pd.read_parquet(ROUGH, columns=["centroid_id", "roughness_factor"]).set_index("centroid_id")["roughness_factor"]
    cmap = pyogrio.read_dataframe(GPKG, read_geometry=False, columns=["centroid_id", "lon", "lat"])
    tree = cKDTree(cmap[["lon", "lat"]].to_numpy())
    cids = cmap.centroid_id.to_numpy()
    satg = RR.load_sat_grouped(); coef = RR.load_relation()
    norm = lambda s: s.upper().replace("-", "").replace(" ", "").replace("_", "")
    ORIG = M.track_to_dataset

    res = {}
    for en, yr, cn, tcity in PAIRS:
        recs = M.parse_cma_files(ROOT / "01_raw/02_hazard/cma_bst", [yr])
        rs = [x for x in recs if norm(x.name) == en]
        if not rs:
            print(f"{cn}: 未找到记录"); continue
        rec = rs[0]; sid = rec.sid
        # (a) 未修正：原始 track_to_dataset（默认 RMW），不乘 f
        M.track_to_dataset = ORIG
        args = RR.build_args([yr], [sid], 0, overwrite=True)
        tr0 = M.load_tracks(args)[0].data[0]
        t0 = pd.to_datetime(tr0.time.values)

        # (b) 已修正：注入 CMA 卫星 RMW + 关系式，乘 f
        RR._RMW_NM_BY_SID[sid] = RR.rmw_km_for_record(rec, satg, coef)[0] / 1.852
        M.track_to_dataset = RR.make_patched_track_to_dataset(ORIG)
        args = RR.build_args([yr], [sid], 0, overwrite=True)
        tr1 = M.load_tracks(args)[0].data[0]
        t1 = pd.to_datetime(tr1.time.values)

        # 选模型有效期内常规报告有效时刻最多的站；每站内部只选 FM-12/FM-15
        # 中覆盖更完整的一套，禁止把同站同刻的两套报告混在一起。
        best = None
        for s in bycity.get(tcity, []):
            f = ISD.format(yr=yr, st=s)
            if not os.path.exists(f):
                continue
            try:
                d, report_type, report_coverage = read_selected_routine_observations(
                    f, t1.min(), t1.max()
                )
            except ValueError:
                continue
            if len(d) < 10:
                continue
            if best is None or len(d) > len(best[1]):
                best = (s, d, report_type, report_coverage)
        if best is None:
            print(f"{cn}·{tcity}: 无可用常规报告站"); continue
        s, d, report_type, report_coverage = best
        _, idx = tree.query([[SLON[s], SLAT[s]]]); fv = float(fb.get(cids[idx][0], 1.0))

        sim_base = sim_at_station(tr0, SLAT[s], SLON[s])
        sim_corr = sim_at_station(tr1, SLAT[s], SLON[s]) * fv

        obs, obs_peak, window_start, window_end = select_peak_window(d, t1)
        sim_open = sim_corr / fv
        sim_at_obs = interpolate_model_at_observations(t1, sim_open, obs["t"])
        corr, rmse = validation_metrics(obs["ws"].to_numpy(), sim_at_obs)

        closest = t1[np.argmin(hav(tr1.lat.values, tr1.lon.values, SLAT[s], SLON[s]))]
        res[(en, yr, cn, tcity)] = dict(cn=cn, yr=yr, city=tcity[:-1], station=s, fv=fv,
                                        closest=closest,
                                        times=t1, sim_base=sim_base, t_base=t0, sim_corr=sim_corr,
                                        obs=obs, d=obs, report_type=report_type,
                                        report_coverage=report_coverage, obs_peak=obs_peak,
                                        window_start=window_start, window_end=window_end,
                                        validation_r=corr, validation_rmse=rmse)
        print(f"{tcity[:-1]}·{cn}{str(yr)[2:]} 站…{s[-7:]} {report_type} n={len(obs)} "
              f"r={corr:.5f} RMSE={rmse:.4f} f={fv:.2f} "
              f"obs峰={obs.ws.max():.0f} 未修正峰={sim_base.max():.1f} 修正峰={sim_corr.max():.1f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(res, open(OUT, "wb"))
    print("→", OUT, f"({len(res)} 对)")


if __name__ == "__main__":
    main()
