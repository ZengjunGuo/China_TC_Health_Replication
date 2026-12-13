#!/usr/bin/env python3
"""Plot annual TC influence and medical-risk variation for 2015-2024."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator
from matplotlib.transforms import ScaledTranslation

try:
    from fontTools.ttLib import TTCollection
except Exception:  # pragma: no cover - local plotting fallback only
    TTCollection = None


ROOT = Path(__file__).resolve().parents[2]

ANNUAL_SOURCE = (
    ROOT / "release/figure3_data/annual_tc_medical_risk_2015_2024.csv"
)

OUT_DIR = ROOT / "06_results/qa/annual_tc_medical_risk_v10"
OUT_DATA = OUT_DIR / "annual_tc_medical_risk_2015_2024.csv"
OUT_PNG = OUT_DIR / "annual_tc_medical_risk_2015_2024.png"
OUT_PDF = OUT_DIR / "annual_tc_medical_risk_2015_2024.pdf"

SONGTI = Path("/System/Library/Fonts/Supplemental/Songti.ttc")
TIMES = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")
FONT_CACHE = ROOT / "07_paper/assets/fonts"
SONGTI_SC_REGULAR = FONT_CACHE / "SongtiSC-Regular.ttf"


def ensure_songti_sc_regular() -> Path:
    """Extract the regular Songti SC face from macOS Songti.ttc.

    Matplotlib otherwise picks the first face in the TTC, which is the Black
    weight. Face 6 is named "宋体-简 常规体" / STSongti-SC-Regular.
    """
    if SONGTI_SC_REGULAR.exists():
        return SONGTI_SC_REGULAR
    if TTCollection is None or not SONGTI.exists():
        return SONGTI
    FONT_CACHE.mkdir(parents=True, exist_ok=True)
    collection = TTCollection(str(SONGTI))
    collection.fonts[6].save(str(SONGTI_SC_REGULAR))
    return SONGTI_SC_REGULAR


def font_props() -> tuple[FontProperties, FontProperties, FontProperties]:
    song_path = ensure_songti_sc_regular()
    for path in (song_path, TIMES):
        if path.exists():
            fontManager.addfont(str(path))
    song = FontProperties(fname=str(song_path), size=8.8)
    song_small = FontProperties(fname=str(song_path), size=7.8)
    times = FontProperties(fname=str(TIMES), size=9)
    return song, song_small, times


SONG, SONG_SMALL, TIMES_FP = font_props()


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "axes.unicode_minus": False,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def build_annual_data() -> pd.DataFrame:
    out = pd.read_csv(ANNUAL_SOURCE)
    required = {
        "year",
        "tc_event_count",
        "affected_city_count",
        "pop65_total",
        "pop65_exposed",
        "pop65_exposure_rate_percent",
        "loss_rmb_2020",
        "loss_rate_percent",
        "pop65_exposed_10k",
        "loss_100m_rmb_2020",
    }
    missing = sorted(required.difference(out.columns))
    if missing:
        raise ValueError(f"{ANNUAL_SOURCE} missing columns: {missing}")
    out = out.sort_values("year", kind="mergesort").reset_index(drop=True)
    if out["year"].tolist() != list(range(2015, 2025)):
        raise ValueError("Annual plotting table must contain exactly 2015-2024.")
    if out[list(required)].isna().any().any():
        raise ValueError("Annual plotting table has missing values.")
    if not np.allclose(
        out["pop65_exposure_rate_percent"],
        out["pop65_exposed"] / out["pop65_total"] * 100,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Population exposure rate is inconsistent with counts.")
    if not np.allclose(
        out["pop65_exposed_10k"],
        out["pop65_exposed"] / 1e4,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("10,000-person display unit is inconsistent.")
    if not np.allclose(
        out["loss_100m_rmb_2020"],
        out["loss_rmb_2020"] / 1e8,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("100-million-RMB display unit is inconsistent.")
    return out


def add_panel_heading(ax: plt.Axes, letter: str, parts: list[tuple[str, FontProperties]]) -> None:
    children = [
        TextArea(f"{letter}.", textprops={"fontproperties": TIMES_FP, "size": 9.2}),
        TextArea(" ", textprops={"fontproperties": SONG, "size": 9.2}),
    ]
    for text, fp in parts:
        children.append(TextArea(text, textprops={"fontproperties": fp, "size": 9.2}))
    box = HPacker(children=children, align="center", pad=0, sep=0)
    transform = ax.transAxes + ScaledTranslation(0, 3 / 72, ax.figure.dpi_scale_trans)
    anchored = AnchoredOffsetbox(
        loc="lower left",
        child=box,
        pad=0,
        frameon=False,
        bbox_to_anchor=(0.0, 1.0),
        bbox_transform=transform,
        borderpad=0,
    )
    anchored.set_zorder(30)
    ax.add_artist(anchored)


def format_axes(ax: plt.Axes, right_ax: plt.Axes | None = None) -> None:
    ax.grid(axis="y", color="0.82", linestyle=(0, (3, 3)), linewidth=0.55, zorder=0)
    for one in [ax, right_ax]:
        if one is None:
            continue
        one.set_facecolor("white")
        one.tick_params(labelsize=8.3, pad=2)
        for label in one.get_xticklabels() + one.get_yticklabels():
            label.set_fontproperties(TIMES_FP)
            label.set_fontsize(8.3)
        for spine in one.spines.values():
            spine.set_linewidth(0.8)
            spine.set_color("black")
            spine.set_zorder(20)


def set_year_axis(ax: plt.Axes, years: np.ndarray) -> None:
    ax.set_xlim(years.min() - 0.6, years.max() + 0.6)
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], fontproperties=TIMES_FP, fontsize=7.6)


BAR_GREY = "#BDBDBD"
BAR_BLUE = "#A9DFF1"
BAR_ORANGE = "#F4A261"
LINE_GREY = "#4D4D4D"
LINE_EXPOSURE_RATE = "#2166AC"
LINE_LOSS_RATE = "#B35806"


def panel_a(ax: plt.Axes, df: pd.DataFrame) -> None:
    years = df["year"].to_numpy()
    ax2 = ax.twinx()
    ax.bar(
        years,
        df["tc_event_count"],
        width=0.58,
        color=BAR_GREY,
        edgecolor="black",
        linewidth=0.75,
        label="事件数",
        zorder=3,
    )
    ax2.plot(
        years,
        df["affected_city_count"],
        color=LINE_GREY,
        linewidth=1.15,
        marker="s",
        markersize=4.2,
        markerfacecolor="white",
        markeredgewidth=0.9,
        label="受影响城市数",
        zorder=5,
    )
    set_year_axis(ax, years)
    ax.set_ylim(0, 15)
    ax2.set_ylim(0, 50)
    ax.yaxis.set_major_locator(MultipleLocator(3))
    ax2.yaxis.set_major_locator(MultipleLocator(10))
    ax.set_ylabel("事件数（个）", fontproperties=SONG, fontsize=9)
    ax2.set_ylabel("受影响城市数（个）", fontproperties=SONG, fontsize=9)
    ax.set_xlabel("年份", fontproperties=SONG, fontsize=9)
    add_panel_heading(ax, "a", [("热带气旋影响事件数与受影响城市数", SONG)])
    format_axes(ax, ax2)


def panel_b(ax: plt.Axes, df: pd.DataFrame) -> None:
    years = df["year"].to_numpy()
    ax2 = ax.twinx()
    ax.bar(
        years,
        df["pop65_exposed_10k"],
        width=0.56,
        color=BAR_BLUE,
        edgecolor="black",
        linewidth=0.7,
        label="暴露量",
        zorder=3,
    )
    ax2.plot(
        years,
        df["pop65_exposure_rate_percent"],
        color=LINE_EXPOSURE_RATE,
        linewidth=1.25,
        marker="s",
        markersize=3.8,
        markerfacecolor="white",
        markeredgewidth=0.85,
        label="暴露率",
        zorder=5,
    )
    set_year_axis(ax, years)
    ax.set_ylim(0, 2600)
    ax2.set_ylim(0, 85)
    ax.yaxis.set_major_locator(MultipleLocator(500))
    ax2.yaxis.set_major_locator(MultipleLocator(20))
    ax.set_ylabel("暴露量（万人）", fontproperties=SONG, fontsize=9)
    ax2.set_ylabel("暴露率（%）", fontproperties=SONG, fontsize=9)
    ax.set_xlabel("年份", fontproperties=SONG, fontsize=9)
    add_panel_heading(
        ax,
        "b",
        [("65", TIMES_FP), ("岁及以上人口暴露量与暴露率", SONG)],
    )
    format_axes(ax, ax2)


def panel_c(ax: plt.Axes, df: pd.DataFrame) -> None:
    years = df["year"].to_numpy()
    ax2 = ax.twinx()
    ax.bar(
        years,
        df["loss_100m_rmb_2020"],
        width=0.56,
        color=BAR_ORANGE,
        edgecolor="black",
        linewidth=0.7,
        label="损失量",
        zorder=3,
    )
    ax2.plot(
        years,
        df["loss_rate_percent"],
        color=LINE_LOSS_RATE,
        linewidth=1.25,
        marker="s",
        markersize=3.8,
        markerfacecolor="white",
        markeredgewidth=0.85,
        label="损失率",
        zorder=5,
    )
    set_year_axis(ax, years)
    ax.set_ylim(0, 6.25)
    ax2.set_ylim(0, 0.16)
    ax.yaxis.set_major_locator(MultipleLocator(1.5))
    ax2.yaxis.set_major_locator(FixedLocator([0.00, 0.05, 0.10, 0.15]))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}"))
    ax.set_ylabel("潜在直接损失（亿元）", fontproperties=SONG, fontsize=9)
    ax2.set_ylabel("损失率（%）", fontproperties=SONG, fontsize=9)
    ax.set_xlabel("年份", fontproperties=SONG, fontsize=9)
    add_panel_heading(ax, "c", [("综合医院固定资产潜在直接损失与损失率", SONG)])
    format_axes(ax, ax2)


def add_shared_legend(fig: plt.Figure) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=BAR_GREY, edgecolor="black", linewidth=0.7, label="影响事件数"),
        Line2D([0], [0], color=LINE_GREY, marker="s", markersize=4.0, markerfacecolor="white", markeredgecolor=LINE_GREY, linewidth=1.15, label="受影响城市数"),
        Patch(facecolor=BAR_BLUE, edgecolor="black", linewidth=0.7, label="老年人口暴露量"),
        Line2D([0], [0], color=LINE_EXPOSURE_RATE, marker="s", markersize=4.0, markerfacecolor="white", markeredgecolor=LINE_EXPOSURE_RATE, linewidth=1.15, label="暴露率"),
        Patch(facecolor=BAR_ORANGE, edgecolor="black", linewidth=0.7, label="综合医院固定资产潜在直接损失"),
        Line2D([0], [0], color=LINE_LOSS_RATE, marker="s", markersize=4.0, markerfacecolor="white", markeredgecolor=LINE_LOSS_RATE, linewidth=1.15, label="损失率"),
    ]
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.145),
        ncol=6,
        prop=SONG_SMALL,
        frameon=False,
        handlelength=1.7,
        columnspacing=1.15,
        handletextpad=0.55,
    )
    legend.set_zorder(40)


def plot(df: pd.DataFrame) -> None:
    configure_matplotlib()
    fig = plt.figure(figsize=(11.0, 3.45), dpi=600)
    grid = fig.add_gridspec(
        nrows=1,
        ncols=3,
        width_ratios=[1.0, 1.0, 1.0],
        left=0.055,
        right=0.975,
        bottom=0.315,
        top=0.815,
        wspace=0.300,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    panel_a(ax_a, df)
    panel_b(ax_b, df)
    panel_c(ax_c, df)
    add_shared_legend(fig)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(OUT_PDF, dpi=600, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def main() -> None:
    df = build_annual_data()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ANNUAL_SOURCE, OUT_DATA)
    plot(df)
    print(f"wrote_data={OUT_DATA}")
    print(f"wrote_png={OUT_PNG}")
    print(f"wrote_pdf={OUT_PDF}")


if __name__ == "__main__":
    main()
