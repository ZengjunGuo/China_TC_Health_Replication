"""Plot exposure, hospital asset loss and physician supply for the 52 cities."""

import argparse
from pathlib import Path

import numpy as np

from tc_health import cities


def plot(period="historical"):
    """Draw the city comparison using the location quotients in the selected table."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.ticker import StrMethodFormatter

    df = cities(period)
    history = period == "historical"
    # Historical losses are stored as annual means. The paper plots ten-year totals.
    loss = df.hospital_loss_cny * (10 if history else 1) / 1e6
    scale = 300 if history else 30
    shades = LinearSegmentedColormap.from_list("support", ["#bd5279", "#f4ece6", "#b9c995"])
    shades.set_bad("#aaa9a9")
    norm = Normalize(0, 2, clip=True)
    font = findfont(FontProperties(family=["Times New Roman", "Liberation Serif", "DejaVu Serif"]))
    style = {"font.family": FontProperties(fname=font).get_name(), "font.size": 12,
             "axes.linewidth": .75, "axes.labelsize": 14, "xtick.direction": "in",
             "ytick.direction": "in", "axes.edgecolor": "#252125"}

    def sizes(values):
        # A small outline keeps zero-loss cities visible.
        return 18 + 350 * np.asarray(values) / scale

    with plt.rc_context(style):
        fig = plt.figure(figsize=(8.4, 6.6), facecolor="white")
        ax = fig.add_axes([.10, .19, .745, .765])
        ax.set(xlim=(-.055, 2.35), ylim=(-.1, 5 if history else 3.5),
               xlabel="Relative exposure of older adults (LQ)",
               ylabel="Relative hospital asset loss (LQ)")
        ax.set_xticks([0, .5, 1, 1.5, 2])
        ax.set_yticks(np.arange(6) if history else np.arange(0, 3.6, .5))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        for x0, x1, y0, y1, color in [
            (-.055, 1, 1, 5, "#f7fbfb"), (1, 2.35, 1, 5, "#fef9fa"),
            (-.055, 1, -.1, 1, "#fafafa"), (1, 2.35, -.1, 1, "#fdfcf8"),
        ]:
            ax.fill_between([x0, x1], y0, y1, color=color, linewidth=0, zorder=-2)
        ax.axvspan(.95, 1.05, color="#f0eff0", lw=0, zorder=-1)
        ax.axhspan(.95, 1.05, color="#f0eff0", lw=0, zorder=-1)
        ax.axhline(1, lw=.85, color="#8b8b8b", ls="--")
        ax.axvline(1, lw=.85, color="#8b8b8b", ls="--")
        high = df.loss_lq > ax.get_ylim()[1]
        axes = [(ax, df[~high])]
        if high.any():
            inset = ax.inset_axes([.077, .66, .29, .30])
            inset.set(xlim=(1.65, 2.36), ylim=(11.15, 12.75),
                      xticks=[1.75, 2.25], yticks=[11.5, 12.5])
            inset.tick_params(labelsize=11)
            inset.set_facecolor("#fef9fa")
            axes.append((inset, df[high]))
        for panel, group in axes:
            panel.grid(color="#dbdadd", lw=.55, ls=(0, (4, 4)))
            panel.set_axisbelow(True)
            bubbles = panel.scatter(group.exposure_lq, group.loss_lq,
                                    s=sizes(loss.loc[group.index]), c=group.support_lq,
                                    cmap=shades, norm=norm, edgecolors="#714853",
                                    linewidths=.55, plotnonfinite=True, zorder=3)
            # Use short labels where space permits. Never move the data points.
            if history:
                labels = {"Taizhou", "Quanzhou", "Zhanjiang", "Jiangmen", "Zhongshan",
                          "Xiamen", "Maoming", "Shenzhen", "Zhoushan", "Yangjiang",
                          "Shanwei", "Putian", "Shanghai", "Haikou", "Zhuhai"}
                for i, row in group[group.city.isin(labels)].iterrows():
                    side = -1 if row.city in {"Haikou", "Zhoushan"} else 1
                    dy = {"Zhanjiang": 10, "Putian": -3, "Shanghai": -8, "Shanwei": -2}.get(row.city, 0)
                    gap = float(np.sqrt(sizes(loss.loc[i]))) / 2 + 3
                    panel.annotate(row.city, (row.exposure_lq, row.loss_lq),
                                   xytext=(side * gap, dy), textcoords="offset points",
                                   ha="left" if side > 0 else "right", va="center", fontsize=11)
        colorbar = fig.colorbar(bubbles, cax=fig.add_axes([.878, .19, .025, .765]),
                                 ticks=[0, 1, 2])
        colorbar.ax.set_yticklabels(["0", "1", "≥2"])
        colorbar.set_label("Relative physician supply (LQ)", labelpad=8)
        title = "Cumulative potential direct loss" if history else "Expected annual direct loss"
        fig.text(.48, .048, title + " (million CNY)", ha="right", va="center", fontsize=12)
        amounts = [0, scale // 2, scale]
        markers = [ax.scatter([], [], s=sizes(n), facecolor="white",
                              edgecolor="#714853", lw=.65) for n in amounts]
        fig.legend(markers, [str(n) for n in amounts], loc="center left",
                   bbox_to_anchor=(.49, .048), ncol=3, frameon=False,
                   handlelength=1.5, handletextpad=.5, columnspacing=1.6, borderpad=0)
        return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city", nargs="?", help="Print a city comparison by name or code instead of drawing a chart")
    parser.add_argument("--period", default=None,
                        choices=["historical", "baseline", "midcentury"])
    parser.add_argument("--output", type=Path, default=Path("cities.svg"))
    args = parser.parse_args()
    if args.city:
        from tc_health import city

        try:
            rows = city(args.city)
        except KeyError as exc:
            parser.error(exc.args[0])
        if args.period:
            rows = rows.loc[rows.period == args.period]
        fields = ["city", "period", "exposed_65plus", "hospital_loss_cny", "physicians", "profile"]
        print(rows[fields].to_string(index=False, float_format="{:,.0f}".format))
        raise SystemExit(0)

    import matplotlib as mpl

    mpl.rcParams.update({"svg.fonttype": "path", "pdf.fonttype": 42,
                         "svg.hashsalt": "tc-health"})
    fig = plot(args.period or "historical")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    metadata = {"Date": None} if args.output.suffix == ".svg" else None
    fig.savefig(args.output, dpi=160, metadata=metadata)
    if args.output.suffix == ".svg":
        lines = args.output.read_text(encoding="utf-8").splitlines()
        args.output.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
