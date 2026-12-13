"""Plot each city's share of exposure, potential hospital losses and physicians."""

import argparse
from pathlib import Path

import numpy as np

from tc_health import cities


def plot(period="historical"):
    import matplotlib.pyplot as plt
    sample = cities(period)
    selected = sample[sample.profile == "compound"].sort_values("loss_share", ascending=False)
    n = len(selected)
    ink = "#132D40"
    muted = "#4D6472"
    series = [
        ("exposure_share", "Exposure at age 65+", "#097D7A"),
        ("loss_share", "Potential asset losses", "#C7532F"),
        ("physician_share", "Hospital physicians", "#365B98"),
    ]
    years = {"historical": "2015–2024", "baseline": "Baseline", "midcentury": "Midcentury"}
    fig = plt.figure(figsize=(12, 2.35 + 0.345 * n), facecolor="white")
    height = fig.get_figheight()
    def label(x, y, text, size, **kw):
        fig.text(x, 1 - y / height, text, fontsize=size, va="center", **kw)

    label(.033, .31, f"Cyclone exposure and hospital resources in {n} coastal cities",
          18, weight="bold", color=ink)
    label(.033, .66, f"{years[period]}    /    Shares of the 52-city total    /    "
          "Each column uses the same scale", 11, color=muted)
    scale = selected[[s[0] for s in series]].max().max() * 100
    y = np.arange(n)
    for i, (key, title, colour) in enumerate(series):
        x = .174 + .276 * i
        values = selected[key].to_numpy() * 100
        label(x, 1.15, f"{values.sum():.1f}%", 21, weight="bold", color=colour)
        label(x, 1.5, title, 11.5, weight="bold", color=ink)
        ax = fig.add_axes([x, .53 / height, .242, .345 * n / height])
        ax.set_xlim(0, scale * 1.28)
        ax.set_ylim(n - .5, -.5)
        ax.axis("off")
        ax.barh(y, [scale] * n, color="#EFF3F5", height=.42)
        ax.barh(y, values, color=colour, height=.42)
        for j, value in enumerate(values):
            ax.text(scale * 1.27, j, f"{value:.1f}%", ha="right", va="center",
                    color=ink, fontsize=10)
            if i == 0:
                ax.text(-.58 * scale * 1.28, j, selected.iloc[j].city,
                        va="center", fontsize=11, color=ink, clip_on=False)
    label(.033, height - .24,
          "Cities with above-average exposure and loss rates and a low physician share relative to exposure.",
          10, color=muted)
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

    mpl.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path",
                         "svg.hashsalt": "tc-health"})
    fig = plot(args.period or "historical")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    metadata = {"Date": None} if args.output.suffix == ".svg" else None
    fig.savefig(args.output, dpi=160, metadata=metadata)
    if args.output.suffix == ".svg":
        lines = args.output.read_text(encoding="utf-8").splitlines()
        args.output.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
