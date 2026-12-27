"""Vector figures from the generated CSV files. No simulated data are embedded here."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import numpy as np

INK = "#182431"
STYLE = {"IEA": ("#165A99", "o"), "China": ("#BF481A", "s"), "Joint": ("#186854", "D")}
SETTINGS = {
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "pdf.fonttype": 42,
    "axes.labelsize": 8.6,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#81909C",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.55,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "legend.frameon": False,
}


def save(fig, root, name):
    fig.savefig(
        root / "figures" / (name + ".pdf"), metadata={"Creator": "Matplotlib", "CreationDate": None}
    )
    plt.close(fig)


def base(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D7DFE6", lw=0.48)
    ax.grid(axis="x", color="#E8EDF1", lw=0.36)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def style(player, shock=False):
    color, marker = STYLE[player]
    return dict(
        color=color,
        marker=marker,
        lw=1.28,
        ms=3.45 if shock else 2.85,
        mew=0.85 if shock else 0.5,
        mfc="white" if shock else color,
        ls=(0, (3, 1.9)) if shock else "-",
    )


def paths(root, name):
    with (root / "results" / (name + ".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))

    def data(case):
        return np.array(
            [
                [int(r[k]) for k in ["year", "IEA_normal", "China_normal", "IEA_shock", "China_shock"]]
                for r in rows
                if r["case"] == case
            ]
        )

    np.testing.assert_array_equal(data("IV"), data("V"))
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(469.57126 / 72, 382.5275 / 72))
    fig.subplots_adjust(left=0.112, right=0.97, bottom=0.199, top=0.933, wspace=0.115, hspace=0.276)
    panels = [
        ("I", "(a) I. Nash"),
        ("II", "(b) II. Stackelberg"),
        ("III", "(c) III. Stackelberg with commitment"),
        ("IV", "(d) IV and V. Cooperation"),
    ]
    for ax, (case, title) in zip(axes.flat, panels):
        base(ax)
        d = data(case)
        years = d[:, 0]
        ax.axvspan(2035, 2036, facecolor="#DDE1E5", edgecolor="none", zorder=0)
        for k, player in enumerate(["IEA", "China"]):
            ax.plot(years, d[:, k + 1], **style(player))
            mask = years >= 2035
            ax.plot(years[mask], d[mask, k + 3], **style(player, True))
        ax.set(
            xlim=(2025.7, 2046.3),
            ylim=(-35, 1500),
            xticks=np.arange(2026, 2047, 4),
            yticks=np.arange(0, 1501, 250),
        )
        ax.set_title(title, loc="left", pad=6)
    axes[0, 0].text(2035.5, 1450, "Disruption", ha="center", va="top", fontsize=7.1, color="#3C4753")
    fig.text(
        0.017, 0.562, "SPR size (million barrels)", va="center", ha="center", rotation=90, fontsize=9
    )
    fig.text(0.541, 0.126, "Year", ha="center", fontsize=8.7)
    handles = [
        Line2D([], [], **style(player, shock), label=player + suffix)
        for player in ["IEA", "China"]
        for shock, suffix in [(False, ", no disruption"), (True, ", disruption in 2035")]
    ]
    fig.legend(
        handles=handles,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.528, 0.005),
        columnspacing=2.3,
        handlelength=3.0,
        handletextpad=0.7,
        fontsize=8.1,
    )
    save(fig, root, name)


def target(root):
    d = np.genfromtxt(root / "results" / "fig3_target.csv", delimiter=",", names=True)
    t = d["target"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(469.61874 / 72, 194.16425 / 72))
    fig.subplots_adjust(left=0.098, right=0.967, bottom=0.265, top=0.878, wspace=0.305)
    for ax in [a, b]:
        base(ax)
        ax.set(xticks=[0, 400, 800, 1200, 1600], xlim=(-40, 1640))
        ax.set_xticks(np.arange(200, 1600, 400), minor=True)
        ax.tick_params(axis="x", labelsize=7.7)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    a.set_title("(a) Long-run average SPR size", loc="left", pad=7)
    b.set_title("(b) Change in discounted cost", loc="left", pad=7)
    a.set(ylabel="Million barrels", ylim=(0, 900), yticks=np.arange(0, 901, 150))
    b.set(ylabel="USD billion", ylim=(-3.6, 5.25), yticks=np.arange(-3, 6))
    b.axhline(0, color="#75808A", lw=0.7)
    for player in ["IEA", "China"]:
        a.plot(t, d[player + "_III"], **style(player))
        a.plot(t, d[player + "_II"], color=STYLE[player][0], ls=(0, (1, 1.4)), lw=1.2, zorder=1.9)
    for player in STYLE:
        b.plot(
            t,
            d["joint_change" if player == "Joint" else player + "_change"],
            label=player,
            **style(player),
        )
    handles = [Line2D([], [], label=player, **style(player)) for player in STYLE]
    handles.append(Line2D([], [], color=INK, ls=(0, (1, 1.4)), label="Case II in panel (a)"))
    fig.text(0.53, 0.113, "IEA SPR target (million barrels)", ha="center", fontsize=8.6)
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.525, -0.008),
        ncol=4,
        columnspacing=1.65,
        handlelength=2.2,
        fontsize=8.0,
    )
    save(fig, root, "fig3_target")


def draw(root):
    with plt.rc_context(SETTINGS):
        for name in ["fig1_paths", "fig2_paths_lowrisk"]:
            paths(root, name)
        target(root)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent)
