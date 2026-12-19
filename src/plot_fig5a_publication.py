import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path("output")
INPUT = OUT / "fig5a_combined_five_methods_95ci.xlsx"

# Load previously calculated results
summary = pd.read_excel(INPUT, sheet_name="yearly_summary")

# Original paper's legend order and exact colour mapping
styles = {
    "Proposed (with RL)": {
        "label": "Proposed (with RL)",
        "color": "#1F77B4"
    },
    "miniRNN": {
        "label": "miniRNN",
        "color": "#FF7F0E"
    },
    "SVR": {
        "label": "SVR",
        "color": "#2CA02C"
    },
    "Proposed (without RL)": {
        "label": "Proposed (w/o RL)",
        "color": "#D62728"
    },
    "Ground truth": {
        "label": "Ground Truth",
        "color": "#9467BD"
    }
}

# Publication typography
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.titlesize": 20,
    "axes.titleweight": "bold",
    "axes.labelsize": 19,
    "axes.labelweight": "bold",
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 12,
    "axes.linewidth": 1.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none"
})

fig, ax = plt.subplots(figsize=(12, 7.5))

years = summary["Years"].to_numpy(dtype=float)

for method, style in styles.items():

    mean = summary[f"{method}_mean"].to_numpy(dtype=float)
    lower = summary[f"{method}_ci_lower"].to_numpy(dtype=float)
    upper = summary[f"{method}_ci_upper"].to_numpy(dtype=float)

    ax.plot(
        years,
        mean,
        color=style["color"],
        linewidth=2.2,
        linestyle="-",
        marker="o",
        markersize=5.5,
        markeredgewidth=0,
        label=style["label"],
        zorder=3
    )

    ax.fill_between(
        years,
        lower,
        upper,
        color=style["color"],
        alpha=0.13,
        linewidth=0,
        zorder=2
    )

# Title and axis labels
ax.set_title(
    "Alzheimer's Disease Progression Forecast",
    pad=18
)

ax.set_xlabel("Years from baseline", labelpad=12)
ax.set_ylabel("Cognition Score", labelpad=12)

# Axes
ax.set_xlim(0, 10)
ax.set_xticks(np.arange(0, 11, 2))

ax.set_ylim(8.0, 10.3)
ax.set_yticks(np.arange(8.0, 10.31, 0.5))

# Subtle grid and clean background
ax.set_facecolor("white")
fig.patch.set_facecolor("white")

ax.grid(
    True,
    which="major",
    color="#D0D0D0",
    linewidth=0.8,
    alpha=0.75
)

ax.set_axisbelow(True)

# Legend
legend = ax.legend(
    title="Method",
    title_fontsize=13,
    loc="lower left",
    frameon=True,
    framealpha=0.94,
    facecolor="white",
    edgecolor="#CCCCCC",
    borderpad=0.8,
    handlelength=2.2,
    labelspacing=0.65
)

legend.get_title().set_fontweight("bold")

fig.tight_layout()

# Export publication formats
fig.savefig(
    OUT / "fig5a_final_publication.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    OUT / "fig5a_final_publication.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    OUT / "fig5a_final_publication.svg",
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

print("\nPublication figures saved:")
print(OUT / "fig5a_final_publication.png")
print(OUT / "fig5a_final_publication.pdf")
print(OUT / "fig5a_final_publication.svg")
