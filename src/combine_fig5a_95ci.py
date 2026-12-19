import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path("output")
OUT.mkdir(exist_ok=True)

# Load the existing RL results and ground truth
rl = pd.read_excel(
    OUT / "fig5a_rl_fivefold_seedavg.xlsx",
    sheet_name="participant_predictions"
)

data = rl[["RID", "Years", "cogsc", "cogsc_rl"]].copy()
data = data.rename(columns={
    "cogsc": "Ground truth",
    "cogsc_rl": "Proposed (with RL)"
})

# Load the other three methods, preserving existing results
for method, filename, column in [
    ("Proposed (without RL)", "without_rl_fold{}.xlsx", "without_rl_pred"),
    ("SVR", "svr_fold{}.xlsx", "svr_pred"),
    ("miniRNN", "minirnn_fold{}.xlsx", "minirnn_pred"),
]:
    frames = []

    for fold in range(5):
        df = pd.read_excel(OUT / filename.format(fold))
        frames.append(df[["RID", "Years", column]])

    predictions = pd.concat(frames, ignore_index=True)

    data = data.merge(
        predictions,
        on=["RID", "Years"],
        how="left",
        validate="one_to_one"
    )

    data = data.rename(columns={column: method})

methods = [
    "Ground truth",
    "Proposed (with RL)",
    "Proposed (without RL)",
    "SVR",
    "miniRNN"
]

# Calculate yearly mean and 95% confidence intervals
summary_rows = []

for year in sorted(data["Years"].dropna().unique()):
    row = {"Years": year}

    for method in methods:
        values = data.loc[
            data["Years"] == year, method
        ].dropna()

        n = len(values)
        mean = values.mean()
        sd = values.std(ddof=1) if n > 1 else np.nan
        sem = sd / np.sqrt(n) if n > 1 else np.nan
        margin = 1.96 * sem if n > 1 else np.nan

        row[f"{method}_mean"] = mean
        row[f"{method}_sd"] = sd
        row[f"{method}_n"] = n
        row[f"{method}_ci_lower"] = mean - margin
        row[f"{method}_ci_upper"] = mean + margin

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

# Save combined predictions and yearly statistics
with pd.ExcelWriter(
    OUT / "fig5a_combined_five_methods_95ci.xlsx"
) as writer:
    data.to_excel(writer, sheet_name="participant_predictions", index=False)
    summary.to_excel(writer, sheet_name="yearly_summary", index=False)

# Figure styling
styles = {
    "Ground truth": {
        "color": "tab:blue", "marker": "o",
        "linestyle": "-", "linewidth": 2.5
    },
    "Proposed (with RL)": {
        "color": "darkorange", "marker": "s",
        "linestyle": "-", "linewidth": 2.5
    },
    "Proposed (without RL)": {
        "color": "tab:green", "marker": "^",
        "linestyle": "--", "linewidth": 2.5
    },
    "SVR": {
        "color": "tab:red", "marker": "D",
        "linestyle": "-.", "linewidth": 2.5
    },
    "miniRNN": {
        "color": "tab:purple", "marker": "v",
        "linestyle": ":", "linewidth": 2.8
    }
}

fig, ax = plt.subplots(figsize=(12, 7))

for method in methods:
    style = styles[method]
    mean = summary[f"{method}_mean"].to_numpy(dtype=float)
    lower = summary[f"{method}_ci_lower"].to_numpy(dtype=float)
    upper = summary[f"{method}_ci_upper"].to_numpy(dtype=float)
    years = summary["Years"].to_numpy(dtype=float)

    ax.plot(
        years, mean,
        label=method,
        color=style["color"],
        marker=style["marker"],
        linestyle=style["linestyle"],
        linewidth=style["linewidth"],
        markersize=7
    )

    ax.fill_between(
        years, lower, upper,
        color=style["color"],
        alpha=0.10,
        linewidth=0
    )

ax.set_title("Alzheimer's Disease Progression Forecast", fontsize=17)
ax.set_xlabel("Years", fontsize=13)
ax.set_ylabel("Cognition score", fontsize=13)
ax.set_xticks(range(11))
ax.set_xlim(0, 10)
ax.set_ylim(8.0, 10.3)
ax.grid(alpha=0.22)
ax.legend(loc="lower left", framealpha=0.9, fontsize=11)

fig.tight_layout()

fig.savefig(
    OUT / "fig5a_combined_five_methods_95ci.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nYEARLY MEANS AND SAMPLE SIZES")
for _, row in summary.iterrows():
    print(f"\nYear {int(row['Years'])}")
    for method in methods:
        print(
            f"  {method:25s} "
            f"mean={row[f'{method}_mean']:.4f} "
            f"n={int(row[f'{method}_n'])}"
        )

print("\nSaved:")
print(OUT / "fig5a_combined_five_methods_95ci.png")
print(OUT / "fig5a_combined_five_methods_95ci.xlsx")
