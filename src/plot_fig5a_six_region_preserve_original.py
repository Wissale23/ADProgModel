import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path("output")

# ---------------------------------------------------------
# 1. Load the ORIGINAL five-method yearly summary.
# Do not recompute or filter these reference trajectories.
# ---------------------------------------------------------

original_path = OUT / "fig5a_combined_five_methods_95ci.xlsx"
original = pd.read_excel(original_path, sheet_name="yearly_summary")

original_methods = [
    "Proposed (with RL)",
    "miniRNN",
    "SVR",
    "Proposed (without RL)",
    "Ground truth",
]

for method in original_methods:
    required = [
        f"{method}_mean",
        f"{method}_ci_lower",
        f"{method}_ci_upper",
    ]
    missing = [c for c in required if c not in original.columns]
    if missing:
        raise ValueError(f"Missing original summary columns: {missing}")

print("Loaded original five-method yearly summary.")
print("Original years:", original["Years"].tolist())

# ---------------------------------------------------------
# 2. Load six-region MRI-only five-fold OOF predictions.
# ---------------------------------------------------------

oof_path = (
    OUT / "six_region_modality_ablation_5fold"
    / "fivefold_oof_predictions.csv"
)

oof = pd.read_csv(oof_path)
oof = oof[oof["feature_set"] == "MRI_only"].copy()

if oof.empty:
    raise ValueError("No MRI_only OOF predictions found.")

required = [
    "RID", "elapsed_years", "MMSE_actual",
    "MMSE_prediction", "MMSE_persistence",
]
missing = [c for c in required if c not in oof.columns]
if missing:
    raise ValueError(f"Missing OOF columns: {missing}")

oof["RID"] = pd.to_numeric(oof["RID"], errors="raise").astype(int)
oof["elapsed_years"] = pd.to_numeric(
    oof["elapsed_years"], errors="raise"
)
oof["MMSE_actual"] = pd.to_numeric(
    oof["MMSE_actual"], errors="raise"
)
oof["MMSE_prediction"] = pd.to_numeric(
    oof["MMSE_prediction"], errors="raise"
)
oof["MMSE_persistence"] = pd.to_numeric(
    oof["MMSE_persistence"], errors="raise"
)

# Convert elapsed time after M24 to the original calendar-year axis.
calendar_year = 2.0 + oof["elapsed_years"]
nearest_year = np.rint(calendar_year)
deviation = np.abs(calendar_year - nearest_year)

if deviation.max() > 0.20:
    examples = calendar_year[deviation > 0.20].head(10).tolist()
    raise ValueError(
        "Some follow-up times are too far from annual visits. "
        f"Examples: {examples}"
    )

oof["Year_key"] = nearest_year.astype(int)

future = oof[[
    "RID", "Year_key", "MMSE_actual",
    "MMSE_prediction", "MMSE_persistence"
]].copy()

future = future.rename(columns={
    "MMSE_prediction": "Proposed (six-region MRI)"
})

# ---------------------------------------------------------
# 3. Add the observed M24 baseline as the initial point.
# This is an initial condition, not a forecast.
# ---------------------------------------------------------

initial = (
    future.sort_values(["RID", "Year_key"])
    .groupby("RID", as_index=False)
    .first()[["RID", "MMSE_persistence"]]
)

initial = initial.rename(columns={
    "MMSE_persistence": "MMSE_actual"
})
initial["Year_key"] = 2
initial["Proposed (six-region MRI)"] = initial["MMSE_actual"]

proposed = pd.concat([
    future[[
        "RID", "Year_key", "MMSE_actual",
        "Proposed (six-region MRI)"
    ]],
    initial[[
        "RID", "Year_key", "MMSE_actual",
        "Proposed (six-region MRI)"
    ]]
], ignore_index=True)

if proposed.duplicated(["RID", "Year_key"]).any():
    raise ValueError(
        "Duplicate participant-year observations in six-region data. "
        "Inspect visit timing before plotting."
    )

# ---------------------------------------------------------
# 4. Calculate six-region yearly mean and 95% CI.
# Use the SAME formula as the original five methods.
# ---------------------------------------------------------

six_rows = []

for year, group in proposed.groupby("Year_key"):
    values = group["Proposed (six-region MRI)"].dropna()
    n = len(values)
    mean = values.mean()
    sd = values.std(ddof=1) if n > 1 else np.nan
    sem = sd / np.sqrt(n) if n > 1 else np.nan
    margin = 1.96 * sem if n > 1 else np.nan

    six_rows.append({
        "Years": year,
        "Proposed (six-region MRI)_mean": mean,
        "Proposed (six-region MRI)_sd": sd,
        "Proposed (six-region MRI)_n": n,
        "Proposed (six-region MRI)_ci_lower": mean - margin,
        "Proposed (six-region MRI)_ci_upper": mean + margin,
    })

six_summary = pd.DataFrame(six_rows).sort_values("Years")

print("\nSIX-REGION MRI YEARLY COVERAGE")
print(
    six_summary[
        ["Years", "Proposed (six-region MRI)_n"]
    ].to_string(index=False)
)

# ---------------------------------------------------------
# 5. Publication plotting style.
# Original five methods retain their original summary values.
# ---------------------------------------------------------

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.titlesize": 20,
    "axes.titleweight": "bold",
    "axes.labelsize": 19,
    "axes.labelweight": "bold",
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 11,
    "axes.linewidth": 1.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

styles = {
    "Proposed (with RL)": {
        "label": "Proposed (with RL)",
        "color": "#1F77B4",
    },
    "miniRNN": {
        "label": "miniRNN",
        "color": "#FF7F0E",
    },
    "SVR": {
        "label": "SVR",
        "color": "#2CA02C",
    },
    "Proposed (without RL)": {
        "label": "Proposed (w/o RL)",
        "color": "#D62728",
    },
    "Ground truth": {
        "label": "Ground Truth",
        "color": "#9467BD",
    },
}

fig, ax = plt.subplots(figsize=(12, 7.5))

# Plot the original five methods directly from their saved summary.
for method, style in styles.items():
    years = original["Years"].to_numpy(dtype=float)
    mean = original[f"{method}_mean"].to_numpy(dtype=float)
    lower = original[f"{method}_ci_lower"].to_numpy(dtype=float)
    upper = original[f"{method}_ci_upper"].to_numpy(dtype=float)

    ax.plot(
        years, mean,
        color=style["color"],
        linewidth=2.2,
        linestyle="-",
        marker="o",
        markersize=5.5,
        markeredgewidth=0,
        label=style["label"],
        zorder=3,
    )

    ax.fill_between(
        years, lower, upper,
        color=style["color"],
        alpha=0.13,
        linewidth=0,
        zorder=2,
    )

# Add the six-region MRI model as a separate sixth series.
six_label = "Proposed (six-region MRI)"
six_color = "#17BECF"

years = six_summary["Years"].to_numpy(dtype=float)
mean = six_summary[f"{six_label}_mean"].to_numpy(dtype=float)
lower = six_summary[f"{six_label}_ci_lower"].to_numpy(dtype=float)
upper = six_summary[f"{six_label}_ci_upper"].to_numpy(dtype=float)

ax.plot(
    years, mean,
    color=six_color,
    linewidth=2.5,
    linestyle="--",
    marker="D",
    markersize=5.5,
    markeredgewidth=0,
    label=six_label,
    zorder=4,
)

ax.fill_between(
    years, lower, upper,
    color=six_color,
    alpha=0.13,
    linewidth=0,
    zorder=2,
)

# ---------------------------------------------------------
# 6. Original publication axes and formatting.
# ---------------------------------------------------------

ax.set_title(
    "Alzheimer's Disease Progression Forecast",
    pad=18,
)
ax.set_xlabel("Years from baseline", labelpad=12)
ax.set_ylabel("Cognition Score", labelpad=12)

ax.set_xlim(0, 10)
ax.set_xticks(np.arange(0, 11, 2))
ax.set_ylim(8.0, 10.3)
ax.set_yticks(np.arange(8.0, 10.31, 0.5))

ax.set_facecolor("white")
fig.patch.set_facecolor("white")

ax.grid(
    True,
    which="major",
    color="#D0D0D0",
    linewidth=0.8,
    alpha=0.75,
)
ax.set_axisbelow(True)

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
    labelspacing=0.65,
)
legend.get_title().set_fontweight("bold")

fig.tight_layout()

# ---------------------------------------------------------
# 7. Save separately. Do NOT overwrite original figure.
# ---------------------------------------------------------

png_path = OUT / "fig5a_final_publication_with_six_region_MRI.png"
pdf_path = OUT / "fig5a_final_publication_with_six_region_MRI.pdf"
svg_path = OUT / "fig5a_final_publication_with_six_region_MRI.svg"
xlsx_path = OUT / "fig5a_six_region_overlay_summary.xlsx"

fig.savefig(
    png_path, dpi=600, bbox_inches="tight", facecolor="white"
)
fig.savefig(
    pdf_path, bbox_inches="tight", facecolor="white"
)
fig.savefig(
    svg_path, bbox_inches="tight", facecolor="white"
)

with pd.ExcelWriter(xlsx_path) as writer:
    original.to_excel(
        writer, sheet_name="original_five_methods", index=False
    )
    six_summary.to_excel(
        writer, sheet_name="six_region_MRI", index=False
    )

print("\nSUCCESS")
print("Original five curves reused without recalculation.")
print("New six-region MRI curve added.")
print("Original fig5a_final_publication.png was not overwritten.")
print("Saved:")
print(png_path)
print(pdf_path)
print(svg_path)
print(xlsx_path)

plt.show()
