from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

out = Path("output")
out.mkdir(exist_ok=True)

# ---------------------------------------------------------
# Load original reference methods
# ---------------------------------------------------------
rl_file = out / "fig5a_rl_fivefold_seedavg.xlsx"
rl = pd.read_excel(rl_file, sheet_name="participant_predictions")

rl = rl[["RID", "Years", "cogsc_rl", "cogsc"]].copy()
rl = rl.rename(columns={
    "cogsc_rl": "Proposed (with RL)",
    "cogsc": "Ground truth",
})

def add_year_key(df):
    df = df.copy()
    df["RID"] = pd.to_numeric(df["RID"], errors="raise").astype(int)
    df["Year_key"] = pd.to_numeric(
        df["Years"], errors="raise"
    ).round(3)
    return df

rl = add_year_key(rl)
rl = rl.drop(columns=["Years"])  # Use the common Year_key for merging and plotting.


def load_folds(prefix, prediction_column, method_name):
    frames = []

    for fold in range(5):
        filename = out / f"{prefix}_fold{fold}.xlsx"

        if not filename.exists():
            raise FileNotFoundError(filename)

        df = pd.read_excel(filename)
        df = df[["RID", "Years", prediction_column]].copy()
        df = df.rename(columns={prediction_column: method_name})
        df = add_year_key(df)

        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    if combined.duplicated(["RID", "Year_key"]).any():
        raise ValueError(
            f"Duplicate participant-year records in {method_name}"
        )

    print(
        f"{method_name}: {combined['RID'].nunique()} participants, "
        f"{len(combined)} records"
    )
    return combined[["RID", "Year_key", method_name]]


without_rl = load_folds(
    "without_rl", "without_rl_pred", "Proposed (without RL)"
)
svr = load_folds("svr", "svr_pred", "SVR")
minirnn = load_folds("minirnn", "minirnn_pred", "miniRNN")

if rl.duplicated(["RID", "Year_key"]).any():
    raise ValueError("Duplicate participant-year records in RL results")

# ---------------------------------------------------------
# Load six-region MRI-only out-of-fold predictions
# ---------------------------------------------------------
oof_path = (
    out / "six_region_modality_ablation_5fold"
    / "fivefold_oof_predictions.csv"
)

oof = pd.read_csv(oof_path)
oof = oof[oof["feature_set"] == "MRI_only"].copy()

if oof.empty:
    raise ValueError("No MRI-only out-of-fold predictions found")

oof["RID"] = pd.to_numeric(
    oof["RID"], errors="raise"
).astype(int)

# The six-region model starts at M24, corresponding to Year 2.
# Convert elapsed time after M24 into the original calendar-year axis.
calendar_year = 2.0 + pd.to_numeric(
    oof["elapsed_years"], errors="raise"
)

nearest_year = np.rint(calendar_year)
deviation = np.abs(calendar_year - nearest_year)

if deviation.max() > 0.20:
    examples = calendar_year[deviation > 0.20].head(10).tolist()
    raise ValueError(
        "Some follow-up times are too far from annual visits to "
        f"place on the original Figure 5(a) axis. Examples: {examples}"
    )

oof["Year_key"] = nearest_year.astype(int)

future = oof[[
    "RID", "Year_key", "MMSE_actual",
    "MMSE_prediction", "MMSE_persistence"
]].copy()

future = future.rename(columns={
    "MMSE_prediction": "Proposed (six-region MRI)",
})

# Add the observed M24 value as the model's initial point at Year 2.
# This is an initial condition, not a future prediction.
initial = (
    future.groupby("RID", as_index=False)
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
        "Multiple six-region observations fall in the same annual bin. "
        "Inspect the visit timing before plotting."
    )

# ---------------------------------------------------------
# Match participants and participant-year observations
# ---------------------------------------------------------
method_frames = [
    rl[["RID", "Year_key"]],
    without_rl[["RID", "Year_key"]],
    svr[["RID", "Year_key"]],
    minirnn[["RID", "Year_key"]],
    proposed[["RID", "Year_key"]],
]

common_rids = set(method_frames[0]["RID"].unique())
for frame in method_frames[1:]:
    common_rids &= set(frame["RID"].unique())

print("\nCommon participants across all methods:", len(common_rids))

if len(common_rids) < 30:
    raise ValueError(
        "Too few participants overlap between the six-region "
        "test cohort and the original reference results."
    )

def keep_common(df):
    return df[df["RID"].isin(common_rids)].copy()

rl = keep_common(rl)
without_rl = keep_common(without_rl)
svr = keep_common(svr)
minirnn = keep_common(minirnn)
proposed = keep_common(proposed)

# Join the original methods on identical participant-year records.
merged = rl.merge(
    without_rl, on=["RID", "Year_key"], how="inner",
    validate="one_to_one"
)
merged = merged.merge(
    svr, on=["RID", "Year_key"], how="inner",
    validate="one_to_one"
)
merged = merged.merge(
    minirnn, on=["RID", "Year_key"], how="inner",
    validate="one_to_one"
)
merged = merged.merge(
    proposed, on=["RID", "Year_key"], how="inner",
    validate="one_to_one"
)

if merged.empty:
    raise ValueError(
        "No matched participant-year observations across all methods. "
        "Check the Year 2 landmark alignment."
    )

# Confirm that both sources use the same observed MMSE values.
ground_truth_difference = np.abs(
    merged["Ground truth"] - merged["MMSE_actual"]
)
max_gt_difference = ground_truth_difference.max()

print("Matched participant-year observations:", len(merged))
print("Participants represented:", merged["RID"].nunique())
print("Maximum ground-truth discrepancy:", max_gt_difference)

if max_gt_difference > 0.02:
    raise ValueError(
        "The original and six-region data have materially different "
        "ground-truth MMSE values. Do not combine these trajectories "
        "until the score scales and visit alignment are reconciled."
    )

# Use the six-region test-set actual MMSE as common ground truth.
merged["Ground truth"] = merged["MMSE_actual"]
merged = merged.rename(columns={"Year_key": "Years"})

methods = [
    "Ground truth",
    "Proposed (with RL)",
    "Proposed (without RL)",
    "SVR",
    "miniRNN",
    "Proposed (six-region MRI)",
]

print("\nYEARLY COVERAGE")
print(
    merged.groupby("Years")
    .agg(
        participants=("RID", "nunique"),
        observations=("RID", "size"),
    )
    .to_string()
)

# ---------------------------------------------------------
# Yearly mean and SD
# ---------------------------------------------------------
summary = merged.groupby("Years")[methods].agg(
    ["mean", "std", "count"]
)

summary.columns = [
    f"{method}_{stat}" for method, stat in summary.columns
]
summary = summary.reset_index()

print("\nYEARLY MEAN PREDICTIONS")
for _, row in summary.iterrows():
    year = int(row["Years"])
    print(f"\nYear {year}")

    for method in methods:
        mean = row[f"{method}_mean"]
        sd = row[f"{method}_std"]
        count = int(row[f"{method}_count"])

        print(
            f"  {method}: mean={mean:.4f}, "
            f"SD={sd:.4f}, n={count}"
        )

# ---------------------------------------------------------
# Save workbook
# ---------------------------------------------------------
xlsx_path = out / "fig5a_six_region_MRI_comparison.xlsx"

metadata = pd.DataFrame({
    "item": [
        "Common participants",
        "Matched participant-year records",
        "Maximum ground-truth discrepancy",
        "Six-region prediction origin",
        "Reference model prediction origin",
        "Six-region feature set",
    ],
    "value": [
        merged["RID"].nunique(),
        len(merged),
        max_gt_difference,
        "M24 landmark (Year 2)",
        "Original baseline (Year 0)",
        "MRI-only six-region model",
    ],
})

with pd.ExcelWriter(xlsx_path) as writer:
    merged.to_excel(
        writer, sheet_name="participant_predictions", index=False
    )
    summary.to_excel(
        writer, sheet_name="mean_trajectory", index=False
    )
    metadata.to_excel(
        writer, sheet_name="metadata", index=False
    )

# ---------------------------------------------------------
# Plot Figure 5(a)-style mean trajectories and SD
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6))

styles = {
    "Ground truth": {"marker": "o", "linestyle": "-"},
    "Proposed (with RL)": {"marker": "s", "linestyle": "-"},
    "Proposed (without RL)": {"marker": "^", "linestyle": "--"},
    "SVR": {"marker": "D", "linestyle": "-."},
    "miniRNN": {"marker": "v", "linestyle": ":"},
    "Proposed (six-region MRI)": {"marker": "P", "linestyle": "-"},
}

for method in methods:
    x = summary["Years"].to_numpy()
    mean = summary[f"{method}_mean"].to_numpy()
    sd = summary[f"{method}_std"].to_numpy()

    line, = ax.plot(
        x,
        mean,
        label=method,
        linewidth=2.2 if method == "Proposed (six-region MRI)" else 1.8,
        markersize=6 if method == "Proposed (six-region MRI)" else 5,
        **styles[method]
    )

    ax.fill_between(
        x,
        mean - sd,
        mean + sd,
        color=line.get_color(),
        alpha=0.15
    )

ax.set_xlim(2, 10)
ax.set_ylim(8, 10.3)
ax.set_xticks(range(2, 11))
ax.set_yticks(np.arange(8, 10.31, 0.2))
ax.set_xlabel("Years from original ADNI baseline")
ax.set_ylabel("Cognition score")
ax.set_title("Alzheimer's Disease Progression Forecast")

ax.text(
    0.02, 0.025,
    "Six-region model initialised at M24 (Year 2); "
    "reference models retain Year-0 origin.",
    transform=ax.transAxes,
    fontsize=8,
    verticalalignment="bottom",
)

ax.legend(fontsize=8)
ax.grid(True, alpha=0.25)
fig.tight_layout()

png_path = out / "fig5a_six_region_MRI_comparison.png"
fig.savefig(png_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("\nSUCCESS")
print("Excel:", xlsx_path.resolve())
print("Figure:", png_path.resolve())
