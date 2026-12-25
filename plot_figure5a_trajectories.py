import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 1. Locate the five held-out prediction files for each model
# ------------------------------------------------------------

patterns = {
    "Six-region predictive":
        "output/six_region_scaled_graph_predictive_1k_split*_seed1/six_region_test_predictions.csv",

    "Six-region original reward":
        "output/six_region_scaled_graph_original_reward_lambda1.0_split*_seed1/six_region_test_predictions.csv",

    "Two-region predictive":
        "output/two_region_m24_predictive_matched_1k_split*_seed1/*test_predictions.csv",
}


def canonical_rid(value):
    """Standardise participant identifiers across CSV files."""
    if pd.isna(value):
        return None
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return str(value)


def load_model(label, pattern, model_type):
    files = sorted(glob.glob(pattern))

    if len(files) != 5:
        raise RuntimeError(
            f"{label}: expected five fold files, found {len(files)}"
        )

    frames = []

    for file in files:
        fold_match = re.search(r"split(\d+)", file)
        if not fold_match:
            raise RuntimeError(f"Cannot identify fold in {file}")

        fold = int(fold_match.group(1))
        if fold not in range(5):
            raise RuntimeError(f"Unexpected fold {fold}: {file}")

        df = pd.read_csv(file)

        if model_type == "six":
            required = ["RID", "Years", "MMSE_actual", "MMSE_RL"]
            missing = set(required) - set(df.columns)
            if missing:
                raise RuntimeError(
                    f"Missing columns in {file}: {missing}"
                )

            df = df[required].rename(columns={
                "Years": "year",
                "MMSE_actual": "actual",
                "MMSE_RL": "prediction",
            })

        else:
            required = [
                "RID", "followup_year",
                "target_MMSE", "predicted_MMSE"
            ]
            missing = set(required) - set(df.columns)
            if missing:
                raise RuntimeError(
                    f"Missing columns in {file}: {missing}"
                )

            df = df[required].rename(columns={
                "followup_year": "year",
                "target_MMSE": "actual",
                "predicted_MMSE": "prediction",
            })

        df["fold"] = fold
        df["RID"] = df["RID"].map(canonical_rid)
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        df["actual"] = pd.to_numeric(df["actual"], errors="coerce")
        df["prediction"] = pd.to_numeric(
            df["prediction"], errors="coerce"
        )

        df = df.dropna(
            subset=["RID", "year", "actual", "prediction"]
        ).copy()

        df["year"] = df["year"].round(6)

        if df.duplicated(["RID", "year"]).any():
            raise RuntimeError(
                f"Duplicate participant-year records in {file}"
            )

        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    if combined["fold"].nunique() != 5:
        raise RuntimeError(f"{label}: not all five folds represented")

    # Participants may have multiple follow-up visits within a fold.
    # Only flag participants assigned to more than one test fold.
    folds_per_participant = combined.groupby("RID")["fold"].nunique()
    repeated_folds = folds_per_participant[folds_per_participant > 1]

    if not repeated_folds.empty:
        raise RuntimeError(
            f"{label}: {len(repeated_folds)} participants "
            "appear in multiple test folds."
        )

    print(
        f"{label}: {len(combined)} observations, "
        f"{combined['RID'].nunique()} test participants"
    )

    return combined


models = {
    "Six-region predictive": load_model(
        "Six-region predictive", patterns["Six-region predictive"], "six"
    ),
    "Six-region original reward": load_model(
        "Six-region original reward",
        patterns["Six-region original reward"], "six"
    ),
    "Two-region predictive": load_model(
        "Two-region predictive", patterns["Two-region predictive"], "two"
    ),
}


# ------------------------------------------------------------
# 2. Match participants and clinical visits across all models
# ------------------------------------------------------------

key_sets = [
    set(zip(df["RID"], df["year"]))
    for df in models.values()
]

common_keys = set.intersection(*key_sets)

if not common_keys:
    raise RuntimeError("No common test participant-visits were found.")

print("\nMatched test participant-visits:", len(common_keys))

common_ids = set(rid for rid, year in common_keys)
print("Matched test participants:", len(common_ids))

matched = {}

for label, df in models.items():
    subset = df[
        df.apply(
            lambda row: (row["RID"], row["year"]) in common_keys,
            axis=1
        )
    ].copy()

    matched[label] = subset


# Check that observed MMSE is consistent between all datasets.
reference = matched["Six-region predictive"][
    ["RID", "year", "actual"]
].rename(columns={"actual": "actual_reference"})

for label, df in matched.items():
    check = reference.merge(
        df[["RID", "year", "actual"]],
        on=["RID", "year"],
        validate="one_to_one"
    )

    difference = np.max(
        np.abs(
            check["actual_reference"].to_numpy()
            - check["actual"].to_numpy()
        )
    )

    if difference > 1e-5:
        raise RuntimeError(
            f"Observed MMSE differs between models for {label}: "
            f"maximum difference = {difference}"
        )

print("Ground-truth MMSE consistency check passed.")


# Combine aligned predictions into one table.
combined = reference.rename(
    columns={"actual_reference": "Ground truth"}
)

column_names = {
    "Six-region predictive": "Six-region predictive",
    "Six-region original reward": "Six-region original reward",
    "Two-region predictive": "Two-region predictive",
}

for label, df in matched.items():
    pred = df[["RID", "year", "prediction"]].rename(
        columns={"prediction": column_names[label]}
    )

    combined = combined.merge(
        pred,
        on=["RID", "year"],
        validate="one_to_one"
    )

# ADNI Year 2 corresponds to M24.
combined["years_since_M24"] = combined["year"] - 2.0

combined = combined.sort_values(
    ["RID", "years_since_M24"]
).reset_index(drop=True)


# ------------------------------------------------------------
# 3. Calculate mean trajectories and participant-bootstrap CIs
# ------------------------------------------------------------

series = [
    "Ground truth",
    "Six-region predictive",
    "Six-region original reward",
    "Two-region predictive",
]

timepoints = np.array(
    sorted(combined["years_since_M24"].unique())
)

participant_ids = sorted(combined["RID"].unique())

# Each participant is one bootstrap sampling unit.
bootstrap_replicates = 2000
rng = np.random.RandomState(42)

bootstrap_indices = rng.randint(
    0,
    len(participant_ids),
    size=(bootstrap_replicates, len(participant_ids))
)

summary = pd.DataFrame({
    "years_since_M24": timepoints
})

for name in series:
    matrix = combined.pivot(
        index="RID",
        columns="years_since_M24",
        values=name
    ).reindex(
        index=participant_ids,
        columns=timepoints
    ).to_numpy(dtype=float)

    mean = np.nanmean(matrix, axis=0)
    n = np.sum(np.isfinite(matrix), axis=0)

    bootstrap_means = np.full(
        (bootstrap_replicates, len(timepoints)), np.nan
    )

    for b, indices in enumerate(bootstrap_indices):
        sample = matrix[indices, :]
        valid_counts = np.sum(np.isfinite(sample), axis=0)
        sums = np.nansum(sample, axis=0)

        bootstrap_means[b, :] = np.divide(
            sums,
            valid_counts,
            out=np.full(len(timepoints), np.nan),
            where=valid_counts > 0
        )

    lower = np.nanpercentile(bootstrap_means, 2.5, axis=0)
    upper = np.nanpercentile(bootstrap_means, 97.5, axis=0)

    summary[name + "_mean"] = mean
    summary[name + "_CI_lower"] = lower
    summary[name + "_CI_upper"] = upper
    summary[name + "_n"] = n


# ------------------------------------------------------------
# 4. Generate publication-style Figure 5A
# ------------------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(9, 5.8))

styles = {
    "Ground truth": {
        "linestyle": "-",
        "marker": "o",
        "linewidth": 2.8,
    },
    "Six-region predictive": {
        "linestyle": "--",
        "marker": "s",
        "linewidth": 2.2,
    },
    "Six-region original reward": {
        "linestyle": "-.",
        "marker": "^",
        "linewidth": 2.2,
    },
    "Two-region predictive": {
        "linestyle": ":",
        "marker": "D",
        "linewidth": 2.2,
    },
}

for name in series:
    style = styles[name]

    line, = ax.plot(
        timepoints,
        summary[name + "_mean"],
        label=name,
        linestyle=style["linestyle"],
        marker=style["marker"],
        linewidth=style["linewidth"],
        markersize=5,
    )

    ax.fill_between(
        timepoints,
        summary[name + "_CI_lower"],
        summary[name + "_CI_upper"],
        color=line.get_color(),
        alpha=0.13,
        linewidth=0,
    )

ax.set_xlabel("Years since M24 baseline")
ax.set_ylabel("Normalised MMSE")
ax.set_title(
    "Longitudinal cognitive trajectories across held-out test participants",
    pad=12
)

ax.set_xticks(timepoints)
ax.set_xlim(timepoints.min() - 0.25, timepoints.max() + 0.25)

# Focus the y-axis on the MMSE range 8–10.
ax.set_ylim(8, 10)
ax.set_yticks(np.arange(8, 10.01, 0.25))

ax.grid(axis="y", alpha=0.25, linewidth=0.7)
ax.legend(frameon=False, loc="best")

counts = [
    f"{int(summary['Ground truth_n'].iloc[i])}"
    for i in range(len(timepoints))
]

count_text = "Participants per follow-up year: " + "; ".join(
    f"{timepoints[i]:g} y: n={counts[i]}"
    for i in range(len(timepoints))
)

fig.text(
    0.5, 0.025,
    "Lines show mean MMSE; shaded bands show 95% participant-bootstrap CIs.\n"
    + count_text
    + "\nM24 baseline itself is not included: prediction files contain follow-up visits only.",
    ha="center",
    va="bottom",
    fontsize=8,
)

fig.tight_layout(rect=[0, 0.13, 1, 1])

output_dir = Path("figures")
output_dir.mkdir(exist_ok=True)

png_path = output_dir / "figure5a_test_trajectories.png"
pdf_path = output_dir / "figure5a_test_trajectories.pdf"
csv_path = output_dir / "figure5a_trajectory_summary.csv"

fig.savefig(png_path, dpi=600, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
summary.to_csv(csv_path, index=False)

plt.close(fig)


# ------------------------------------------------------------
# 5. Print the trajectory summary
# ------------------------------------------------------------

print("\nTRAJECTORY SUMMARY")
print(summary.round(4).to_string(index=False))

print("\nSUCCESS")
print("PNG:", png_path.resolve())
print("PDF:", pdf_path.resolve())
print("CSV:", csv_path.resolve())
