from pathlib import Path
import glob
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# FIGURE 5A: FOUR CURVES, ORIGINAL ADNI YEARS 0–12
# ============================================================

BASE = Path("dataset/processed")
OUTPUT = Path("figures")
OUTPUT.mkdir(exist_ok=True)

MIN_YEAR = 2.0
MAX_YEAR = 12.0
N_BOOTSTRAP = 2000
RANDOM_SEED = 42

PATTERNS = {
    "Six-region predictive":
        "output/six_region_scaled_graph_predictive_1k_split*_seed1/"
        "six_region_test_predictions.csv",

    "Six-region original reward":
        "output/six_region_scaled_graph_original_reward_lambda1.0_split*_seed1/"
        "six_region_test_predictions.csv",

    "Two-region predictive":
        "output/two_region_m24_predictive_matched_1k_split*_seed1/"
        "*test_predictions.csv",
}


def canonical_rid(value):
    if pd.isna(value):
        return None
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return str(value)


# ------------------------------------------------------------
# 1. Load held-out clinical ground truth
# ------------------------------------------------------------

ground_truth_frames = []
test_participants_by_fold = {}

for fold in range(5):

    df = pd.read_excel(
        BASE / f"adni_split{fold}.xls",
        sheet_name="test"
    )

    required = ["RID", "Years", "MMSE_norm"]
    missing = set(required) - set(df.columns)

    if missing:
        raise RuntimeError(
            f"Missing columns in fold {fold}: {missing}"
        )

    df = df[required].copy()
    df["RID"] = df["RID"].map(canonical_rid)

    for col in ["Years", "MMSE_norm"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["RID", "Years", "MMSE_norm"]
    )

    # Original ADNI Years 2–12, inclusive.
    df = df.loc[
        df["Years"].between(MIN_YEAR, MAX_YEAR)
    ].copy()

    df["year"] = df["Years"].round(6)
    df["fold"] = fold

    test_participants_by_fold[fold] = set(df["RID"].unique())

    ground_truth_frames.append(
        df[["RID", "year", "MMSE_norm", "fold"]].rename(
            columns={"MMSE_norm": "value"}
        )
    )

ground_truth = pd.concat(
    ground_truth_frames,
    ignore_index=True
)

all_test_ids = set()

for fold, ids in test_participants_by_fold.items():
    overlap = all_test_ids.intersection(ids)
    if overlap:
        raise RuntimeError(
            f"Test participants overlap across folds: {list(overlap)[:10]}"
        )
    all_test_ids.update(ids)

if ground_truth.duplicated(["RID", "year"]).any():
    raise RuntimeError("Duplicate ground-truth participant/year records.")

print("\nGROUND TRUTH")
print("Participants:", ground_truth["RID"].nunique())
print("Observations:", len(ground_truth))
print("Years:", sorted(ground_truth["year"].unique()))


# ------------------------------------------------------------
# 2. Load predictions independently for each model
# ------------------------------------------------------------

def load_model(label, pattern, model_type):

    files = sorted(glob.glob(pattern))

    if len(files) != 5:
        raise RuntimeError(
            f"{label}: expected 5 files, found {len(files)}.\n"
            f"Pattern: {pattern}"
        )

    frames = []

    for file in files:

        match = re.search(r"split(\d+)", file)

        if not match:
            raise RuntimeError(f"Cannot identify fold: {file}")

        fold = int(match.group(1))

        if fold not in range(5):
            raise RuntimeError(f"Unexpected fold: {fold}")

        allowed_ids = test_participants_by_fold[fold]
        df = pd.read_csv(file)

        if model_type == "six":

            required = ["RID", "Years", "MMSE_RL"]
            missing = set(required) - set(df.columns)

            if missing:
                raise RuntimeError(
                    f"Missing columns in {file}: {missing}"
                )

            df = df[required].rename(columns={
                "Years": "year",
                "MMSE_RL": "prediction"
            })

        else:

            required = [
                "RID", "followup_year", "predicted_MMSE"
            ]
            missing = set(required) - set(df.columns)

            if missing:
                raise RuntimeError(
                    f"Missing columns in {file}: {missing}"
                )

            df = df[required].rename(columns={
                "followup_year": "year",
                "predicted_MMSE": "prediction"
            })

        df["RID"] = df["RID"].map(canonical_rid)
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        df["prediction"] = pd.to_numeric(
            df["prediction"], errors="coerce"
        )

        df = df.dropna(
            subset=["RID", "year", "prediction"]
        ).copy()

        df["year"] = df["year"].round(6)

        # Retain only the corresponding held-out test participants.
        df = df.loc[df["RID"].isin(allowed_ids)].copy()

        # Preserve original ADNI study-year coordinates.
        df = df.loc[
            df["year"].between(MIN_YEAR, MAX_YEAR)
        ].copy()

        df["fold"] = fold

        if df.duplicated(["RID", "year"]).any():
            raise RuntimeError(
                f"Duplicate participant/year predictions in {file}"
            )

        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    if combined["fold"].nunique() != 5:
        raise RuntimeError(f"{label}: not all five folds represented.")

    print(f"\n{label}")
    print("Participants:", combined["RID"].nunique())
    print("Predictions:", len(combined))
    print("Available years:", sorted(combined["year"].unique()))

    return combined


models = {}

for label, pattern in PATTERNS.items():

    model_type = "two" if label == "Two-region predictive" else "six"

    models[label] = load_model(
        label,
        pattern,
        model_type
    )


# ------------------------------------------------------------
# 3. Participant-level bootstrap confidence intervals
# ------------------------------------------------------------

rng = np.random.RandomState(RANDOM_SEED)


def calculate_summary(df, value_column, label):

    records = []

    for year, group in df.groupby("year"):

        values = (
            group.groupby("RID")[value_column]
            .mean()
            .dropna()
            .to_numpy(dtype=float)
        )

        if len(values) == 0:
            continue

        mean = values.mean()

        indices = rng.randint(
            0,
            len(values),
            size=(N_BOOTSTRAP, len(values))
        )

        bootstrap_means = values[indices].mean(axis=1)

        lower, upper = np.percentile(
            bootstrap_means,
            [2.5, 97.5]
        )

        records.append({
            "model": label,
            "year": float(year),
            "n_participants": len(values),
            "mean": mean,
            "ci_lower": lower,
            "ci_upper": upper
        })

    return pd.DataFrame(records)


summaries = [
    calculate_summary(
        ground_truth,
        "value",
        "Ground truth"
    )
]

for label, df in models.items():

    summaries.append(
        calculate_summary(
            df,
            "prediction",
            label
        )
    )

summary = pd.concat(summaries, ignore_index=True)

summary.to_csv(
    OUTPUT / "figure5a_full_timeline_summary.csv",
    index=False
)


# ------------------------------------------------------------
# 4. Publication-style figure
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 7))

styles = {
    "Ground truth": {
        "marker": "o",
        "linestyle": "-",
        "linewidth": 2.8,
        "markersize": 5,
        "zorder": 5
    },
    "Six-region predictive": {
        "marker": "s",
        "linestyle": "-",
        "linewidth": 2.0,
        "markersize": 4,
        "zorder": 4
    },
    "Six-region original reward": {
        "marker": "^",
        "linestyle": "--",
        "linewidth": 2.0,
        "markersize": 4,
        "zorder": 3
    },
    "Two-region predictive": {
        "marker": "D",
        "linestyle": "-.",
        "linewidth": 2.0,
        "markersize": 4,
        "zorder": 2
    }
}

plot_order = [
    "Ground truth",
    "Six-region predictive",
    "Six-region original reward",
    "Two-region predictive"
]

for label in plot_order:

    data = (
        summary.loc[summary["model"] == label]
        .sort_values("year")
    )

    if data.empty:
        continue

    style = styles[label]

    ax.fill_between(
        data["year"].to_numpy(dtype=float),
        data["ci_lower"].to_numpy(dtype=float),
        data["ci_upper"].to_numpy(dtype=float),
        alpha=0.09,
        zorder=1
    )

    ax.plot(
        data["year"],
        data["mean"],
        label=label,
        marker=style["marker"],
        linestyle=style["linestyle"],
        linewidth=style["linewidth"],
        markersize=style["markersize"],
        zorder=style["zorder"]
    )

# Full original ADNI timeline.
ax.set_xlim(0, 12)
ax.set_xticks(np.arange(0, 13, 1))

# Give the curves room above 10.
ax.set_ylim(0, 10.5)
ax.set_yticks(np.arange(0, 10.6, 1))

ax.set_xlabel("ADNI study year", fontsize=12)
ax.set_ylabel("Normalised MMSE", fontsize=12)

ax.set_title(
    "Longitudinal MMSE trajectories on the original ADNI timeline",
    fontsize=13
)

ax.grid(True, alpha=0.25, linewidth=0.7)

ax.legend(
    frameon=False,
    fontsize=9,
    loc="best"
)

fig.tight_layout()

png_path = OUTPUT / "figure5a_full_timeline.png"
pdf_path = OUTPUT / "figure5a_full_timeline.pdf"

fig.savefig(
    png_path,
    dpi=400,
    bbox_inches="tight"
)

fig.savefig(
    pdf_path,
    bbox_inches="tight"
)

plt.close(fig)


# ------------------------------------------------------------
# 5. Coverage report
# ------------------------------------------------------------

print("\n========== FIGURE 5A COMPLETE ==========")

for label in plot_order:

    data = summary.loc[summary["model"] == label]

    if data.empty:
        print(f"{label}: NO DATA")
        continue

    print(
        f"{label}: "
        f"{len(data)} timepoints; "
        f"Year {data['year'].min():g}–{data['year'].max():g}; "
        f"participants per timepoint: "
        f"{data['n_participants'].min()}–"
        f"{data['n_participants'].max()}"
    )

print("\nSaved:")
print(png_path.resolve())
print(pdf_path.resolve())
print((OUTPUT / "figure5a_full_timeline_summary.csv").resolve())
