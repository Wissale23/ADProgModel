import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE = "../output"
all_runs = []
fold_test_sets = {}

for fold in range(5):
    fold_seed_data = []

    for seed in range(1, 6):
        folder = (
            f"{BASE}/adni_split{fold}_TRPO_11_7.0_delta_fixed_"
            f"1.0_1000_1000_2.0_fixed_full_1.0_1.0_11_inverse_"
            f"MMSE_32_seed{seed}"
        )
        filename = (
            f"{folder}/adni_split{fold}_TRPO_11_7.0_delta_fixed_"
            f"1.0_1000_1000_2.0_fixed_full_1.0_1.0_11_inverse_"
            f"MMSE_32_seed{seed}.xlsx"
        )

        if not os.path.isfile(filename):
            raise FileNotFoundError(filename)

        df = pd.read_excel(filename, sheet_name="test")

        required = ["RID", "Years", "cogsc_rl", "cogsc"]
        if not all(c in df.columns for c in required):
            raise ValueError(f"Missing columns in {filename}")

        if df.duplicated(["RID", "Years"]).any():
            raise ValueError(f"Duplicate participant/year in {filename}")

        if df.RID.nunique() != 32:
            raise ValueError(
                f"Fold {fold}, seed {seed}: expected 32 test participants"
            )

        fold_seed_data.append(df[required].copy())

    # All five seeds must use the same test participants.
    test_sets = [set(d.RID.unique()) for d in fold_seed_data]
    if not all(s == test_sets[0] for s in test_sets):
        raise ValueError(f"Test participants differ between seeds in fold {fold}")

    fold_test_sets[fold] = test_sets[0]

    # Reference cognition should be identical across random seeds.
    reference = fold_seed_data[0][["RID", "Years", "cogsc"]].copy()

    for other in fold_seed_data[1:]:
        check = reference.merge(
            other[["RID", "Years", "cogsc"]],
            on=["RID", "Years"],
            suffixes=("_first", "_other")
        )
        if not np.allclose(
            check.cogsc_first, check.cogsc_other,
            equal_nan=True
        ):
            raise ValueError(
                f"Reference cognition differs across seeds in fold {fold}"
            )

    # Average the five RL predictions for each participant/year.
    stacked = pd.concat(
        [d.assign(seed=i + 1) for i, d in enumerate(fold_seed_data)],
        ignore_index=True
    )

    averaged = (
        stacked.groupby(["RID", "Years"], as_index=False)
        .agg(
            cogsc_rl=("cogsc_rl", "mean"),
            cogsc=("cogsc", "first"),
            seed_count=("cogsc_rl", "count")
        )
    )

    if not (averaged.seed_count == 5).all():
        raise ValueError(f"Not all five seeds present in fold {fold}")

    all_runs.append(averaged)
    print(f"Fold {fold}: 32 participants, five seeds verified")

# Check that each participant appears in exactly one test fold.
all_test_rids = set()
for fold, rids in fold_test_sets.items():
    if all_test_rids & rids:
        raise ValueError("A participant appears in multiple test folds")
    all_test_rids |= rids

if len(all_test_rids) != 160:
    raise ValueError(f"Expected 160 unique test participants, got {len(all_test_rids)}")

predictions = pd.concat(all_runs, ignore_index=True)

if predictions.RID.nunique() != 160:
    raise ValueError("Combined predictions do not contain 160 participants")

# Mean trajectory across the 160 participants.
trajectory = (
    predictions.groupby("Years")
    .agg(
        RL_mean=("cogsc_rl", "mean"),
        RL_sd=("cogsc_rl", "std"),
        reference_mean=("cogsc", "mean"),
        reference_sd=("cogsc", "std"),
        participants=("RID", "nunique")
    )
    .reset_index()
)

print("\nParticipant coverage:", predictions.RID.nunique())
print("\nFigure 5A trajectory:")
print(trajectory.round(4).to_string(index=False))

# Save participant-level predictions and summary.
xlsx = f"{BASE}/fig5a_rl_fivefold_seedavg.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
    predictions.to_excel(writer, sheet_name="participant_predictions", index=False)
    trajectory.to_excel(writer, sheet_name="mean_trajectory", index=False)

# Plot the two trajectories.
plt.figure(figsize=(9, 5.5))
plt.plot(
    trajectory.Years, trajectory.reference_mean,
    marker="o", label="Ground truth"
)
plt.plot(
    trajectory.Years, trajectory.RL_mean,
    marker="o", label="Proposed (with RL)"
)
plt.xlabel("Years")
plt.ylabel("Mean cognition score")
plt.xticks(range(11))
plt.ylim(0, 10.3)
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

png = f"{BASE}/fig5a_rl_fivefold_seedavg.png"
plt.savefig(png, dpi=300)
plt.close()

print("\nSaved:", xlsx)
print("Saved:", png)
print("SUCCESS: 160 participants, each tested once, five seeds averaged.")
