import os
import numpy as np
import pandas as pd

BASE = "dataset/processed/six_region_volume_scale_refnorm"
OUTPUT = "output/six_region_cross_weight_sensitivity.csv"
PREVIOUS = "output/six_region_pet_graph_ablation.csv"

REGIONS = [
    "hippocampus", "entorhinal", "parahippocampal",
    "superior_frontal", "rostral_middle_frontal",
    "medial_orbitofrontal"
]

PET_COLS = {
    "raw": [f"{r}_pet_suvr" for r in REGIONS],
    "normalised": [
        f"{r}_pet_suvr_composite_refnorm" for r in REGIONS
    ]
}

# Relative cross-subsystem coupling strengths.
WEIGHTS = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0]
REFERENCE_WEIGHT = 0.15


def make_laplacian(cross_weight):
    adj = np.zeros((6, 6), dtype=float)
    adj[:3, :3] = 1.0
    adj[3:, 3:] = 1.0
    np.fill_diagonal(adj, 0.0)
    adj[:3, 3:] = cross_weight
    adj[3:, :3] = cross_weight
    return np.diag(adj.sum(axis=1)) - adj


def prepare_pet_data(df, columns):
    x = df.copy()

    x["PET_SCANDATE"] = pd.to_datetime(
        x["PET_SCANDATE"], errors="coerce"
    )
    x["MRI_PET_DATE_DIFFERENCE_DAYS"] = pd.to_numeric(
        x["MRI_PET_DATE_DIFFERENCE_DAYS"], errors="coerce"
    )

    tracer = x["SOURCE_PET_TRACER"].fillna(x["PET_TRACER"])

    x = x[
        tracer.astype(str).str.upper().eq("FBP")
        & x["PET_SCANDATE"].notna()
        & x["PET_MATCHED_30D"].fillna(False).astype(bool)
    ].copy()

    x["_date_distance"] = x[
        "MRI_PET_DATE_DIFFERENCE_DAYS"
    ].abs()

    x = (
        x.sort_values("_date_distance")
         .drop_duplicates(["RID", "PET_SCANDATE"], keep="first")
    )

    x[columns] = x[columns].apply(pd.to_numeric, errors="coerce")
    return x.dropna(subset=columns)


def subject_trajectories(df, columns):
    output = []

    for rid, subject in df.groupby("RID"):
        subject = subject.sort_values("PET_SCANDATE")

        if len(subject) < 3:
            continue

        dates = subject["PET_SCANDATE"]
        times = (
            (dates - dates.iloc[0]).dt.total_seconds().to_numpy()
            / (365.25 * 24 * 3600)
        )

        phi = subject[columns].to_numpy(dtype=float)
        dt = np.diff(times)

        if np.any(dt <= 0):
            continue

        velocity = np.diff(phi, axis=0) / dt[:, None]
        midpoint = (times[:-1] + times[1:]) / 2.0
        midpoint_dt = np.diff(midpoint)

        if np.any(midpoint_dt <= 0):
            continue

        output.append((rid, velocity, midpoint_dt))

    return output


def estimate_beta(trajectories, L):
    numerator = 0.0
    denominator = 0.0

    for _, velocity, midpoint_dt in trajectories:
        acceleration = np.diff(velocity, axis=0) / midpoint_dt[:, None]
        predictor = (L @ velocity[:-1].T).T

        numerator -= np.sum(predictor * acceleration)
        denominator += np.sum(predictor ** 2)

    return numerator / denominator if denominator > 0 else np.nan


def score(trajectories, beta, L, fold, split, variant, weight):
    rows = []

    for rid, velocity, midpoint_dt in trajectories:
        actual = velocity[1:]

        predicted = (
            velocity[:-1]
            - beta * (L @ velocity[:-1].T).T * midpoint_dt[:, None]
        )

        persistence = velocity[:-1]

        rows.append({
            "RID": rid,
            "fold": fold,
            "split": split,
            "PET_variant": variant,
            "cross_weight": weight,
            "model_RMSE": float(np.sqrt(np.mean((predicted - actual) ** 2))),
            "persistence_RMSE": float(np.sqrt(np.mean((persistence - actual) ** 2))),
            "model_MAE": float(np.mean(np.abs(predicted - actual))),
            "persistence_MAE": float(np.mean(np.abs(persistence - actual))),
            "training_beta": float(beta),
            "transitions": len(midpoint_dt)
        })

    return rows


all_rows = []

print("CROSS-SUBSYSTEM WEIGHT SENSITIVITY")
print("Within-subsystem edge weights fixed at 1.0")
print("Training beta estimated independently for each fold and weight.")
print()

for fold in range(5):
    train_df = pd.read_csv(
        f"{BASE}/adni_split{fold}_six_region_train.csv"
    )

    heldout = {
        split: pd.read_csv(
            f"{BASE}/adni_split{fold}_six_region_{split}.csv"
        )
        for split in ["valid", "test"]
    }

    for variant, columns in PET_COLS.items():
        train_clean = prepare_pet_data(train_df, columns)
        train_traj = subject_trajectories(train_clean, columns)

        heldout_traj = {}
        for split in ["valid", "test"]:
            clean = prepare_pet_data(heldout[split], columns)
            heldout_traj[split] = subject_trajectories(clean, columns)

        for weight in WEIGHTS:
            L = make_laplacian(weight)
            beta = estimate_beta(train_traj, L)

            for split in ["valid", "test"]:
                all_rows.extend(
                    score(
                        heldout_traj[split], beta, L,
                        fold, split, variant, weight
                    )
                )

            print(
                f"Fold {fold} | {variant:10s} | "
                f"cross weight={weight:5.3f} | beta={beta:.6f}"
            )

results = pd.DataFrame(all_rows)
os.makedirs("output", exist_ok=True)
results.to_csv(OUTPUT, index=False)

# Verify that weight 0.15 reproduces the previously validated script.
previous = pd.read_csv(PREVIOUS)
current = results[
    np.isclose(results["cross_weight"], REFERENCE_WEIGHT)
].copy()

keys = ["fold", "split", "PET_variant", "RID"]
metrics = [
    "model_RMSE", "persistence_RMSE",
    "model_MAE", "persistence_MAE", "training_beta"
]

check = current.merge(
    previous[previous["graph"] == "current_cross_015"][keys + metrics],
    on=keys,
    how="outer",
    suffixes=("_new", "_old"),
    indicator=True
)

reproduced = (check["_merge"] == "both").all() and all(
    np.allclose(
        check[f"{m}_new"], check[f"{m}_old"],
        rtol=1e-8, atol=1e-10, equal_nan=True
    )
    for m in metrics
)

print("\nREFERENCE REPRODUCTION AT CROSS WEIGHT 0.15:", reproduced)

def bootstrap_ci(values, seed, repetitions=10000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return (np.nan, np.nan)

    rng = np.random.RandomState(seed)
    samples = rng.choice(
        values, size=(repetitions, len(values)), replace=True
    ).mean(axis=1)

    return tuple(np.percentile(samples, [2.5, 97.5]))


print("\n" + "=" * 75)
print("WEIGHT SENSITIVITY SUMMARIES")
print("Each participant is averaged across any repeated validation-fold appearances.")
print("Test summaries are exploratory and must not select the weight.")

for split in ["valid", "test"]:
    for variant in ["normalised", "raw"]:
        subset = results[
            (results["split"] == split)
            & (results["PET_variant"] == variant)
        ]

        print(f"\n{split.upper()} | {variant.upper()}")

        by_person = (
            subset.groupby(["RID", "cross_weight"], as_index=False)
            [["model_RMSE", "persistence_RMSE", "model_MAE",
              "persistence_MAE"]]
            .mean()
        )

        summaries = []

        for weight in WEIGHTS:
            g = by_person[np.isclose(by_person["cross_weight"], weight)]
            delta = (
                g["model_RMSE"] - g["persistence_RMSE"]
            ).to_numpy()

            ci = bootstrap_ci(delta, 20261221 + int(weight * 10000))

            summaries.append((weight, g["model_RMSE"].mean()))

            print(
                f"w={weight:5.3f} | unique participants={g['RID'].nunique():2d} | "
                f"model RMSE={g['model_RMSE'].mean():.7f} | "
                f"persistence={g['persistence_RMSE'].mean():.7f} | "
                f"model - persistence={delta.mean():+.7f} | "
                f"95% CI=[{ci[0]:+.7f}, {ci[1]:+.7f}]"
            )

        if split == "valid":
            winner = min(summaries, key=lambda item: item[1])[0]
            print("Lowest validation macro-RMSE weight:", winner)

        # Paired comparison against the pre-existing 0.15 graph.
        pivot = by_person.pivot(
            index="RID", columns="cross_weight", values="model_RMSE"
        )

        if REFERENCE_WEIGHT in pivot.columns:
            print("\nPaired RMSE difference versus w=0.15:")
            for weight in WEIGHTS:
                if weight == REFERENCE_WEIGHT or weight not in pivot.columns:
                    continue

                pair = pivot[[REFERENCE_WEIGHT, weight]].dropna()
                difference = pair[weight] - pair[REFERENCE_WEIGHT]
                ci = bootstrap_ci(
                    difference,
                    20261222 + int(weight * 10000)
                )

                print(
                    f"w={weight:5.3f} minus 0.15: "
                    f"{difference.mean():+.7f} | "
                    f"95% CI=[{ci[0]:+.7f}, {ci[1]:+.7f}] | "
                    f"n={len(pair)}"
                )

print("\nSaved:", OUTPUT)
