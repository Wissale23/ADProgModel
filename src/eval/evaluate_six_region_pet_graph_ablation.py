import os
import numpy as np
import pandas as pd

BASE = "dataset/processed/six_region_volume_scale_refnorm"
REFERENCE_PATH = "output/six_region_pet_rate_holdout_validation.csv"
OUTPUT_PATH = "output/six_region_pet_graph_ablation.csv"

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

# Original graph: within-subsystem weights 1.0, cross-subsystem 0.15.
ADJ_CURRENT = np.zeros((6, 6), dtype=float)
ADJ_CURRENT[:3, :3] = 1.0
ADJ_CURRENT[3:, 3:] = 1.0
np.fill_diagonal(ADJ_CURRENT, 0.0)
ADJ_CURRENT[:3, 3:] = 0.15
ADJ_CURRENT[3:, :3] = 0.15

# Ablation: preserve the two internal three-region networks,
# but remove every connection between MTL and frontal regions.
ADJ_WITHIN = np.zeros((6, 6), dtype=float)
ADJ_WITHIN[:3, :3] = 1.0
ADJ_WITHIN[3:, 3:] = 1.0
np.fill_diagonal(ADJ_WITHIN, 0.0)

def laplacian(adj):
    return np.diag(adj.sum(axis=1)) - adj

GRAPHS = {
    "current_cross_015": laplacian(ADJ_CURRENT),
    "within_only": laplacian(ADJ_WITHIN),
}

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

    # Retain the MRI visit nearest to each PET acquisition.
    x["_date_distance"] = x[
        "MRI_PET_DATE_DIFFERENCE_DAYS"
    ].abs()

    x = (
        x.sort_values("_date_distance")
         .drop_duplicates(["RID", "PET_SCANDATE"], keep="first")
    )

    x[columns] = x[columns].apply(pd.to_numeric, errors="coerce")
    x = x.dropna(subset=columns)

    return x

def subject_trajectories(df, columns):
    trajectories = []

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

        trajectories.append((rid, velocity, midpoint_dt))

    return trajectories

def estimate_beta(trajectories, L):
    numerator = 0.0
    denominator = 0.0

    for _, velocity, midpoint_dt in trajectories:
        acceleration = np.diff(velocity, axis=0) / midpoint_dt[:, None]
        predictor = (L @ velocity[:-1].T).T

        numerator -= np.sum(predictor * acceleration)
        denominator += np.sum(predictor ** 2)

    if denominator <= 0:
        return np.nan

    return numerator / denominator

def score_trajectories(trajectories, beta, L, fold, split, variant, graph):
    rows = []

    for rid, velocity, midpoint_dt in trajectories:
        actual = velocity[1:]

        predicted_model = (
            velocity[:-1]
            - beta * (L @ velocity[:-1].T).T * midpoint_dt[:, None]
        )

        predicted_persistence = velocity[:-1]

        rows.append({
            "RID": rid,
            "fold": fold,
            "split": split,
            "PET_variant": variant,
            "graph": graph,
            "model_RMSE": float(np.sqrt(np.mean(
                (predicted_model - actual) ** 2
            ))),
            "persistence_RMSE": float(np.sqrt(np.mean(
                (predicted_persistence - actual) ** 2
            ))),
            "model_MAE": float(np.mean(
                np.abs(predicted_model - actual)
            )),
            "persistence_MAE": float(np.mean(
                np.abs(predicted_persistence - actual)
            )),
            "transitions": len(midpoint_dt),
            "training_beta": float(beta),
        })

    return rows

all_rows = []

print("SIX-REGION PET GRAPH ABLATION")
print("FBP only | PET acquisition dates | training-fold beta estimation")
print()

for fold in range(5):
    train_path = f"{BASE}/adni_split{fold}_six_region_train.csv"
    train_df = pd.read_csv(train_path)

    for variant, columns in PET_COLS.items():
        train_clean = prepare_pet_data(train_df, columns)
        train_trajectories = subject_trajectories(train_clean, columns)

        for graph_name, L in GRAPHS.items():
            beta = estimate_beta(train_trajectories, L)

            for split in ["valid", "test"]:
                path = f"{BASE}/adni_split{fold}_six_region_{split}.csv"
                heldout_df = pd.read_csv(path)
                heldout_clean = prepare_pet_data(heldout_df, columns)
                heldout_trajectories = subject_trajectories(
                    heldout_clean, columns
                )

                rows = score_trajectories(
                    heldout_trajectories, beta, L,
                    fold, split, variant, graph_name
                )
                all_rows.extend(rows)

                print(
                    f"Fold {fold} | {variant:10s} | "
                    f"{graph_name:18s} | {split:5s} | "
                    f"beta={beta:.6f} | "
                    f"participants={len(rows)}"
                )

results = pd.DataFrame(all_rows)
os.makedirs("output", exist_ok=True)
results.to_csv(OUTPUT_PATH, index=False)

# ---------------------------------------------------------
# Reproduction check against the previously saved results.
# ---------------------------------------------------------
reference = pd.read_csv(REFERENCE_PATH)

current = results[
    results["graph"] == "current_cross_015"
].copy()

keys = ["fold", "split", "PET_variant", "RID"]
metrics = [
    "model_RMSE", "persistence_RMSE",
    "model_MAE", "persistence_MAE", "training_beta"
]

comparison = current.merge(
    reference[keys + metrics],
    on=keys,
    how="outer",
    suffixes=("_new", "_reference"),
    indicator=True
)

print("\n" + "=" * 72)
print("CURRENT-GRAPH REPRODUCTION CHECK")
print("Matched rows:", int((comparison["_merge"] == "both").sum()))
print("Reference rows:", len(reference))
print("Reconstructed rows:", len(current))

for metric in metrics:
    a = comparison[f"{metric}_new"]
    b = comparison[f"{metric}_reference"]
    difference = (a - b).abs()
    print(
        f"{metric:22s} max absolute difference: "
        f"{difference.max():.12g}"
    )

exact_reproduction = (
    (comparison["_merge"] == "both").all()
    and all(
        np.allclose(
            comparison[f"{m}_new"],
            comparison[f"{m}_reference"],
            rtol=1e-8, atol=1e-10, equal_nan=True
        )
        for m in metrics
    )
)

print("Exact reproduction:", exact_reproduction)

# ---------------------------------------------------------
# Participant-level paired bootstrap summaries.
# ---------------------------------------------------------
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

print("\n" + "=" * 72)
print("POOLED PARTICIPANT-LEVEL RESULTS")

for split in ["valid", "test"]:
    for variant in ["normalised", "raw"]:
        subset = results[
            (results["split"] == split)
            & (results["PET_variant"] == variant)
        ]

        print(f"\n{split.upper()} | {variant.upper()}")

        for graph in GRAPHS:
            g = subset[subset["graph"] == graph]
            delta = (
                g["model_RMSE"] - g["persistence_RMSE"]
            ).to_numpy()

            ci = bootstrap_ci(delta, 20261221)

            print(
                f"{graph:18s} n={len(g):2d} | "
                f"model RMSE={g['model_RMSE'].mean():.7f} | "
                f"persistence RMSE={g['persistence_RMSE'].mean():.7f} | "
                f"paired difference={delta.mean():+.7f} | "
                f"95% CI=[{ci[0]:+.7f}, {ci[1]:+.7f}]"
            )

        # Paired comparison of graph structures on identical participants.
        wide = subset.pivot_table(
            index="RID",
            columns="graph",
            values="model_RMSE",
            aggfunc="first"
        ).dropna()

        if len(wide) >= 2:
            difference = (
                wide["within_only"] - wide["current_cross_015"]
            ).to_numpy()
            ci = bootstrap_ci(difference, 20261222)

            print(
                "Within-only minus current graph RMSE: "
                f"{difference.mean():+.7f} | "
                f"95% CI=[{ci[0]:+.7f}, {ci[1]:+.7f}] | "
                f"paired participants={len(difference)}"
            )

print("\nSaved:", OUTPUT_PATH)
print(
    "\nInterpretation note: the graph comparison is exploratory. "
    "The test folds have already informed model development."
)
