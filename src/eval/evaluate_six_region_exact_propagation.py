import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

BASE = "dataset/processed/six_region_volume_scale_refnorm"
OUTPUT = "output/six_region_exact_propagation_validation.csv"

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

WEIGHTS = [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]


def make_laplacian(weight):
    adj = np.zeros((6, 6), dtype=float)
    adj[:3, :3] = 1.0
    adj[3:, 3:] = 1.0
    np.fill_diagonal(adj, 0.0)
    adj[:3, 3:] = weight
    adj[3:, :3] = weight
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
         .drop_duplicates(["RID", "PET_SCANDATE"])
    )

    x[columns] = x[columns].apply(pd.to_numeric, errors="coerce")
    return x.dropna(subset=columns)


def make_transitions(df, columns):
    transitions = []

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
        scan_dt = np.diff(times)

        if np.any(scan_dt <= 0):
            continue

        velocity = np.diff(phi, axis=0) / scan_dt[:, None]
        midpoint = (times[:-1] + times[1:]) / 2.0
        transition_dt = np.diff(midpoint)

        if np.any(transition_dt <= 0):
            continue

        transitions.append({
            "RID": rid,
            "v_previous": velocity[:-1],
            "v_next": velocity[1:],
            "dt": transition_dt
        })

    return transitions


def exact_predict(v_previous, dt, beta, eigenvalues, eigenvectors):
    # Exact solution: v(t+dt) = exp(-beta * L * dt) v(t).
    # L is symmetric, so use its orthonormal eigendecomposition.
    coefficients = (eigenvectors.T @ v_previous.T).T
    decay = np.exp(
        -beta * dt[:, None] * eigenvalues[None, :]
    )
    return (coefficients * decay) @ eigenvectors.T


def fit_beta(training_transitions, eigenvalues, eigenvectors):
    def objective(beta):
        total_sse = 0.0

        for item in training_transitions:
            predicted = exact_predict(
                item["v_previous"], item["dt"],
                beta, eigenvalues, eigenvectors
            )
            residual = predicted - item["v_next"]
            total_sse += np.sum(residual ** 2)

        return total_sse

    zero_loss = objective(0.0)

    result = minimize_scalar(
        objective,
        bounds=(0.0, 10.0),
        method="bounded",
        options={"xatol": 1e-10}
    )

    # Include beta=0 explicitly in case the optimum is at the boundary.
    if zero_loss <= result.fun:
        beta = 0.0
        fitted_loss = zero_loss
    else:
        beta = float(result.x)
        fitted_loss = float(result.fun)

    return beta, zero_loss, fitted_loss, result.success


def score_transitions(transitions, beta, eigenvalues, eigenvectors,
                      fold, variant, weight):
    rows = []

    for item in transitions:
        previous = item["v_previous"]
        actual = item["v_next"]
        dt = item["dt"]

        predicted = exact_predict(
            previous, dt, beta, eigenvalues, eigenvectors
        )

        # beta=0 is exactly the persistence predictor.
        persistence = previous

        rows.append({
            "RID": item["RID"],
            "fold": fold,
            "split": "valid",
            "PET_variant": variant,
            "cross_weight": weight,
            "model_RMSE": float(np.sqrt(np.mean(
                (predicted - actual) ** 2
            ))),
            "persistence_RMSE": float(np.sqrt(np.mean(
                (persistence - actual) ** 2
            ))),
            "model_MAE": float(np.mean(
                np.abs(predicted - actual)
            )),
            "persistence_MAE": float(np.mean(
                np.abs(persistence - actual)
            )),
            "training_beta": beta,
            "transitions": len(dt)
        })

    return rows


all_rows = []

print("EXACT CONTINUOUS-TIME SIX-REGION PET PROPAGATION")
print("FBP only | training-only beta fitting | validation evaluation")
print("beta is fitted by minimising exact transition prediction error.")
print()

for fold in range(5):
    train_df = pd.read_csv(
        f"{BASE}/adni_split{fold}_six_region_train.csv"
    )
    valid_df = pd.read_csv(
        f"{BASE}/adni_split{fold}_six_region_valid.csv"
    )

    for variant, columns in PET_COLS.items():
        train_clean = prepare_pet_data(train_df, columns)
        valid_clean = prepare_pet_data(valid_df, columns)

        train_transitions = make_transitions(train_clean, columns)
        valid_transitions = make_transitions(valid_clean, columns)

        for weight in WEIGHTS:
            L = make_laplacian(weight)
            eigenvalues, eigenvectors = np.linalg.eigh(L)

            beta, zero_loss, fitted_loss, success = fit_beta(
                train_transitions, eigenvalues, eigenvectors
            )

            rows = score_transitions(
                valid_transitions, beta, eigenvalues, eigenvectors,
                fold, variant, weight
            )
            all_rows.extend(rows)

            improvement = (
                1.0 - fitted_loss / zero_loss
                if zero_loss > 0 else 0.0
            )

            print(
                f"Fold {fold} | {variant:10s} | "
                f"w={weight:5.3f} | beta={beta:.7f} | "
                f"train SSE reduction={improvement:.2%} | "
                f"optimizer_ok={success} | "
                f"valid participants={len(rows)}"
            )

results = pd.DataFrame(all_rows)
os.makedirs("output", exist_ok=True)
results.to_csv(OUTPUT, index=False)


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
print("POOLED VALIDATION SUMMARIES")
print("Repeated validation appearances are averaged within participant.")

for variant in ["normalised", "raw"]:
    subset = results[results["PET_variant"] == variant]

    print(f"\n{variant.upper()} PET")

    by_person = (
        subset.groupby(["RID", "cross_weight"], as_index=False)
        [["model_RMSE", "persistence_RMSE",
          "model_MAE", "persistence_MAE"]]
        .mean()
    )

    summary = []

    for weight in WEIGHTS:
        g = by_person[
            np.isclose(by_person["cross_weight"], weight)
        ]

        delta = (
            g["model_RMSE"] - g["persistence_RMSE"]
        ).to_numpy()

        ci = bootstrap_ci(
            delta, 20261221 + int(weight * 10000)
        )

        summary.append((weight, g["model_RMSE"].mean()))

        print(
            f"w={weight:5.3f} | n={g['RID'].nunique():2d} | "
            f"model RMSE={g['model_RMSE'].mean():.7f} | "
            f"persistence={g['persistence_RMSE'].mean():.7f} | "
            f"difference={delta.mean():+.7f} | "
            f"95% CI=[{ci[0]:+.7f}, {ci[1]:+.7f}]"
        )

    winner = min(summary, key=lambda x: x[1])
    print("Lowest validation macro-RMSE weight:", winner[0])

    wide = by_person.pivot(
        index="RID", columns="cross_weight", values="model_RMSE"
    )

    if 0.15 in wide.columns:
        print("\nPaired comparisons against w=0.15:")
        for weight in WEIGHTS:
            if weight == 0.15:
                continue

            pair = wide[[0.15, weight]].dropna()
            difference = pair[weight] - pair[0.15]
            ci = bootstrap_ci(
                difference, 20261222 + int(weight * 10000)
            )

            print(
                f"w={weight:5.3f} minus 0.15: "
                f"{difference.mean():+.7f} | "
                f"95% CI=[{ci[0]:+.7f}, {ci[1]:+.7f}] | "
                f"n={len(pair)}"
            )

print("\nSaved:", OUTPUT)
