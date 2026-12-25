import os
import numpy as np
import pandas as pd

from data.six_region_data import load_six_region_split
from trainer.train_six_region_forecast import prepare_participants

SPLIT = 1
GAMMA = 2.1
OUTPUT = "output/supervised_m24_split1"

ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def make_dataset(participants):
    records = []

    for patient in participants:
        baseline = float(patient["initial_mmse"])
        initial_year = float(patient["initial_year"])
        health = np.asarray(patient["health"], dtype=float)
        pathology = np.asarray(patient["pathology"], dtype=float)
        tpo = float(patient["tpo"])

        visits = patient["visits"].dropna(
            subset=["MMSE_norm", "Years"]
        ).copy()

        for _, row in visits.iterrows():
            actual = float(row["MMSE_norm"])
            elapsed = float(row["Years"]) - initial_year

            if not np.isfinite([baseline, actual, elapsed, tpo]).all():
                continue

            if elapsed < 0:
                continue

            temporal = np.array([
                baseline,
                elapsed,
                elapsed ** 2,
            ])

            regional = np.concatenate([
                temporal,
                [tpo],
                health,
                pathology,
            ])

            if not np.isfinite(regional).all():
                continue

            records.append({
                "RID": patient["RID"],
                "elapsed": elapsed,
                "actual": actual,
                "baseline": baseline,
                "delta": actual - baseline,
                "temporal_features": temporal,
                "regional_features": regional,
            })

    if not records:
        raise ValueError("No forecasting observations were constructed")

    return records


def participant_weights(records):
    rids = np.asarray([r["RID"] for r in records])
    unique, counts = np.unique(rids, return_counts=True)
    count_map = dict(zip(unique, counts))

    weights = np.asarray([
        1.0 / count_map[rid] for rid in rids
    ])

    # Keep mean sample weight equal to one.
    return weights / weights.mean()


def fit_weighted_ridge(X, y, weights, alpha):
    """
    Weighted ridge regression with an unpenalised intercept.
    Standardisation is also participant-weighted.
    """
    mean = np.average(X, axis=0, weights=weights)
    variance = np.average(
        (X - mean) ** 2,
        axis=0,
        weights=weights,
    )
    scale = np.sqrt(variance)
    scale[scale < 1e-10] = 1.0

    X_scaled = (X - mean) / scale
    design = np.column_stack([
        np.ones(len(X_scaled)),
        X_scaled,
    ])

    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0

    lhs = design.T @ (weights[:, None] * design) + penalty
    rhs = design.T @ (weights * y)

    coefficients = np.linalg.solve(lhs, rhs)

    return {
        "mean": mean,
        "scale": scale,
        "coefficients": coefficients,
        "alpha": alpha,
    }


def predict(model, X, baseline):
    X_scaled = (X - model["mean"]) / model["scale"]
    design = np.column_stack([np.ones(len(X_scaled)), X_scaled])

    predicted_delta = design @ model["coefficients"]
    prediction = baseline + predicted_delta

    # MMSE_norm is constrained to [0, 10].
    return np.clip(prediction, 0.0, 10.0)


def evaluate(records, predictions):
    actual = np.asarray([r["actual"] for r in records])
    baseline = np.asarray([r["baseline"] for r in records])
    rid = np.asarray([r["RID"] for r in records])

    error = predictions - actual
    persistence_error = baseline - actual

    per_participant = pd.DataFrame({
        "RID": rid,
        "model_error": np.abs(error),
        "persistence_error": np.abs(persistence_error),
    }).groupby("RID").mean()

    return {
        "n": len(actual),
        "participants": len(np.unique(rid)),
        "MAE": np.mean(np.abs(error)),
        "MSE": np.mean(error ** 2),
        "bias": np.mean(error),
        "correlation": (
            np.corrcoef(predictions, actual)[0, 1]
            if np.std(predictions) > 0 and np.std(actual) > 0
            else np.nan
        ),
        "persistence_MAE": np.mean(np.abs(persistence_error)),
        "persistence_MSE": np.mean(persistence_error ** 2),
        "macro_MAE": per_participant["model_error"].mean(),
        "macro_persistence_MAE":
            per_participant["persistence_error"].mean(),
    }


def main():
    os.makedirs(OUTPUT, exist_ok=True)

    data = load_six_region_split(
        split_id=SPLIT,
        base_dir="dataset/processed",
        score="MMSE",
    )

    # Only train and validation are prepared or evaluated.
    train_participants = prepare_participants(data["train"], GAMMA)
    valid_participants = prepare_participants(data["valid"], GAMMA)

    train = make_dataset(train_participants)
    valid = make_dataset(valid_participants)

    print("\nDATASET")
    print("Training:", len(train), "observations from",
          len(set(r["RID"] for r in train)), "participants")
    print("Validation:", len(valid), "observations from",
          len(set(r["RID"] for r in valid)), "participants")

    X_train = {
        "temporal": np.asarray(
            [r["temporal_features"] for r in train]
        ),
        "regional": np.asarray(
            [r["regional_features"] for r in train]
        ),
    }

    X_valid = {
        "temporal": np.asarray(
            [r["temporal_features"] for r in valid]
        ),
        "regional": np.asarray(
            [r["regional_features"] for r in valid]
        ),
    }

    y_train = np.asarray([r["delta"] for r in train])
    y_valid = np.asarray([r["delta"] for r in valid])

    baseline_valid = np.asarray([r["baseline"] for r in valid])
    weights = participant_weights(train)

    results = []
    fitted_models = {}

    print("\nFITTING REGULARISED RESIDUAL FORECASTERS")

    for feature_set in ["temporal", "regional"]:
        for alpha in ALPHAS:
            model = fit_weighted_ridge(
                X_train[feature_set],
                y_train,
                weights,
                alpha,
            )

            prediction = predict(
                model,
                X_valid[feature_set],
                baseline_valid,
            )

            metrics = evaluate(valid, prediction)

            row = {
                "feature_set": feature_set,
                "alpha": alpha,
                **metrics,
            }
            results.append(row)
            fitted_models[(feature_set, alpha)] = model

            print(
                f"{feature_set:10s} alpha={alpha:8.3f} | "
                f"validation MAE={metrics['MAE']:.6f} | "
                f"persistence={metrics['persistence_MAE']:.6f} | "
                f"bias={metrics['bias']:+.5f}"
            )

    leaderboard = pd.DataFrame(results).sort_values(
        ["MAE", "MSE"]
    ).reset_index(drop=True)

    leaderboard.to_csv(
        os.path.join(OUTPUT, "validation_leaderboard.csv"),
        index=False,
    )

    print("\n" + "=" * 80)
    print("VALIDATION LEADERBOARD")
    print(leaderboard.to_string(index=False))

    best = leaderboard.iloc[0]
    best_key = (best["feature_set"], float(best["alpha"]))
    best_model = fitted_models[best_key]

    feature_set = best["feature_set"]
    prediction = predict(
        best_model,
        X_valid[feature_set],
        baseline_valid,
    )

    prediction_df = pd.DataFrame({
        "RID": [r["RID"] for r in valid],
        "elapsed_years": [r["elapsed"] for r in valid],
        "MMSE_actual": [r["actual"] for r in valid],
        "MMSE_persistence": baseline_valid,
        "MMSE_supervised": prediction,
        "absolute_error": np.abs(
            prediction - np.asarray([r["actual"] for r in valid])
        ),
    })

    prediction_df.to_csv(
        os.path.join(OUTPUT, "best_validation_predictions.csv"),
        index=False,
    )

    np.savez(
        os.path.join(OUTPUT, "best_model.npz"),
        mean=best_model["mean"],
        scale=best_model["scale"],
        coefficients=best_model["coefficients"],
        alpha=best_model["alpha"],
        feature_set=feature_set,
    )

    print("\nSELECTED MODEL")
    print("Feature set:", feature_set)
    print("Alpha:", best_model["alpha"])
    print("Validation MAE:", best["MAE"])
    print("Persistence MAE:", best["persistence_MAE"])
    print("Validation MSE:", best["MSE"])
    print("Validation bias:", best["bias"])
    print("Saved outputs to:", OUTPUT)


if __name__ == "__main__":
    main()
