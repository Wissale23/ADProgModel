import os
import numpy as np
import pandas as pd

from data.six_region_data import load_six_region_split
from trainer.train_six_region_forecast import prepare_participants

GAMMA = 2.1
ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
FEATURE_SETS = ["temporal", "regional"]

OUTPUT = "output/six_region_supervised_5fold"


def make_dataset(participants):
    records = []

    for patient in participants:
        baseline = float(patient["initial_mmse"])
        initial_year = float(patient["initial_year"])
        tpo = float(patient["tpo"])

        health = np.asarray(patient["health"], dtype=float)
        pathology = np.asarray(patient["pathology"], dtype=float)

        visits = patient["visits"].dropna(
            subset=["MMSE_norm", "Years"]
        )

        for _, row in visits.iterrows():
            actual = float(row["MMSE_norm"])
            year = float(row["Years"])
            elapsed = year - initial_year

            if not np.isfinite(
                [baseline, actual, elapsed, tpo]
            ).all():
                continue

            if elapsed < 0:
                continue

            temporal = np.array([
                baseline,
                elapsed,
                elapsed ** 2,
            ], dtype=float)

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
                "actual": actual,
                "baseline": baseline,
                "delta": actual - baseline,
                "elapsed": elapsed,
                "temporal": temporal,
                "regional": regional,
            })

    return records


def participant_weights(records):
    rids = np.asarray([r["RID"] for r in records])
    _, inverse, counts = np.unique(
        rids, return_inverse=True, return_counts=True
    )

    weights = 1.0 / counts[inverse]
    return weights / weights.mean()


def fit_weighted_ridge(X, y, weights, alpha):
    mean = np.average(X, axis=0, weights=weights)

    variance = np.average(
        (X - mean) ** 2,
        axis=0,
        weights=weights,
    )

    scale = np.sqrt(variance)
    scale[scale < 1e-10] = 1.0

    Z = (X - mean) / scale
    design = np.column_stack([np.ones(len(Z)), Z])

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


def model_predict(model, X, baseline):
    Z = (X - model["mean"]) / model["scale"]
    design = np.column_stack([np.ones(len(Z)), Z])

    delta = design @ model["coefficients"]
    return np.clip(baseline + delta, 0.0, 10.0)


def evaluate(records, predictions):
    actual = np.asarray([r["actual"] for r in records])
    baseline = np.asarray([r["baseline"] for r in records])
    rid = np.asarray([r["RID"] for r in records])

    error = predictions - actual
    persistence_error = baseline - actual

    df = pd.DataFrame({
        "RID": rid,
        "model_abs": np.abs(error),
        "model_sq": error ** 2,
        "persistence_abs": np.abs(persistence_error),
        "persistence_sq": persistence_error ** 2,
    })

    per_person = df.groupby("RID").mean()

    correlation = np.nan
    if np.std(predictions) > 0 and np.std(actual) > 0:
        correlation = np.corrcoef(predictions, actual)[0, 1]

    return {
        "observations": len(actual),
        "participants": len(np.unique(rid)),
        "MAE": np.mean(np.abs(error)),
        "MSE": np.mean(error ** 2),
        "bias": np.mean(error),
        "correlation": correlation,
        "macro_MAE": per_person["model_abs"].mean(),
        "macro_MSE": per_person["model_sq"].mean(),
        "persistence_MAE": np.mean(np.abs(persistence_error)),
        "persistence_MSE": np.mean(persistence_error ** 2),
        "macro_persistence_MAE":
            per_person["persistence_abs"].mean(),
        "macro_persistence_MSE":
            per_person["persistence_sq"].mean(),
        "person_differences": (
            per_person["model_abs"]
            - per_person["persistence_abs"]
        ),
        "person_mse_differences": (
            per_person["model_sq"]
            - per_person["persistence_sq"]
        ),
    }


def feature_matrix(records, feature_set):
    return np.asarray([
        r[feature_set] for r in records
    ], dtype=float)


def prepare_features(records, feature_set):
    X = feature_matrix(records, feature_set)
    y = np.asarray([r["delta"] for r in records])
    baseline = np.asarray([r["baseline"] for r in records])
    return X, y, baseline


def fit_and_evaluate(train_records, valid_records,
                     feature_set, alpha):
    X_train, y_train, _ = prepare_features(
        train_records, feature_set
    )
    X_valid, _, baseline_valid = prepare_features(
        valid_records, feature_set
    )

    weights = participant_weights(train_records)

    model = fit_weighted_ridge(
        X_train, y_train, weights, alpha
    )

    predictions = model_predict(
        model, X_valid, baseline_valid
    )

    metrics = evaluate(valid_records, predictions)
    return model, predictions, metrics


def bootstrap_ci(values, seed=20261221, repetitions=20000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return np.nan, np.nan

    rng = np.random.RandomState(seed)
    samples = rng.choice(
        values,
        size=(repetitions, len(values)),
        replace=True,
    ).mean(axis=1)

    return tuple(np.percentile(samples, [2.5, 97.5]))


def main():
    os.makedirs(OUTPUT, exist_ok=True)

    validation_rows = []
    selected_rows = []
    oof_frames = []
    fold_summaries = []
    selected_models = []

    for fold in range(5):
        print("\n" + "=" * 75)
        print("FOLD", fold)

        data = load_six_region_split(
            split_id=fold,
            base_dir="dataset/processed",
            score="MMSE",
        )

        train_participants = prepare_participants(
            data["train"], GAMMA
        )
        valid_participants = prepare_participants(
            data["valid"], GAMMA
        )
        test_participants = prepare_participants(
            data["test"], GAMMA
        )

        train_records = make_dataset(train_participants)
        valid_records = make_dataset(valid_participants)
        test_records = make_dataset(test_participants)

        if not train_records or not valid_records or not test_records:
            raise RuntimeError(
                "Empty train, validation or test dataset in fold "
                + str(fold)
            )

        train_rids = set(r["RID"] for r in train_records)
        valid_rids = set(r["RID"] for r in valid_records)
        test_rids = set(r["RID"] for r in test_records)

        if train_rids & valid_rids:
            raise RuntimeError("Participant overlap: train and validation")
        if train_rids & test_rids:
            raise RuntimeError("Participant overlap: train and test")
        if valid_rids & test_rids:
            raise RuntimeError("Participant overlap: validation and test")

        print(
            "Training:", len(train_records), "observations,",
            len(train_rids), "participants"
        )
        print(
            "Validation:", len(valid_records), "observations,",
            len(valid_rids), "participants"
        )
        print(
            "Test:", len(test_records), "observations,",
            len(test_rids), "participants"
        )

        # Select features and alpha using validation macro-MAE.
        candidates = []

        for feature_set in FEATURE_SETS:
            for alpha in ALPHAS:
                _, _, metrics = fit_and_evaluate(
                    train_records,
                    valid_records,
                    feature_set,
                    alpha,
                )

                row = {
                    "fold": fold,
                    "feature_set": feature_set,
                    "alpha": alpha,
                    **{
                        k: v for k, v in metrics.items()
                        if not k.startswith("person_")
                    },
                }

                candidates.append(row)
                validation_rows.append(row)

        leaderboard = pd.DataFrame(candidates).sort_values(
            ["macro_MAE", "macro_MSE", "MAE", "MSE"]
        ).reset_index(drop=True)

        best = leaderboard.iloc[0]

        feature_set = str(best["feature_set"])
        alpha = float(best["alpha"])

        print("\nSelected using validation:")
        print(leaderboard.head(5).to_string(index=False))
        print("\nSelected:", feature_set, "| alpha:", alpha)

        selected_rows.append({
            "fold": fold,
            "feature_set": feature_set,
            "alpha": alpha,
            "validation_macro_MAE": best["macro_MAE"],
            "validation_macro_MSE": best["macro_MSE"],
            "validation_MAE": best["MAE"],
            "validation_MSE": best["MSE"],
        })

        # Refit on train + validation after hyperparameter selection.
        combined_records = train_records + valid_records

        X_fit, y_fit, _ = prepare_features(
            combined_records, feature_set
        )
        X_test, _, baseline_test = prepare_features(
            test_records, feature_set
        )

        fit_weights = participant_weights(combined_records)

        final_model = fit_weighted_ridge(
            X_fit,
            y_fit,
            fit_weights,
            alpha,
        )

        test_predictions = model_predict(
            final_model,
            X_test,
            baseline_test,
        )

        test_metrics = evaluate(
            test_records,
            test_predictions,
        )

        print("\nHELD-OUT TEST RESULTS")
        for metric in [
            "observations", "participants",
            "MAE", "MSE", "macro_MAE", "macro_MSE",
            "persistence_MAE", "persistence_MSE",
            "macro_persistence_MAE",
            "macro_persistence_MSE", "bias", "correlation",
        ]:
            print(f"{metric}: {test_metrics[metric]}")

        fold_summaries.append({
            "fold": fold,
            "feature_set": feature_set,
            "alpha": alpha,
            **{
                k: v for k, v in test_metrics.items()
                if not k.startswith("person_")
            },
        })

        frame = pd.DataFrame({
            "fold": fold,
            "RID": [r["RID"] for r in test_records],
            "elapsed_years": [r["elapsed"] for r in test_records],
            "MMSE_actual": [
                r["actual"] for r in test_records
            ],
            "MMSE_persistence": baseline_test,
            "MMSE_supervised": test_predictions,
            "absolute_error": np.abs(
                test_predictions
                - np.asarray([r["actual"] for r in test_records])
            ),
            "squared_error": (
                test_predictions
                - np.asarray([r["actual"] for r in test_records])
            ) ** 2,
        })

        oof_frames.append(frame)

        model_path = os.path.join(
            OUTPUT, f"fold{fold}_selected_model.npz"
        )

        np.savez(
            model_path,
            mean=final_model["mean"],
            scale=final_model["scale"],
            coefficients=final_model["coefficients"],
            alpha=alpha,
            feature_set=feature_set,
        )

    validation_df = pd.DataFrame(validation_rows)
    selected_df = pd.DataFrame(selected_rows)
    fold_df = pd.DataFrame(fold_summaries)
    oof = pd.concat(oof_frames, ignore_index=True)

    # Ensure each test participant is genuinely out of fold once.
    test_fold_counts = oof.groupby("RID")["fold"].nunique()
    repeated = test_fold_counts[test_fold_counts > 1]

    if len(repeated):
        raise RuntimeError(
            "Some participants appear in test sets across multiple folds: "
            + str(repeated.index.tolist()[:20])
        )

    validation_df.to_csv(
        os.path.join(OUTPUT, "validation_model_selection.csv"),
        index=False,
    )
    selected_df.to_csv(
        os.path.join(OUTPUT, "selected_models_by_fold.csv"),
        index=False,
    )
    fold_df.to_csv(
        os.path.join(OUTPUT, "test_metrics_by_fold.csv"),
        index=False,
    )
    oof.to_csv(
        os.path.join(OUTPUT, "fivefold_oof_predictions.csv"),
        index=False,
    )

    # Pooled out-of-fold observation-level results.
    actual = oof["MMSE_actual"].to_numpy()
    prediction = oof["MMSE_supervised"].to_numpy()
    persistence = oof["MMSE_persistence"].to_numpy()

    oof["model_abs"] = np.abs(prediction - actual)
    oof["model_sq"] = (prediction - actual) ** 2
    oof["persistence_abs"] = np.abs(persistence - actual)
    oof["persistence_sq"] = (persistence - actual) ** 2

    per_person = oof.groupby("RID").agg(
        model_MAE=("model_abs", "mean"),
        persistence_MAE=("persistence_abs", "mean"),
        model_MSE=("model_sq", "mean"),
        persistence_MSE=("persistence_sq", "mean"),
    )

    mae_difference = (
        per_person["model_MAE"]
        - per_person["persistence_MAE"]
    ).to_numpy()

    mse_difference = (
        per_person["model_MSE"]
        - per_person["persistence_MSE"]
    ).to_numpy()

    mae_ci = bootstrap_ci(mae_difference, 20261221)
    mse_ci = bootstrap_ci(mse_difference, 20261222)

    summary = {
        "folds": 5,
        "test_participants": oof["RID"].nunique(),
        "test_observations": len(oof),
        "OOF_MAE": oof["model_abs"].mean(),
        "OOF_MSE": oof["model_sq"].mean(),
        "OOF_bias": (prediction - actual).mean(),
        "OOF_correlation": np.corrcoef(prediction, actual)[0, 1],
        "persistence_MAE": oof["persistence_abs"].mean(),
        "persistence_MSE": oof["persistence_sq"].mean(),
        "participant_macro_MAE": per_person["model_MAE"].mean(),
        "participant_macro_MSE": per_person["model_MSE"].mean(),
        "persistence_macro_MAE": per_person["persistence_MAE"].mean(),
        "persistence_macro_MSE": per_person["persistence_MSE"].mean(),
        "participant_MAE_difference": mae_difference.mean(),
        "participant_MAE_CI_lower": mae_ci[0],
        "participant_MAE_CI_upper": mae_ci[1],
        "participant_MSE_difference": mse_difference.mean(),
        "participant_MSE_CI_lower": mse_ci[0],
        "participant_MSE_CI_upper": mse_ci[1],
        "participants_model_wins_MAE": int((mae_difference < 0).sum()),
        "participants_persistence_wins_MAE": int((mae_difference > 0).sum()),
    }

    pd.DataFrame([summary]).to_csv(
        os.path.join(OUTPUT, "fivefold_oof_summary.csv"),
        index=False,
    )

    print("\n" + "=" * 75)
    print("FIVE-FOLD OUT-OF-FOLD SUMMARY")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nSelected models by fold:")
    print(selected_df.to_string(index=False))

    print("\nSaved all outputs to:", OUTPUT)


if __name__ == "__main__":
    main()
