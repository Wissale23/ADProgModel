import os
import numpy as np
import pandas as pd

from data.six_region_data import load_six_region_split
from trainer.train_six_region_forecast import prepare_participants

GAMMA = 2.1
ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
OUTPUT = "output/six_region_modality_ablation_5fold"

FEATURE_SETS = {
    "baseline_time": ("temporal",),
    "MRI_only": ("temporal", "health"),
    "PET_only": ("temporal", "pathology"),
    "MRI_PET_combined": ("temporal", "health", "pathology"),
}


def make_dataset(participants):
    records = []

    for patient in participants:
        baseline = float(patient["initial_mmse"])
        initial_year = float(patient["initial_year"])
        health = np.asarray(patient["health"], dtype=float)
        pathology = np.asarray(patient["pathology"], dtype=float)

        visits = patient["visits"].dropna(
            subset=["MMSE_norm", "Years"]
        )

        for _, row in visits.iterrows():
            actual = float(row["MMSE_norm"])
            elapsed = float(row["Years"]) - initial_year

            if not np.isfinite([baseline, actual, elapsed]).all():
                continue
            if elapsed < 0:
                continue
            if not np.isfinite(health).all():
                continue
            if not np.isfinite(pathology).all():
                continue

            records.append({
                "RID": patient["RID"],
                "actual": actual,
                "baseline": baseline,
                "elapsed": elapsed,
                "delta": actual - baseline,

                "temporal": np.array([
                    baseline,
                    elapsed,
                    elapsed ** 2,
                ], dtype=float),

                "health": health.copy(),
                "pathology": pathology.copy(),
            })

    return records


def build_X(records, feature_set):
    components = FEATURE_SETS[feature_set]
    return np.column_stack([
        np.concatenate([
            np.atleast_1d(record[name])
            for name in components
        ])
        for record in records
    ]).T


def participant_weights(records):
    rids = np.asarray([r["RID"] for r in records])
    _, inverse, counts = np.unique(
        rids, return_inverse=True, return_counts=True
    )
    weights = 1.0 / counts[inverse]
    return weights / weights.mean()


def fit_ridge(X, y, weights, alpha):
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


def predict(model, X, baseline):
    Z = (X - model["mean"]) / model["scale"]
    design = np.column_stack([np.ones(len(Z)), Z])
    delta = design @ model["coefficients"]
    return np.clip(baseline + delta, 0.0, 10.0)


def evaluate(records, predictions):
    actual = np.asarray([r["actual"] for r in records])
    baseline = np.asarray([r["baseline"] for r in records])
    rids = np.asarray([r["RID"] for r in records])

    error = predictions - actual
    persistence_error = baseline - actual

    person = pd.DataFrame({
        "RID": rids,
        "model_abs": np.abs(error),
        "model_sq": error ** 2,
        "persistence_abs": np.abs(persistence_error),
        "persistence_sq": persistence_error ** 2,
    }).groupby("RID").mean()

    correlation = np.nan
    if np.std(predictions) > 0 and np.std(actual) > 0:
        correlation = np.corrcoef(predictions, actual)[0, 1]

    return {
        "observations": len(actual),
        "participants": len(person),
        "MAE": np.mean(np.abs(error)),
        "MSE": np.mean(error ** 2),
        "bias": np.mean(error),
        "correlation": correlation,
        "macro_MAE": person["model_abs"].mean(),
        "macro_MSE": person["model_sq"].mean(),
        "persistence_MAE": np.mean(np.abs(persistence_error)),
        "persistence_MSE": np.mean(persistence_error ** 2),
        "macro_persistence_MAE": person["persistence_abs"].mean(),
        "macro_persistence_MSE": person["persistence_sq"].mean(),
        "person": person,
    }


def bootstrap_ci(values, seed, repetitions=20000):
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
    fold_test_rows = []
    oof_frames = []

    for fold in range(5):
        print("\n" + "=" * 75)
        print("FOLD", fold)

        data = load_six_region_split(
            split_id=fold,
            base_dir="dataset/processed",
            score="MMSE",
        )

        train_p = prepare_participants(data["train"], GAMMA)
        valid_p = prepare_participants(data["valid"], GAMMA)
        test_p = prepare_participants(data["test"], GAMMA)

        train = make_dataset(train_p)
        valid = make_dataset(valid_p)
        test = make_dataset(test_p)

        train_ids = set(r["RID"] for r in train)
        valid_ids = set(r["RID"] for r in valid)
        test_ids = set(r["RID"] for r in test)

        if train_ids & valid_ids or train_ids & test_ids or valid_ids & test_ids:
            raise RuntimeError("Participant leakage between fold splits")

        print(
            "Participants — train:", len(train_ids),
            "| valid:", len(valid_ids),
            "| test:", len(test_ids)
        )

        for feature_set in FEATURE_SETS:
            X_train = build_X(train, feature_set)
            X_valid = build_X(valid, feature_set)

            y_train = np.asarray([r["delta"] for r in train])
            baseline_valid = np.asarray([r["baseline"] for r in valid])
            weights = participant_weights(train)

            # Select alpha exclusively using validation participants.
            candidates = []

            for alpha in ALPHAS:
                model = fit_ridge(
                    X_train, y_train, weights, alpha
                )
                predictions = predict(
                    model, X_valid, baseline_valid
                )
                metrics = evaluate(valid, predictions)

                row = {
                    "fold": fold,
                    "feature_set": feature_set,
                    "alpha": alpha,
                    **{
                        k: v for k, v in metrics.items()
                        if k != "person"
                    },
                }
                candidates.append(row)
                validation_rows.append(row)

            leaderboard = pd.DataFrame(candidates).sort_values(
                ["macro_MAE", "macro_MSE", "MAE", "MSE"]
            ).reset_index(drop=True)

            best = leaderboard.iloc[0]
            alpha = float(best["alpha"])

            selected_rows.append({
                "fold": fold,
                "feature_set": feature_set,
                "alpha": alpha,
                "validation_macro_MAE": best["macro_MAE"],
                "validation_macro_MSE": best["macro_MSE"],
                "validation_MAE": best["MAE"],
                "validation_MSE": best["MSE"],
            })

            # Refit the selected model on train + validation.
            combined = train + valid
            X_combined = build_X(combined, feature_set)
            y_combined = np.asarray([r["delta"] for r in combined])
            fit_weights = participant_weights(combined)

            final_model = fit_ridge(
                X_combined, y_combined, fit_weights, alpha
            )

            X_test = build_X(test, feature_set)
            baseline_test = np.asarray([r["baseline"] for r in test])

            predictions = predict(
                final_model, X_test, baseline_test
            )

            metrics = evaluate(test, predictions)

            fold_test_rows.append({
                "fold": fold,
                "feature_set": feature_set,
                "alpha": alpha,
                **{
                    k: v for k, v in metrics.items()
                    if k != "person"
                },
            })

            frame = pd.DataFrame({
                "fold": fold,
                "feature_set": feature_set,
                "alpha": alpha,
                "RID": [r["RID"] for r in test],
                "elapsed_years": [r["elapsed"] for r in test],
                "MMSE_actual": [r["actual"] for r in test],
                "MMSE_persistence": baseline_test,
                "MMSE_prediction": predictions,
            })

            frame["absolute_error"] = abs(
                frame["MMSE_prediction"] - frame["MMSE_actual"]
            )
            frame["squared_error"] = (
                frame["MMSE_prediction"] - frame["MMSE_actual"]
            ) ** 2

            oof_frames.append(frame)

            np.savez(
                os.path.join(
                    OUTPUT,
                    f"fold{fold}_{feature_set}_model.npz",
                ),
                mean=final_model["mean"],
                scale=final_model["scale"],
                coefficients=final_model["coefficients"],
                alpha=alpha,
            )

            print(
                f"{feature_set:20s} | alpha={alpha:8.3f} | "
                f"test MAE={metrics['MAE']:.5f} | "
                f"test MSE={metrics['MSE']:.5f} | "
                f"persistence MAE={metrics['persistence_MAE']:.5f}"
            )

    validation_df = pd.DataFrame(validation_rows)
    selected_df = pd.DataFrame(selected_rows)
    fold_df = pd.DataFrame(fold_test_rows)
    oof = pd.concat(oof_frames, ignore_index=True)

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

    # Verify all four feature sets use exactly the same held-out cohort.
    cohort_sets = {}
    for feature_set in FEATURE_SETS:
        g = oof[oof["feature_set"] == feature_set]
        counts = g.groupby("RID")["fold"].nunique()

        if (counts > 1).any():
            raise RuntimeError(
                "Participant appears in multiple held-out folds"
            )

        cohort_sets[feature_set] = set(g["RID"].unique())

    first_cohort = next(iter(cohort_sets.values()))
    if any(s != first_cohort for s in cohort_sets.values()):
        raise RuntimeError("Feature sets do not share an identical test cohort")

    # Calculate pooled OOF performance and participant-matched comparisons.
    summary_rows = []
    person_tables = {}

    for feature_set in FEATURE_SETS:
        g = oof[oof["feature_set"] == feature_set].copy()

        actual = g["MMSE_actual"].to_numpy()
        prediction = g["MMSE_prediction"].to_numpy()
        persistence = g["MMSE_persistence"].to_numpy()

        g["model_abs"] = np.abs(prediction - actual)
        g["model_sq"] = (prediction - actual) ** 2
        g["persistence_abs"] = np.abs(persistence - actual)
        g["persistence_sq"] = (persistence - actual) ** 2

        person = g.groupby("RID").agg(
            model_MAE=("model_abs", "mean"),
            model_MSE=("model_sq", "mean"),
            persistence_MAE=("persistence_abs", "mean"),
            persistence_MSE=("persistence_sq", "mean"),
        )

        person_tables[feature_set] = person

        summary_rows.append({
            "feature_set": feature_set,
            "test_participants": person.shape[0],
            "test_observations": len(g),
            "OOF_MAE": g["model_abs"].mean(),
            "OOF_MSE": g["model_sq"].mean(),
            "OOF_bias": (prediction - actual).mean(),
            "OOF_correlation": np.corrcoef(prediction, actual)[0, 1],
            "participant_macro_MAE": person["model_MAE"].mean(),
            "participant_macro_MSE": person["model_MSE"].mean(),
            "persistence_MAE": g["persistence_abs"].mean(),
            "persistence_MSE": g["persistence_sq"].mean(),
            "persistence_macro_MAE": person["persistence_MAE"].mean(),
            "persistence_macro_MSE": person["persistence_MSE"].mean(),
        })

    summary = pd.DataFrame(summary_rows)

    # Paired bootstrap comparisons against baseline-time and persistence.
    paired_rows = []

    base = person_tables["baseline_time"]

    for feature_set in FEATURE_SETS:
        person = person_tables[feature_set].loc[base.index]

        for comparator_name, comparator in [
            ("baseline_time", base),
        ]:
            if feature_set == comparator_name:
                continue

            for metric in ["MAE", "MSE"]:
                difference = (
                    person[f"model_{metric}"]
                    - comparator[f"model_{metric}"]
                ).to_numpy()

                ci = bootstrap_ci(
                    difference,
                    20261221 + len(paired_rows),
                )

                paired_rows.append({
                    "feature_set": feature_set,
                    "comparison": comparator_name,
                    "metric": metric,
                    "mean_paired_difference": difference.mean(),
                    "CI_lower": ci[0],
                    "CI_upper": ci[1],
                    "participants_model_better": int((difference < 0).sum()),
                    "participants_baseline_better": int((difference > 0).sum()),
                })

        for metric in ["MAE", "MSE"]:
            difference = (
                person[f"model_{metric}"]
                - person[f"persistence_{metric}"]
            ).to_numpy()

            ci = bootstrap_ci(
                difference,
                20261222 + len(paired_rows),
            )

            paired_rows.append({
                "feature_set": feature_set,
                "comparison": "persistence",
                "metric": metric,
                "mean_paired_difference": difference.mean(),
                "CI_lower": ci[0],
                "CI_upper": ci[1],
                "participants_model_better": int((difference < 0).sum()),
                "participants_baseline_better": int((difference > 0).sum()),
            })

    paired = pd.DataFrame(paired_rows)

    summary.to_csv(
        os.path.join(OUTPUT, "fivefold_oof_summary.csv"),
        index=False,
    )
    paired.to_csv(
        os.path.join(OUTPUT, "paired_participant_comparisons.csv"),
        index=False,
    )

    print("\n" + "=" * 85)
    print("FIVE-FOLD OUT-OF-FOLD MODALITY COMPARISON")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\nPAIRED PARTICIPANT-LEVEL COMPARISONS")
    print(paired.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\nSELECTED REGULARISATION BY FOLD")
    print(selected_df.to_string(index=False))

    print("\nIdentical held-out participants across all four feature sets:",
          len(first_cohort))
    print("Outputs saved to:", OUTPUT)


if __name__ == "__main__":
    main()
