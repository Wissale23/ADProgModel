import os
import numpy as np
import pandas as pd

from data.six_region_data import load_six_region_split
from trainer.train_six_region_forecast import prepare_participants

OUT = "output/rate_forecast_m24_split1"
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

def make_data(participants):
    X, y, baseline, rids, elapsed_values = [], [], [], [], []

    for p in participants:
        b = float(p["initial_mmse"])
        tpo = float(p["tpo"])
        health = np.asarray(p["health"], dtype=float)
        pathology = np.asarray(p["pathology"], dtype=float)

        visits = p["visits"].dropna(
            subset=["MMSE_norm", "Years"]
        )

        for _, row in visits.iterrows():
            t = float(row["Years"]) - float(p["initial_year"])
            actual = float(row["MMSE_norm"])

            if t <= 0 or not np.isfinite(actual):
                continue

            # All terms vanish at t=0, enforcing the baseline condition.
            features = np.concatenate([
                [t, t*t, t*b, t*tpo],
                t * health,
                t * pathology,
            ])

            X.append(features)
            y.append(actual - b)
            baseline.append(b)
            rids.append(p["RID"])
            elapsed_values.append(t)

    return (
        np.asarray(X), np.asarray(y), np.asarray(baseline),
        np.asarray(rids), np.asarray(elapsed_values)
    )


def participant_weights(rids):
    _, inverse, counts = np.unique(
        rids, return_inverse=True, return_counts=True
    )
    w = 1.0 / counts[inverse]
    return w / w.mean()


def fit_rate_ridge(X, y, weights, alpha):
    # Scale without centring: X=0 at t=0 must remain X_scaled=0.
    scale = np.sqrt(np.average(X**2, axis=0, weights=weights))
    scale[scale < 1e-10] = 1.0
    Z = X / scale

    lhs = Z.T @ (weights[:, None] * Z)
    lhs += alpha * np.eye(Z.shape[1])
    rhs = Z.T @ (weights * y)

    coef = np.linalg.solve(lhs, rhs)
    return {"scale": scale, "coef": coef, "alpha": alpha}


def predict(model, X, baseline):
    delta = (X / model["scale"]) @ model["coef"]
    return np.clip(baseline + delta, 0.0, 10.0)


def metrics(actual, prediction, baseline, rids):
    err = prediction - actual
    persistence_err = baseline - actual

    temp = pd.DataFrame({
        "RID": rids,
        "model": np.abs(err),
        "persistence": np.abs(persistence_err),
    })
    macro = temp.groupby("RID").mean()

    return {
        "MAE": np.mean(np.abs(err)),
        "MSE": np.mean(err**2),
        "bias": np.mean(err),
        "macro_MAE": macro["model"].mean(),
        "persistence_MAE": np.mean(np.abs(persistence_err)),
        "persistence_MSE": np.mean(persistence_err**2),
        "macro_persistence_MAE": macro["persistence"].mean(),
    }


def main():
    os.makedirs(OUT, exist_ok=True)

    data = load_six_region_split(
        split_id=1, base_dir="dataset/processed", score="MMSE"
    )
    train_p = prepare_participants(data["train"], 2.1)
    valid_p = prepare_participants(data["valid"], 2.1)

    Xtr, ytr, _, ridtr, _ = make_data(train_p)
    Xv, yv, bv, ridv, tv = make_data(valid_p)

    weights = participant_weights(ridtr)
    actual = bv + yv

    print("Training observations:", len(ytr))
    print("Training participants:", len(np.unique(ridtr)))
    print("Validation observations:", len(yv))
    print("Validation participants:", len(np.unique(ridv)))

    rows = []
    models = {}

    for alpha in ALPHAS:
        model = fit_rate_ridge(Xtr, ytr, weights, alpha)
        pred = predict(model, Xv, bv)
        result = metrics(actual, pred, bv, ridv)

        rows.append({"alpha": alpha, **result})
        models[alpha] = model

        print(
            f"alpha={alpha:8.3f} | "
            f"MAE={result['MAE']:.6f} | "
            f"MSE={result['MSE']:.6f} | "
            f"macro MAE={result['macro_MAE']:.6f} | "
            f"bias={result['bias']:+.5f}"
        )

    board = pd.DataFrame(rows).sort_values(
        ["macro_MAE", "MAE"]
    ).reset_index(drop=True)

    board.to_csv(f"{OUT}/validation_leaderboard.csv", index=False)

    # Select using participant-macro MAE, not test data.
    best_alpha = float(board.iloc[0]["alpha"])
    best_model = models[best_alpha]
    best_pred = predict(best_model, Xv, bv)

    predictions = pd.DataFrame({
        "RID": ridv,
        "elapsed_years": tv,
        "MMSE_actual": actual,
        "MMSE_persistence": bv,
        "MMSE_rate_model": best_pred,
    })
    predictions.to_csv(
        f"{OUT}/best_validation_predictions.csv", index=False
    )

    # Compare with the previous regional ridge validation result.
    previous = pd.read_csv(
        "output/supervised_m24_split1/best_validation_predictions.csv"
    )
    old_error = abs(
        previous["MMSE_supervised"] - previous["MMSE_actual"]
    )
    old_persistence = abs(
        previous["MMSE_persistence"] - previous["MMSE_actual"]
    )

    print("\nSELECTED RATE MODEL")
    print("Alpha:", best_alpha)
    print(board.iloc[0].to_string())
    print("\nPREVIOUS REGIONAL MODEL")
    print("Observation MAE:", old_error.mean())
    print("Persistence MAE:", old_persistence.mean())
    print("\nSaved:", OUT)


if __name__ == "__main__":
    main()
