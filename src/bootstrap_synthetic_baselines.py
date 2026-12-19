import numpy as np
import pandas as pd

FILES = {
    "SVR": ("output/synthetic_svr_predictions.xlsx", "test_predictions",
            "svr_pred"),
    "Proposed without RL": ("output/synthetic_without_rl_predictions.xlsx",
                            "Sheet1", "without_rl_pred")
}

rng = np.random.default_rng(2026)
N_BOOT = 10000

for method, (file, sheet, pred_col) in FILES.items():
    df = pd.read_excel(file, sheet_name=sheet)
    df = df.dropna(subset=["RID", "cogsc", pred_col])

    participants = df["RID"].unique()
    mae_boot, mse_boot = [], []

    for _ in range(N_BOOT):
        sampled = rng.choice(participants, size=len(participants), replace=True)
        sample = pd.concat(
            [df[df["RID"] == rid] for rid in sampled],
            ignore_index=True
        )
        errors = sample[pred_col].to_numpy() - sample["cogsc"].to_numpy()
        mae_boot.append(np.mean(np.abs(errors)))
        mse_boot.append(np.mean(errors ** 2))

    errors = df[pred_col].to_numpy() - df["cogsc"].to_numpy()

    print(f"\n{method}")
    print(f"Participants: {len(participants)}")
    print(f"Observations: {len(df)}")
    print(f"MAE: {np.mean(np.abs(errors)):.6f}")
    print(f"MAE 95% CI: {np.percentile(mae_boot, 2.5):.6f} – "
          f"{np.percentile(mae_boot, 97.5):.6f}")
    print(f"MSE: {np.mean(errors**2):.6f}")
    print(f"MSE 95% CI: {np.percentile(mse_boot, 2.5):.6f} – "
          f"{np.percentile(mse_boot, 97.5):.6f}")
