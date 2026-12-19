import os
import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA = "../dataset/processed/adni_split0.xls"
OUT = "../output/svr_fig5a_split0.xlsx"

FEATURES = [
    "mri_FRONT_norm",
    "mri_HIPPO_norm",
    "FRONTAL_SUVR",
    "HIPPOCAMPAL_SUVR",
    "PTGENDER_num",
    "APOEPOS",
    "CurAGE",
]

sheets = pd.read_excel(DATA, sheet_name=None)
train = sheets["train"]
valid = sheets["valid"]
test = sheets["test"]

def baseline_features(df):
    return (
        df[df["Years"] == 0]
        .sort_values("RID")
        .drop_duplicates("RID")
        .set_index("RID")[FEATURES]
    )

X_train = baseline_features(train)
X_valid = baseline_features(valid)
X_test = baseline_features(test)

predictions = []

for year in range(11):
    tr = train[train["Years"] == year].dropna(subset=["MMSE_norm"])
    va = valid[valid["Years"] == year].dropna(subset=["MMSE_norm"])
    te = test[test["Years"] == year].copy()

    tr = tr[tr["RID"].isin(X_train.index)]
    va = va[va["RID"].isin(X_valid.index)]

    if len(tr) < 2:
        print("Skipping year", year, "- insufficient training observations")
        continue

    model = SVR(kernel="rbf", C=1, epsilon=0.1, gamma=0.01)

    model.fit(
        X_train.loc[tr["RID"]].to_numpy(),
        tr["MMSE_norm"].to_numpy()
    )

    # Validation error is reported for transparency; paper does not
    # specify a separate year-specific model-selection procedure.
    if len(va):
        valid_pred = model.predict(X_valid.loc[va["RID"]].to_numpy())
        mae = mean_absolute_error(va["MMSE_norm"], valid_pred)
        print(f"Year {year}: train n={len(tr)}, valid n={len(va)}, "
              f"validation MAE={mae:.4f}")
    else:
        print(f"Year {year}: train n={len(tr)}, validation n=0")

    # Predict for every test participant, including those without
    # an observed MMSE score at this year.
    year_pred = model.predict(X_test.to_numpy())

    for rid, pred in zip(X_test.index, year_pred):
        predictions.append({
            "RID": rid,
            "Years": year,
            "svr_pred": float(pred)
        })

pred_df = pd.DataFrame(predictions)
test_truth = test[["RID", "Years", "MMSE_norm"]].copy()
result = pred_df.merge(test_truth, on=["RID", "Years"], how="left")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with pd.ExcelWriter(OUT) as writer:
    result.to_excel(writer, sheet_name="test_predictions", index=False)

    summary = (
        result.groupby("Years")
        .agg(
            svr_mean=("svr_pred", "mean"),
            svr_std=("svr_pred", "std"),
            observed_mean=("MMSE_norm", "mean"),
            observed_count=("MMSE_norm", "count"),
            participant_count=("RID", "nunique")
        )
        .reset_index()
    )
    summary.to_excel(writer, sheet_name="yearly_summary", index=False)

print("\nSaved:", OUT)
print("\nYearly SVR predictions:")
print(summary.to_string(index=False))
