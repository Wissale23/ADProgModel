import os
import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA = "../dataset/processed/synthetic_split0.xls"
OUT = "../output/synthetic_svr_predictions.xlsx"

FEATURES = [
    "reg1_mri",
    "reg2_mri",
    "reg1_av45",
    "reg2_av45",
    "demog1",
    "demog2",
]

sheets = pd.read_excel(DATA, sheet_name=None)
train = sheets["train"]
test = sheets["test"]

def baseline_features(df):
    return (
        df[df["Years"] == 0]
        .sort_values("RID")
        .drop_duplicates("RID")
        .set_index("RID")[FEATURES]
    )

X_train = baseline_features(train)
X_test = baseline_features(test)

predictions = []

for year in range(11):
    tr = train[train["Years"] == year].dropna(subset=["cogsc"])

    tr = tr[tr["RID"].isin(X_train.index)]

    if len(tr) < 2:
        print("Skipping year", year)
        continue

    model = SVR(kernel="rbf", C=1, epsilon=0.1, gamma=0.01)

    model.fit(
        X_train.loc[tr["RID"]].to_numpy(),
        tr["cogsc"].to_numpy()
    )

    year_pred = model.predict(X_test.to_numpy())

    for rid, pred in zip(X_test.index, year_pred):
        predictions.append({
            "RID": rid,
            "Years": year,
            "svr_pred": float(pred)
        })

pred_df = pd.DataFrame(predictions)

truth = test[["RID", "Years", "cogsc"]].copy()
result = pred_df.merge(truth, on=["RID", "Years"], how="left")

valid = result.dropna(subset=["cogsc"])
mae = mean_absolute_error(valid["cogsc"], valid["svr_pred"])
mse = mean_squared_error(valid["cogsc"], valid["svr_pred"])

os.makedirs("../output", exist_ok=True)

with pd.ExcelWriter(OUT) as writer:
    result.to_excel(writer, sheet_name="test_predictions", index=False)

    pd.DataFrame([{
        "n": len(valid),
        "participants": valid["RID"].nunique(),
        "MAE": mae,
        "MSE": mse
    }]).to_excel(writer, sheet_name="metrics", index=False)

print("\nSynthetic SVR results")
print("Participants:", valid["RID"].nunique())
print("Valid observations:", len(valid))
print(f"MAE: {mae:.6f}")
print(f"MSE: {mse:.6f}")
print("Saved:", OUT)
