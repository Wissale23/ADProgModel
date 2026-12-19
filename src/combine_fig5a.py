import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

out = Path("../output")
years = list(range(11))

# ---------- Load RL results ----------
rl_file = out / "fig5a_rl_fivefold_seedavg.xlsx"
rl = pd.read_excel(rl_file, sheet_name="participant_predictions")

rl = rl[["RID", "Years", "cogsc_rl", "cogsc"]].copy()
rl = rl.rename(columns={
    "cogsc_rl": "Proposed (with RL)",
    "cogsc": "Ground truth"
})

# ---------- Load five baseline folds ----------
def load_folds(prefix, prediction_column, method_name):
    frames = []

    for fold in range(5):
        filename = out / f"{prefix}_fold{fold}.xlsx"

        if not filename.exists():
            raise FileNotFoundError(f"Missing file: {filename}")

        df = pd.read_excel(filename)
        df = df[["RID", "Years", prediction_column]].copy()
        df = df.rename(columns={prediction_column: method_name})

        frames.append(df)

        print(
            f"{method_name}: fold {fold}, "
            f"{df['RID'].nunique()} participants, {len(df)} rows"
        )

    combined = pd.concat(frames, ignore_index=True)

    if combined.duplicated(["RID", "Years"]).any():
        raise ValueError(f"Duplicate participant-year records in {method_name}")

    return combined


without_rl = load_folds(
    "without_rl", "without_rl_pred", "Proposed (without RL)"
)

svr = load_folds("svr", "svr_pred", "SVR")

minirnn = load_folds("minirnn", "minirnn_pred", "miniRNN")

# ---------- Validate participant coverage ----------
rl_rids = set(rl["RID"].unique())
print("\nRL participants:", len(rl_rids))

for name, df in [
    ("Without RL", without_rl),
    ("SVR", svr),
    ("miniRNN", minirnn)
]:
    rids = set(df["RID"].unique())
    print(f"{name} participants: {len(rids)}")

    if rids != rl_rids:
        raise ValueError(
            f"{name} participant set differs from RL. "
            f"Missing: {len(rl_rids - rids)}, "
            f"extra: {len(rids - rl_rids)}"
        )

# ---------- Merge predictions ----------
merged = rl.merge(without_rl, on=["RID", "Years"], how="outer")
merged = merged.merge(svr, on=["RID", "Years"], how="outer")
merged = merged.merge(minirnn, on=["RID", "Years"], how="outer")

methods = [
    "Ground truth",
    "Proposed (with RL)",
    "Proposed (without RL)",
    "SVR",
    "miniRNN"
]

print("\nPrediction coverage:")
for method in methods:
    print(f"{method}: {merged[method].notna().sum()} / {len(merged)}")

# ---------- Calculate yearly mean, SD and coverage ----------
summary = (
    merged.groupby("Years")[methods]
    .agg(["mean", "std", "count"])
)

summary.columns = [
    f"{method}_{stat}" for method, stat in summary.columns
]
summary = summary.reset_index()

print("\nYEARLY MEAN PREDICTIONS")
for _, row in summary.iterrows():
    year = int(row["Years"])
    print(f"\nYear {year}")

    for method in methods:
        mean = row[f"{method}_mean"]
        sd = row[f"{method}_std"]
        count = int(row[f"{method}_count"])

        print(
            f"  {method}: mean={mean:.4f}, "
            f"SD={sd:.4f}, n={count}"
        )

# ---------- Save combined Excel workbook ----------
xlsx_path = out / "fig5a_combined_five_methods.xlsx"

with pd.ExcelWriter(xlsx_path) as writer:
    merged.to_excel(
        writer,
        sheet_name="participant_predictions",
        index=False
    )
    summary.to_excel(
        writer,
        sheet_name="mean_trajectory",
        index=False
    )

# ---------- Plot mean trajectories with shaded SD ----------
plt.figure(figsize=(9, 6))

styles = {
    "Ground truth": {"marker": "o", "linestyle": "-"},
    "Proposed (with RL)": {"marker": "s", "linestyle": "-"},
    "Proposed (without RL)": {"marker": "^", "linestyle": "--"},
    "SVR": {"marker": "D", "linestyle": "-."},
    "miniRNN": {"marker": "v", "linestyle": ":"}
}

for method in methods:
    x = summary["Years"].to_numpy()
    mean = summary[f"{method}_mean"].to_numpy()
    sd = summary[f"{method}_std"].to_numpy()

    line, = plt.plot(
        x,
        mean,
        label=method,
        linewidth=2,
        markersize=5,
        **styles[method]
    )

    plt.fill_between(
        x,
        mean - sd,
        mean + sd,
        color=line.get_color(),
        alpha=0.15
    )

plt.xlim(0, 10)
plt.ylim(8, 10.3)
plt.xticks(years)
plt.yticks(np.arange(8, 10.31, 0.2))

plt.xlabel("Years")
plt.ylabel("Cognition score")
plt.title("Alzheimer's Disease Progression Forecast")
plt.legend()
plt.grid(True, alpha=0.25)
plt.tight_layout()

png_path = out / "fig5a_combined_five_methods.png"
plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.close()

print("\nSUCCESS")
print("Excel:", xlsx_path.resolve())
print("Figure:", png_path.resolve())
