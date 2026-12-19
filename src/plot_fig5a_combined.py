import glob
import os
import pandas as pd
import matplotlib.pyplot as plt

OUT = "../output"
DATA = "../dataset/processed/adni_split0.xls"

# Ground truth: TEST participants only, to match the prediction cohort.
sheets = pd.read_excel(DATA, sheet_name=None)
all_data = pd.concat(
    [sheets[name] for name in ["train", "valid", "test"]],
    ignore_index=True
)
if all_data["RID"].nunique() != 160:
    raise ValueError("Expected 160 unique ADNI participants")

curves = {
    "Ground truth": all_data.groupby("Years")["MMSE_norm"].agg(["mean", "std"])
}

# Without RL
wo = pd.read_excel(f"{OUT}/control_mod_adni_split0.xlsx")
curves["Without RL"] = wo.groupby("Years")["MMSE_norm_pred"].agg(["mean", "std"])

# SVR
svr = pd.read_excel(f"{OUT}/svr_fig5a_split0.xlsx", sheet_name="test_predictions")
curves["SVR"] = svr.groupby("Years")["svr_pred"].agg(["mean", "std"])

# miniRNN (forecast horizon is six years)
mini = pd.read_excel(f"{OUT}/minirnn_fig5a_split0.xlsx", sheet_name="test_predictions")
curves["miniRNN"] = mini.groupby("Years")["MMSE_pred"].agg(["mean", "std"])

# Proposed RL: seed 2 only
matches = glob.glob(
    f"{OUT}/adni_split0_TRPO_*_1000_1000_*_seed2/*.xlsx"
)
if len(matches) != 1:
    raise RuntimeError(f"Expected one RL seed-2 workbook; found {len(matches)}")

rl = pd.read_excel(matches[0], sheet_name="test")
curves["With RL"] = rl.groupby("Years")["cogsc_rl"].agg(["mean", "std"])

# Verify all methods use exactly the same 32 test participants.
expected = set(pd.read_excel(DATA, sheet_name="test")["RID"].dropna().unique())
print("Prediction test participants:", len(expected))

for name, frame in [
    ("Without RL", wo), ("SVR", svr), ("miniRNN", mini), ("With RL", rl)
]:
    actual = set(frame["RID"].dropna().unique())
    if actual != expected:
        raise ValueError(
            f"{name} has {len(actual)} participants; "
            f"expected the same {len(expected)} test participants. "
            f"Missing: {len(expected-actual)}, extra: {len(actual-expected)}"
        )
    print(f"{name}: verified {len(actual)} matching participants")

# Plot mean cognition and standard-deviation bands.
fig, ax = plt.subplots(figsize=(10, 6))
styles = {
    "With RL": "-",
    "miniRNN": "--",
    "SVR": "-.",
    "Without RL": ":",
    "Ground truth": "-"
}

for name, stats in curves.items():
    stats = stats.sort_index()
    x = stats.index.to_numpy()
    mean = stats["mean"].to_numpy()
    std = stats["std"].fillna(0).to_numpy()
    line, = ax.plot(x, mean, styles[name], marker="o", linewidth=2, label=name)
    ax.fill_between(x, mean - std, mean + std, color=line.get_color(), alpha=0.12)

ax.set(
    xlabel="Years from baseline",
    ylabel="Normalised MMSE",
    title="Figure 5A comparison — ADNI split 0 test cohort (32 participants)"
)
ax.set_xticks(range(11))
ax.set_xlim(0, 10)
ax.grid(True, alpha=0.25)
ax.legend()
fig.tight_layout()

png = f"{OUT}/fig5a_extended_minirnn_seed2.png"
xlsx = f"{OUT}/fig5a_extended_minirnn_seed2.xlsx"
fig.savefig(png, dpi=300, bbox_inches="tight")

with pd.ExcelWriter(xlsx) as writer:
    for name, stats in curves.items():
        stats.to_excel(writer, sheet_name=name[:31])

print("\nSaved:", png)
print("Saved:", xlsx)
print("\nMean predictions by year:")
for name, stats in curves.items():
    print(f"\n{name}\n{stats['mean'].round(3).to_string()}")

plt.show()
