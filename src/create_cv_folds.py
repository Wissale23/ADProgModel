import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from models import param_estimation_v1 as prestm

DATA = "../dataset/processed"
SOURCE = os.path.join(DATA, "adni_split0.xls")

# Load the existing split. Fold 0 will remain unchanged.
original = {
    s: pd.read_excel(SOURCE, sheet_name=s)
    for s in ["train", "valid", "test"]
}

rid_sets = {s: set(df.RID.unique()) for s, df in original.items()}

assert not (rid_sets["train"] & rid_sets["valid"])
assert not (rid_sets["train"] & rid_sets["test"])
assert not (rid_sets["valid"] & rid_sets["test"])

all_rows = pd.concat(original.values(), ignore_index=True)
all_rids = set(all_rows.RID.unique())
fold0_test = rid_sets["test"]

print("Total participants:", len(all_rids))
print("Existing fold 0 test participants:", len(fold0_test))

# Obtain one baseline demographic record per participant.
baseline = (
    all_rows[all_rows.Years == 0]
    .sort_values("RID")
    .drop_duplicates("RID")
    [["RID", "PTGENDER", "APOEPOS"]]
    .copy()
)

assert set(baseline.RID) == all_rids

baseline["group"] = (
    baseline.PTGENDER.astype(str) + "_" +
    baseline.APOEPOS.astype(str)
)

# Split the remaining 128 participants into four disjoint test groups.
remaining = baseline[~baseline.RID.isin(fold0_test)].copy()

print("Participants remaining for folds 1-4:", len(remaining))
print("Demographic group counts:")
print(remaining["group"].value_counts())

skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

test_groups = []
for _, test_idx in skf.split(remaining.RID, remaining.group):
    test_groups.append(set(remaining.iloc[test_idx].RID))

assert len(set.union(*test_groups)) == len(remaining)
assert sum(len(x) for x in test_groups) == len(remaining)

# Parameter-estimation settings copied from ParameterEstimation.ipynb.
dfcolnms = prestm.ColumnNames(
    "RID", "Years", "CurAGE", "MMSE_norm",
    "mri_HIPPO_norm", "mri_FRONT_norm",
    "HIPPOCAMPAL_SUVR", "FRONTAL_SUVR"
)

dticlinfo = prestm.DTIMat(np.matrix([[0, 1], [1, 0]]))

demog_features = ["PTGENDER", "APOEPOS"]
pmdf_col_list = [
    "RID", "beta_estm", "alpha1_estm",
    "alpha2_gamma_estm", "tpo_estm"
]

# Generate folds 1-4.
for fold, test_rids in enumerate(test_groups, start=1):

    print(f"\nGenerating fold {fold}...")

    pool_rids = all_rids - test_rids
    pool_meta = baseline[baseline.RID.isin(pool_rids)].copy()

    train_rids, valid_rids = train_test_split(
        pool_meta.RID.values,
        test_size=0.20,
        random_state=100 + fold,
        stratify=pool_meta.group
    )

    split = {
        "train": all_rows[all_rows.RID.isin(train_rids)].copy(),
        "valid": all_rows[all_rows.RID.isin(valid_rids)].copy(),
        "test": all_rows[all_rows.RID.isin(test_rids)].copy()
    }

    # Check participant-level separation and sizes.
    sets = {s: set(d.RID.unique()) for s, d in split.items()}
    assert not (sets["train"] & sets["valid"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["valid"] & sets["test"])
    assert len(sets["test"]) == 32

    print(
        "Participants:",
        {s: len(sets[s]) for s in sets}
    )

    # Save the split workbook.
    split_path = os.path.join(DATA, f"adni_split{fold}.xls")
    with pd.ExcelWriter(split_path, engine="xlwt") as writer:
        for sheet, df in split.items():
            df.to_excel(writer, sheet_name=sheet, index=False)

    # Estimate parameters using TRAIN participants only.
    train_df = split["train"]

    grouptypedf = (
        train_df[demog_features]
        .value_counts()
        .reset_index()[demog_features]
    )

    pmdf, grouptypedf = prestm.compute_all_params_woY_bygroup(
        train_df, dfcolnms, dticlinfo, grouptypedf
    )

    # Assign training-derived group parameters to validation and test.
    for sheet in ["valid", "test"]:

        vdf = split[sheet].copy()
        vdf.set_index(demog_features, inplace=True)

        nvdf = vdf.merge(
            grouptypedf.set_index(demog_features),
            how="left",
            left_index=True,
            right_index=True
        ).reset_index()

        nvdf["tpo_estm"] = np.floor(nvdf["CurAGE"]) - 50

        extra = nvdf.loc[nvdf.Years == 0, pmdf_col_list]

        if extra[["beta_estm", "alpha1_estm",
                  "alpha2_gamma_estm", "tpo_estm"]].isna().any().any():
            raise ValueError(
                f"Missing parameter estimates in fold {fold}, {sheet}"
            )

        pmdf = pd.concat([pmdf, extra], ignore_index=True)

    # Save the parameter workbook in the format expected by trainer_tf.py.
    param_path = os.path.join(DATA, f"adni_split{fold}_parameters.xls")

    with pd.ExcelWriter(param_path, engine="xlwt") as writer:
        pmdf.to_excel(
            writer,
            sheet_name="MMSE_norm_PTGENDER_APOEPOS",
            index=False
        )

    print("Saved:", split_path)
    print("Saved:", param_path)
    print("Parameter rows:", len(pmdf))

print("\nAll four additional folds generated.")
print("Fold 0 was left unchanged.")
