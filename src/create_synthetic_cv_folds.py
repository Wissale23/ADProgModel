import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

DATA = "../dataset/processed"
SOURCE = os.path.join(DATA, "synthetic_split0.xls")

sheets = ["train", "valid", "test"]
original = {
    s: pd.read_excel(SOURCE, sheet_name=s)
    for s in sheets
}

sets = {s: set(d.RID.unique()) for s, d in original.items()}

assert not (sets["train"] & sets["valid"])
assert not (sets["train"] & sets["test"])
assert not (sets["valid"] & sets["test"])

all_rows = pd.concat(original.values(), ignore_index=True)
all_rids = set(all_rows.RID.unique())

assert len(all_rids) == 200, f"Expected 200 participants, got {len(all_rids)}"
assert len(sets["test"]) == 40

baseline = (
    all_rows[all_rows.Years == 0]
    .sort_values("RID")
    .drop_duplicates("RID")
    [["RID", "demog1", "demog2"]]
    .copy()
)

assert set(baseline.RID) == all_rids

baseline["group"] = (
    baseline.demog1.astype(str) + "_" +
    baseline.demog2.astype(str)
)

remaining = baseline[~baseline.RID.isin(sets["test"])].copy()

assert len(remaining) == 160

skf = StratifiedKFold(
    n_splits=4, shuffle=True, random_state=42
)

test_groups = []

for _, idx in skf.split(remaining.RID, remaining.group):
    test_groups.append(set(remaining.iloc[idx].RID))

all_test_sets = [sets["test"]] + test_groups

assert len(set.union(*all_test_sets)) == 200
assert sum(len(x) for x in all_test_sets) == 200

for fold, test_rids in enumerate(test_groups, start=1):
    pool = baseline[~baseline.RID.isin(test_rids)]

    train_rids, valid_rids = train_test_split(
        pool.RID.values,
        test_size=0.20,
        random_state=100 + fold,
        stratify=pool.group
    )

    split = {
        "train": all_rows[all_rows.RID.isin(train_rids)].copy(),
        "valid": all_rows[all_rows.RID.isin(valid_rids)].copy(),
        "test": all_rows[all_rows.RID.isin(test_rids)].copy()
    }

    split_sets = {s: set(d.RID.unique()) for s, d in split.items()}

    assert len(split_sets["train"]) == 128
    assert len(split_sets["valid"]) == 32
    assert len(split_sets["test"]) == 40

    assert not (split_sets["train"] & split_sets["valid"])
    assert not (split_sets["train"] & split_sets["test"])
    assert not (split_sets["valid"] & split_sets["test"])

    path = os.path.join(DATA, f"synthetic_split{fold}.xls")

    with pd.ExcelWriter(path, engine="xlwt") as writer:
        for sheet, df in split.items():
            df.to_excel(writer, sheet_name=sheet, index=False)

    print(
        f"Fold {fold}: train=128, valid=32, test=40 | saved {path}",
        flush=True
    )

print("\nAll five folds verified.")
print("Each participant appears in exactly one test fold.")
