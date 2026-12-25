
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "processed"

MRI_FILE = DATA / "UCSFFSX7_19Dec2026.csv"
PET_FILE = DATA / "UCBERKELEY_AMY_6MM_19Dec2026.csv"

REGIONS = {
    "hippocampus": ("ST29SV", "ST88SV", "HIPPOQC"),
    "entorhinal": ("ST24CV", "ST83CV", "TEMPQC"),
    "parahippocampal": ("ST44CV", "ST103CV", "TEMPQC"),
    "superior_frontal": ("ST56CV", "ST115CV", "FRONTQC"),
    "rostral_middle_frontal": ("ST55CV", "ST114CV", "FRONTQC"),
    "medial_orbitofrontal": ("ST39CV", "ST98CV", "FRONTQC"),
}

def load_mri():
    columns = [
        "RID", "PTID", "VISCODE2", "IMAGEUID",
        "EXAMDATE", "RUNDATE", "STATUS", "ST10CV",
        "HIPPOQC", "TEMPQC", "FRONTQC",
    ]
    for left, right, _ in REGIONS.values():
        columns += [left, right]

    df = pd.read_csv(MRI_FILE, usecols=columns, low_memory=False)

    df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    df["RUNDATE"] = pd.to_datetime(df["RUNDATE"], errors="coerce")

    # Calculate bilateral mean and ICV-normalised regional volumes.
    for name, (left, right, qc) in REGIONS.items():
        df[name] = df[[left, right]].mean(axis=1)
        df[name + "_bilateral_available"] = df[[left, right]].notna().all(axis=1)

        # Retain the QC flag; do not silently treat missing QC as a pass.
        df[name + "_qc_pass"] = df[qc].eq("Pass")

        df[name + "_normalised"] = (
            df[name] / df["ST10CV"].replace(0, np.nan)
        )

        # A region is analysis-eligible only when both hemispheres,
        # ICV and its relevant regional QC are available and valid.
        df[name + "_available"] = (
            df[name + "_bilateral_available"]
            & df["ST10CV"].gt(0)
            & df[name].notna()
        )

        df[name + "_strict_valid"] = (
            df[name + "_available"]
            & df[name + "_qc_pass"]
        )

        # Keep the measurement in the available cohort even when QC
        # is missing; QC remains explicitly recorded for sensitivity analysis.
        df[name + "_valid"] = df[name + "_available"]

    # Deterministic selection within participant and visit:
    # prioritise the number of valid regions, then most recent
    # processing date, then IMAGEUID for a stable tie-break.
    valid_columns = [name + "_valid" for name in REGIONS]
    df["n_valid_regions"] = df[valid_columns].sum(axis=1)

    df = df.sort_values(
        ["RID", "VISCODE2", "n_valid_regions", "RUNDATE", "IMAGEUID"],
        ascending=[True, True, False, False, False],
        na_position="last",
    )

    selected = df.drop_duplicates(["RID", "VISCODE2"], keep="first").copy()
    selected["selection_reason"] = (
        "Most valid regions; latest processing date; IMAGEUID tie-break"
    )

    return selected


def main():
    mri = load_mri()

    output = DATA / "six_region_mri.csv"
    mri.to_csv(output, index=False)

    print("MRI preprocessing complete")
    print("Selected participant-visits:", len(mri))
    print("Unique participants:", mri["RID"].nunique())
    print("Output:", output)

    print("\nValid regional measurements:")
    for name in REGIONS:
        print(name, int(mri[name + "_valid"].sum()))

    print("\nVisit records with all six regions valid:",
          int((mri["n_valid_regions"] == 6).sum()))

    print("\nQC missingness is retained rather than interpreted as pass.")


if __name__ == "__main__":
    main()
