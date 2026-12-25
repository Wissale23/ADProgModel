
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "processed"

MRI_FILE = DATA / "six_region_mri.csv"
PET_FILE = DATA / "UCBERKELEY_AMY_6MM_19Dec2026.csv"
OUTPUT = DATA / "six_region_mri_pet.csv"

PET_REGIONS = {
    "hippocampus": "HIPPOCAMPUS_SUVR",
    "entorhinal": "CTX_ENTORHINAL_SUVR",
    "parahippocampal": "CTX_PARAHIPPOCAMPAL_SUVR",
    "superior_frontal": "CTX_SUPERIORFRONTAL_SUVR",
    "rostral_middle_frontal": "CTX_ROSTRALMIDDLEFRONTAL_SUVR",
    "medial_orbitofrontal": "CTX_MEDIALORBITOFRONTAL_SUVR",
}

def main():
    mri = pd.read_csv(MRI_FILE, low_memory=False)
    pet = pd.read_csv(PET_FILE, low_memory=False)

    mri["EXAMDATE"] = pd.to_datetime(mri["EXAMDATE"], errors="coerce")
    pet["SCANDATE"] = pd.to_datetime(pet["SCANDATE"], errors="coerce")

    # Only full visual QC pass is used for all six regional PET measures.
    pet = pet.loc[pet["qc_flag"].eq(2)].copy()

    # Require all six regional SUVR measurements.
    pet_columns = list(PET_REGIONS.values())
    for col in pet_columns:
        pet[col] = pd.to_numeric(pet[col], errors="coerce")

    pet = pet.dropna(subset=["RID", "SCANDATE"] + pet_columns)

    # Keep PET provenance and tracer metadata.
    metadata = [
        c for c in [
            "RID", "SCANDATE", "qc_flag", "AMYLOID_STATUS",
            "AMYLOID_STATUS_COMPOSITE_REF",
            "TRACER_SUVR_WARNING", "TRACER",
            "PROCESSDATE", "SUMMARY_SUVR", "COMPOSITE_REF_SUVR"
        ] if c in pet.columns
    ]
    pet = pet[metadata + pet_columns].copy()

    # If multiple full-pass PET records exist for the same participant/date,
    # retain one deterministically, preferring the latest processing date.
    if "PROCESSDATE" in pet.columns:
        pet["PROCESSDATE"] = pd.to_datetime(
            pet["PROCESSDATE"], errors="coerce"
        )
        pet = pet.sort_values("PROCESSDATE")

    pet = pet.drop_duplicates(["RID", "SCANDATE"], keep="last")

    rename = {
        col: name + "_pet_suvr"
        for name, col in PET_REGIONS.items()
    }
    pet = pet.rename(columns=rename)
    pet = pet.rename(columns={
        "SCANDATE": "PET_SCANDATE",
        "qc_flag": "PET_QC",
        "AMYLOID_STATUS": "PET_AMYLOID_STATUS",
        "AMYLOID_STATUS_COMPOSITE_REF": "PET_AMYLOID_STATUS_COMPOSITE_REF",
        "TRACER_SUVR_WARNING": "PET_TRACER_WARNING",
        "TRACER": "PET_TRACER",
        "PROCESSDATE": "PET_PROCESSDATE",
        "SUMMARY_SUVR": "PET_SUMMARY_SUVR",
        "COMPOSITE_REF_SUVR": "PET_COMPOSITE_REF_SUVR",
    })

    # Match each MRI visit to its nearest eligible PET scan within 30 days.
    mri = mri.dropna(subset=["RID", "EXAMDATE"]).copy()
    mri["RID"] = pd.to_numeric(mri["RID"], errors="coerce")
    pet["RID"] = pd.to_numeric(pet["RID"], errors="coerce")
    mri = mri.dropna(subset=["RID"])
    pet = pet.dropna(subset=["RID"])

    mri["RID"] = mri["RID"].astype(int)
    pet["RID"] = pet["RID"].astype(int)

    mri = mri.sort_values("EXAMDATE")
    pet = pet.sort_values("PET_SCANDATE")

    merged = pd.merge_asof(
        mri,
        pet.sort_values("PET_SCANDATE"),
        left_on="EXAMDATE",
        right_on="PET_SCANDATE",
        by="RID",
        direction="nearest",
        tolerance=pd.Timedelta(days=30),
    )

    merged["MRI_PET_DATE_DIFFERENCE_DAYS"] = (
        merged["PET_SCANDATE"] - merged["EXAMDATE"]
    ).dt.days

    merged["PET_MATCHED_30D"] = merged["PET_SCANDATE"].notna()

    merged.to_csv(OUTPUT, index=False)

    print("MRI-PET integration complete")
    print("MRI participant-visits:", len(merged))
    print("Participants:", merged["RID"].nunique())
    print("Matched within 30 days:", int(merged["PET_MATCHED_30D"].sum()))
    print("Unmatched:", int((~merged["PET_MATCHED_30D"]).sum()))
    print("Output:", OUTPUT)

    print("\nPET amyloid status among matched records:")
    print(merged.loc[merged["PET_MATCHED_30D"],
                     "PET_AMYLOID_STATUS"].value_counts(dropna=False))

    print("\nPET tracer fields retained:",
          [c for c in merged.columns if "TRACER" in c.upper()])

if __name__ == "__main__":
    main()
