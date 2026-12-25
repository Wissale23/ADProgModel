from pathlib import Path

import pandas as pd


MRI_REGIONS = [
    "hippocampus",
    "entorhinal",
    "parahippocampal",
    "superior_frontal",
    "rostral_middle_frontal",
    "medial_orbitofrontal",
]

PET_REGIONS = [
    "hippocampus_pet_suvr",
    "entorhinal_pet_suvr",
    "parahippocampal_pet_suvr",
    "superior_frontal_pet_suvr",
    "rostral_middle_frontal_pet_suvr",
    "medial_orbitofrontal_pet_suvr",
]

PARAMETER_COLUMNS = [
    "beta_estm",
    "tpo_estm",
    "max_tpo",
    "alpha1_estm",
    "alpha2_gamma_estm",
]

REQUIRED_MODEL_PARAMETERS = [
    "beta_estm",
    "tpo_estm",
    "alpha1_estm",
    "alpha2_gamma_estm",
]

SPLITS = ("train", "valid", "test")


def load_six_region_split(split_id, base_dir="../dataset/processed",
                          score="MMSE"):
    """
    Load one enriched six-region ADNI split.

    Clinical visits are preserved. Participant-level parameter estimates
    are joined by RID. MRI and PET measurements remain visit-specific.
    Missing PET measurements are retained as NaN.

    Returns:
        Dictionary with train, valid and test DataFrames.
    """
    if not isinstance(split_id, int) or not 0 <= split_id <= 4:
        raise ValueError("split_id must be an integer from 0 to 4.")

    if score not in ("MMSE", "ADAS11", "ADAS13"):
        raise ValueError("Unsupported score: " + str(score))

    base = Path(base_dir)
    parameter_path = base / f"adni_split{split_id}_parameters.xls"

    if not parameter_path.exists():
        raise FileNotFoundError(parameter_path)

    parameter_sheet = f"{score}_norm_PTGENDER_APOEPOS"
    params = pd.read_excel(parameter_path, sheet_name=parameter_sheet)

    required_params = ["RID"] + PARAMETER_COLUMNS
    missing_params = [c for c in required_params if c not in params.columns]
    if missing_params:
        raise ValueError(
            f"Parameter workbook is missing columns: {missing_params}"
        )

    if params["RID"].duplicated().any():
        raise ValueError("Parameter workbook contains duplicate RIDs.")

    result = {}

    for split in SPLITS:
        csv_path = (
            base / "six_region_volume_scale"
            / f"adni_split{split_id}_six_region_{split}.csv"
        )

        if not csv_path.exists():
            raise FileNotFoundError(csv_path)

        visits = pd.read_csv(csv_path, low_memory=False)

        required_visits = [
            "RID", "VISCODE", "Years", score + "_norm",
            "PET_MATCHED_30D", "ST10CV"
        ] + MRI_REGIONS + PET_REGIONS

        missing_visits = [
            c for c in required_visits if c not in visits.columns
        ]
        if missing_visits:
            raise ValueError(
                f"{csv_path.name} is missing columns: {missing_visits}"
            )

        if visits.duplicated(["RID", "VISCODE"]).any():
            raise ValueError(
                f"{csv_path.name} contains duplicate RID/VISCODE visits."
            )

        original_rows = len(visits)
        original_rids = set(visits["RID"].dropna().unique())

        # Keep clinical visits in chronological order within participant.
        visits = visits.copy()
        visits["_source_row"] = range(len(visits))
        visits = visits.sort_values(
            ["RID", "Years", "_source_row"],
            kind="stable"
        ).drop(columns="_source_row")

        # Attach participant-level parameters without changing visit count.
        visits = visits.merge(
            params[required_params],
            on="RID",
            how="left",
            validate="many_to_one",
            indicator="_parameter_merge",
        )

        unmatched_rids = set(
            visits.loc[
                visits["_parameter_merge"] != "both", "RID"
            ].dropna().unique()
        )

        if unmatched_rids:
            raise ValueError(
                f"{split}: missing parameter estimates for RIDs "
                f"{sorted(unmatched_rids)[:10]}"
            )

        visits = visits.drop(columns="_parameter_merge")

        if len(visits) != original_rows:
            raise RuntimeError("Participant parameter join changed row count.")

        if set(visits["RID"].dropna().unique()) != original_rids:
            raise RuntimeError("Participant set changed during parameter join.")

        # Explicit visit-level modality indicators.
        visits["MRI_SIX_REGION_COMPLETE"] = (
            visits[MRI_REGIONS].notna().all(axis=1)
        )

        visits["PET_SIX_REGION_COMPLETE"] = (
            visits[PET_REGIONS].notna().all(axis=1)
        )

        result[split] = visits

    return result


def describe_six_region_split(data):
    """Print a concise audit of the loaded split."""
    for split in SPLITS:
        df = data[split]

        print(f"\n{split.upper()}")
        print("Clinical visits:", len(df))
        print("Participants:", df["RID"].nunique())
        print("Complete six-region MRI visits:",
              int(df["MRI_SIX_REGION_COMPLETE"].sum()))
        print("Complete six-region PET visits:",
              int(df["PET_SIX_REGION_COMPLETE"].sum()))
        print("Participants missing required model parameters:",
              int(df[REQUIRED_MODEL_PARAMETERS].isna().any(axis=1).groupby(
                  df["RID"]
              ).any().sum()))
        print("Participants missing max_tpo:",
              int(df.groupby("RID")["max_tpo"].apply(
                  lambda x: x.isna().all()
              ).sum()))
