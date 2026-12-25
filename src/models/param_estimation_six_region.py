"""Six-region calibration for the ADProgModel disease model.

Implements the estimators in the supplementary appendix of
"Model-based reinforcement learning for Alzheimer's disease progression"
(NeurIPS 2021), replacing the original two-region vectors by six-region
vectors. Fit this ONLY on the training split. Reuse the returned MRI scales
and shared parameters unchanged on validation and test data.

Expected default columns:
  RID, Years, MMSE_norm
  MRI: hippocampus, entorhinal, parahippocampal,
       superior_frontal, rostral_middle_frontal, medial_orbitofrontal
  PET: corresponding *_pet_suvr columns.

MRI inputs must be raw FreeSurfer regional volumes (mm^3 or cm^3), not
ICV-normalised fractions. The returned mri_scales map each raw volume to a
roughly hippocampus-sized scale, extending the training-only scaling used in
the original paper. Use those same scales in the trainer.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


REGIONS = [
    "hippocampus",
    "entorhinal",
    "parahippocampal",
    "superior_frontal",
    "rostral_middle_frontal",
    "medial_orbitofrontal",
]
MRI_COLS = REGIONS
PET_COLS = [f"{r}_pet_suvr" for r in REGIONS]


@dataclass
class Calibration:
    beta: float
    alpha1: float
    alpha2_gamma: float
    mri_scales: Dict[str, float]
    tpo_by_rid: Dict[str, float]
    diagnostics: Dict[str, object]

    def save(self, path: str | Path) -> None:
        payload = {
            "beta": self.beta,
            "alpha1": self.alpha1,
            "alpha2_gamma": self.alpha2_gamma,
            "mri_scales": self.mri_scales,
            "tpo_by_rid": self.tpo_by_rid,
            "diagnostics": self.diagnostics,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True))


def _check_columns(df: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing {label} columns: {missing}")


def _laplacian_ok(laplacian: np.ndarray) -> np.ndarray:
    L = np.asarray(laplacian, dtype=float)
    if L.shape != (6, 6):
        raise ValueError(f"Expected a 6x6 Laplacian, got {L.shape}")
    if not np.all(np.isfinite(L)) or not np.allclose(L, L.T, atol=1e-8):
        raise ValueError("Laplacian must be finite and symmetric")
    if not np.allclose(L.sum(axis=1), 0.0, atol=1e-7):
        raise ValueError("Laplacian rows must sum to zero")
    if np.linalg.eigvalsh(L).min() < -1e-7:
        raise ValueError("Laplacian must be positive semidefinite")
    return L


def fit_mri_scales(
    train_df: pd.DataFrame,
    id_col: str = "RID",
    time_col: str = "Years",
    mri_cols: Sequence[str] = MRI_COLS,
) -> Dict[str, float]:
    """Training-only regional scale factors, anchored to hippocampus.

    For each region r, scale_r = reference * median(X_r / X_hippocampus)
    across each training participant's earliest complete MRI visit.
    reference is 1000 for mm^3 inputs, or 1 for cm^3 inputs.
    """
    _check_columns(train_df, [id_col, time_col, *mri_cols], "MRI scaling")
    d = train_df[[id_col, time_col, *mri_cols]].copy()
    for c in mri_cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d[time_col] = pd.to_numeric(d[time_col], errors="coerce")
    d = d.dropna(subset=[id_col, time_col, *mri_cols])
    d = d.sort_values([id_col, time_col]).drop_duplicates(id_col, keep="first")
    if len(d) < 5:
        raise ValueError(f"Only {len(d)} complete training participants for MRI scaling")
    hip = d[mri_cols[0]].to_numpy(float)
    if np.any(hip <= 0):
        raise ValueError("Hippocampal MRI volumes must be positive")
    median_hip = float(np.nanmedian(hip))
    reference = 1000.0 if median_hip > 100.0 else 1.0
    scales: Dict[str, float] = {}
    for c in mri_cols:
        vals = d[c].to_numpy(float)
        ratios = vals / hip
        ratio = 1.0 if c == mri_cols[0] else float(np.nanmedian(ratios[np.isfinite(ratios)]))
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"Invalid training MRI scale ratio for {c}: {ratio}")
        scales[c] = reference * ratio
    return scales


def _complete_sorted(
    df: pd.DataFrame,
    id_col: str,
    time_col: str,
    value_cols: Sequence[str],
) -> pd.DataFrame:
    d = df[[id_col, time_col, *value_cols]].copy()
    d[time_col] = pd.to_numeric(d[time_col], errors="coerce")
    for c in value_cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=[id_col, time_col, *value_cols])
    d = d.sort_values([id_col, time_col])
    d = d.drop_duplicates([id_col, time_col], keep="last")
    return d


def estimate_beta_six_region(
    train_df: pd.DataFrame,
    laplacian: np.ndarray,
    id_col: str = "RID",
    time_col: str = "Years",
    pet_cols: Sequence[str] = PET_COLS,
) -> Tuple[float, Dict[str, object]]:
    """Beta estimator matching the released ADProgModel notebook.

    First difference the measured PET trajectories to obtain interval
    changes D. Then estimate the change in D using the next interval's
    elapsed time, exactly as in estimate_beta_from_AV45.
    """
    _check_columns(train_df, [id_col, time_col, *pet_cols], "PET beta")

    L = np.asarray(laplacian, dtype=float)
    n_regions = len(pet_cols)

    if L.shape != (n_regions, n_regions):
        raise ValueError(
            f"Laplacian shape {L.shape} does not match "
            f"{n_regions} PET regions."
        )

    d = _complete_sorted(train_df, id_col, time_col, pet_cols)

    numerator = 0.0
    denominator = 0.0
    n_participants = 0
    n_pairs = 0

    for _, g in d.groupby(id_col, sort=False):
        t = g[time_col].to_numpy(dtype=float)
        phi = g[list(pet_cols)].to_numpy(dtype=float)

        if len(t) < 3:
            continue

        # Match the released notebook: difference PET and time first.
        D = np.diff(phi, axis=0)
        delta_t = np.diff(t)

        participant_used = False

        for k in range(len(D) - 1):
            # The original function uses the next visit interval.
            dt_next = delta_t[k + 1]

            if not np.isfinite(dt_next) or dt_next <= 0:
                continue

            delta_D_dt = (D[k + 1] - D[k]) / dt_next
            L_times_D = L @ D[k]

            numerator += float(L_times_D @ delta_D_dt)
            denominator += float(L_times_D @ L_times_D)

            n_pairs += 1
            participant_used = True

        if participant_used:
            n_participants += 1

    if denominator <= 1e-14 or n_pairs == 0:
        raise ValueError(
            "Insufficient longitudinal PET difference pairs: "
            f"participants={n_participants}, pairs={n_pairs}, "
            f"denominator={denominator:.6g}"
        )

    beta = -numerator / denominator

    if not np.isfinite(beta) or beta <= 0:
        raise ValueError(
            f"Legacy beta estimate is non-positive/invalid ({beta:.6g})."
        )

    return float(beta), {
        "beta": float(beta),
        "beta_n_participants": int(n_participants),
        "beta_pairs": int(n_pairs),
        "beta_numerator_before_sign": float(numerator),
        "beta_denominator": float(denominator),
        "beta_method": "released_repository_first_difference",
    }


def estimate_alpha_six_region_without_y(
    train_df: pd.DataFrame,
    mri_scales: Dict[str, float],
    id_col: str = "RID",
    time_col: str = "Years",
    cognition_col: str = "MMSE_norm",
    mri_cols: Sequence[str] = MRI_COLS,
    pet_cols: Sequence[str] = PET_COLS,
) -> Tuple[float, float, Dict[str, object]]:
    """Paper A.4 estimator using all six regions.

    For each transition, a1 = X_t^T dX/dt and a2 = X_t^T d(phi)/dt.
    Fit -C_t = delta1*a1 + (delta1*alpha1)*a2 by least squares.
    Then alpha1 = q/p and alpha2*gamma = 1/p.
    """
    _check_columns(train_df, [id_col, time_col, cognition_col, *mri_cols, *pet_cols], "alpha")
    if set(mri_cols) - set(mri_scales):
        raise KeyError("Missing MRI scale factors for: " + str(sorted(set(mri_cols) - set(mri_scales))))
    use_cols = [id_col, time_col, cognition_col, *mri_cols, *pet_cols]
    d = train_df[use_cols].copy()
    d[time_col] = pd.to_numeric(d[time_col], errors="coerce")
    d[cognition_col] = pd.to_numeric(d[cognition_col], errors="coerce")
    for c in [*mri_cols, *pet_cols]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=[id_col, time_col, cognition_col, *mri_cols, *pet_cols])
    d = d.sort_values([id_col, time_col]).drop_duplicates([id_col, time_col], keep="last")

    feats: List[Tuple[float, float]] = []
    targets: List[float] = []
    participants = set()
    for rid, g in d.groupby(id_col, sort=False):
        t = g[time_col].to_numpy(float)
        X = g[list(mri_cols)].to_numpy(float) / np.array([mri_scales[c] for c in mri_cols])[None, :]
        phi = g[list(pet_cols)].to_numpy(float)
        C = g[cognition_col].to_numpy(float)
        for k in range(len(t) - 1):
            dt = t[k + 1] - t[k]
            if dt <= 0:
                continue
            dX_dt = (X[k + 1] - X[k]) / dt
            D_t = (phi[k + 1] - phi[k]) / dt
            a1 = float(X[k] @ dX_dt)
            a2 = float(X[k] @ D_t)
            if np.isfinite(a1) and np.isfinite(a2) and np.isfinite(C[k]):
                feats.append((a1, a2))
                targets.append(-float(C[k]))
                participants.add(str(rid))
    if len(feats) < 10:
        raise ValueError(f"Only {len(feats)} complete MRI/PET/MMSE transitions for alpha estimation")
    A = np.asarray(feats, dtype=float)
    y = np.asarray(targets, dtype=float)
    coef, _, rank, svals = np.linalg.lstsq(A, y, rcond=None)
    p, q = map(float, coef)  # p=1/(alpha2*gamma); q=alpha1/(alpha2*gamma)
    if rank < 2 or abs(p) < 1e-10:
        raise ValueError(
            f"Alpha system is not identifiable: rank={rank}, p={p:.3e}, "
            f"singular_values={svals.tolist()}"
        )
    alpha1 = q / p
    alpha2_gamma = 1.0 / p
    residual = y - A @ coef
    cond = float(svals[0] / svals[-1]) if len(svals) > 1 and svals[-1] > 0 else float("inf")
    if not np.isfinite(alpha1) or not np.isfinite(alpha2_gamma):
        raise ValueError("Alpha estimates are non-finite")
    return float(alpha1), float(alpha2_gamma), {
        "alpha1": float(alpha1),
        "alpha2_gamma": float(alpha2_gamma),
        "alpha_transitions": int(len(feats)),
        "alpha_participants": int(len(participants)),
        "alpha_design_rank": int(rank),
        "alpha_design_condition_number": cond,
        "alpha_rmse": float(np.sqrt(np.mean(residual ** 2))),
        "alpha_p_inverse_alpha2gamma": p,
        "alpha_q_alpha1_over_alpha2gamma": q,
    }


def _compute_h_tilda(laplacian, beta, tpo, time_since_baseline):
    """Six-region equivalent of the original compute_H_tilda_mat."""
    L = np.asarray(laplacian, dtype=float)
    beta = float(beta)
    t_org = float(tpo) + float(time_since_baseline)

    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    if not np.isfinite(t_org) or t_org <= 0:
        raise ValueError("TPO plus elapsed time must be positive and finite")

    eigenvalues, U = np.linalg.eigh(L)
    diagonal = np.empty_like(eigenvalues)

    for i, lam in enumerate(eigenvalues):
        if abs(lam) < 1e-10:
            diagonal[i] = 1.0 / (beta * t_org)
        else:
            x = beta * lam * t_org
            if x > 700:
                diagonal[i] = 0.0
            else:
                diagonal[i] = lam / np.expm1(x)

    return (U * diagonal) @ U.T


def estimate_tpo_by_participant(
    train_df: pd.DataFrame,
    beta: float,
    laplacian: np.ndarray,
    id_col: str = "RID",
    time_col: str = "Years",
    age_col: str = "CurAGE",
    pet_cols: Sequence[str] = PET_COLS,
) -> Tuple[Dict[str, float], Dict[str, object]]:
    """Estimate participant TPO using the original repository's MSE grid search.

    The fitted TPO is referenced to study baseline (Years = 0).
    At each consecutive PET interval, this minimises the squared error
    between observed d(phi)/dt and beta * H_tilda * phi(t).

    The grid is 0.5, 1.0, 1.5, ... years, stopping before
    floor(minimum observed age - 50), matching find_best_tpo_mse.
    """
    _check_columns(
        train_df,
        [id_col, time_col, age_col, *pet_cols],
        "TPO",
    )

    L = np.asarray(laplacian, dtype=float)
    n_regions = len(pet_cols)

    if L.shape != (n_regions, n_regions):
        raise ValueError(
            f"Laplacian shape {L.shape} does not match "
            f"{n_regions} PET regions."
        )

    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("TPO estimation requires a positive finite beta.")

    columns = [id_col, time_col, age_col, *pet_cols]
    d = train_df[columns].copy()

    for col in [time_col, age_col, *pet_cols]:
        d[col] = pd.to_numeric(d[col], errors="coerce")

    d = d.dropna(subset=columns)
    d = d.sort_values([id_col, time_col])
    d = d.drop_duplicates([id_col, time_col], keep="last")

    tpo_by_rid: Dict[str, float] = {}
    errors = []
    skipped_too_few_visits = 0
    skipped_empty_grid = 0
    boundary_fits = 0
    total_grid_candidates = 0

    for rid, g in d.groupby(id_col, sort=False):
        times = g[time_col].to_numpy(dtype=float)
        ages = g[age_col].to_numpy(dtype=float)
        phi = g[list(pet_cols)].to_numpy(dtype=float)

        if len(times) < 2:
            skipped_too_few_visits += 1
            continue

        delta_t = np.diff(times)
        if np.any(delta_t <= 0):
            raise ValueError(
                f"Non-increasing PET visit times for participant {rid}."
            )

        # Match original find_best_tpo_mse age-derived grid limit.
        max_tpo = float(np.floor(np.min(ages) - 50.0))
        grid = np.arange(0.5, max_tpo, 0.5, dtype=float)

        if len(grid) == 0:
            skipped_empty_grid += 1
            continue

        observed_rates = np.diff(phi, axis=0) / delta_t[:, None]

        def objective(tpo_value):
            total_error = 0.0

            for k in range(len(delta_t)):
                # Original code uses the absolute study time at the
                # beginning of the interval, not time relative to
                # the first PET observation.
                H_tilda = _compute_h_tilda(
                    L,
                    beta,
                    tpo_value,
                    times[k],
                )

                predicted_rate = beta * (H_tilda @ phi[k])
                residual = observed_rates[k] - predicted_rate
                total_error += float(residual @ residual)

            return total_error

        grid_errors = np.asarray(
            [objective(value) for value in grid],
            dtype=float,
        )

        if not np.isfinite(grid_errors).all():
            continue

        best_index = int(np.argmin(grid_errors))
        best_tpo = float(grid[best_index])
        best_error = float(grid_errors[best_index])

        tpo_by_rid[str(rid)] = best_tpo
        errors.append(best_error)
        total_grid_candidates += len(grid)

        if best_index == 0 or best_index == len(grid) - 1:
            boundary_fits += 1

    if not tpo_by_rid:
        raise ValueError(
            "Could not estimate TPO: no participants had at least "
            "two complete PET visits and a valid TPO grid."
        )

    fitted_values = np.asarray(list(tpo_by_rid.values()), dtype=float)

    return tpo_by_rid, {
        "tpo_method": "released_repository_find_best_tpo_mse",
        "tpo_reference": "study_baseline_year_zero",
        "tpo_participants_fitted": int(len(tpo_by_rid)),
        "tpo_participants_skipped_too_few_visits": int(
            skipped_too_few_visits
        ),
        "tpo_participants_skipped_empty_grid": int(
            skipped_empty_grid
        ),
        "tpo_median": float(np.median(fitted_values)),
        "tpo_mean": float(np.mean(fitted_values)),
        "tpo_min": float(np.min(fitted_values)),
        "tpo_max": float(np.max(fitted_values)),
        "tpo_median_pet_mse": float(np.median(errors)),
        "tpo_mean_pet_mse": float(np.mean(errors)),
        "tpo_boundary_fits": int(boundary_fits),
        "tpo_grid_candidates_evaluated": int(total_grid_candidates),
    }



def calibrate_six_region(
    train_df: pd.DataFrame,
    laplacian: np.ndarray,
    gamma: float = 2.1,
    id_col: str = "RID",
    time_col: str = "Years",
    cognition_col: str = "MMSE_norm",
    age_col: str = "CurAGE",
    mri_cols: Sequence[str] = MRI_COLS,
    pet_cols: Sequence[str] = PET_COLS,
) -> Calibration:
    """Fit shared beta/alphas and participant-specific tpo on training only."""
    L = _laplacian_ok(laplacian)
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    _check_columns(train_df, [id_col, time_col, cognition_col, *mri_cols, *pet_cols], "calibration")

    # Respect strict QC when the preprocessing validity flags are present.
    d = train_df.copy()
    strict_flags = [f"{r}_strict_valid" for r in mri_cols]
    if all(c in d.columns for c in strict_flags):
        for c in strict_flags:
            d = d.loc[d[c].fillna(False).astype(bool)]
    # Require all six PET measurements and complete MRI/cognition for alpha;
    # beta and tpo functions separately select their own complete observations.

    scales = fit_mri_scales(d, id_col=id_col, time_col=time_col, mri_cols=mri_cols)
    beta, beta_diag = estimate_beta_six_region(d, L, id_col=id_col, time_col=time_col, pet_cols=pet_cols)
    alpha1, alpha2_gamma, alpha_diag = estimate_alpha_six_region_without_y(
        d, scales, id_col=id_col, time_col=time_col,
        cognition_col=cognition_col, mri_cols=mri_cols, pet_cols=pet_cols
    )
    tpo, tpo_diag = estimate_tpo_by_participant(
        d, beta, L, id_col=id_col, time_col=time_col, age_col=age_col, pet_cols=pet_cols
    )

    diagnostics = {
        "method": "NeurIPS2021 supplementary A.2/A.4 generalized to six regions",
        "n_train_rows": int(len(d)),
        "n_train_participants": int(d[id_col].nunique()),
        "regions": list(mri_cols),
        "pet_columns": list(pet_cols),
        "gamma": float(gamma),
        "alpha2_for_trainer": float(alpha2_gamma / gamma),
        "mri_scales": scales,
        **beta_diag,
        **alpha_diag,
        **tpo_diag,
    }
    return Calibration(
        beta=beta,
        alpha1=alpha1,
        alpha2_gamma=alpha2_gamma,
        mri_scales=scales,
        tpo_by_rid=tpo,
        diagnostics=diagnostics,
    )


def apply_mri_scales(df: pd.DataFrame, mri_scales: Dict[str, float], mri_cols: Sequence[str] = MRI_COLS) -> np.ndarray:
    """Return scaled six-region MRI matrix in the exact fitted region order."""
    _check_columns(df, list(mri_cols), "MRI scaling application")
    return df[list(mri_cols)].to_numpy(dtype=float) / np.array([mri_scales[c] for c in mri_cols])[None, :]
