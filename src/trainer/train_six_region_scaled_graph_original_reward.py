
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf

from garage import TFTrainer, wrap_experiment
from garage.envs import GymEnv
from garage.experiment.deterministic import set_seed
from garage.np.baselines import LinearFeatureBaseline
from garage.tf.algos import TRPO
from garage.tf.policies import GaussianMLPPolicy
from garage.sampler import LocalSampler

import gym
from gym.spaces import Box

from data.six_region_data import load_six_region_split


# ---------------------------------------------------------
# Six-region network
# ---------------------------------------------------------

REGIONS = [
    "Hippocampus",
    "Entorhinal",
    "Parahippocampal",
    "Superior_frontal",
    "Rostral_middle_frontal",
    "Medial_orbitofrontal",
]

MRI_COLUMNS = [
    "hippocampus",
    "entorhinal",
    "parahippocampal",
    "superior_frontal",
    "rostral_middle_frontal",
    "medial_orbitofrontal",
]

PET_COLUMNS = [
    "hippocampus_pet_suvr",
    "entorhinal_pet_suvr",
    "parahippocampal_pet_suvr",
    "superior_frontal_pet_suvr",
    "rostral_middle_frontal_pet_suvr",
    "medial_orbitofrontal_pet_suvr",
]

N = len(REGIONS)

COGNITIVE_ALLOCATION = np.array([
    [0.40, 0.00],  # Hippocampus
    [0.35, 0.00],  # Entorhinal cortex
    [0.25, 0.00],  # Parahippocampal gyrus
    [0.00, 0.40],  # Superior frontal gyrus
    [0.00, 0.40],  # Rostral middle frontal gyrus
    [0.00, 0.20],  # Medial orbitofrontal cortex
], dtype=np.float64)

ADJ = np.array([
    [0, 1, 1, 0, 0, 0],
    [1, 0, 1, 0, 0, 0],
    [1, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 1],
    [0, 0, 0, 1, 0, 1],
    [0, 0, 0, 1, 1, 0],
], dtype=np.float64)

ADJ[:3, 3:] = 0.15
ADJ[3:, :3] = 0.15

# Spectrally matched six-region graph.
# Preserve the original adjacency topology and relative edge weights,
# while matching the maximum Laplacian eigenvalue to the two-region
# reference graph (lambda_max = 2).

RAW_LAPLACIAN = np.diag(ADJ.sum(axis=1)) - ADJ

TARGET_LAPLACIAN_MAX_EIGENVALUE = 2.0

RAW_EIGENVALUES = np.linalg.eigvalsh(RAW_LAPLACIAN)

LAPLACIAN_SCALE = (
    TARGET_LAPLACIAN_MAX_EIGENVALUE
    / float(RAW_EIGENVALUES.max())
)

LAPLACIAN = LAPLACIAN_SCALE * RAW_LAPLACIAN

if not np.isclose(
    np.linalg.eigvalsh(LAPLACIAN).max(),
    TARGET_LAPLACIAN_MAX_EIGENVALUE,
    rtol=0.0,
    atol=1e-10,
):
    raise RuntimeError("Six-region spectral matching failed.")



# ---------------------------------------------------------
# Original PET-to-pathology reconstruction, generalised
# from two regions to six regions.
# ---------------------------------------------------------

def calculate_initial_pathology(pet_values, beta, tpo, H):

    pet_values = np.asarray(pet_values, dtype=np.float64)

    z = float(beta) * float(tpo)

    if z <= 0:
        raise ValueError("beta * tpo must be positive")

    eigenvalues, U = np.linalg.eigh(H)

    coefficients = np.empty(len(eigenvalues), dtype=np.float64)

    for i, lam in enumerate(eigenvalues):

        if abs(lam) < 1e-10:
            coefficients[i] = 1.0 / z

        else:
            coefficients[i] = (
                lam * np.exp(-lam * z)
                / (-np.expm1(-lam * z))
            )

    return beta * U @ np.diag(coefficients) @ U.T @ pet_values


# ---------------------------------------------------------
# Prepare participant-level initial conditions.
# ---------------------------------------------------------


def prepare_participants(df, gamma, mri_scales=None):
    """Prepare participants from paired M24 MRI/PET measurements.

    The raw regional volumes are hemisphere-averaged FreeSurfer volumes
    in mm^3. They are converted to cm^3 for the model's health state.
    The inherited parameter estimates are retained only for the initial
    implementation smoke test; they are not validated six-node estimates.
    """
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be positive and finite")

    if mri_scales is None:
        raise ValueError("Training-fitted MRI scales must be supplied")

    missing_scales = [c for c in MRI_COLUMNS if c not in mri_scales]
    if missing_scales:
        raise ValueError(f"Missing MRI scales: {missing_scales}")

    mri_scale_vector = np.asarray(
        [mri_scales[c] for c in MRI_COLUMNS],
        dtype=np.float64,
    )
    if (
        not np.isfinite(mri_scale_vector).all()
        or np.any(mri_scale_vector <= 0)
    ):
        raise ValueError("MRI scales must be positive and finite")

    participants = []
    skipped = {
        "missing_parameters": 0,
        "missing_M24_paired_MRI_PET": 0,
        "invalid_initial_conditions": 0,
        "fewer_than_two_future_MMSE": 0,
    }

    df = df.copy()
    df["_years_numeric"] = pd.to_numeric(df["Years"], errors="coerce")
    df = df.sort_values(
        ["RID", "_years_numeric"], kind="stable"
    )

    parameter_columns = [
        "beta_estm",
        "alpha1_estm",
        "alpha2_gamma_estm",
    ]
    complete_columns = MRI_COLUMNS + PET_COLUMNS

    for rid, group in df.groupby("RID", sort=True):
        group = group.sort_values(
            "_years_numeric", kind="stable"
        ).copy()

        first = group.iloc[0]
        parameters = pd.to_numeric(
            first[parameter_columns], errors="coerce"
        ).to_numpy(dtype=np.float64)

        if not np.isfinite(parameters).all():
            skipped["missing_parameters"] += 1
            continue

        # Require an explicitly paired M24 MRI/PET acquisition.
        years = group["_years_numeric"]
        m24_mask = np.isclose(
            years.to_numpy(dtype=np.float64),
            2.0,
            atol=1e-3,
            rtol=0.0,
        )

        paired_mask = group["PET_MATCHED_30D"].map(
            lambda value: str(value).strip().lower()
            in {"true", "1", "1.0", "yes"}
        )

        complete_mask = group[complete_columns].notna().all(axis=1)
        candidates = group.loc[m24_mask & paired_mask & complete_mask]

        if candidates.empty:
            skipped["missing_M24_paired_MRI_PET"] += 1
            continue

        initial = candidates.iloc[0]

        try:
            beta = float(first["beta_estm"])
            alpha1 = float(first["alpha1_estm"])
            alpha2_gamma = float(first["alpha2_gamma_estm"])

            baseline_age = float(first["CurAGE"])
            baseline_year = float(first["_years_numeric"])
            initial_year = float(initial["_years_numeric"])

            timing = np.array(
                [baseline_age, baseline_year, initial_year],
                dtype=np.float64,
            )
            if not np.isfinite(timing).all():
                raise ValueError("Invalid participant timing")

            time_since_baseline = initial_year - baseline_year
            if time_since_baseline < -1e-8:
                raise ValueError("M24 acquisition predates baseline")

            # Retain the existing baseline-age-derived time-post-onset
            # convention; do not use the future-derived tpo_estm field.
            tpo = (
                np.floor(baseline_age) - 50.0
                + max(0.0, time_since_baseline)
            )

            if beta <= 0 or tpo <= 0:
                raise ValueError("Invalid beta or time-post-onset")

            # Raw regional measurements are averaged across hemispheres.
            # Convert their mm^3 values to cm^3.
            health_mm3 = pd.to_numeric(
                initial[MRI_COLUMNS], errors="coerce"
            ).to_numpy(dtype=np.float64)
            health = health_mm3 / mri_scale_vector

            pet = pd.to_numeric(
                initial[PET_COLUMNS], errors="coerce"
            ).to_numpy(dtype=np.float64)

            icv = float(initial["ST10CV"])
            score = float(initial["MMSE_norm"])

            if not np.isfinite(icv) or icv <= 0:
                raise ValueError("Invalid ST10CV")
            if not np.isfinite(health).all() or np.any(health <= 0):
                raise ValueError("Invalid regional MRI volumes")
            if not np.isfinite(pet).all():
                raise ValueError("Invalid regional PET values")
            if not np.isfinite(score) or not 0.0 <= score <= 10.0:
                raise ValueError("Invalid M24 MMSE_norm")

            # Generalised six-node PET-to-pathology reconstruction.
            pathology = calculate_initial_pathology(
                pet, beta, tpo, LAPLACIAN
            )

            if not np.isfinite(pathology).all():
                raise ValueError("Invalid reconstructed pathology")

            # Preserve the original alpha2*gamma parameter convention.
            alpha2 = alpha2_gamma / gamma

            # Two cognitive subsystems, initialised equally from M24 MMSE.
            cognition = np.array(
                [score / 2.0, score / 2.0],
                dtype=np.float64,
            )

            # Only future clinical MMSE observations are retained for
            # transition scheduling and evaluation. They do not enter
            # the RL reward or the policy observation.
            future = group.loc[
                group["_years_numeric"] > initial_year + 1e-8
            ].copy()

            future["_mmse_numeric"] = pd.to_numeric(
                future["MMSE_norm"], errors="coerce"
            )
            future = future.loc[
                future["_mmse_numeric"].notna()
            ].copy()

            if len(future) < 2:
                skipped["fewer_than_two_future_MMSE"] += 1
                continue

            future = future.drop(
                columns=["_years_numeric", "_mmse_numeric"]
            ).sort_values("Years", kind="stable")

            participants.append({
                "RID": rid,
                "alpha1": alpha1,
                "alpha2": alpha2,
                "beta": beta,
                "gamma": gamma,
                "health": health,
                "pathology": pathology,
                "cognition": cognition,
                "initial_mmse": score,
                "initial_year": initial_year,
                "tpo": tpo,
                "visits": future,
            })

        except (ValueError, TypeError, FloatingPointError, OverflowError):
            skipped["invalid_initial_conditions"] += 1
            continue

    print("\nM24 PARTICIPANT PREPARATION")
    print("Usable participants:", len(participants))
    for reason, count in skipped.items():
        print(reason, ":", count)

    if not participants:
        raise ValueError(
            "No usable M24 participants. Check paired MRI/PET, "
            "parameter values and future MMSE availability."
        )

    return participants



class SixRegionEnv(gym.Env):
    """Six anatomical states with the original two-state cognitive controller."""

    metadata = {"render.modes": []}

    def __init__(
        self,
        participants,
        horizon=10,
        action_limit=1.0,
        w_lambda=1.0,
        energy_model="inverse",
        seed=1,
    ):
        super().__init__()

        self.participants = [
            p for p in participants
            if len(p["visits"].dropna(subset=["MMSE_norm"])) >= 2
        ]
        if not self.participants:
            raise ValueError(
                "No participants have at least two future MMSE observations."
            )

        self.horizon = int(horizon)
        self.action_limit = float(action_limit)
        self.w_lambda = float(w_lambda)
        self.energy_model = energy_model
        self.rng = np.random.RandomState(seed)

        self.C_task = 10.0
        self.reward_bound = 2000.0

        # Observation: cognition(2) + health(6) + pathology(6) + time(2).
        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(16,),
            dtype=np.float32,
        )

        # Preserve the original two-dimensional MTL/frontal action space.
        self.action_space = Box(
            low=-self.action_limit,
            high=self.action_limit,
            shape=(2,),
            dtype=np.float32,
        )

        self.reset()

    def reset(self):
        self.t = 0
        self.patient_idx = self.rng.randint(len(self.participants))
        patient = self.participants[self.patient_idx]

        self.alpha_1 = float(patient["alpha1"])
        self.alpha_2 = float(patient["alpha2"])
        self.beta = float(patient["beta"])
        self.gamma_v = float(patient["gamma"])

        self.X_V = np.asarray(
            patient["health"], dtype=np.float64
        ).copy()
        self.D = np.asarray(
            patient["pathology"], dtype=np.float64
        ).copy()
        self.cognition = np.asarray(
            patient["cognition"], dtype=np.float64
        ).copy()

        self.initial_year = float(patient["initial_year"])
        self.current_year = self.initial_year
        self.delta_years = 0.0

        self.followup_visits = (
            patient["visits"]
            .dropna(subset=["MMSE_norm"])
            .sort_values("Years", kind="stable")
            .reset_index(drop=True)
        )

        self.reward = None
        return self.observation()

    def observation(self):
        elapsed_years = max(
            0.0, self.current_year - self.initial_year
        )
        obs = np.concatenate([
            self.cognition,
            self.X_V / 5.0,
            self.D,
            np.array([
                elapsed_years / 10.0,
                self.delta_years / 10.0,
            ], dtype=np.float64),
        ])
        return obs.astype(np.float32)

    def calc_node_energy(self, cognition, health):
        """Allocate the two cognitive states across the six regions."""
        regional_cognition = COGNITIVE_ALLOCATION @ np.asarray(
            cognition, dtype=np.float64
        )
        health = np.maximum(
            np.asarray(health, dtype=np.float64), 1e-4
        )

        if self.energy_model == "inverse":
            return self.gamma_v * regional_cognition / health

        if self.energy_model == "inverse-squared":
            return self.gamma_v * regional_cognition / (health ** 2)

        raise ValueError(
            "Unsupported energy model: " + self.energy_model
        )

    def get_new_structure(self, D_old, Y_V, X_V):
        # Preserve the original discrete disease-propagation equation.
        D_new = D_old - self.beta * (LAPLACIAN @ D_old)

        if self.energy_model == "inverse-squared":
            delta_X = (
                -self.alpha_1 * D_new
                - self.alpha_2 * Y_V / np.maximum(X_V, 1e-4)
            )
        else:
            delta_X = (
                -self.alpha_1 * D_new
                - self.alpha_2 * Y_V
            )

        X_V_new = X_V + delta_X
        return X_V_new, D_new

    def calc_reward(self, cognition, energy, target_mmse):
        """Original Saboo reward with over-capacity penalty.

        The future observed MMSE is deliberately not used here.
        """
        predicted_mmse = float(np.sum(cognition))
        energy_cost = float(np.sum(energy))

        if not (
            np.isfinite(predicted_mmse)
            and np.isfinite(energy_cost)
            and np.isfinite(self.w_lambda)
        ):
            return -self.reward_bound

        if energy_cost >= self.reward_bound:
            return -self.reward_bound

        mismatch = abs(self.C_task - predicted_mmse)
        over_capacity = max(predicted_mmse - self.C_task, 0.0)

        if mismatch == 0.0:
            cognitive_penalty = 0.0
        else:
            log_penalty = (
                np.log(self.w_lambda)
                + np.log(mismatch)
                + over_capacity * np.log(100.0)
            )

            remaining_bound = self.reward_bound - energy_cost

            if log_penalty >= np.log(remaining_bound):
                return -self.reward_bound

            cognitive_penalty = float(np.exp(log_penalty))

        reward = -(cognitive_penalty + energy_cost)

        return float(np.clip(
            reward, -self.reward_bound, self.reward_bound
        ))
    def step(self, action):
        if self.t >= min(self.horizon, len(self.followup_visits)):
            raise RuntimeError(
                "Episode finished. Call reset() before step()."
            )

        # The observed score is recorded for evaluation only.
        target_row = self.followup_visits.iloc[self.t]
        target_mmse = float(target_row["MMSE_norm"])
        next_year = float(target_row["Years"])

        self.delta_years = max(
            0.0, next_year - self.current_year
        )
        self.current_year = next_year

        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape != (2,):
            raise ValueError(
                "Expected two cognitive actions; received "
                + str(action.shape)
            )
        if not np.isfinite(action).all():
            raise ValueError("Action contains non-finite values")

        action = np.clip(
            action,
            self.action_space.low,
            self.action_space.high,
        )

        # Preserve the original per-subsystem clipping.
        # Do not rescale the sum: the original overshoot penalty matters.
        cognition_new = np.clip(
            self.cognition + action,
            0.0,
            self.C_task,
        )

        energy = self.calc_node_energy(
            cognition_new, self.X_V
        )

        health_new, pathology_new = self.get_new_structure(
            self.D.copy(),
            energy,
            self.X_V.copy(),
        )

        if not np.isfinite(health_new).all():
            raise FloatingPointError("Non-finite regional health update")
        if not np.isfinite(pathology_new).all():
            raise FloatingPointError("Non-finite pathology update")

        health_new = np.maximum(health_new, 1e-4)

        # Future MMSE is deliberately absent from the reward calculation.
        reward = self.calc_reward(cognition_new, energy, target_mmse)

        self.cognition = cognition_new
        self.X_V = health_new
        self.D = pathology_new
        self.reward = reward
        self.t += 1

        done = (
            self.t >= self.horizon
            or self.t >= len(self.followup_visits)
        )

        predicted_mmse = float(np.sum(cognition_new))
        info = {
            "RID": self.participants[self.patient_idx]["RID"],
            "global_cognition": predicted_mmse,
            "target_MMSE": target_mmse,
            "prediction_error": abs(predicted_mmse - target_mmse),
            "elapsed_years": self.current_year - self.initial_year,
            "delta_years": self.delta_years,
            "regional_cognition": cognition_new.copy(),
            "regional_health": health_new.copy(),
            "regional_pathology": pathology_new.copy(),
            "regional_energy": energy.copy(),
        }

        return self.observation(), reward, done, info



def evaluate_split(
    policy,
    participants,
    split_name,
    output_dir,
    horizon=10,
    action_limit=1.0,
    w_lambda=1.0,
    energy_model="inverse",
):
    records = []

    for patient in participants:
        subsequent = patient["visits"].sort_values(
            "Years", kind="stable"
        )
        if len(subsequent) < 2:
            continue

        # The initial M24 score is used only for the initial prediction
        # and is never read from a future follow-up row.
        initial_mmse = float(patient["initial_mmse"])

        env = SixRegionEnv(
            participants=[patient],
            horizon=horizon,
            action_limit=action_limit,
            w_lambda=w_lambda,
            energy_model=energy_model,
            seed=1,
        )
        obs = env.reset()
        subsequent = env.followup_visits.copy()

        for step, (_, row) in enumerate(
            subsequent.iterrows(), start=1
        ):
            if step > horizon:
                break

            # Match the original two-region deterministic evaluation.
            _, agent_info = policy.get_action(obs)
            action = agent_info["mean"]
            obs, reward, done, info = env.step(action)

            actual = float(info["target_MMSE"])
            row_actual = float(row["MMSE_norm"])

            if not np.isclose(
                actual, row_actual, rtol=0.0, atol=1e-8
            ):
                raise RuntimeError(
                    "Evaluation target mismatch for participant "
                    + str(patient["RID"])
                )

            rl_prediction = float(info["global_cognition"])
            persistence_prediction = initial_mmse

            records.append({
                "RID": patient["RID"],
                "Years": float(row["Years"]),
                "step": step,
                "MMSE_actual": actual,
                "MMSE_RL": rl_prediction,
                "MMSE_persistence": persistence_prediction,
                "RL_absolute_error": abs(actual - rl_prediction),
                "RL_squared_error": (actual - rl_prediction) ** 2,
                "persistence_absolute_error": abs(
                    actual - persistence_prediction
                ),
                "persistence_squared_error": (
                    actual - persistence_prediction
                ) ** 2,
            })

            if done:
                break

    results = pd.DataFrame(records)
    if results.empty:
        raise ValueError(
            "No future MMSE observations available for " + split_name
        )

    rl_mae = float(results["RL_absolute_error"].mean())
    rl_mse = float(results["RL_squared_error"].mean())
    persistence_mae = float(
        results["persistence_absolute_error"].mean()
    )
    persistence_mse = float(
        results["persistence_squared_error"].mean()
    )

    results.to_csv(
        os.path.join(
            output_dir,
            f"six_region_{split_name}_predictions.csv",
        ),
        index=False,
    )

    print(f"\n{split_name.upper()} RESULTS")
    print("Participants:", results["RID"].nunique())
    print("Follow-up observations:", len(results))
    print("RL MMSE MAE:", rl_mae)
    print("RL MMSE MSE:", rl_mse)

    return (
        rl_mae,
        rl_mse,
        persistence_mae,
        persistence_mse,
        results,
    )


# Main training pipeline
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--split-id", type=int, default=0)
    parser.add_argument("--score", type=str, default="MMSE")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--network", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Biological gamma; fixed to 1.0 as in the NeurIPS 2021 paper.",
    )
    parser.add_argument("--action-limit", type=float, default=1.0)
    parser.add_argument("--w-lambda", type=float, default=1.0)
    parser.add_argument(
        "--energy-model",
        choices=["inverse", "inverse-squared"],
        default="inverse",
    )
    parser.add_argument(
        "--output",
        default=None,
    )

    args = parser.parse_args()

    if not np.isclose(args.gamma, 1.0, rtol=0.0, atol=1e-12):
        parser.error(
            "Biological gamma must be 1.0 to reproduce the paper. "
            "This is separate from the RL discount and GAE settings."
        )

    if args.output is None:
        args.output = (
            f"output/six_region_split{args.split_id}"
        )

    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)

    set_seed(args.seed)

    # Load the existing five-fold ADNI split.
    data = load_six_region_split(
        split_id=args.split_id,
        base_dir="dataset/processed",
        score=args.score,
    )
    # Fit regional MRI scales on training data only. Reuse these
    # unchanged for training, validation and test participants.
    from src.models.param_estimation_six_region import fit_mri_scales
    mri_scales = fit_mri_scales(
        data["train"], mri_cols=MRI_COLUMNS
    )
    print("\nTRAINING-FITTED MRI SCALES")
    for region in MRI_COLUMNS:
        print(f"{region}: {mri_scales[region]:.6f}")


    # Prepare each split independently.
    train_participants = prepare_participants(
        data["train"],
        args.gamma,
    mri_scales=mri_scales,
    )

    valid_participants = prepare_participants(
        data["valid"],
        args.gamma,
    mri_scales=mri_scales,
    )

    test_participants = prepare_participants(
        data["test"],
        args.gamma,
    mri_scales=mri_scales,
    )

    print("\nADNI SPLIT")
    print("Split:", args.split_id)
    print("Training participants:", len(train_participants))
    print("Validation participants:", len(valid_participants))
    print("Test participants:", len(test_participants))

    # Only training participants enter the TRPO environment.
    env_raw = SixRegionEnv(
        participants=train_participants,
        horizon=args.horizon,
        action_limit=args.action_limit,
        w_lambda=args.w_lambda,
        energy_model=args.energy_model,
        seed=args.seed,
    )

    env = GymEnv(
        env_raw,
        max_episode_length=args.horizon,
    )

    log_dir = os.path.join(
        output_dir,
        "garage",
    )

    @wrap_experiment(
        log_dir=log_dir,
        archive_launch_repo=False,
        use_existing_dir=True,
    )
    def train(ctxt=None):

        set_seed(args.seed)

        with TFTrainer(snapshot_config=ctxt) as trainer:

            policy = GaussianMLPPolicy(
                name="six_region_policy",
                env_spec=env.spec,
                hidden_sizes=[
                    args.network,
                    args.network,
                ],
                max_std=None,
                adaptive_std=False,
                std_share_network=False,
                output_nonlinearity=None,
            )

            baseline = LinearFeatureBaseline(
                env_spec=env.spec
            )

            sampler = LocalSampler(
                agents=policy,
                envs=env,
                max_episode_length=args.horizon,
            )

            algo = TRPO(
                env_spec=env.spec,
                policy=policy,
                baseline=baseline,
                sampler=sampler,
                discount=1.0,
                gae_lambda=0.97,
                lr_clip_range=0.2,
                policy_ent_coeff=0.0,
            )

            trainer.setup(algo, env)

            trainer.train(
                n_epochs=args.epochs,
                batch_size=args.batch_size,
            )

            # Evaluate while the TensorFlow session is active.
            train_mae, train_mse, train_base_mae, train_base_mse, _ = evaluate_split(
                policy,
                train_participants,
                "train",
                output_dir,
                args.horizon,
                args.action_limit,
                args.w_lambda,
                args.energy_model,
            )

            valid_mae, valid_mse, valid_base_mae, valid_base_mse, _ = evaluate_split(
                policy,
                valid_participants,
                "valid",
                output_dir,
                args.horizon,
                args.action_limit,
                args.w_lambda,
                args.energy_model,
            )

            test_mae, test_mse, test_base_mae, test_base_mse, _ = evaluate_split(
                policy,
                test_participants,
                "test",
                output_dir,
                args.horizon,
                args.action_limit,
                args.w_lambda,
                args.energy_model,
            )

            metrics = pd.DataFrame([{
                "split_id": args.split_id,
                "train_MAE": train_mae,
                "train_MSE": train_mse,
                "valid_MAE": valid_mae,
                "valid_MSE": valid_mse,
                "test_MAE": test_mae,
                "test_MSE": test_mse,
                "train_persistence_MAE": train_base_mae,
                "train_persistence_MSE": train_base_mse,
                "valid_persistence_MAE": valid_base_mae,
                "valid_persistence_MSE": valid_base_mse,
                "test_persistence_MAE": test_base_mae,
                "test_persistence_MSE": test_base_mse,
            }])

            metrics.to_csv(
                os.path.join(output_dir, "metrics.csv"),
                index=False,
            )

            print("\nFINAL METRICS")
            print(metrics.to_string(index=False))

            return policy

    train()


if __name__ == "__main__":
    main()
