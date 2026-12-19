import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA = "dataset/processed/synthetic_split0.xls"
OUT = Path("output")
OUT.mkdir(exist_ok=True)

H = np.array([[1., -1.], [-1., 1.]])
GAMMA = 1.0
LAMBDA = 8.0

def get_D_init(phi, beta, tpo):
    eigvals, U = np.linalg.eigh(H)
    factors = []
    for lam in eigvals:
        if abs(lam) < 1e-12:
            factors.append(1.0 / (beta * tpo))
        else:
            factors.append(
                lam * np.exp(-lam * beta * tpo) /
                (1.0 - np.exp(-lam * beta * tpo))
            )
    return beta * U @ np.diag(factors) @ U.T @ phi

def get_info_and_cog(x1, x2):
    best_reward = -np.inf
    best_cog = 0.0
    for i1 in np.arange(0, 10.5, 0.1):
        for i2 in np.arange(0, 10.5, 0.1):
            cog = i1 + i2
            y = np.array([GAMMA*i1/x1, GAMMA*i2/x2])
            factor = 100 ** max(0, cog - 10)
            reward = -(abs(10-cog)*factor*LAMBDA + y.sum())
            if reward > best_reward:
                best_reward = reward
                best_cog = cog
    return best_cog

def simulate(x, D, beta, alpha1, alpha2):
    cognition = np.zeros(11)
    phi = D.copy()
    for year in range(11):
        if np.any(x <= 0):
            break
        i1 = i2 = None
        best_reward = -np.inf
        best_y = None
        best_cog = 0.0
        for a in np.arange(0, 10.5, 0.1):
            for b in np.arange(0, 10.5, 0.1):
                cog = a + b
                y = np.array([a/x[0], b/x[1]])
                reward = -(abs(10-cog)*100**max(0,cog-10)*LAMBDA + y.sum())
                if reward > best_reward:
                    best_reward, best_cog, best_y = reward, cog, y
        cognition[year] = best_cog
        D_new = D - beta * H @ D
        x = x - alpha1 * D_new - alpha2 * best_y
        D = D_new
        phi = phi + D
    return cognition

test = pd.read_excel(DATA, sheet_name="test")
rows = []

for rid, group in test.groupby("RID"):
    group = group.sort_values("Years")
    baseline = group[group.Years == 0]
    if len(baseline) != 1:
        raise ValueError(f"RID {rid}: expected one year-0 row")

    b = baseline.iloc[0]
    beta = float(b.beta)
    tpo = float(b.tpo) + 0.5
    alpha1 = float(b.alpha1)
    alpha2 = float(b.alpha2)

    x = b[["reg1_mri", "reg2_mri"]].to_numpy(dtype=float)
    phi = b[["reg1_av45", "reg2_av45"]].to_numpy(dtype=float)
    D = get_D_init(phi, beta, tpo)
    pred = simulate(x, D, beta, alpha1, alpha2)

    for year, value in enumerate(pred):
        rows.append({"RID": rid, "Years": year, "without_rl_pred": value})

pred = pd.DataFrame(rows)
actual = test[["RID", "Years", "cogsc"]]
result = pred.merge(actual, on=["RID", "Years"], validate="one_to_one")
result.to_excel(OUT / "synthetic_without_rl_predictions.xlsx", index=False)

mae = mean_absolute_error(result.cogsc, result.without_rl_pred)
mse = mean_squared_error(result.cogsc, result.without_rl_pred)

print(f"Participants: {result.RID.nunique()}")
print(f"Observations: {len(result)}")
print(f"Synthetic without-RL MAE: {mae:.6f}")
print(f"Synthetic without-RL MSE: {mse:.6f}")
