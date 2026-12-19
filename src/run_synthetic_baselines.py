import os
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA = "../dataset/processed"
OUT = "../output"
os.makedirs(OUT, exist_ok=True)

# ---------- Original synthetic without-RL model ----------

H = np.array([[1., -1.], [-1., 1.]])
GAMMA = 1.0
LAMBDA = 1.0

def get_D_init(phi, beta, tpo):
    eig, U = np.linalg.eig(H)
    with np.errstate(divide="ignore", invalid="ignore"):
        diag = np.diag([
            eig[0] * np.exp(-eig[0] * beta * tpo) /
            (1 - np.exp(-eig[0] * beta * tpo)),
            1 / (beta * tpo)
        ])
    return np.real(beta * U @ diag @ U.T @ phi)

def get_info_and_cog(x1, x2):
    best_reward = -np.inf
    for i1 in np.arange(0, 10.5, 0.1):
        for i2 in np.arange(0, 10.5, 0.1):
            cog = i1 + i2
            y = np.array([i1 / x1, i2 / x2])
            factor = 100 ** max(0, cog - 10)
            reward = -(abs(10 - cog) * factor * LAMBDA + y.sum())
            if reward > best_reward:
                best_reward = reward
                best_cog = cog
                best_y = y
    return best_cog, best_y

def run_without_rl(test):
    rows = []
    for rid, g in test.groupby("RID"):
        b = g[g.Years == 0].iloc[0]
        x = np.array([b.reg1_mri, b.reg2_mri], dtype=float)
        phi = np.array([b.reg1_av45, b.reg2_av45], dtype=float)
        beta, a1, a2 = float(b.beta), float(b.alpha1), float(b.alpha2)
        tpo = float(b.tpo) + 0.5
        D = get_D_init(phi, beta, tpo)
        cognition = []

        for year in range(11):
            if np.any(x <= 0):
                cognition.extend([np.nan] * (11 - year))
                break
            cog, y = get_info_and_cog(x[0], x[1])
            cognition.append(cog)
            D = D - beta * H @ D
            x = x - a1 * D - a2 * y

        for year, pred in enumerate(cognition):
            rows.append({"RID": rid, "Years": year, "pred": pred})
    return pd.DataFrame(rows)

# ---------- SVR ----------

SVR_FEATURES = [
    "reg1_mri", "reg2_mri", "reg1_av45", "reg2_av45",
    "reg1_fdg", "reg2_fdg", "demog1", "demog2"
]

def run_svr(train, test):
    baseline_train = (
        train[train.Years == 0].drop_duplicates("RID")
        .set_index("RID")[SVR_FEATURES]
    )
    baseline_test = (
        test[test.Years == 0].drop_duplicates("RID")
        .set_index("RID")[SVR_FEATURES]
    )
    rows = []

    for year in range(11):
        tr = train[train.Years == year].dropna(subset=["cogsc"])
        if len(tr) < 2:
            continue
        model = SVR(kernel="rbf", C=1, epsilon=0.1, gamma=0.01)
        model.fit(baseline_train.loc[tr.RID].to_numpy(),
                  tr.cogsc.to_numpy())
        preds = model.predict(baseline_test.to_numpy())
        for rid, pred in zip(baseline_test.index, preds):
            rows.append({"RID": rid, "Years": year, "pred": float(pred)})
    return pd.DataFrame(rows)

# ---------- miniRNN ----------

CONT = ["reg1_mri", "reg2_mri", "reg1_av45", "reg2_av45",
        "reg1_fdg", "reg2_fdg", "demog1"]
STATIC = ["demog2"]
HIDDEN = 128

class Cell(nn.Module):
    def __init__(self, n_in, n_hidden):
        super().__init__()
        self.input = nn.Linear(n_in, n_hidden)
        self.gate = nn.Linear(n_in + n_hidden, n_hidden)

    def forward(self, x, h):
        z = torch.sigmoid(self.gate(torch.cat([x, h], dim=1)))
        candidate = torch.tanh(self.input(x))
        return (1 - z) * h + z * candidate

class MiniRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = Cell(len(CONT) + len(STATIC), HIDDEN)
        self.measure = nn.Linear(HIDDEN, len(CONT))
        self.cognition = nn.Linear(HIDDEN, 1)

    def step(self, x, h):
        h = self.cell(x, h)
        next_x = x[:, :len(CONT)] + self.measure(h)
        pred = self.cognition(h).squeeze(1)
        return h, next_x, pred

def run_minirnn(train, test, fold):
    seed = 42 + fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")

    means = train[CONT].mean()
    stds = train[CONT].std().replace(0, 1).fillna(1)
    train = train.copy()
    test = test.copy()
    train[CONT] = (train[CONT] - means) / stds
    test[CONT] = (test[CONT] - means) / stds

    def sequences(df):
        result = []
        for rid, g in df.groupby("RID"):
            g = g.set_index("Years").reindex(range(11))
            x = g[CONT].to_numpy(dtype=np.float32)
            s = g[STATIC].iloc[0].to_numpy(dtype=np.float32)
            y = g.cogsc.to_numpy(dtype=np.float32)
            result.append((rid, x, s, y))
        return result

    train_seq = sequences(train)
    test_seq = sequences(test)
    model = MiniRNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4,
                           weight_decay=5e-7)

    for epoch in range(100):
        model.train()
        for rid, x_np, s_np, y_np in train_seq:
            x = torch.tensor(x_np, device=device)
            s = torch.tensor(s_np, device=device).view(1, -1)
            y = torch.tensor(y_np, device=device)
            h = torch.zeros(1, HIDDEN, device=device)
            filled = x[0].view(1, -1)
            loss = torch.tensor(0., device=device)
            terms = 0

            for year in range(11):
                inp = torch.cat([filled, s], dim=1)
                h, next_x, pred = model.step(inp, h)
                if torch.isfinite(y[year]):
                    loss = loss + (pred[0] - y[year]).pow(2)
                    terms += 1
                if year < 10:
                    target = x[year + 1]
                    observed = torch.isfinite(target)
                    if observed.any():
                        loss = loss + (
                            next_x[0, observed] - target[observed]
                        ).pow(2).mean()
                        terms += 1
                    filled = next_x

            if terms:
                opt.zero_grad()
                (loss / terms).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step()

    model.eval()
    rows = []
    with torch.no_grad():
        for rid, x_np, s_np, y_np in test_seq:
            s = torch.tensor(s_np, device=device).view(1, -1)
            filled = torch.tensor(x_np[0], device=device).view(1, -1)
            h = torch.zeros(1, HIDDEN, device=device)
            for year in range(11):
                inp = torch.cat([filled, s], dim=1)
                h, next_x, pred = model.step(inp, h)
                rows.append({"RID": rid, "Years": year,
                             "pred": float(pred.item())})
                filled = next_x
    return pd.DataFrame(rows)

# ---------- Five-fold evaluation ----------

results = []

for fold in range(5):
    print(f"\n===== SYNTHETIC FOLD {fold} =====", flush=True)
    path = f"{DATA}/synthetic_split{fold}.xls"
    train = pd.read_excel(path, sheet_name="train")
    test = pd.read_excel(path, sheet_name="test")

    methods = {
        "without_RL": run_without_rl(test),
        "SVR": run_svr(train, test),
        "miniRNN": run_minirnn(train, test, fold)
    }

    truth = test[["RID", "Years", "cogsc"]].dropna()
    for method, pred in methods.items():
        merged = truth.merge(pred, on=["RID", "Years"], how="inner")
        merged = merged.replace([np.inf, -np.inf], np.nan)
        invalid = merged["pred"].isna().sum()
        merged = merged.dropna(subset=["cogsc", "pred"])

        if len(merged) == 0:
            raise ValueError(f"No valid predictions for {method}, fold {fold}")

        mae = mean_absolute_error(merged.cogsc, merged.pred)
        mse = mean_squared_error(merged.cogsc, merged.pred)

        print(
            f"  Valid predictions: {len(merged)}; "
            f"excluded non-finite predictions: {invalid}",
            flush=True
        )
        results.append({
            "fold": fold, "method": method, "n": len(merged),
            "MAE": mae, "MSE": mse
        })
        pred.to_excel(f"{OUT}/synthetic_{method}_fold{fold}.xlsx",
                      index=False)
        print(f"{method}: n={len(merged)}, MAE={mae:.4f}, MSE={mse:.4f}",
              flush=True)

df = pd.DataFrame(results)
df.to_excel(f"{OUT}/synthetic_baseline_fold_metrics.xlsx", index=False)

summary = df.groupby("method").agg(
    MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std"),
    MSE_mean=("MSE", "mean"), MSE_sd=("MSE", "std")
).reset_index()

summary.to_excel(f"{OUT}/synthetic_baseline_summary.xlsx", index=False)
print("\n===== FIVE-FOLD SUMMARY: MEAN ± SAMPLE SD =====")
print(summary.to_string(index=False))
print("\nSaved fold metrics and summary in output/.")
