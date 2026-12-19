import os
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error

BASE = "../output"
DATA_DIR = "../dataset/processed"

# ---------- Original without-RL model ----------

def get_info_and_cog(reg1_mri, reg2_mri, gamma_, lambda_, C_task=10):
    best_reward = -np.inf
    for info1 in np.arange(0, 10.5, 0.1):
        for info2 in np.arange(0, 10.5, 0.1):
            cog = info1 + info2
            Y = np.array([gamma_ * info1 / reg1_mri,
                          gamma_ * info2 / reg2_mri])
            factor = 100 ** max(0, cog - C_task)
            reward = -(abs(C_task - cog) * factor * lambda_ + Y.sum())
            if reward > best_reward:
                best_reward = reward
                best_info = np.array([info1, info2])
                best_cog = cog
                best_Y = Y
    return best_info, best_cog, best_Y


def get_new_structure(D_old, Y, X_old, phi_old, beta, alpha1, alpha2, H):
    D_new = D_old - beta * H @ D_old
    phi_new = phi_old + D_new
    X_new = X_old - alpha1 * D_new - alpha2 * Y
    return X_new, D_new, phi_new


def simulate_without_rl(X, D, beta, alpha1, alpha2, gamma, lam, H):
    X_old, D_old, phi_old = X.copy(), D.copy(), D.copy()
    X_traj = np.zeros((2, 11))
    Y_traj = np.zeros((2, 11))
    I_traj = np.zeros((2, 11))
    cognition = np.zeros(11)

    for year in range(11):
        if np.any(X_old <= 0):
            break
        I, cog, Y = get_info_and_cog(
            X_old[0], X_old[1], gamma, lam
        )
        X_traj[:, year] = X_old
        Y_traj[:, year] = Y
        I_traj[:, year] = I
        cognition[year] = cog

        X_old, D_old, phi_old = get_new_structure(
            D_old, Y, X_old, phi_old, beta, alpha1, alpha2, H
        )

    return X_traj, Y_traj, I_traj, cognition


def run_without_rl(fold):
    data = pd.read_excel(
        f"{DATA_DIR}/adni_split{fold}.xls", sheet_name="test"
    )
    params = pd.read_excel(
        f"{DATA_DIR}/adni_split{fold}_parameters.xls",
        sheet_name="MMSE_norm_PTGENDER_APOEPOS"
    )

    adjacency = np.array([[0, 1], [1, 0]])
    H = np.diag(adjacency.sum(axis=1)) - adjacency

    rows = []
    for rid in data.RID.unique():
        p = params.loc[params.RID == rid]
        baseline = data.loc[(data.RID == rid) & (data.Years == 0)]

        if p.empty or baseline.empty:
            raise ValueError(f"Missing parameters or baseline for RID {rid}")

        p = p.iloc[0]
        b = baseline.iloc[0]

        beta = float(p.beta_estm)
        alpha1 = float(p.alpha1_estm)
        alpha2 = float(p.alpha2_gamma_estm)
        tpo = float(p.tpo_estm)

        phi = np.array([
            b.FRONTAL_SUVR, b.HIPPOCAMPAL_SUVR
        ], dtype=float)

        # Original paper-reproduction notebook's initial D calculation.
        lamb, U = np.linalg.eig(H)
        with np.errstate(divide="ignore", invalid="ignore"):
            diag = np.diag([
                lamb[0] * np.exp(-lamb[0] * beta * tpo) /
                (1 - np.exp(-lamb[0] * beta * tpo)),
                1 / (beta * tpo)
            ])
        D = beta * U.dot(diag).dot(U.T).dot(phi.T)

        X = np.array([
            b.mri_FRONT_norm, b.mri_HIPPO_norm
        ], dtype=float)

        Xtraj, Ytraj, Itraj, cognition = simulate_without_rl(
            X, D, beta, alpha1, alpha2, 1, 1, H
        )

        for year in range(11):
            rows.append({
                "RID": rid,
                "Years": year,
                "without_rl_pred": cognition[year]
            })

    out = pd.DataFrame(rows)
    out.to_excel(f"{BASE}/without_rl_fold{fold}.xlsx", index=False)
    print(f"Fold {fold}: without-RL saved ({out.RID.nunique()} participants)")


# ---------- SVR baseline ----------

FEATURES = [
    "mri_FRONT_norm", "mri_HIPPO_norm",
    "FRONTAL_SUVR", "HIPPOCAMPAL_SUVR",
    "PTGENDER_num", "APOEPOS", "CurAGE"
]


def run_svr(fold):
    sheets = pd.read_excel(
        f"{DATA_DIR}/adni_split{fold}.xls", sheet_name=None
    )
    train, valid, test = sheets["train"], sheets["valid"], sheets["test"]

    def baseline(df):
        return (
            df[df.Years == 0].sort_values("RID")
            .drop_duplicates("RID").set_index("RID")[FEATURES]
        )

    Xt, Xv, Xtest = baseline(train), baseline(valid), baseline(test)
    rows = []

    for year in range(11):
        tr = train[
            (train.Years == year) & train.MMSE_norm.notna()
        ]
        va = valid[
            (valid.Years == year) & valid.MMSE_norm.notna()
        ]

        tr = tr[tr.RID.isin(Xt.index)]
        va = va[va.RID.isin(Xv.index)]

        if len(tr) < 2:
            print(f"Fold {fold}, SVR year {year}: insufficient training data")
            continue

        model = SVR(kernel="rbf", C=1, epsilon=0.1, gamma=0.01)
        model.fit(Xt.loc[tr.RID].to_numpy(), tr.MMSE_norm.to_numpy())

        if len(va):
            vp = model.predict(Xv.loc[va.RID].to_numpy())
            print(
                f"Fold {fold}, SVR year {year}: "
                f"validation MAE={mean_absolute_error(va.MMSE_norm, vp):.4f}"
            )

        predictions = model.predict(Xtest.to_numpy())
        for rid, pred in zip(Xtest.index, predictions):
            rows.append({
                "RID": rid, "Years": year, "svr_pred": float(pred)
            })

    out = pd.DataFrame(rows)
    out.to_excel(f"{BASE}/svr_fold{fold}.xlsx", index=False)
    print(f"Fold {fold}: SVR saved ({out.RID.nunique()} participants)")


# ---------- MinimalRNN baseline ----------

CONTINUOUS = [
    "mri_FRONT_norm", "mri_HIPPO_norm",
    "FRONTAL_SUVR", "HIPPOCAMPAL_SUVR", "CurAGE"
]
STATIC = ["PTGENDER_num", "APOEPOS"]
FEATURES_RNN = CONTINUOUS + STATIC
HIDDEN = 512


class MinimalRNNCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input = nn.Linear(input_size, hidden_size)
        self.gate = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x, h):
        z = torch.sigmoid(self.gate(torch.cat([x, h], dim=1)))
        candidate = torch.tanh(self.input(x))
        return (1 - z) * h + z * candidate


class MiniRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = MinimalRNNCell(len(FEATURES_RNN), HIDDEN)
        self.dropout = nn.Dropout(0.1)
        self.measure_head = nn.Linear(HIDDEN, len(CONTINUOUS))
        self.cognition_head = nn.Linear(HIDDEN, 1)

    def step(self, x, h):
        h = self.cell(self.dropout(x), h)
        next_x = x[:, :len(CONTINUOUS)] + self.measure_head(h)
        cognition = self.cognition_head(h).squeeze(1)
        return h, next_x, cognition


def run_minirnn(fold):
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    sheets = pd.read_excel(
        f"{DATA_DIR}/adni_split{fold}.xls", sheet_name=None
    )
    train, valid, test = [
        sheets[name].sort_values(["RID", "Years"]).copy()
        for name in ["train", "valid", "test"]
    ]

    means = train[CONTINUOUS].mean()
    stds = train[CONTINUOUS].std().replace(0, 1).fillna(1)

    for df in (train, valid, test):
        df[CONTINUOUS] = (df[CONTINUOUS] - means) / stds

    def make_sequences(df):
        result = []
        for rid, group in df.groupby("RID"):
            group = group.set_index("Years").reindex(range(11))
            x = group[CONTINUOUS].to_numpy(dtype=np.float32)
            s = group[STATIC].iloc[0].to_numpy(dtype=np.float32)
            y = group.MMSE_norm.to_numpy(dtype=np.float32)
            if not np.isfinite(x[0]).all():
                raise ValueError(f"Missing baseline features for RID {rid}")
            result.append((rid, x, s, y))
        return result

    train_seq = make_sequences(train)
    test_seq = make_sequences(test)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MiniRNN().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=5e-4, weight_decay=5e-7
    )

    for epoch in range(100):
        model.train()
        losses = []

        for rid, x_np, s_np, y_np in train_seq:
            x = torch.tensor(x_np, device=device)
            s = torch.tensor(s_np, device=device).view(1, -1)
            y = torch.tensor(y_np, device=device)
            h = torch.zeros(1, HIDDEN, device=device)
            filled = x[0].view(1, -1).clone()
            loss = torch.tensor(0.0, device=device)
            terms = 0

            for year in range(11):
                inp = torch.cat([filled, s], dim=1)
                h, next_x, pred_y = model.step(inp, h)

                if torch.isfinite(y[year]):
                    loss = loss + (pred_y[0] - y[year]).pow(2)
                    terms += 1
                if year < 10:
                    truth_next = x[year + 1]
                    observed = torch.isfinite(truth_next)

                    if observed.any():
                        loss = loss + (
                            next_x[0, observed] - truth_next[observed]
                        ).pow(2).mean()
                        terms += 1

                    # Match training rollout to inference:
                    # feed predicted measurements into the next year.
                    filled = next_x


            if terms:
                optimizer.zero_grad()
                (loss / terms).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                losses.append((loss / terms).item())

        if (epoch + 1) % 10 == 0:
            print(
                f"Fold {fold}, miniRNN epoch {epoch+1}/100, "
                f"loss={np.mean(losses):.5f}"
            )

    model.eval()
    rows = []
    with torch.no_grad():
        for rid, x_np, s_np, y_np in test_seq:
            s = torch.tensor(s_np, device=device).view(1, -1)
            filled = torch.tensor(x_np[0], device=device).view(1, -1)
            h = torch.zeros(1, HIDDEN, device=device)

            for year in range(11):
                inp = torch.cat([filled, s], dim=1)
                h, next_x, pred_y = model.step(inp, h)
                rows.append({
                    "RID": rid,
                    "Years": year,
                    "minirnn_pred": float(pred_y.item())
                })
                filled = next_x

    out = pd.DataFrame(rows)
    out.to_excel(f"{BASE}/minirnn_fold{fold}.xlsx", index=False)
    print(f"Fold {fold}: miniRNN saved ({out.RID.nunique()} participants)")


# ---------- Run all folds ----------

for fold in range(5):
    print(f"\n========== MINIRNN FOLD {fold} ==========")
    run_minirnn(fold)

print("\nAll five miniRNN folds completed.")
