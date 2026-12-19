import os
import random
import numpy as np
import pandas as pd
import torch

def torch_nan_to_num(x, nan=0.0):
    return torch.where(torch.isnan(x), torch.full_like(x, nan), x)

from torch import nn

# ============================================================
# Configuration
# ============================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DATA = "../dataset/processed/adni_split0.xls"
OUT = "../output/minirnn_fig5a_split0.xlsx"

YEARS = 10
EPOCHS = 100
BATCH_SIZE = 128
HIDDEN = 512
LR = 5e-4
WEIGHT_DECAY = 5e-7

INPUT_DROPOUT = 0.1
HIDDEN_DROPOUT = 0.1

continuous = [
    "mri_FRONT_norm",
    "mri_HIPPO_norm",
    "FRONTAL_SUVR",
    "HIPPOCAMPAL_SUVR",
    "CurAGE",
]

static = ["PTGENDER_num", "APOEPOS"]
target = "MMSE_norm"

N_MEASURES = len(continuous)
N_INPUT = N_MEASURES + len(static)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# Reference MinimalRNN cell
# ============================================================

class MinimalRNNCell(nn.Module):

    def __init__(self, input_size, hidden_size):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.W = nn.Linear(input_size, hidden_size)

        self.weight_uh = nn.Parameter(
            torch.Tensor(hidden_size, hidden_size)
        )

        self.weight_uz = nn.Parameter(
            torch.Tensor(hidden_size, hidden_size)
        )

        self.bias_hh = nn.Parameter(
            torch.Tensor(hidden_size)
        )

        self.reset_parameters()

    def reset_parameters(self):

        stdv = 1.0 / np.sqrt(self.hidden_size)

        self.weight_uh.data.uniform_(-stdv, stdv)
        self.weight_uz.data.uniform_(-stdv, stdv)
        self.bias_hh.data.uniform_(stdv)

    def forward(self, x, h):

        z = torch.tanh(self.W(x))

        u = torch.addmm(
            self.bias_hh,
            h,
            self.weight_uh
        )

        u = torch.addmm(
            u,
            z,
            self.weight_uz
        )

        u = torch.sigmoid(u)

        return u * h + (1.0 - u) * z


# ============================================================
# ADNI MinimalRNN
# ============================================================

class MiniRNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.cell = MinimalRNNCell(N_INPUT, HIDDEN)

        self.measure_head = nn.Linear(
            HIDDEN, N_MEASURES
        )

        self.cognition_head = nn.Linear(HIDDEN, 1)

        # Same initialisation used by CBIG MinimalRNN.
        self.cell.bias_hh.data.fill_(1.0)

    def dropout_masks(self, batch_size):

        if self.training:

            input_mask = torch.empty(
                batch_size, N_MEASURES, device=device
            ).bernoulli_(1.0 - INPUT_DROPOUT)

            hidden_mask = torch.empty(
                batch_size, HIDDEN, device=device
            ).bernoulli_(1.0 - HIDDEN_DROPOUT)

        else:

            input_mask = torch.ones(
                batch_size, N_MEASURES, device=device
            )

            hidden_mask = torch.ones(
                batch_size, HIDDEN, device=device
            )

        return input_mask, hidden_mask

    def step(self, measures, demographics, h, masks):

        input_mask, hidden_mask = masks

        x = torch.cat(
            [measures * input_mask, demographics],
            dim=1
        )

        h = self.cell(x, h * hidden_mask)

        next_measures = (
            measures + self.measure_head(h)
        )

        cognition = self.cognition_head(h).squeeze(1)

        return h, next_measures, cognition


# ============================================================
# Load and preprocess data
# ============================================================

def load_split(name):

    df = pd.read_excel(DATA, sheet_name=name)

    df["Years"] = pd.to_numeric(
        df["Years"], errors="coerce"
    )

    df = df.dropna(subset=["RID", "Years"])

    return df.sort_values(["RID", "Years"])


train = load_split("train")
valid = load_split("valid")
test = load_split("test")

# Training-set-only standardisation.
means = train[continuous].mean()

stds = (
    train[continuous]
    .std()
    .replace(0, 1)
    .fillna(1)
)

for df in (train, valid, test):
    df[continuous] = (df[continuous] - means) / stds


def make_sequences(df):

    sequences = []

    for rid, group in df.groupby("RID", sort=True):

        group = (
            group
            .drop_duplicates("Years", keep="first")
            .set_index("Years")
            .reindex(range(YEARS + 1))
        )

        x = group[continuous].to_numpy(dtype=np.float32)
        y = group[target].to_numpy(dtype=np.float32)

        available = group[static].dropna()

        if available.empty:
            continue

        s = available.iloc[0].to_numpy(dtype=np.float32)

        if not np.isfinite(s).all():
            continue

        sequences.append({
            "rid": rid,
            "x": x,
            "s": s,
            "y": y
        })

    return sequences


train_seq = make_sequences(train)
valid_seq = make_sequences(valid)
test_seq = make_sequences(test)

print("Training participants:", len(train_seq))
print("Validation participants:", len(valid_seq))
print("Test participants:", len(test_seq))


# ============================================================
# Model and optimiser
# ============================================================

model = MiniRNN().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# Training
# ============================================================

def train_epoch(sequences):

    model.train()

    order = np.random.permutation(len(sequences))

    total_loss = 0.0
    batches = 0

    for start in range(0, len(order), BATCH_SIZE):

        batch = [
            sequences[i]
            for i in order[start:start + BATCH_SIZE]
        ]

        x = torch.tensor(
            np.stack([item["x"] for item in batch]),
            dtype=torch.float32,
            device=device
        )

        s = torch.tensor(
            np.stack([item["s"] for item in batch]),
            dtype=torch.float32,
            device=device
        )

        y = torch.tensor(
            np.stack([item["y"] for item in batch]),
            dtype=torch.float32,
            device=device
        )

        batch_size = x.shape[0]

        filled = torch_nan_to_num(
            x[:, 0, :], nan=0.0
        )

        h = torch.zeros(
            batch_size, HIDDEN, device=device
        )

        masks = model.dropout_masks(batch_size)

        measurement_losses = []
        cognition_losses = []

        for year in range(YEARS + 1):

            h, next_x, pred_y = model.step(
                filled, s, h, masks
            )

            observed_y = torch.isfinite(y[:, year])

            if observed_y.any():

                cognition_losses.append(
                    torch.abs(
                        pred_y[observed_y]
                        - y[observed_y, year]
                    ).mean()
                )

            if year < YEARS:

                truth_next = x[:, year + 1, :]
                observed = torch.isfinite(truth_next)

                if observed.any():

                    measurement_losses.append(
                        torch.abs(
                            next_x[observed]
                            - truth_next[observed]
                        ).mean()
                    )

                # Observed values retained during training;
                # missing values filled by model predictions.
                filled = torch.where(
                    observed,
                    torch_nan_to_num(
                        truth_next, nan=0.0
                    ),
                    next_x.detach()
                )

        if not measurement_losses and not cognition_losses:
            continue

        loss = torch.tensor(0.0, device=device)

        if measurement_losses:
            loss = loss + torch.stack(
                measurement_losses
            ).mean()

        if cognition_losses:
            loss = loss + torch.stack(
                cognition_losses
            ).mean()

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.0
        )

        optimizer.step()

        total_loss += loss.item()
        batches += 1

    return total_loss / max(batches, 1)


# ============================================================
# Baseline-only recursive test prediction
# ============================================================

def predict_test(sequences):

    model.eval()
    rows = []

    with torch.no_grad():

        for item in sequences:

            rid = item["rid"]
            x_np = item["x"]
            y_np = item["y"]

            s = torch.tensor(
                item["s"],
                dtype=torch.float32,
                device=device
            ).view(1, -1)

            # Only baseline measurements are supplied.
            filled = torch.tensor(
                np.nan_to_num(x_np[0], nan=0.0),
                dtype=torch.float32,
                device=device
            ).view(1, -1)

            h = torch.zeros(1, HIDDEN, device=device)
            masks = model.dropout_masks(1)

            for year in range(YEARS + 1):

                h, next_x, pred_y = model.step(
                    filled, s, h, masks
                )

                rows.append({
                    "RID": rid,
                    "Years": year,
                    "MMSE_pred": float(pred_y.item()),
                    "MMSE_observed": (
                        float(y_np[year])
                        if np.isfinite(y_np[year])
                        else np.nan
                    )
                })

                if year < YEARS:
                    filled = next_x

    return pd.DataFrame(rows)


# ============================================================
# Run training
# ============================================================

print("\nTraining MinimalRNN...")

for epoch in range(EPOCHS):

    loss = train_epoch(train_seq)

    if (epoch + 1) % 10 == 0:

        print(
            "Epoch {}/{} - loss {:.5f}".format(
                epoch + 1, EPOCHS, loss
            )
        )


# ============================================================
# Save predictions
# ============================================================

predictions = predict_test(test_seq)

summary = (
    predictions
    .groupby("Years")
    .agg(
        mean_prediction=("MMSE_pred", "mean"),
        std_prediction=("MMSE_pred", "std"),
        observed_mean=("MMSE_observed", "mean"),
        observed_count=("MMSE_observed", "count")
    )
    .reset_index()
)

os.makedirs("../output", exist_ok=True)

with pd.ExcelWriter(OUT) as writer:

    predictions.to_excel(
        writer,
        sheet_name="test_predictions",
        index=False
    )

    summary.to_excel(
        writer,
        sheet_name="yearly_summary",
        index=False
    )

print("\nSaved:", OUT)
print(summary.to_string(index=False))
