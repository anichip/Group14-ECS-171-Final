"""Shared setup for all HPO methods: data split, model, objective, budget tracking.

Copied from random_search_code_ani/random_search.py (sections 1-4, 11) so every
method trains and scores configs exactly the same way.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

EPOCHS = 10
N_TRIALS = 50
SEEDS = [0, 1, 2]
TARGET = 0.565
BUDGET_EPOCHS = N_TRIALS * EPOCHS
DATA_DIR = Path(__file__).resolve().parent / "data"

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

train_set = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True)
test_set = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True)
X_all = train_set.data.astype(np.float32) / 255.0
y_all = np.array(train_set.targets)
X_test_raw = test_set.data.astype(np.float32) / 255.0
y_test = np.array(test_set.targets)
classes = train_set.classes

perm = np.random.default_rng(171).permutation(len(X_all))
tr_idx, va_idx = perm[:45000], perm[45000:]
ch_mean = X_all[tr_idx].mean(axis=(0, 1, 2))
ch_std = X_all[tr_idx].std(axis=(0, 1, 2))


def prep(X, mean, std):
    return torch.tensor(((X - mean) / std).reshape(len(X), -1))


Xtr = prep(X_all[tr_idx], ch_mean, ch_std).to(device)
ytr = torch.tensor(y_all[tr_idx]).to(device)
Xva = prep(X_all[va_idx], ch_mean, ch_std).to(device)
yva = torch.tensor(y_all[va_idx]).to(device)


def build_mlp(n_layers, units, dropout):
    layers, d_in = [], 3072
    for _ in range(n_layers):
        layers += [nn.Linear(d_in, units), nn.ReLU(), nn.Dropout(dropout)]
        d_in = units
    layers.append(nn.Linear(d_in, 10))
    return nn.Sequential(*layers)


def train_one_epoch(model, opt, X, y, bs):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    order = torch.randperm(len(X), device=X.device)
    for i in range(0, len(X), bs):
        b = order[i:i + bs]
        opt.zero_grad()
        loss_fn(model(X[b]), y[b]).backward()
        opt.step()


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    n_layers = trial.suggest_int("n_layers", 2, 3)
    units = trial.suggest_int("units", 128, 1024)
    dropout = trial.suggest_float("dropout", 0.0, 0.5)
    wd = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    bs = trial.suggest_categorical("batch_size", [64, 128, 256])

    torch.manual_seed(trial.number)
    model = build_mlp(n_layers, units, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    for epoch in range(1, EPOCHS + 1):
        train_one_epoch(model, opt, Xtr, ytr, bs)
        acc = accuracy(model, Xva, yva)
        trial.report(acc, epoch)  # step = epochs completed, which HyperbandPruner treats as the resource
        if trial.should_prune():
            raise optuna.TrialPruned()
    return acc


class EpochBudget:
    """Optuna callback that stops the study once `limit` training epochs have been used."""

    def __init__(self, limit):
        self.limit, self.used = limit, 0

    def __call__(self, study, trial):
        self.used += len(trial.intermediate_values)
        if self.used >= self.limit:
            study.stop()


def study_to_df(study, method, seed):
    df = study.trials_dataframe()
    df["epochs_used"] = [len(t.intermediate_values) for t in study.trials]
    df["cum_epochs"] = df["epochs_used"].cumsum()
    df["elapsed_min"] = (df["datetime_complete"] - df["datetime_start"].min()).dt.total_seconds() / 60
    # incumbent = best fully trained trial; pruned trials only have partial-epoch scores
    df["best_so_far"] = df["value"].where(df["state"] == "COMPLETE").cummax().ffill()
    df["seed"] = seed
    df["method"] = method
    return df


def best_config(row):
    return {
        "lr": float(row["params_lr"]),
        "n_layers": int(row["params_n_layers"]),
        "units": int(row["params_units"]),
        "dropout": float(row["params_dropout"]),
        "weight_decay": float(row["params_weight_decay"]),
        "batch_size": int(row["params_batch_size"]),
    }


def final_eval(cfg, seed=0):
    """Retrain cfg on all 50k training images and score it once on the test set."""
    full_mean = X_all.mean(axis=(0, 1, 2))
    full_std = X_all.std(axis=(0, 1, 2))
    Xfull = prep(X_all, full_mean, full_std).to(device)
    yfull = torch.tensor(y_all).to(device)
    Xte = prep(X_test_raw, full_mean, full_std).to(device)
    yte = torch.tensor(y_test).to(device)

    torch.manual_seed(seed)
    model = build_mlp(cfg["n_layers"], cfg["units"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    for _ in range(EPOCHS):
        train_one_epoch(model, opt, Xfull, yfull, cfg["batch_size"])
    return accuracy(model, Xte, yte), model, full_mean, full_std
