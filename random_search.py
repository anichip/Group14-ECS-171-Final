# ECS 171 Group 14 - Random search baseline (Ani)
# Run top to bottom. Each "# %%" is a separate notebook cell (works in VS Code / Jupyter).
# Install once in your terminal:  pip install torch torchvision optuna pandas matplotlib


# %% 1. Imports and device
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)


# %% 2. Load CIFAR-10 and make the shared 45k/5k train/val split
train_set = torchvision.datasets.CIFAR10(root="./data", train=True, download=True)
test_set = torchvision.datasets.CIFAR10(root="./data", train=False, download=True)

X_all = train_set.data.astype(np.float32) / 255.0      # (50000, 32, 32, 3)
y_all = np.array(train_set.targets)
X_test_raw = test_set.data.astype(np.float32) / 255.0
y_test = np.array(test_set.targets)
classes = train_set.classes

# same split for all three methods (seed 171) -> tell Andrew and Ralph to use this too
perm = np.random.default_rng(171).permutation(len(X_all))
tr_idx, va_idx = perm[:45000], perm[45000:]

# normalization stats from the 45k TRAINING images only (no leakage from val)
ch_mean = X_all[tr_idx].mean(axis=(0, 1, 2))
ch_std = X_all[tr_idx].std(axis=(0, 1, 2))
print("channel mean:", ch_mean.round(4), " std:", ch_std.round(4))

def prep(X, mean, std):
    # normalize per channel, then flatten 32x32x3 -> 3072 for the MLP
    return torch.tensor(((X - mean) / std).reshape(len(X), -1))

Xtr = prep(X_all[tr_idx], ch_mean, ch_std).to(device)
ytr = torch.tensor(y_all[tr_idx]).to(device)
Xva = prep(X_all[va_idx], ch_mean, ch_std).to(device)
yva = torch.tensor(y_all[va_idx]).to(device)
print("train:", Xtr.shape, " val:", Xva.shape)


# %% 3. Model + training helpers
def build_mlp(n_layers, units, dropout):
    layers, d_in = [], 3072
    for _ in range(n_layers):
        layers += [nn.Linear(d_in, units), nn.ReLU(), nn.Dropout(dropout)]
        d_in = units
    layers.append(nn.Linear(d_in, 10))
    return nn.Sequential(*layers)

def train_one_epoch(model, opt, X, y, bs):
    # data already lives on the device, so shuffle and batch by hand (faster than a DataLoader)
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

EPOCHS = 10


# %% 4. Shared objective (same search space as the report)
# Reports val acc every epoch. Random search ignores that, but Hyperband needs it,
# so Ralph and Andrew can reuse this exact function for a fair comparison.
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

    for epoch in range(EPOCHS):
        train_one_epoch(model, opt, Xtr, ytr, bs)
        acc = accuracy(model, Xva, yva)
        trial.report(acc, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return acc


# %% 5. Quick timing test (1 trial) before committing to the full run
t = time.time()
test_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=99))
test_study.optimize(objective, n_trials=1)
sec = time.time() - t
print(f"1 trial took {sec:.0f}s -> full run (150 trials) is roughly {sec * 150 / 3600:.1f} hours")


# %% 6. THE MAIN RUN: random search, 50 trials x 3 seeds  (leave this running)
N_TRIALS = 50
studies, all_runs = [], []

for seed in [0, 1, 2]:
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.RandomSampler(seed=seed))
    t0 = time.time()
    study.optimize(objective, n_trials=N_TRIALS)
    studies.append(study)
    print(f"seed {seed}: best val acc = {study.best_value:.4f}   ({(time.time() - t0) / 60:.1f} min)")

    df = study.trials_dataframe()
    df["elapsed_min"] = (df["datetime_complete"] - df["datetime_start"].min()).dt.total_seconds() / 60
    df["best_so_far"] = df["value"].cummax()
    df["seed"] = seed
    df["method"] = "random"
    all_runs.append(df)

results = pd.concat(all_runs, ignore_index=True)
results.to_csv("random_search_results.csv", index=False)   # share this file with the team
print("saved random_search_results.csv")


# %% 7. Summary numbers (objective 2 and 3)
TARGET = 0.50   # time-to-target threshold; change if the team picks a different one

summary = []
for seed, g in results.groupby("seed"):
    hit = g[g["best_so_far"] >= TARGET]
    summary.append({
        "seed": seed,
        "best_val_acc": g["value"].max(),
        "total_min": g["elapsed_min"].max(),
        f"min_to_{int(TARGET * 100)}pct": hit["elapsed_min"].iloc[0] if len(hit) else np.nan,
    })
summary = pd.DataFrame(summary)
print(summary.round(4))
print(f"\nbest val acc across seeds: mean {summary['best_val_acc'].mean():.4f}, std {summary['best_val_acc'].std():.4f}")


# %% 8. Plot 1: best validation accuracy so far vs wall-clock time (objective 1)
plt.figure(figsize=(7, 4))
for seed, g in results.groupby("seed"):
    plt.step(g["elapsed_min"], g["best_so_far"], where="post", label=f"seed {seed}")
plt.axhline(TARGET, color="gray", ls="--", lw=1)
plt.xlabel("wall-clock time (minutes)")
plt.ylabel("best validation accuracy so far")
plt.title(f"Random search: {N_TRIALS} trials x {EPOCHS} epochs, 3 seeds")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig("rs_best_so_far.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 9. Plot 2: random experiment efficiency curve (replicates Figure 2 of the paper)
# random trials are independent, so we can resample them into many smaller "experiments"
vals = results["value"].dropna().to_numpy()
rng = np.random.default_rng(171)
sizes = [1, 2, 4, 8, 16, 32]
box_data = [[rng.choice(vals, s, replace=False).max() for _ in range(200)] for s in sizes]

plt.figure(figsize=(7, 4))
plt.boxplot(box_data, labels=sizes)
plt.xlabel("experiment size (# random trials)")
plt.ylabel("best validation accuracy")
plt.title("Random search efficiency curve (CIFAR-10 MLP)")
plt.grid(alpha=0.3)
plt.savefig("rs_efficiency_curve.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 10. Plot 3: which hyperparameters mattered (replicates the idea of Figure 7)
combo = optuna.create_study(direction="maximize")
for s in studies:
    combo.add_trials(s.trials)
imp = optuna.importance.get_param_importances(combo)
print(imp)

plt.figure(figsize=(6, 3.5))
plt.barh(list(imp.keys())[::-1], list(imp.values())[::-1])
plt.xlabel("importance (fANOVA)")
plt.title("Hyperparameter importance, all 150 random trials")
plt.tight_layout()
plt.savefig("rs_importance.png", dpi=200, bbox_inches="tight")
plt.show()

# scatter: val acc vs learning rate (the pilot showed lr dominates)
plt.figure(figsize=(6, 3.8))
plt.scatter(results["params_lr"], results["value"], s=15, alpha=0.7)
plt.xscale("log"); plt.xlabel("learning rate (log scale)"); plt.ylabel("validation accuracy")
plt.title("Validation accuracy vs learning rate"); plt.grid(alpha=0.3)
plt.savefig("rs_lr_scatter.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 11. Final evaluation: retrain best config on all 50k, test ONCE
best_row = results.loc[results["value"].idxmax()]
best_cfg = {
    "lr": float(best_row["params_lr"]),
    "n_layers": int(best_row["params_n_layers"]),
    "units": int(best_row["params_units"]),
    "dropout": float(best_row["params_dropout"]),
    "weight_decay": float(best_row["params_weight_decay"]),
    "batch_size": int(best_row["params_batch_size"]),
}
print("best config:", best_cfg, " val acc:", round(best_row["value"], 4))

# refit normalization on all 50k training images (test set stays untouched)
full_mean = X_all.mean(axis=(0, 1, 2))
full_std = X_all.std(axis=(0, 1, 2))
Xfull = prep(X_all, full_mean, full_std).to(device)
yfull = torch.tensor(y_all).to(device)
Xte = prep(X_test_raw, full_mean, full_std).to(device)
yte = torch.tensor(y_test).to(device)

torch.manual_seed(0)
final_model = build_mlp(best_cfg["n_layers"], best_cfg["units"], best_cfg["dropout"]).to(device)
opt = torch.optim.AdamW(final_model.parameters(), lr=best_cfg["lr"], weight_decay=best_cfg["weight_decay"])
for epoch in range(EPOCHS):
    train_one_epoch(final_model, opt, Xfull, yfull, best_cfg["batch_size"])

test_acc = accuracy(final_model, Xte, yte)
print(f"FINAL TEST ACCURACY (random search best config): {test_acc:.4f}")


# %% 12. Save the model for the web demo
torch.save(final_model.state_dict(), "rs_best_mlp.pt")
with open("rs_best_config.json", "w") as f:
    json.dump({"config": best_cfg, "mean": full_mean.tolist(), "std": full_std.tolist(),
               "classes": classes, "test_acc": test_acc}, f, indent=2)
print("saved rs_best_mlp.pt and rs_best_config.json (the demo needs both)")
