# ECS 171 Group 14 - Bayesian optimization (Andrew)
# Optuna TPE sampler, no pruning, same objective/search space as random search and Hyperband.

# %% 1. Setup
import sys, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import optuna

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import (EPOCHS, N_TRIALS, SEEDS, TARGET, device, classes,
                    objective, study_to_df, best_config, final_eval)

print("device:", device)

warm = optuna.create_study(direction="maximize", pruner=optuna.pruners.NopPruner())
warm.enqueue_trial({"lr": 1e-3, "n_layers": 2, "units": 128, "dropout": 0.0,
                    "weight_decay": 1e-4, "batch_size": 256})
warm.optimize(objective, n_trials=1)


# %% 2. Main run: 50 trials x 3 seeds
studies, runs = [], []
for seed in SEEDS:
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.NopPruner())
    study.optimize(objective, n_trials=N_TRIALS)
    studies.append(study)
    df = study_to_df(study, "tpe", seed)
    runs.append(df)
    print(f"seed {seed}: best val acc {study.best_value:.4f}, {df['elapsed_min'].iloc[-1]:.1f} min")

results = pd.concat(runs, ignore_index=True)
results.to_csv(OUT / "bo_results.csv", index=False)


# %% 3. Summary
def first_hit(g, col):
    hit = g[g["best_so_far"] >= TARGET]
    return hit[col].iloc[0] if len(hit) else np.nan

summary = pd.DataFrame([{
    "seed": seed,
    "best_val_acc": g["best_so_far"].iloc[-1],
    "total_min": g["elapsed_min"].iloc[-1],
    "total_epochs": g["cum_epochs"].iloc[-1],
    "min_to_target": first_hit(g, "elapsed_min"),
    "epochs_to_target": first_hit(g, "cum_epochs"),
} for seed, g in results.groupby("seed")])
print(summary.round(4).to_string(index=False))
print(f"best val acc: mean {summary['best_val_acc'].mean():.4f}, std {summary['best_val_acc'].std():.4f}")


# %% 4. Plot: best val acc so far vs cumulative epochs and vs wall-clock
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for seed, g in results.groupby("seed"):
    axes[0].step(g["cum_epochs"], g["best_so_far"], where="post", label=f"seed {seed}")
    axes[1].step(g["elapsed_min"], g["best_so_far"], where="post", label=f"seed {seed}")
axes[0].set_xlabel("cumulative training epochs")
axes[1].set_xlabel("wall-clock time (minutes)")
axes[0].set_ylabel("best validation accuracy so far")
for ax in axes:
    ax.axhline(TARGET, color="gray", ls="--", lw=1)
    ax.grid(alpha=0.3); ax.legend()
fig.suptitle(f"Bayesian optimization (TPE): {N_TRIALS} trials x {EPOCHS} epochs")
fig.savefig(OUT / "bo_best_so_far.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 5. Plot: hyperparameter importance
combo = optuna.create_study(direction="maximize")
for s in studies:
    combo.add_trials(s.trials)
imp = optuna.importance.get_param_importances(combo)
print(imp)

plt.figure(figsize=(6, 3.5))
plt.barh(list(imp.keys())[::-1], list(imp.values())[::-1])
plt.xlabel("importance (fANOVA)")
plt.title(f"Hyperparameter importance, {len(results)} TPE trials")
plt.tight_layout()
plt.savefig(OUT / "bo_importance.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 6. Plot: learning rate sampled per trial (TPE narrows in after the random startup trials)
plt.figure(figsize=(7, 4))
sc = plt.scatter(results["number"], results["params_lr"], c=results["value"], s=15, cmap="viridis")
plt.colorbar(sc, label="validation accuracy")
plt.axvline(10, color="gray", ls="--", lw=1, label="end of random startup")
plt.yscale("log"); plt.xlabel("trial number"); plt.ylabel("learning rate (log scale)")
plt.title("TPE learning rate choices (all seeds)")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig(OUT / "bo_lr_over_trials.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 7. Final evaluation: best config per seed, retrained on 50k, tested once
test_rows = []
for seed, g in results.groupby("seed"):
    best = g.loc[g["value"].idxmax()]
    cfg = best_config(best)
    test_acc, model, mean, std = final_eval(cfg)
    test_rows.append({"seed": seed, "val_acc": best["value"], "test_acc": test_acc,
                      "cfg": cfg, "model": model, "mean": mean, "std": std})
tests = pd.DataFrame(test_rows)
print(tests[["seed", "val_acc", "test_acc"]].round(4).to_string(index=False))
print(f"test acc: mean {tests['test_acc'].mean():.4f}, std {tests['test_acc'].std():.4f}")
tests[["seed", "val_acc", "test_acc"]].to_csv(OUT / "bo_test_results.csv", index=False)


# %% 8. Save the overall best model for the web demo
best = tests.sort_values("val_acc").iloc[-1]
torch.save(best["model"].state_dict(), OUT / "bo_best_mlp.pt")
with open(OUT / "bo_best_config.json", "w") as f:
    json.dump({"config": best["cfg"], "mean": best["mean"].tolist(), "std": best["std"].tolist(),
               "classes": classes, "test_acc": best["test_acc"]}, f, indent=2)
print("saved bo_best_mlp.pt and bo_best_config.json")
