# ECS 171 Group 14 - Hyperband (Ralph)
# Random sampling + Optuna's HyperbandPruner, same objective/search space as random search.
# Each seed runs until 500 epochs are spent (= 50 full random-search trials). The first
# 50 trials are identical to a 50-trial run, so both views come from the same study.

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
from common import (EPOCHS, N_TRIALS, SEEDS, TARGET, BUDGET_EPOCHS, device, classes,
                    objective, EpochBudget, study_to_df, best_config, final_eval)

print("device:", device)

# warm up the GPU so the first trial's wall-clock time isn't inflated
warm = optuna.create_study(direction="maximize", pruner=optuna.pruners.NopPruner())
warm.enqueue_trial({"lr": 1e-3, "n_layers": 2, "units": 128, "dropout": 0.0,
                    "weight_decay": 1e-4, "batch_size": 256})
warm.optimize(objective, n_trials=1)


# %% 2. Main run: 3 seeds x 500 epochs
studies, runs = [], []
for seed in SEEDS:
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.RandomSampler(seed=seed),
        pruner=optuna.pruners.HyperbandPruner(min_resource=1, max_resource=EPOCHS, reduction_factor=3),
    )
    study.optimize(objective, callbacks=[EpochBudget(BUDGET_EPOCHS)])
    studies.append(study)
    df = study_to_df(study, "hyperband", seed)
    runs.append(df)
    print(f"seed {seed}: {len(df)} trials, best val acc {df['best_so_far'].iloc[-1]:.4f}, "
          f"{df['elapsed_min'].iloc[-1]:.1f} min")

results = pd.concat(runs, ignore_index=True)
results.to_csv(OUT / "hyperband_results.csv", index=False)


# %% 3. Summary: first 50 trials (team spec) and full 500-epoch budget
def first_hit(g, col):
    hit = g[g["best_so_far"] >= TARGET]
    return hit[col].iloc[0] if len(hit) else np.nan

views = {"50_trials": results[results["number"] < N_TRIALS], "500_epochs": results}
rows = []
for view, res in views.items():
    for seed, g in res.groupby("seed"):
        rows.append({
            "view": view, "seed": seed,
            "best_val_acc": g["best_so_far"].iloc[-1],
            "total_min": g["elapsed_min"].iloc[-1],
            "total_epochs": g["cum_epochs"].iloc[-1],
            "min_to_target": first_hit(g, "elapsed_min"),
            "epochs_to_target": first_hit(g, "cum_epochs"),
            "n_trials": len(g),
            "n_complete": (g["state"] == "COMPLETE").sum(),
        })
summary = pd.DataFrame(rows)
print(summary.round(4).to_string(index=False))
print(summary.groupby("view")["best_val_acc"].agg(["mean", "std"]).round(4))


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
fig.suptitle(f"Hyperband: {BUDGET_EPOCHS} epochs per seed")
fig.savefig(OUT / "hb_best_so_far.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 5. Plot: how many epochs each trial got
plt.figure(figsize=(6, 3.5))
counts = results["epochs_used"].value_counts().sort_index()
plt.bar(counts.index, counts.values)
plt.xticks(range(1, EPOCHS + 1))
plt.xlabel("epochs trained before stop"); plt.ylabel("# trials")
plt.title("Hyperband: epochs per trial (all seeds)")
plt.savefig(OUT / "hb_epochs_hist.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 6. Plot: learning curves, and whether early accuracy predicts final accuracy
plt.figure(figsize=(7, 4))
for s in studies:
    for t in s.trials:
        steps = sorted(t.intermediate_values)
        done = t.state == optuna.trial.TrialState.COMPLETE
        plt.plot([k + 1 for k in steps], [t.intermediate_values[k] for k in steps],
                 color="C0" if done else "C3", alpha=0.6 if done else 0.25, lw=1)
plt.plot([], [], color="C0", label="complete"); plt.plot([], [], color="C3", label="pruned")
plt.xlabel("epoch"); plt.ylabel("validation accuracy")
plt.title("Hyperband learning curves (all seeds)")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig(OUT / "hb_learning_curves.png", dpi=200, bbox_inches="tight")
plt.show()

full = [t for s in studies for t in s.trials if t.state == optuna.trial.TrialState.COMPLETE]
ep1 = pd.Series([t.intermediate_values[0] for t in full]).rank()
ep10 = pd.Series([t.value for t in full]).rank()
print(f"Spearman(epoch 1, epoch 10) over {len(full)} complete trials: {np.corrcoef(ep1, ep10)[0, 1]:.3f}")


# %% 7. Plot: hyperparameter importance (fANOVA, complete trials only)
combo = optuna.create_study(direction="maximize")
combo.add_trials(full)
imp = optuna.importance.get_param_importances(combo)
print(imp)

plt.figure(figsize=(6, 3.5))
plt.barh(list(imp.keys())[::-1], list(imp.values())[::-1])
plt.xlabel("importance (fANOVA)")
plt.title(f"Hyperparameter importance, {len(full)} complete Hyperband trials")
plt.tight_layout()
plt.savefig(OUT / "hb_importance.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 8. Final evaluation: best complete config per seed, retrained on 50k, tested once
test_rows = []
for view, res in views.items():
    for seed, g in res[res["state"] == "COMPLETE"].groupby("seed"):
        best = g.loc[g["value"].idxmax()]
        cfg = best_config(best)
        test_acc, model, mean, std = final_eval(cfg)
        test_rows.append({"view": view, "seed": seed, "val_acc": best["value"], "test_acc": test_acc,
                          "cfg": cfg, "model": model, "mean": mean, "std": std})
tests = pd.DataFrame(test_rows)
print(tests[["view", "seed", "val_acc", "test_acc"]].round(4).to_string(index=False))
print(tests.groupby("view")["test_acc"].agg(["mean", "std"]).round(4))
tests[["view", "seed", "val_acc", "test_acc"]].to_csv(OUT / "hyperband_test_results.csv", index=False)


# %% 9. Save the overall best model (500-epoch view) for the web demo, same format as random search
best = tests[tests["view"] == "500_epochs"].sort_values("val_acc").iloc[-1]
torch.save(best["model"].state_dict(), OUT / "hb_best_mlp.pt")
with open(OUT / "hb_best_config.json", "w") as f:
    json.dump({"config": best["cfg"], "mean": best["mean"].tolist(), "std": best["std"].tolist(),
               "classes": classes, "test_acc": best["test_acc"]}, f, indent=2)
print("saved hb_best_mlp.pt and hb_best_config.json")
