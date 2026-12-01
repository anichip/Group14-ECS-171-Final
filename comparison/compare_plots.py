# ECS 171 Group 14 - Cross-method comparison plots
# Built only from the saved results CSVs (no training). Produces:
#   cmp_best_so_far.png  best val acc so far vs epochs / wall-clock, all methods, mean + min-max band
#   cmp_lr_over_trials.png  learning rate sampled per trial, random search vs TPE
#   cmp_test_acc.png  test accuracy per seed, all methods

# %% 1. Setup
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

# same values as common.py (not imported, since importing it loads CIFAR-10)
TARGET, N_TRIALS, BUDGET_EPOCHS = 0.565, 50, 500

# fixed colors per method (validated for color-vision deficiency); text stays in neutral inks
COLORS = {"random_search": "#257de0", "hyperband": "#f47230", "bayes_opt": "#00b894"}
LABELS = {"random_search": "Random search", "hyperband": "Hyperband", "bayes_opt": "Bayesian opt. (TPE)"}
TEXT, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "font.size": 10,
})

results = {
    "random_search": pd.read_csv(ROOT / "random_search_rerun/random_search_results.csv"),
    "hyperband": pd.read_csv(ROOT / "hyperband_code_ralph/hyperband_results.csv"),
    "bayes_opt": pd.read_csv(ROOT / "bayes_opt_code_andrew/bo_results.csv"),
}


# %% 2. Best val acc so far vs epochs and wall-clock (mean of seeds + min-max band)
def curves_on_grid(df, xcol, grid):
    """Each seed's best-so-far as a step function sampled on a common x grid."""
    out = []
    for _, g in df.groupby("seed"):
        g = g.sort_values(xcol)
        idx = np.searchsorted(g[xcol].to_numpy(), grid, side="right") - 1
        vals = np.where(idx >= 0, g["best_so_far"].to_numpy()[np.clip(idx, 0, None)], np.nan)
        out.append(vals)
    return np.array(out)

def epochs_to_target(df):
    hits = [g.loc[g["best_so_far"] >= TARGET, "cum_epochs"].min() for _, g in df.groupby("seed")]
    return hits

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, xcol, xlabel in [(axes[0], "cum_epochs", "cumulative training epochs"),
                         (axes[1], "elapsed_min", "wall-clock time (minutes)")]:
    xmax = max(df[xcol].max() for df in results.values())
    grid = np.linspace(0, xmax, 2000)
    for m, df in results.items():
        c = curves_on_grid(df, xcol, grid)
        ok = ~np.isnan(c).any(axis=0)                      # only where every seed has a complete trial
        mean, lo, hi = c.mean(0), c.min(0), c.max(0)
        ax.fill_between(grid[ok], lo[ok], hi[ok], step="post", color=COLORS[m], alpha=0.15, lw=0)
        ax.step(grid[ok], mean[ok], where="post", color=COLORS[m], lw=2, label=LABELS[m])
        dy = {"hyperband": 5, "random_search": -5}.get(m, 0)  # keep end labels from colliding
        ax.annotate(LABELS[m], (grid[ok][-1], mean[ok][-1]), xytext=(4, dy), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    ax.axhline(TARGET, color=MUTED, ls="--", lw=1)
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, xmax * 1.22)                            # room for direct labels
    ax.set_ylim(0.545, 0.58)                               # crops one seed's 0.519 first trial
axes[0].set_ylabel("best validation accuracy so far")
axes[0].text(5, TARGET + 0.0005, f"target {TARGET}", color=MUTED, fontsize=8, va="bottom")

summary = "mean epochs to target (seeds 0/1/2):\n" + "\n".join(
    f"{LABELS[m]}: {np.mean(h):.0f}  ({' / '.join(str(int(x)) for x in h)})"
    for m, h in ((m, epochs_to_target(df)) for m, df in results.items()))
axes[0].text(0.38, 0.03, summary, transform=axes[0].transAxes, fontsize=8, color=TEXT, va="bottom")
axes[1].legend(loc="lower right", frameon=False)
fig.suptitle(f"Best validation accuracy so far, {BUDGET_EPOCHS} epochs per seed "
             "(line = mean of 3 seeds, band = min-max)", color=TEXT)
fig.savefig(OUT / "cmp_best_so_far.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 3. Learning rate sampled per trial: random search vs TPE
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, m in zip(axes, ["random_search", "bayes_opt"]):
    df = results[m]
    ax.scatter(df["number"], df["params_lr"], s=22, color=COLORS[m], alpha=0.55, lw=0)
    best = df.loc[df[df["state"] == "COMPLETE"].groupby("seed")["value"].idxmax()]
    ax.scatter(best["number"], best["params_lr"], s=70, facecolors="none", edgecolors=TEXT, lw=1.5,
               label="best trial of each seed")
    if m == "bayes_opt":
        ax.axvline(9.5, color=MUTED, ls="--", lw=1)
        ax.text(10, df["params_lr"].max(), " TPE takes over\n (trials 0-9 random)", color=MUTED,
                fontsize=8, va="top")
    ax.set_yscale("log")
    ax.set_xlabel("trial number")
    ax.set_title(f"{LABELS[m]} (all 3 seeds)", color=TEXT)
axes[0].set_ylabel("learning rate (log scale)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.1), frameon=False)
fig.savefig(OUT / "cmp_lr_over_trials.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 4. Test accuracy per seed (best config by val acc, retrained on 50k, tested once)
hb = pd.read_csv(ROOT / "hyperband_code_ralph/hyperband_test_results.csv")
tests = [
    ("Random search\n(50 trials)", "random_search",
     pd.read_csv(ROOT / "random_search_rerun/random_search_test_results.csv")),
    ("Hyperband\n(first 50 trials)", "hyperband", hb[hb["view"] == "50_trials"]),
    ("Hyperband\n(500 epochs)", "hyperband", hb[hb["view"] == "500_epochs"]),
    ("Bayesian opt.\n(50 trials)", "bayes_opt", pd.read_csv(ROOT / "bayes_opt_code_andrew/bo_test_results.csv")),
]
fig, ax = plt.subplots(figsize=(8, 4))
markers = {0: "o", 1: "s", 2: "^"}
for i, (name, m, t) in enumerate(tests):
    for _, r in t.iterrows():
        ax.scatter(i + (r["seed"] - 1) * 0.08, r["test_acc"], s=60, color=COLORS[m],
                   marker=markers[int(r["seed"])], edgecolors="white", lw=1, zorder=3)
    mu = t["test_acc"].mean()
    ax.hlines(mu, i - 0.25, i + 0.25, color=TEXT, lw=2, zorder=2)
    ax.text(i + 0.28, mu, f"{mu:.4f}", va="center", fontsize=8, color=TEXT)
for s, mk in markers.items():
    ax.scatter([], [], marker=mk, color=MUTED, label=f"seed {s}")
ax.plot([], [], color=TEXT, lw=2, label="mean")
ax.set_xticks(range(len(tests)), [t[0] for t in tests])
ax.set_xlim(-0.5, len(tests) - 0.35)
ax.set_ylabel("test accuracy")
ax.set_title("Test accuracy per seed (best config by validation, retrained on 50k, tested once)",
             color=TEXT, fontsize=10)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
fig.savefig(OUT / "cmp_test_acc.png", dpi=200, bbox_inches="tight")
plt.show()
