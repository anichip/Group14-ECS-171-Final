# Hyperparameter Optimization on CIFAR-10 (ECS 171, Group 14)

We compare three hyperparameter optimization (HPO) methods on the same task: **random search**, **Hyperband**, and **Bayesian optimization (TPE)**. Each one tunes an MLP on CIFAR-10 with [Optuna](https://optuna.org/) under the same compute budget.

**Result in brief:** All three reach about 57% validation and 56% test accuracy. Hyperband matches random search's best model while using about 45% of the epochs, and it reaches the 56.5% target 1.6–1.9× sooner. TPE finds slightly better configs but is not faster to the target.

## Results

Mean ± std over seeds 0, 1 and 2, all run on the same machine (RTX 4060).

| | Random search | Hyperband (first 50 trials) | Hyperband (500 epochs) | TPE |
|---|---|---|---|---|
| Best val acc | 0.5715 ± 0.0001 | 0.5715 ± 0.0001 | 0.5731 ± 0.0014 | **0.5764 ± 0.0026** |
| Test acc | 0.5617 ± 0.0057 | 0.5617 ± 0.0057 | 0.5605 ± 0.0030 | **0.5638 ± 0.0027** |
| Epochs used per seed | 500 | 203–249 | ~500 | 500 |
| Epochs to 56.5% (seeds 0/1/2) | 10 / 310 / 310 | 10 / 163 / 198 | same | 10 / 270 / 160 |
| Wall-clock (3 seeds) | ~12.5 min | (part of the next run) | ~14 min | ~15 min |

![Best validation accuracy so far vs. epochs](comparison/cmp_best_so_far.png)

**Takeaways**
- **Hyperband saves compute, not accuracy.** With the same seed, random search and Hyperband sample the same 50 configs. Hyperband never pruned the winning config, so it found the same best models with fewer epochs. Extending it to the full 500 epochs added almost no accuracy.
- **TPE narrows the search.** Its first 10 trials match random search's. After that it focuses the learning rate on about 2e-5 to 2e-3 and beats the random-search best on every seed.

More plots: [`comparison/`](comparison/) and each method's folder.

## Experimental setup

The setup is shared through [`common.py`](common.py), so every method trains and scores configs the same way.

- **Data:** CIFAR-10. A fixed 45k/5k train/validation split (seed 171), normalized with training-set statistics only.
- **Model:** an MLP on flattened images, trained with AdamW for 10 epochs per trial.
- **Search space:** learning rate and weight decay (log scale), 2–3 hidden layers, 128–1024 units, dropout 0–0.5, batch size {64, 128, 256}.
- **Budget:** 50 trials × 10 epochs = **500 epochs per seed**. Compute is measured in training epochs, with wall-clock time as a second view.
- **Methods:**
  - Random search: `RandomSampler` + `NopPruner`.
  - Hyperband: `RandomSampler` + `HyperbandPruner(min_resource=1, max_resource=10, reduction_factor=3)`, run until the 500-epoch budget. Its first 50 trials are also reported separately.
  - TPE: `TPESampler` + `NopPruner`.
- **Evaluation:** "best so far" counts only fully trained trials. The best config per seed is retrained on all 50k images and scored on the test set once.

## Repository layout

| Path | Contents |
|---|---|
| `common.py` | Shared data split, model, objective, budget tracking |
| `random_search_rerun/` | Random search, the baseline used in the results above |
| `hyperband_code_ralph/` | Hyperband |
| `bayes_opt_code_andrew/` | Bayesian optimization (TPE) |
| `comparison/` | Cross-method plots, built from the saved CSVs |
| `demo/` | Offline interactive "tuning race" ([`demo/README.md`](demo/README.md)) |
| `random_search_code_ani/` | Original random search baseline, kept for reference (see Notes) |

Each method folder contains its script, per-trial results (`*_results.csv`), test results (`*_test_results.csv`), the best config (`*_best_config.json`), plots and `run.log`.

## Reproducing

Requires Python 3 with `torch`, `torchvision`, `optuna`, `numpy`, `pandas` and `matplotlib`. A GPU (CUDA or Apple MPS) is used if one is available.

```bash
pip install torch torchvision optuna numpy pandas matplotlib

# Each script runs 3 seeds and writes its results next to itself.
# CIFAR-10 is downloaded to ./data on the first run.
python random_search_rerun/random_search.py
python hyperband_code_ralph/hyperband.py
python bayes_opt_code_andrew/bayes_opt.py

# Rebuild the cross-method plots and the demo data from the CSVs (no training needed)
python comparison/compare_plots.py
python demo/build_data.py
```

Trained model weights (`*.pt`) are gitignored. Re-run a script to regenerate them.

## Notes

- **Why random search was re-run.** The original baseline in `random_search_code_ani/` did not set a pruner, so Optuna applied its default `MedianPruner` and stopped 115 of the 150 trials early. Those partial-epoch scores then fed its plots. It also ran on different hardware. `random_search_rerun/` fixes both problems and replaces it in all comparisons.
- **Hyperband pruning-step fix.** The objective reports *epochs completed* (1–10) to Optuna. An earlier version reported epochs counted from 0, which moved the pruning checks to 2, 4 and 10 epochs instead of 1, 3 and 9.
