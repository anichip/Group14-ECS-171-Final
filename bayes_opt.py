"""Bayesian optimization (Optuna TPE) on a CIFAR-10 MLP.

Spec: MLP of Linear -> ReLU -> Dropout blocks, 10-way output, AdamW, cross-entropy.
      45k/5k train/val split with seed 171, per-channel normalization,
      10 epochs per trial, 50 trials per search, seeds 0, 1, 2.

Usage:  python bayes_opt.py --data cifar-10-python.tar.gz
"""
import argparse
import json
import pickle
import tarfile
import time
from pathlib import Path

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F

SPLIT_SEED = 171
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)  # CIFAR-10 train, per channel (R, G, B)
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------- data ----------
def load_cifar(path):
    path = Path(path)
    if path.is_dir():
        get = lambda name: open(path / name, "rb").read()
    else:
        tar = tarfile.open(path, "r:*")  # r:* auto-detects gzip / plain tar
        members = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
        get = lambda name: tar.extractfile(members[name]).read()
    xs, ys = [], []
    for i in range(1, 6):
        d = pickle.loads(get(f"data_batch_{i}"), encoding="bytes")
        xs.append(d[b"data"]); ys += d[b"labels"]
    t = pickle.loads(get("test_batch"), encoding="bytes")
    return np.concatenate(xs), np.array(ys), t[b"data"], np.array(t[b"labels"])


def normalize(x):
    x = torch.as_tensor(x, dtype=torch.float32).reshape(-1, 3, 1024) / 255.0
    m, s = torch.tensor(MEAN).view(1, 3, 1), torch.tensor(STD).view(1, 3, 1)
    return ((x - m) / s).reshape(-1, 3072)


# ---------- model ----------
def build_mlp(cfg):
    layers, d = [], 3072
    for u in cfg["units"]:
        layers += [nn.Linear(d, u), nn.ReLU(), nn.Dropout(cfg["dropout"])]
        d = u
    layers.append(nn.Linear(d, 10))
    return nn.Sequential(*layers)


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    return sum((model(x[i:i + 5000]).argmax(1) == y[i:i + 5000]).sum().item()
               for i in range(0, len(x), 5000)) / len(x)


def fit(cfg, x, y, epochs, seed):
    torch.manual_seed(seed)
    model = build_mlp(cfg).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x), device=x.device)
        for i in range(0, len(x), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x[idx]), y[idx]).backward()
            opt.step()
    return model


# ---------- search space: 6 hyperparameters ----------
def cfg_from_params(p):
    return {"lr": p["lr"], "n_layers": p["n_layers"], "units": [p["units"]] * p["n_layers"],
            "dropout": p["dropout"], "weight_decay": p["weight_decay"], "batch_size": p["batch_size"]}


def suggest(trial):
    return cfg_from_params({
        "lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
        "n_layers": trial.suggest_int("n_layers", 2, 3),
        "units": trial.suggest_int("units", 128, 1024, step=128),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
    })


def run_seed(seed, args, data, out):
    xtr, ytr, xval, yval, xall, yall, xte, yte = data
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=args.startup)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    trials, t0 = [], time.perf_counter()

    def objective(trial):
        cfg = suggest(trial)
        model = fit(cfg, xtr, ytr, args.epochs, seed * 1000 + trial.number)
        return accuracy(model, xval, yval)

    def log(_, tr):
        trials.append({"number": tr.number, "state": tr.state.name, "value": tr.value,
                       "elapsed": time.perf_counter() - t0, "params": tr.params})
        print(f"[tpe s{seed}] trial {tr.number:2d} val={tr.value:.4f} best={study.best_value:.4f} "
              f"t={trials[-1]['elapsed']:.0f}s", flush=True)

    study.optimize(objective, n_trials=args.n_trials, timeout=args.time_budget, callbacks=[log])
    search_time = time.perf_counter() - t0

    # Retrain best config on all 50k images; the test set is touched once.
    best = study.best_trial
    cfg = cfg_from_params(best.params)
    print(f"[tpe s{seed}] search done; retraining best config on 50k and testing once...", flush=True)
    model = fit(cfg, xall, yall, args.epochs, seed)
    test_acc = accuracy(model, xte, yte)
    ck = out / "checkpoints" / f"tpe_seed{seed}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "val_acc": best.value,
                "test_acc": test_acc, "method": "tpe", "seed": seed}, ck)
    res = {"method": "tpe", "seed": seed, "trials": trials, "search_time": search_time,
           "best_val": best.value, "best_cfg": cfg, "test_acc": test_acc, "ckpt": str(ck)}
    (out / f"tpe_seed{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"== tpe seed {seed}: val={best.value:.4f} test={test_acc:.4f}  best params: {best.params}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", "--data-dir", dest="data", default="cifar-10-python.tar.gz",
                    help="path to cifar-10-python.tar.gz (or a folder of extracted batches)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-trials", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--startup", type=int, default=10, help="random trials before TPE starts modeling")
    ap.add_argument("--time-budget", type=float, default=None, help="optional seconds per search")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    x50, y50, xte, yte = load_cifar(args.data)
    perm = np.random.RandomState(SPLIT_SEED).permutation(50000)
    tr, va = perm[:45000], perm[45000:]
    dev = torch.device(args.device)
    T = lambda a: torch.as_tensor(a, device=dev)
    xn = normalize(x50)
    data = (xn[tr].to(dev), T(y50[tr]), xn[va].to(dev), T(y50[va]), xn.to(dev), T(y50),
            normalize(xte).to(dev), T(yte))
    out = Path(args.out); out.mkdir(exist_ok=True)
    for seed in args.seeds:
        if (out / f"tpe_seed{seed}.json").exists():
            print("skip (already done): seed", seed); continue
        run_seed(seed, args, data, out)


if __name__ == "__main__":
    main()
