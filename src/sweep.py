"""Standard TabPFN-4 against TabPFN-4 Thinking on a set of public datasets.

Each run fits on the training split and scores the held-out split. Results go
to results/runs.csv and test predictions to results/preds/, so the report can
be rebuilt without the API. Runs already in runs.csv are skipped. Thinking
fits are submitted in the background and saved to results/models/, so a run
that was interrupted picks up its pending fit instead of starting again.

Runs go one at a time: the tokens of each step are read from the account's
usage counter before and after it.
"""

import argparse
import json
import os
import platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results/runs.csv"
PREDS = ROOT / "results/preds"
MODELS = ROOT / "results/models"
TEST_SIZE = 0.25

# Fit time budget of each effort level, in seconds.
EFFORT_BUDGET = {"micro": 300, "mini": 900, "low": 1800, "medium": 3600}

# name: task, positive class, group column, split seeds
DATASETS = {
    "blood-transfusion": dict(task="binary", positive="2", seeds=(0, 1, 2)),
    "credit-g": dict(task="binary", positive="bad", seeds=(0, 1, 2)),
    "bioresponse": dict(task="binary", positive="1", seeds=(0, 1, 2)),
    "bank-marketing": dict(task="binary", positive="2", seeds=(0,)),
    "adult": dict(task="binary", positive=">50K", seeds=(0,)),
    "house-sales": dict(task="regression", seeds=(0,)),
    "diabetes": dict(task="binary", positive=1, group="patient_nbr", seeds=(0,)),
}

# (dataset, mode); every split seed of the dataset is run
PLAN = [(d, m) for d in DATASETS for m in ("standard", "micro")]


def load(name):
    spec = DATASETS[name]
    df = pd.read_parquet(DATA / f"{name}.parquet")
    if spec["task"] == "binary":
        df["target"] = (df["target"].astype(str) == str(spec["positive"])).astype(int)
    else:
        df["target"] = pd.to_numeric(df["target"])
    for c in df.columns:
        if c != "target" and df[c].dtype == object:
            df[c] = df[c].astype("category")
    return df


def split(df, name, seed):
    spec = DATASETS[name]
    if spec.get("group"):
        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
        tr, te = next(gss.split(df, groups=df[spec["group"]]))
        return df.iloc[tr], df.iloc[te]
    strat = df["target"] if spec["task"] == "binary" else None
    return train_test_split(df, test_size=TEST_SIZE, random_state=seed, stratify=strat)


def features(df, name, mode):
    """Thinking keeps the group column, which it uses to hold out whole groups
    in its internal validation; standard TabPFN gets no patient id."""
    X = df.drop(columns="target")
    group = DATASETS[name].get("group")
    if group and mode == "standard":
        X = X.drop(columns=group)
    return X


def tokens_used():
    from tabpfn_client import get_api_usage

    m = re.search(r"used (\d+)", str(get_api_usage()))
    return int(m.group(1)) if m else None


def settled_tokens(wait=15, tries=8):
    """Usage after a fit: the unused part of a Thinking reservation comes back
    shortly after the fit, so read until two readings agree."""
    last = tokens_used()
    for _ in range(tries):
        time.sleep(wait)
        now = tokens_used()
        if now == last:
            return now
        last = now
    return last


def make_model(name, mode, seed):
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor

    task = DATASETS[name]["task"]
    cls = TabPFNClassifier if task == "binary" else TabPFNRegressor
    if mode == "standard":
        return cls.create_default_for_version("v4", random_state=seed)
    return cls(
        model_path="v4_default",
        thinking_effort=mode,
        thinking_metric="roc_auc" if task == "binary" else "rmse",
        group_col=DATASETS[name].get("group"),
        random_state=seed,
    )


def thinking_fit(model, run_id, X, y):
    """Submit, save the pending fit, wait. Resumes a fit saved by an earlier run."""
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor

    MODELS.mkdir(parents=True, exist_ok=True)
    path, meta_path = MODELS / f"{run_id}.json", MODELS / f"{run_id}.start.json"
    if path.exists():
        cls = type(model)
        model = cls.load_model(path)
        meta = json.loads(meta_path.read_text())
        print(f"   resuming fit {model.model_id_}", flush=True)
    else:
        meta = {"tokens_before": tokens_used(), "t0": time.time()}
        model.submit_fit(X, y)
        model.save_model(path)
        meta_path.write_text(json.dumps(meta))
    model.wait_for_fit()
    model.save_model(path)
    return model, meta


def scores(task, y, pred):
    if task == "binary":
        return {
            "roc_auc": roc_auc_score(y, pred),
            "log_loss": log_loss(y, pred),
            "accuracy": accuracy_score(y, pred > 0.5),
        }
    return {
        "rmse": root_mean_squared_error(y, pred),
        "mae": mean_absolute_error(y, pred),
        "r2": r2_score(y, pred),
    }


def machine():
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError):
        mem = float("nan")
    return f"{platform.machine()} {os.cpu_count()} cores {mem:.0f} GB"


def run(name, mode, seed):
    spec = DATASETS[name]
    run_id = f"{name}_{mode}_s{seed}"
    train, test = split(load(name), name, seed)
    X, y = features(train, name, mode), train["target"].to_numpy()
    Xt, yt = features(test, name, mode), test["target"].to_numpy()
    model = make_model(name, mode, seed)

    if mode == "standard":
        before = tokens_used()
        t0 = time.time()
        model.fit(X, y)
        fit_tokens, fit_wall = 0, time.time() - t0
    else:
        model, meta = thinking_fit(model, run_id, X, y)
        fit_wall = time.time() - meta["t0"]
        after_fit = settled_tokens()
        fit_tokens = after_fit - meta["tokens_before"]
        before = after_fit

    t1 = time.time()
    if spec["task"] == "binary":
        pred = model.predict_proba(Xt)[:, 1]
    else:
        pred = model.predict(Xt)
    predict_wall = time.time() - t1
    predict_tokens = settled_tokens(wait=5, tries=3) - before

    PREDS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"y": yt, "pred": pred}, index=test.index).to_parquet(PREDS / f"{run_id}.parquet")

    timings = model.get_timings()
    ft = (timings.get("fit") or {}) if mode != "standard" else {}
    pt = timings.get("predict") or {}
    server_fit = ft.get("fit_s")
    return {
        "run": run_id,
        "dataset": name,
        "mode": mode,
        "seed": seed,
        "task": spec["task"],
        "train_rows": len(X),
        "test_rows": len(Xt),
        "features": X.shape[1] - (1 if mode != "standard" and spec.get("group") else 0),
        **scores(spec["task"], yt, pred),
        "fit_wall_s": fit_wall,
        "fit_server_s": server_fit,
        "fit_queue_s": ft.get("queue_wait_s"),
        "used_full_budget": (server_fit >= 0.95 * EFFORT_BUDGET[mode]) if server_fit else None,
        "predict_wall_s": predict_wall,
        "predict_server_s": pt.get("predict_s"),
        "fit_tokens": fit_tokens,
        "predict_tokens": predict_tokens,
        "tokens": fit_tokens + predict_tokens,
        "compute": "Prior Labs API",
        "client": machine(),
        "finished": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    }


def append(row):
    """Add a run to runs.csv, keeping one set of columns for both tasks."""
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if RESULTS.exists():
        old = pd.read_csv(RESULTS)
        new = pd.concat([old, new], ignore_index=True)[
            list(old.columns) + [c for c in new.columns if c not in old.columns]]
    new.to_csv(RESULTS, index=False)


def jobs(only=None, modes=None):
    out = []
    for name, mode in PLAN + [(d, m) for d in DATASETS for m in (modes or [])]:
        for seed in DATASETS[name]["seeds"]:
            job = (name, mode, seed)
            if job not in out and not (only and not re.search(only, f"{name}_{mode}_s{seed}")):
                out.append(job)
    return out


def estimate(todo):
    from tabpfn_client import estimate_cost

    total = 0
    for name, mode, seed in todo:
        train, test = split(load(name), name, seed)
        X, Xt = features(train, name, mode), features(test, name, mode)
        if mode == "standard":
            fit_cost = 0
            pred_cost = estimate_cost(X, Xt, model_version="v4").estimated_cost
        else:
            fit_cost = estimate_cost(X, model_version="v4", operation="thinking_fit",
                                     thinking_effort=mode).estimated_cost
            pred_cost = estimate_cost(X, Xt, model_version="v4",
                                      operation="thinking_predict").estimated_cost
        total += fit_cost + pred_cost
        print(f"{name:<18} {mode:<9} s{seed}  {len(X):>7,} x {X.shape[1]:<5}"
              f" fit {fit_cost:>10,}  predict {pred_cost:>10,}")
    print(f"worst case: {total:,} tokens (a Thinking fit is charged for the time it takes)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", help="regex on run id, e.g. 'credit-g' or '_micro_'")
    p.add_argument("--mode", action="append", help="add an effort level, e.g. --mode mini")
    p.add_argument("--dry-run", action="store_true", help="print the plan and token estimates")
    args = p.parse_args()

    load_dotenv(ROOT / ".env")
    if os.environ.get("TABPFN_TOKEN"):
        import tabpfn_client

        tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])

    todo = jobs(args.only, args.mode)
    if args.dry_run:
        estimate(todo)
        return

    done = set(pd.read_csv(RESULTS)["run"]) if RESULTS.exists() else set()
    for name, mode, seed in todo:
        run_id = f"{name}_{mode}_s{seed}"
        if run_id in done:
            continue
        print(f"-> {run_id}", flush=True)
        row = run(name, mode, seed)
        metric = "roc_auc" if row["task"] == "binary" else "rmse"
        print(f"   {metric} {row[metric]:.4f}  fit {row['fit_wall_s']:.0f}s "
              f"(server {row['fit_server_s']})  tokens {row['fit_tokens']:,} + "
              f"{row['predict_tokens']:,}", flush=True)
        append(row)


if __name__ == "__main__":
    main()
