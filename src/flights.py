"""Think harder or read more? TabPFN-4 Thinking on 1M flights against
standard TabPFN-4 on 1M and 10M flights.

Uses door 1's data, split and test set: 50,000 flights from September 2026,
with training rows taken from the 23 months before. Thinking stops at 1.1M
training rows, so it gets the most recent 1M; door 1's standard predictions
for 1M and 10M recent rows are reused as they are (results/preds/door1/).
"""

import argparse
import os

import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from flights_data import CATEGORICAL, FEATURES, OUT as DATA, TARGET
from sweep import EFFORT_BUDGET, PREDS, ROOT, machine, settled_tokens, thinking_fit

RESULTS = ROOT / "results/flights.csv"
SEED = 0
TEST_MONTH = "2026-09"
TEST_ROWS = 50_000
TRAIN_ROWS = 1_000_000
TIME_COL = "day"


def split(df):
    """Door 1's split, unchanged."""
    test_mask = df["FlightDate"].dt.strftime("%Y-%m") == TEST_MONTH
    test = df[test_mask].sample(TEST_ROWS, random_state=SEED)
    pool = df[df["FlightDate"] < test["FlightDate"].min()]
    return pool, test


def load():
    df = pd.read_parquet(DATA)
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    df[TIME_COL] = (df["FlightDate"] - df["FlightDate"].min()).dt.days
    pool, test = split(df)
    return pool.iloc[-TRAIN_ROWS:], test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--effort", default="mini")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    load_dotenv(ROOT / ".env")
    import tabpfn_client
    from tabpfn_client import TabPFNClassifier, estimate_cost

    tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])
    train, test = load()
    cols = [*FEATURES, TIME_COL]
    X, y = train[cols], train[TARGET].to_numpy()
    Xt, yt = test[cols], test[TARGET].to_numpy()
    print(f"train {len(X):,} rows ({train.FlightDate.min().date()} to "
          f"{train.FlightDate.max().date()}), test {len(Xt):,} rows")

    if args.dry_run:
        fit = estimate_cost(X, model_version="v4", operation="thinking_fit",
                            thinking_effort=args.effort).estimated_cost
        pred = estimate_cost(X, Xt, model_version="v4",
                             operation="thinking_predict").estimated_cost
        print(f"thinking {args.effort}: fit up to {fit:,}, predict {pred:,}, "
              f"worst case {fit + pred:,} tokens")
        return

    run_id = f"flights_{args.effort}_1000000_recent"
    model = TabPFNClassifier(model_path="v4_default", thinking_effort=args.effort,
                             thinking_metric="roc_auc", time_col=TIME_COL, random_state=SEED)
    model, meta = thinking_fit(model, run_id, X, y)
    fit_wall = pd.Timestamp.now().timestamp() - meta["t0"]
    after_fit = settled_tokens()

    t1 = pd.Timestamp.now().timestamp()
    proba = model.predict_proba(Xt)[:, 1]
    predict_wall = pd.Timestamp.now().timestamp() - t1
    after_pred = settled_tokens(wait=5, tries=3)

    pd.DataFrame({"y": yt, "pred": proba}, index=test.index).to_parquet(PREDS / f"{run_id}.parquet")
    ft = model.get_timings().get("fit") or {}
    row = {
        "run": run_id, "effort": args.effort, "train_rows": len(X), "test_rows": len(Xt),
        "roc_auc": roc_auc_score(yt, proba), "log_loss": log_loss(yt, proba),
        "accuracy": accuracy_score(yt, proba > 0.5),
        "fit_wall_s": fit_wall, "fit_server_s": ft.get("fit_s"),
        "fit_server_elapsed_s": ft.get("elapsed_s"), "fit_queue_s": ft.get("queue_wait_s"),
        "used_full_budget": (ft.get("fit_s") or 0) >= 0.95 * EFFORT_BUDGET[args.effort],
        "predict_wall_s": predict_wall,
        "fit_tokens": after_fit - meta["tokens_before"], "predict_tokens": after_pred - after_fit,
        "compute": "Prior Labs API", "client": machine(),
        "finished": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    }
    row["tokens"] = row["fit_tokens"] + row["predict_tokens"]
    pd.DataFrame([row]).to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)
    print(f"auc {row['roc_auc']:.4f}  log loss {row['log_loss']:.4f}  tokens {row['tokens']:,}")


if __name__ == "__main__":
    main()
