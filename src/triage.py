"""Think only when it matters: 30-day readmission triage with TabPFN-4.

A hospital calls the patients most likely to come back within 30 days. Every
discharge gets a fast, cheap standard TabPFN-4 risk. The cases close to the
call threshold, where a better estimate can change the decision, go to a
saved TabPFN-4 Thinking model as one batch.

    python src/triage.py advise data/bank-marketing.parquet --target target
    python src/triage.py testset                  # write the held-out patients to data/
    python src/triage.py fit                      # fit and save the Thinking model (micro)
    python src/triage.py predict new.csv --share 0.1 --out decisions.csv
    python src/triage.py evaluate                 # routing curve on the test split

`advise` and `evaluate` spend no tokens. `fit` spends one Thinking fit,
`predict` one standard prediction plus one Thinking prediction.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import roc_auc_score

from sweep import (MODELS, PREDS, ROOT, features, load, make_model, settled_tokens, split,
                   thinking_fit, tokens_used)

NAME = "diabetes"
SEED = 0
THRESHOLD = 0.2  # call a patient when the predicted risk is at least this
MODEL = MODELS / "triage_thinking.json"
CURVE = ROOT / "results/triage.csv"


def connect():
    load_dotenv(ROOT / ".env")
    import tabpfn_client

    tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])


def advise(args):
    """Rule of thumb from the sweep, plus the token cost of each choice."""
    from tabpfn_client import estimate_cost

    df = pd.read_parquet(args.path) if args.path.endswith(".parquet") else pd.read_csv(args.path)
    X = df.drop(columns=[args.target])
    rows, cols = X.shape
    Xt = X.iloc[: max(1, rows // 4)]
    std = estimate_cost(X, Xt, model_version="v4").estimated_cost
    fit = estimate_cost(X, model_version="v4", operation="thinking_fit",
                        thinking_effort="micro").estimated_cost
    pred = estimate_cost(X, Xt, model_version="v4", operation="thinking_predict").estimated_cost

    think, why = rule(rows, cols)
    print(f"{rows:,} rows x {cols} columns")
    print(f"verdict: {'think (micro)' if think else 'leave Thinking off'}")
    for w in why:
        print(f"  - {w}")
    print(f"cost for a 25% test set: standard {std:,} tokens; Thinking micro fit up to "
          f"{fit:,} (charged by fit time) + prediction {pred:,}")


def rule(rows, cols):
    """What the sweep supports. Each case rests on one or two datasets."""
    if cols > 500:
        return True, ["wide table: the only consistent gain in the sweep "
                      "(Bioresponse, 1,776 columns: +0.003 AUC on 3 of 3 splits)",
                      "micro is enough: mini gave the same result"]
    why = ["no consistent gain at this shape in the sweep"]
    if rows < 2_000:
        why.append("small table: Thinking finished in under 30 s and tied standard")
    elif rows > 500_000:
        why.append("very large table: on 1M flights Thinking lost AUC; "
                   "10M rows of standard context did better")
    else:
        why.append("mid-size tables (16k-75k rows) gained at most +0.0013 AUC")
    why.append("if the gain is still worth testing, use micro: mini never beat it")
    return False, why


def fit(args):
    connect()
    train, _ = split(load(NAME), NAME, SEED)
    X, y = features(train, NAME, "thinking"), train["target"].to_numpy()
    model = make_model(NAME, args.effort, SEED)
    model, _ = thinking_fit(model, "triage_thinking", X, y)
    print(f"Thinking model saved to {MODEL}")


def route(p, share):
    """Indices of the share of rows whose standard risk is closest to the threshold."""
    k = int(round(share * len(p)))
    return np.argsort(np.abs(p - THRESHOLD))[:k]


def predict(args):
    from tabpfn_client import TabPFNClassifier

    connect()
    train, _ = split(load(NAME), NAME, SEED)
    cats = [c for c in train.columns if isinstance(train[c].dtype, pd.CategoricalDtype)]
    new = pd.read_csv(args.path, index_col=0, dtype={c: str for c in cats})
    for c in cats:
        new[c] = new[c].astype("category")
    before = tokens_used()
    std = make_model(NAME, "standard", SEED)
    std.fit(features(train, NAME, "standard"), train["target"].to_numpy())
    p = std.predict_proba(new.drop(columns=["patient_nbr", "target"], errors="ignore"))[:, 1]
    model = np.array(["standard"] * len(p), dtype=object)
    idx = route(p, args.share)
    if len(idx):
        think = TabPFNClassifier.load_model(MODEL)
        cols = features(train, NAME, "thinking").columns
        p[idx] = think.predict_proba(new.iloc[idx][cols])[:, 1]
        model[idx] = "thinking"
    out = pd.DataFrame({"risk": p, "call": p >= THRESHOLD, "model": model}, index=new.index)
    out.to_csv(args.out)
    print(f"{len(out):,} patients, {out.call.sum():,} to call, "
          f"{(model == 'thinking').sum():,} decided by Thinking -> {args.out}")
    print(f"tokens used: {settled_tokens(wait=5, tries=3) - before:,}")


def testset(args):
    _, test = split(load(NAME), NAME, SEED)
    out = ROOT / "data/diabetes_test.csv"
    test.to_csv(out)
    print(f"{len(test):,} held-out patients -> {out}")


def evaluate(args):
    """Routing curve from saved test predictions, no API calls."""
    std = pd.read_parquet(PREDS / f"{NAME}_standard_s{SEED}.parquet")
    think = pd.read_parquet(PREDS / f"{NAME}_{args.effort}_s{SEED}.parquet")
    y, ps, pt = std["y"].to_numpy(), std["pred"].to_numpy(), think["pred"].to_numpy()
    rows = []
    for share in (0, 0.05, 0.1, 0.25, 0.5, 1.0):
        p = ps.copy()
        idx = route(ps, share)
        p[idx] = pt[idx]
        call = p >= THRESHOLD
        rows.append({
            "share": share, "routed": len(idx), "roc_auc": roc_auc_score(y, p),
            "calls": int(call.sum()), "readmissions_caught": int((call & (y == 1)).sum()),
            "decisions_changed": int((call != (ps >= THRESHOLD)).sum()),
        })
    curve = pd.DataFrame(rows)
    curve.to_csv(CURVE, index=False)
    # Same number of calls for both models: the top k risks of each.
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
    caught = lambda yy, p, k: yy[np.argsort(-p)[:k]].sum()
    print("fixed capacity: readmissions among the k highest risks")
    for share in (0.05, 0.1, 0.2):
        k = int(share * len(y))
        d = caught(y, pt, k) - caught(y, ps, k)
        b = [caught(y[i], pt[i], k) - caught(y[i], ps[i], k) for i in boots]
        print(f"  call {share:.0%} ({k:,}): standard {caught(y, ps, k):,}, "
              f"Thinking {caught(y, pt, k):,}, difference {d:+} "
              f"[{np.percentile(b, 2.5):+.0f}, {np.percentile(b, 97.5):+.0f}]")
    print(f"{len(y):,} test patients, {int(y.sum()):,} readmitted within 30 days, "
          f"threshold {THRESHOLD}")
    print(curve.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("advise")
    a.add_argument("path")
    a.add_argument("--target", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--effort", default="micro")
    r = sub.add_parser("predict")
    r.add_argument("path")
    r.add_argument("--share", type=float, default=0.1)
    r.add_argument("--out", default="decisions.csv")
    sub.add_parser("testset")
    e = sub.add_parser("evaluate")
    e.add_argument("--effort", default="micro")
    args = p.parse_args()
    if args.cmd == "advise":
        connect()
    {"advise": advise, "fit": fit, "predict": predict, "testset": testset,
     "evaluate": evaluate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
