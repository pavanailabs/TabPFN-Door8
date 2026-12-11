"""Tables and figures from results/runs.csv and results/preds/. No API calls."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results/runs.csv"
PREDS = ROOT / "results/preds"
FIG = ROOT / "results/figures"
OUT = ROOT / "results/results.md"


def preds(run):
    return pd.read_parquet(PREDS / f"{run}.parquet")


FLIGHTS = ROOT / "results/flights.csv"
TRIAGE = ROOT / "results/triage.csv"
DOOR1 = {"standard, 1M recent (door 1)": "door1/tabpfn-4_1000000_recent",
         "standard, 10M recent (door 1)": "door1/tabpfn-4_10000000_recent"}


def metric_fns(task):
    if task == "binary":
        # sign so that a positive difference always means Thinking is better
        return {"roc_auc": (roc_auc_score, 1), "log_loss": (log_loss, -1)}
    return {"rmse": (root_mean_squared_error, -1)}


def paired_diff(task, a, b, n_boot=1000, seed=0):
    """Thinking (a) minus standard (b) on the same test rows, 95% bootstrap."""
    pa, pb = preds(a), preds(b)
    y = pa["y"].to_numpy()
    xa, xb = pa["pred"].to_numpy(), pb["pred"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    out = {}
    for name, (fn, sign) in metric_fns(task).items():
        d = sign * (fn(y, xa) - fn(y, xb))
        boot = [sign * (fn(y[i], xa[i]) - fn(y[i], xb[i])) for i in idx]
        out[name] = (d, np.percentile(boot, 2.5), np.percentile(boot, 97.5))
    return out


def comparisons(runs):
    rows = []
    std = runs[runs["mode"] == "standard"].set_index(["dataset", "seed"])
    for _, r in runs[runs["mode"] != "standard"].iterrows():
        key = (r["dataset"], r["seed"])
        if key not in std.index:
            continue
        s = std.loc[key]
        diffs = paired_diff(r["task"], r["run"], s["run"])
        main = "roc_auc" if r["task"] == "binary" else "rmse"
        d, lo, hi = diffs[main]
        row = {
            "dataset": r["dataset"], "mode": r["mode"], "seed": r["seed"],
            "train_rows": r["train_rows"], "features": r["features"],
            "metric": main, "standard": s[main], "thinking": r[main],
            "gain": d, "gain_lo": lo, "gain_hi": hi,
            "fit_server_s": r["fit_server_s"], "used_full_budget": r["used_full_budget"],
            "std_tokens": s["tokens"], "think_tokens": r["tokens"],
            "std_wall_s": s["fit_wall_s"] + s["predict_wall_s"],
            "think_wall_s": r["fit_wall_s"] + r["predict_wall_s"],
        }
        if r["task"] == "binary":
            row["logloss_gain"], row["logloss_lo"], row["logloss_hi"] = diffs["log_loss"]
        rows.append(row)
    return pd.DataFrame(rows)


def table(cmp):
    lines = ["| dataset | effort | seed | rows | metric | standard | Thinking | gain [95% CI] "
             "| fit (server s) | tokens std / Thinking |",
             "|---|---|---|---:|---|---:|---:|---|---:|---:|"]
    for _, c in cmp.iterrows():
        lines.append(
            f"| {c.dataset} | {c['mode']} | {c.seed} | {c.train_rows:,} | {c.metric} "
            f"| {c.standard:.4f} | {c.thinking:.4f} "
            f"| {c.gain:+.4f} [{c.gain_lo:+.4f}, {c.gain_hi:+.4f}] "
            f"| {c.fit_server_s:.0f} | {c.std_tokens:,.0f} / {c.think_tokens:,.0f} |")
    return "\n".join(lines)


def pareto_plot(cmp):
    if cmp.empty:
        return
    # relative gain so AUC and RMSE datasets share one axis
    cmp = cmp.copy()
    cmp["rel_gain"] = 100 * cmp["gain"] / cmp["standard"].abs()
    agg = cmp.groupby(["dataset", "mode"]).agg(
        rel_gain=("rel_gain", "mean"), think_tokens=("think_tokens", "mean"),
        think_wall_s=("think_wall_s", "mean")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, x, label in ((axes[0], "think_tokens", "tokens per run (log)"),
                         (axes[1], "think_wall_s", "wall-clock seconds per run (log)")):
        for mode, marker in (("micro", "o"), ("mini", "s"), ("low", "^")):
            sub = agg[agg["mode"] == mode]
            ax.scatter(sub[x], sub["rel_gain"], marker=marker, label=mode, s=45)
            for _, r in sub.iterrows():
                ax.annotate(r["dataset"], (r[x], r["rel_gain"]), fontsize=7,
                            xytext=(4, 3), textcoords="offset points")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel(label)
    axes[0].set_ylabel("Thinking gain over standard (% of metric)")
    axes[0].legend(title="effort", fontsize=8)
    fig.suptitle("What Thinking buys, and what it costs")
    fig.tight_layout()
    fig.savefig(FIG / "pareto.png", dpi=150)
    plt.close(fig)


def flights_section():
    if not FLIGHTS.exists():
        return []
    f = pd.read_csv(FLIGHTS).iloc[-1]
    lines = ["## Flights: think harder or read more?", "",
             f"TabPFN-4 Thinking ({f['effort']}, `time_col`) on the 1M most recent flights, "
             "against door 1's standard TabPFN-4 runs, on the same 50,000 test flights.", "",
             "| model | ROC AUC | log loss | tokens |", "|---|---:|---:|---:|"]
    t = preds(f["run"])
    for label, run in DOOR1.items():
        p = preds(run)
        lines.append(f"| {label} | {roc_auc_score(p.y, p.pred):.4f} | {log_loss(p.y, p.pred):.4f} | see door 1 |")
    lines.append(f"| Thinking {f['effort']}, 1M recent | {f['roc_auc']:.4f} | {f['log_loss']:.4f} "
                 f"| {f['tokens']:,.0f} |")
    lines += ["", "| Thinking minus | AUC [95% CI] | log loss improvement [95% CI] |", "|---|---|---|"]
    for label, run in DOOR1.items():
        d = paired_diff("binary", f["run"], run)
        a, l = d["roc_auc"], d["log_loss"]
        lines.append(f"| {label} | {a[0]:+.4f} [{a[1]:+.4f}, {a[2]:+.4f}] "
                     f"| {l[0]:+.4f} [{l[1]:+.4f}, {l[2]:+.4f}] |")
    return lines + [""]


def triage_section():
    if not TRIAGE.exists():
        return []
    c = pd.read_csv(TRIAGE)
    lines = ["## Readmission triage: route the close calls", "",
             "Standard risk for every patient; the share closest to the call threshold "
             "(0.2) gets the Thinking risk instead.", "",
             "| share routed | patients routed | ROC AUC | calls | readmissions caught | decisions changed |",
             "|---:|---:|---:|---:|---:|---:|"]
    for _, r in c.iterrows():
        lines.append(f"| {r['share']:.0%} | {int(r.routed):,} | {r.roc_auc:.4f} | {int(r.calls):,} "
                     f"| {int(r.readmissions_caught):,} | {int(r.decisions_changed):,} |")
    return lines + [""]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(RESULTS)
    cmp = comparisons(runs)
    pareto_plot(cmp)
    text = ["# Results", "", "Thinking minus standard TabPFN-4 on the same test rows. "
            "Positive gain means Thinking is better (higher AUC, lower RMSE).", "",
            table(cmp), "", *flights_section(), *triage_section()]
    OUT.write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
