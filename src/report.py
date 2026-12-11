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


BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"


def tradeoff_plot(cmp):
    """Gain with 95% interval (left) and tokens per run (right), split 0 only,
    one row per dataset, flights included."""
    rows = cmp[cmp["seed"] == 0].copy()
    if FLIGHTS.exists():
        f = pd.read_csv(FLIGHTS).iloc[-1]
        d = paired_diff("binary", f["run"], DOOR1["standard, 1M recent (door 1)"])["roc_auc"]
        std = preds(DOOR1["standard, 1M recent (door 1)"])
        rows = pd.concat([rows, pd.DataFrame([{
            "dataset": "flights (1M)", "mode": f["effort"], "metric": "roc_auc",
            "standard": roc_auc_score(std.y, std.pred), "gain": d[0], "gain_lo": d[1],
            "gain_hi": d[2], "std_tokens": 2_162_265, "think_tokens": f["tokens"]}])])
    for c in ("gain", "gain_lo", "gain_hi"):
        rows[c] = 100 * rows[c] / rows["standard"].abs()
    order = (rows[rows["mode"] == "micro"].set_index("dataset")["gain"]
             .reindex(rows["dataset"].unique()).fillna(-1).sort_values().index)
    ypos = {d: i for i, d in enumerate(order)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True,
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    for mode, color, off in (("micro", BLUE, 0.15), ("mini", ORANGE, -0.15)):
        sub = rows[rows["mode"] == mode]
        y = sub["dataset"].map(ypos) + off
        ax1.errorbar(sub["gain"], y, xerr=[sub["gain"] - sub["gain_lo"], sub["gain_hi"] - sub["gain"]],
                     fmt="o", color=color, ms=6, lw=2, capsize=0, label=f"Thinking {mode}")
        ax2.scatter(sub["think_tokens"], y, color=color, s=40, zorder=3)
    std = rows.drop_duplicates("dataset")
    ax2.scatter(std["std_tokens"], std["dataset"].map(ypos), color=GREY, marker="|", s=120,
                lw=2, label="standard", zorder=3)
    ax1.axvline(0, color=GREY, lw=1)
    ax1.set_yticks(range(len(order)), order)
    ax1.set_xlabel("Thinking minus standard, % of standard\n(AUC; RMSE for house-sales, sign flipped)")
    ax1.legend(loc="lower right", fontsize=8, frameon=False)
    ax2.set_xscale("log")
    ax2.set_xlabel("tokens per run (fit + predict, log)")
    ax2.legend(loc="upper right", fontsize=8, frameon=False)
    for ax in (ax1, ax2):
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Thinking vs standard TabPFN-4: gain with 95% interval, and token cost (split 0)",
                 fontsize=11)
    fig.text(0.01, 0.01, "Flights: standard is door 1's 1M-row run, charged at December 2 prices.",
             fontsize=7, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "tradeoff.png", dpi=150)
    plt.close(fig)


def cost_section(runs, cmp):
    """Measured charges and times, split 0. Extra tokens are Thinking minus standard."""
    r0 = runs[runs["seed"] == 0].set_index(["dataset", "mode"])
    c0 = cmp[cmp["seed"] == 0]
    lines = ["## What Thinking costs (split 0, measured)", "",
             "| dataset | effort | standard: tokens, seconds | Thinking fit: tokens, server s "
             "| Thinking predict: tokens, s | extra tokens | gain |",
             "|---|---|---|---|---|---:|---|"]
    for _, c in c0.iterrows():
        s_, t = r0.loc[(c.dataset, "standard")], r0.loc[(c.dataset, c["mode"])]
        lines.append(
            f"| {c.dataset} | {c['mode']} | {s_.tokens:,.0f}, {s_.fit_wall_s + s_.predict_wall_s:.0f} "
            f"| {t.fit_tokens:,.0f}, {t.fit_server_s:.0f} | {t.predict_tokens:,.0f}, {t.predict_wall_s:.0f} "
            f"| {t.tokens - s_.tokens:+,.0f} | {c.gain:+.4f} {c.metric} |")
    return lines + [""]


def pareto_plot(cmp):
    """Gain against tokens per run, split 0: each dataset's path from
    standard (gain 0) through micro to mini."""
    rows = cmp[cmp["seed"] == 0].copy()
    if FLIGHTS.exists():
        f = pd.read_csv(FLIGHTS).iloc[-1]
        d = paired_diff("binary", f["run"], DOOR1["standard, 1M recent (door 1)"])["roc_auc"]
        std = preds(DOOR1["standard, 1M recent (door 1)"])
        rows = pd.concat([rows, pd.DataFrame([{
            "dataset": "flights (1M)", "mode": f["effort"], "standard": roc_auc_score(std.y, std.pred),
            "gain": d[0], "std_tokens": 2_162_265, "think_tokens": f["tokens"]}])])
    rows["gain"] = 100 * rows["gain"] / rows["standard"].abs()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, g in rows.groupby("dataset"):
        g = g.set_index("mode").reindex([m for m in ("micro", "mini") if m in set(g["mode"])])
        x = [g["std_tokens"].iloc[0], *g["think_tokens"]]
        y = [0, *g["gain"]]
        color = BLUE if name == "bioresponse" else GREY
        ax.plot(x, y, "-", color=color, lw=1.5, alpha=0.9)
        ax.scatter(x[1:], y[1:], color=color, s=30, zorder=3)
        ax.scatter(x[:1], y[:1], facecolors="white", edgecolors=color, s=30, zorder=3)
        ax.annotate(name, (x[-1], y[-1]), fontsize=7, color="#191919",
                    xytext=(4, 2), textcoords="offset points")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("tokens per run, fit + predict (log); lines start at standard")
    ax.set_ylabel("gain over standard, % of standard score")
    ax.set_title("Accuracy against tokens: standard, then micro, then mini (split 0)", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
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
    tradeoff_plot(cmp)
    pareto_plot(cmp)
    text = ["# Results", "", "Thinking minus standard TabPFN-4 on the same test rows. "
            "Positive gain means Thinking is better (higher AUC, lower RMSE).", "",
            table(cmp), "", *cost_section(runs, cmp), *flights_section(), *triage_section()]
    OUT.write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
