# When is TabPFN-4 Thinking worth switching on?

Entry for [Advent of TabPFN-4, door 8: TabPFN-4 Thinking](https://platform.priorlabs.ai/advent/day/8).

TabPFN-4 Thinking spends extra compute at fit time to get better predictions.
This repo measures what that buys, and what it costs in tokens and seconds,
on seven public tables, on 1M US flights, and in a hospital readmission
triage tool that only sends the close calls to Thinking.

Short answer: **leave it off by default.** Across eight tables Thinking's
gain was clear of noise on two: the one wide table (1,776 columns, +0.003
AUC on all three splits) and bank-marketing (+0.0003 AUC). Elsewhere it tied
standard, and on 1M flights it was slightly worse, while ten times more rows
of plain TabPFN-4 beat it by a wide margin. When it is worth trying, the
cheapest effort level (`micro`) did as well as `mini` everywhere.

## Results

Every comparison is Thinking minus standard TabPFN-4
(`create_default_for_version("v4")`) on the same test rows, with 95% paired
bootstrap intervals. Positive means Thinking is better. Thinking was fitted
with `model_path="v4_default"` and `thinking_metric="roc_auc"` (`"rmse"` for
regression), so it optimises the metric reported here.

![Gain and token cost per dataset](results/figures/tradeoff.png)

| dataset | train rows x columns | Thinking micro minus standard | mini minus standard |
|---|---|---|---|
| blood-transfusion (3 splits) | 561 x 4 | AUC -0.003, +0.000, -0.006 (all intervals cross 0) | - |
| credit-g (3 splits) | 750 x 20 | AUC +0.004, -0.001, -0.002 (all cross 0) | - |
| Bioresponse (3 splits) | 2,813 x 1,776 | AUC **+0.0031, +0.0029, +0.0028**; split 0 [+0.0003, +0.0064] | +0.0031 [+0.0002, +0.0064] |
| bank-marketing (12% positive) | 33,908 x 16 | AUC +0.0003 [+0.0001, +0.0006] | +0.0004 [+0.0001, +0.0007] |
| adult | 36,631 x 14 | AUC +0.0001 [-0.0002, +0.0004] | +0.0001 [-0.0002, +0.0004] |
| house-sales (regression) | 16,209 x 21 | RMSE -243 of 91,105 [-765, +204] | - |
| diabetes readmission (grouped by patient) | 74,485 x 47 | AUC +0.0013 [-0.0005, +0.0031] | +0.0008 [-0.0011, +0.0027] |
| US flights, 1M most recent | 1,000,000 x 10 | - | AUC -0.0017 [-0.0035, -0.0000] |

![Accuracy against tokens](results/figures/pareto.png)

Each line starts at standard TabPFN-4 (open circle, gain 0) and moves to
Thinking micro, then mini where it was run. Only Bioresponse (blue) gains
clear of noise at a moderate price; on diabetes the extra tokens of mini
bought nothing.

Full per-split tables, measured token charges and times are in
[results/results.md](results/results.md).

### What it costs

Token charges are measured, not estimated: the account's usage counter is
read before and after every step, runs go one at a time, and the total
matches the account to the token.

- A Thinking fit is charged for the time it runs, about 820 tokens per server
  second. `estimate_cost` returns the most it can charge for the effort level
  (micro 247,200, mini 741,600), not the expected charge.
- On tables under 1,000 rows micro finished in 15 to 30 seconds and cost
  11k to 23k tokens. From 2,800 rows up it ran 3.5 to 5 minutes (168k to
  247k tokens), and on four of those five tables it used its whole budget.
- A Thinking prediction costs about twice a standard one above the 10k-12k
  minimum, and it is slower: 4 to 122 seconds per test set here, where a
  whole standard run (fit and predict) took 3 to 39 seconds.
- Mini cost 1.0x to 2.6x micro and gave the same result. On three of four
  tables it stopped well before its 15-minute budget. On diabetes it used all
  of it (729k tokens) and its gain was slightly smaller than micro's.

### Flights: think harder or read more?

Door 1 found that TabPFN-4 gets better from 1M to 10M flights. Thinking stops
at 1.1M training rows, so here it gets the 1M most recent flights, with the
flight date as `time_col`, and is compared with door 1's saved standard
predictions on the same 50,000 September 2026 flights.

| model | ROC AUC | log loss | tokens |
|---|---:|---:|---:|
| standard, 1M recent (door 1) | 0.6991 | 0.5009 | 2,162,265 |
| standard, 10M recent (door 1) | **0.7082** | **0.4974** | 2,162,265 |
| Thinking mini, 1M recent | 0.6974 | **0.4974** | 4,997,329 |

Thinking lost AUC against the same 1M rows and fell 0.0108 [0.0079, 0.0138]
short of 10M rows, at more than twice the tokens. Its log loss matched the 10M
run, but that gain is a shift in level: the 1M standard model predicted a
27.9% delay rate for September, Thinking 25.6%, and the true rate was 22.9%.
With one intercept fitted on the test labels (a diagnosis, not a usable
model), standard 1M reaches 0.4937 and Thinking 0.4953. The Thinking fit took
815 server seconds (670k tokens); predicting 50,000 flights from a 1M-row
context took 4.33M tokens, most of the bill.

### Readmission triage: think only about the close calls

`src/triage.py` scores discharged diabetes patients for readmission within 30
days (UCI Diabetes 130-US hospitals, split by patient so no patient is in both
sets). A patient gets a follow-up call when the risk is at least 0.2. Every
patient gets a standard TabPFN-4 risk; the share closest to the threshold is
re-scored by a saved Thinking model.

On 24,858 held-out patients (2,814 readmitted):

- Sending the 10% nearest the threshold to Thinking reproduces 395 of the 438
  call decisions that Thinking on everyone would change.
- At the same number of calls, Thinking catches +6 [-10, +21], +14 [-4, +32]
  and +14 [-9, +31] more readmissions than standard when 5%, 10% and 20% of
  patients are called. All three intervals include zero.
- Routing does not save tokens. Prediction cost is driven by the training
  context, not the rows scored: standard on all patients 30,655 tokens,
  Thinking on the 2,486 routed patients 43,448, Thinking on all 61,567. If you
  have paid for the Thinking fit, scoring everyone with it is cheaper than
  routing. The same holds at flights scale: with 1M training rows, Thinking on
  10% of 50,000 flights is quoted at 3.97M tokens and on all of them at 4.33M
  (free `estimate_cost` quotes).

So the decision that matters is the one-off fit, not the per-row switch.

### Rule of thumb for Marzipan

1. Leave Thinking off by default. Small tables tie, mid-size tables gain at
   most +0.0013 AUC, and very large time-ordered data is better served by more
   rows.
2. Turn it on, at `micro`, for wide tables: hundreds of columns or more. That
   was the only consistent gain here.
3. Don't raise the effort. Mini never beat micro, including where micro used
   its whole budget.
4. Pay for the fit once, then score everything with it. Standard on every
   row plus Thinking on the close calls costs more than Thinking on every row,
   because a prediction's charge follows the training size, not the rows
   scored.

`python src/triage.py advise <table> --target <column>` applies this rule to
any table and prints the token cost of both choices (it calls the free
`estimate_cost`, so it needs a token but spends nothing).

Each part of the rule rests on one or two datasets, so treat it as a starting
point, not a law.

## How to run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). TabPFN-4 runs on
the Prior Labs API, so you need an API key from
[platform.priorlabs.ai](https://platform.priorlabs.ai/account/api-keys).

```bash
make setup
echo 'TABPFN_TOKEN=...' > .env
make data       # seven tables from OpenML and UCI into data/
make estimate   # worst-case token cost of the sweep, uses no tokens
make run        # standard vs Thinking micro, skips runs already in results/runs.csv
.venv/bin/python src/sweep.py --mode mini --only '^(bioresponse|bank-marketing|adult|diabetes)_mini_s0$'
make flights-data   # door 1's flights from BTS (~700 MB)
.venv/bin/python src/flights.py --dry-run
make flights        # Thinking mini on 1M flights, about 5M tokens
make triage         # routing curve from saved predictions, no tokens
make report         # tables and figure from results/, no API key needed
```

`results/runs.csv`, `results/flights.csv` and `results/preds/` are committed,
so `make report` rebuilds every table and the figure without an API key.
Finished runs are skipped, so to repeat the experiment move
`results/runs.csv` aside first. Thinking fits are submitted in the background
and saved to `results/models/` (not committed: a saved fit only works for the
account that made it), so an interrupted run picks up its pending fit.

The triage tool:

```bash
python src/triage.py advise data/bioresponse.parquet --target target   # free
python src/triage.py fit                     # one Thinking micro fit, up to 247k tokens
python src/triage.py testset                 # writes data/diabetes_test.csv
python src/triage.py predict data/diabetes_test.csv --share 0.1 --out decisions.csv
python src/triage.py evaluate                # routing curve, no tokens
```

Everything here used 8.97M tokens: 3.90M for the sweep (including mini),
5.00M for the flights run and 74k for the triage demo.

## Setup details

- Splits: 25% test, stratified, seed 0. Tables under 5,000 rows were run on
  three splits (seeds 0, 1, 2). Diabetes is split by `patient_nbr`; Thinking
  gets it as `group_col` so its internal validation holds out whole patients,
  standard TabPFN gets no patient id.
- Diabetes target: readmitted within 30 days. Encounters ending in death or
  hospice are dropped.
- Flights: door 1's data, test set and training slice, unchanged
  ([TabPFN-Door1](https://github.com/pavanailabs/TabPFN-Door1)). Door 1's
  predictions are in `results/preds/door1/`. Thinking also gets a `day`
  column (days since October 2024) as its `time_col`; door 1's models did not.
- Times: "server" seconds come from the API's own timings. Wall-clock times
  are from the client and include upload. The flights fit's wall-clock time
  is not reported because the client machine slept while it waited; the API
  reports 823 s from submission to completion.
- Compute: Prior Labs API (`tabpfn-client` 0.11.2), client an arm64 Mac with
  18 cores and 64 GB.

## Limitations

- One split for each table over 5,000 rows, and one Thinking fit per
  setting: the run-to-run spread of Thinking itself is not measured.
- Eight tables. "Wide", "grouped", "imbalanced" and "very large" each rest on
  one dataset.
- Token prices are those of December 2026. Door 1's flights charges are from
  2 December; the same standard run is quoted at about 2.17M today.

## Data

- OpenML: blood-transfusion (1464), credit-g (31), Bioresponse (4134),
  bank-marketing (1461), adult (1590), house_sales (42731).
- UCI Machine Learning Repository: Diabetes 130-US Hospitals for Years
  1999-2008 (id 296), CC BY 4.0.
- US DOT Bureau of Transportation Statistics, Reporting Carrier On-Time
  Performance, public domain.

## License

Apache 2.0, see [LICENSE](LICENSE).
