"""Download BTS on-time performance data and build one parquet file.

The same flights as door 1 (github.com/pavanailabs/TabPFN-Door1).

Source: US Bureau of Transportation Statistics, "Reporting Carrier On-Time
Performance (1987-present)". Monthly zips are public, no login needed.
"""

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)

# Everything here is known when the flight is scheduled. Departure delay,
# taxi times etc. are left out on purpose: they leak the answer.
FEATURES = [
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
]
CATEGORICAL = ["Reporting_Airline", "Origin", "Dest"]
TARGET = "ArrDel15"

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
OUT = ROOT / "data/flights.parquet"


def months(start, end):
    y, m = start
    while (y, m) <= end:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def fetch(year, month):
    path = RAW / f"{year}_{month}.zip"
    if not path.exists():
        r = requests.get(URL.format(year=year, month=month), timeout=600)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def load_month(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        df = pd.read_csv(
            io.BytesIO(z.read(name)),
            usecols=["FlightDate", TARGET, *FEATURES],
            low_memory=False,
        )
    # cancelled and diverted flights have no arrival delay
    df = df.dropna(subset=[TARGET, "CRSElapsedTime"])
    df[TARGET] = df[TARGET].astype("int8")
    df["FlightDate"] = pd.to_datetime(df["FlightDate"])
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2024-10")
    p.add_argument("--end", default="2026-09")
    args = p.parse_args()
    start = tuple(int(x) for x in args.start.split("-"))
    end = tuple(int(x) for x in args.end.split("-"))

    RAW.mkdir(parents=True, exist_ok=True)
    frames = []
    for y, m in months(start, end):
        df = load_month(fetch(y, m))
        print(f"{y}-{m:02d}: {len(df):,} flights")
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).astype("category")
    df = df.sort_values("FlightDate", kind="stable").reset_index(drop=True)
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(df):,} rows, delay rate {df[TARGET].mean():.3f}")


if __name__ == "__main__":
    main()
