"""Download the datasets used in the sweep and store them as parquet in data/."""

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests
from sklearn.datasets import fetch_openml

DATA = Path(__file__).resolve().parent.parent / "data"

# name: (OpenML data id, task)
OPENML = {
    "blood-transfusion": (1464, "binary"),
    "credit-g": (31, "binary"),
    "bioresponse": (4134, "binary"),
    "bank-marketing": (1461, "binary"),
    "adult": (1590, "binary"),
    "house-sales": (42731, "regression"),
}

DIABETES_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)


def openml(name, data_id):
    d = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    df = d.data.copy()
    df["target"] = d.target
    return df


def diabetes():
    r = requests.get(DIABETES_URL, timeout=300)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = next(n for n in z.namelist() if n.endswith("diabetic_data.csv"))
        df = pd.read_csv(z.open(name), na_values="?", low_memory=False)
    # Readmitted within 30 days is the outcome a hospital acts on.
    df["target"] = (df.pop("readmitted") == "<30").astype(int)
    # Encounters ending in death or hospice cannot be readmitted.
    df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
    df = df.drop(columns=["encounter_id"])
    return df.reset_index(drop=True)


def main(names=None):
    DATA.mkdir(exist_ok=True)
    todo = names or [*OPENML, "diabetes"]
    for name in todo:
        out = DATA / f"{name}.parquet"
        if out.exists():
            print(f"{name}: already there")
            continue
        df = diabetes() if name == "diabetes" else openml(name, OPENML[name][0])
        for c in df.select_dtypes("category").columns:
            df[c] = df[c].astype(str)
        df.to_parquet(out, index=False)
        print(f"{name}: {df.shape[0]:,} rows x {df.shape[1] - 1} features")


if __name__ == "__main__":
    main(sys.argv[1:])
