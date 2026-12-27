"""Collect Falcon 9 launches from the SpaceX API, clean them and create the modeling data.

Usage: python data_collection_wrangling.py <data_dir>

Writes part1.csv (clean launches), part2.csv (with the Class label) and part3.csv (one-hot encoded features).
If the SpaceX API is unavailable, the prepared data set of the course is used for the collection step.
"""
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
import requests

API = "https://api.spacexdata.com/v4"
PREPARED = ("https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
            "IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_1.csv")
LAST_DATE = "2020-11-13"
FEATURES = ["FlightNumber", "PayloadMass", "Orbit", "LaunchSite", "Flights", "GridFins", "Reused", "Legs",
            "LandingPad", "Block", "ReusedCount", "Serial"]
CATEGORIES = ["Orbit", "LaunchSite", "LandingPad", "Serial"]
BAD_OUTCOMES = {"None None", "False ASDS", "False Ocean", "None ASDS", "False RTLS"}


@lru_cache(maxsize=None)
def get(path):
    """Return the JSON of an API endpoint. Repeated lookups are cached."""
    response = requests.get(f"{API}/{path}", timeout=30)
    response.raise_for_status()
    return response.json()


def collect_from_api():
    """Request past launches and look up the booster, payload, launch pad and core of each one."""
    launches = pd.json_normalize(get("launches/past"))
    # Keep launches with one core and one payload, up to the last date of the study
    launches = launches[(launches["cores"].map(len) == 1) & (launches["payloads"].map(len) == 1)]
    launches = launches.assign(Date=pd.to_datetime(launches["date_utc"]).dt.date.astype(str))
    launches = launches[launches["Date"] <= LAST_DATE]

    rows = []
    for launch in launches.itertuples(index=False):
        payload = get(f"payloads/{launch.payloads[0]}")
        pad = get(f"launchpads/{launch.launchpad}")
        use = launch.cores[0]
        core = get(f"cores/{use['core']}") if use["core"] else {}
        rows.append({
            "Date": launch.Date,
            "BoosterVersion": get(f"rockets/{launch.rocket}")["name"],
            "PayloadMass": payload["mass_kg"],
            "Orbit": payload["orbit"],
            "LaunchSite": pad["name"],
            "Outcome": f"{use['landing_success']} {use['landing_type']}",
            "Flights": use["flight"],
            "GridFins": use["gridfins"],
            "Reused": use["reused"],
            "Legs": use["legs"],
            "LandingPad": use["landpad"],
            "Block": core.get("block"),
            "ReusedCount": core.get("reuse_count"),
            "Serial": core.get("serial"),
            "Longitude": pad["longitude"],
            "Latitude": pad["latitude"],
        })
    df = pd.DataFrame(rows)

    # Keep Falcon 9 only, renumber the flights and fill missing payload mass with the mean
    df = df[df["BoosterVersion"] != "Falcon 1"].reset_index(drop=True)
    df.insert(0, "FlightNumber", df.index + 1)
    df["PayloadMass"] = df["PayloadMass"].astype(float)
    df["PayloadMass"] = df["PayloadMass"].fillna(df["PayloadMass"].mean())
    return df


def add_label(df):
    """Class = 1 if the first stage landed successfully, otherwise 0."""
    return df.assign(Class=(~df["Outcome"].isin(BAD_OUTCOMES)).astype(int))


def encode(df):
    """One-hot encode the categories and the True/False columns."""
    features = pd.get_dummies(df[FEATURES], columns=CATEGORIES)
    return pd.get_dummies(features, columns=["GridFins", "Reused", "Legs"]).astype(float)


def main(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        df = collect_from_api()
        print("Source: SpaceX API")
    except requests.RequestException as error:
        print(f"SpaceX API unavailable ({type(error).__name__}), using the prepared course data")
        df = pd.read_csv(PREPARED)

    print("\nMissing values:\n", df.isna().sum()[lambda s: s > 0].to_string())
    for column in ("LaunchSite", "Orbit", "Outcome"):
        print(f"\n{df[column].value_counts().to_string()}")

    labeled = add_label(df)
    encoded = encode(df)
    print(f"\nLanding success rate: {labeled['Class'].mean():.1%} of {len(labeled)} launches")
    print("Feature table:", encoded.shape)
    for name, table in (("part1", df), ("part2", labeled), ("part3", encoded)):
        table.to_csv(data_dir / f"{name}.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
