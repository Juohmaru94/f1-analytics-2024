"""Phase 1 data pull: lap-level data for every race of a season, via tif1.

Usage:
    python scripts/01_fetch_laps.py 2024
    python scripts/01_fetch_laps.py 2023 2024

Each race is saved to data/processed/races/ as it finishes, so if the run is
interrupted, rerunning skips races that are already done. The per-race files
are then combined into data/processed/laps_<year>.parquet.
"""
import sys
from pathlib import Path

import pandas as pd
import tif1

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED_DIR, RACE_DIR  # noqa: E402

KEEP = [
    "Year", "Round", "EventName", "Driver", "DriverNumber", "Team",
    "LapNumber", "LapTimeSeconds", "Stint", "Compound", "TyreLife",
    "FreshTyre", "TrackStatus", "IsAccurate", "PitInTime", "PitOutTime",
    "Position", "Deleted", "AirTemp", "TrackTemp", "Rainfall",
]


def to_pandas(df):
    """tif1 can return polars; the rest of the project uses pandas."""
    return df.to_pandas() if hasattr(df, "to_pandas") else df


def to_seconds(series: pd.Series) -> pd.Series:
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds()
    return pd.to_numeric(series, errors="coerce")


def fetch_race(year: int, rnd: int, name: str) -> pd.DataFrame:
    session = tif1.get_session(year, name, "Race")
    laps = to_pandas(session.laps).copy()

    # Add team names if the lap table does not already have them.
    if "Team" not in laps.columns:
        drivers = to_pandas(session.drivers_df)
        if {"Driver", "Team"} <= set(drivers.columns):
            laps = laps.merge(
                drivers[["Driver", "Team"]].drop_duplicates("Driver"),
                on="Driver", how="left",
            )

    if "LapTimeSeconds" not in laps.columns and "LapTime" in laps.columns:
        laps["LapTimeSeconds"] = to_seconds(laps["LapTime"])

    for col in ("PitInTime", "PitOutTime"):
        if col in laps.columns:
            laps[col] = to_seconds(laps[col])

    laps["Year"], laps["Round"], laps["EventName"] = year, rnd, name
    return laps[[c for c in KEEP if c in laps.columns]]


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    try:
        df.to_parquet(path, index=False)
    except Exception:
        # Mixed-type object columns can upset pyarrow; fall back to strings.
        df = df.copy()
        for col in df.select_dtypes("object").columns:
            df[col] = df[col].astype("string")
        df.to_parquet(path, index=False)


def main(years: list[int]) -> None:
    RACE_DIR.mkdir(parents=True, exist_ok=True)
    for year in years:
        print(f"Fetching {year}...")
        events = to_pandas(tif1.get_events(year))
        if "RoundNumber" in events.columns:
            events = events[events["RoundNumber"] > 0]  # drop pre-season testing
            rounds = zip(events["RoundNumber"].astype(int), events["EventName"])
        else:
            rounds = enumerate(events["EventName"], start=1)

        for rnd, name in rounds:
            path = RACE_DIR / f"laps_{year}_R{rnd:02d}.parquet"
            if path.exists():
                print(f"  already have {year} R{rnd} {name}")
                continue
            try:
                df = fetch_race(year, rnd, name)
            except Exception as exc:  # race not run yet, data missing, network...
                print(f"  skipped {year} R{rnd} {name}: {type(exc).__name__}: {exc}")
                continue
            save_parquet(df, path)
            print(f"  loaded {year} R{rnd} {name}: {len(df)} laps")

        files = sorted(RACE_DIR.glob(f"laps_{year}_R*.parquet"))
        if not files:
            print(f"No data for {year}")
            continue
        season = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        out = PROCESSED_DIR / f"laps_{year}.parquet"
        save_parquet(season, out)
        print(f"Saved {out} ({len(season)} rows, {len(files)} races)")


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]] or [2024]
    main(args)
