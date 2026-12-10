"""Phase 3 data pull: every driver's fastest qualifying lap, per race, on a 10 m distance grid.

Usage:
    python scripts/02_fetch_telemetry.py 2024                 # whole season
    python scripts/02_fetch_telemetry.py 2024 --rounds 1      # test with one race first
    python scripts/02_fetch_telemetry.py 2024 --rounds 1 2 3

Each race is saved to data/processed/telemetry/ as it finishes, so an interrupted
run resumes where it stopped. Races are then combined into
data/processed/telemetry_<year>.parquet.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import tif1

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED_DIR  # noqa: E402
from src.style import resample_lap  # noqa: E402

TEL_DIR = PROCESSED_DIR / "telemetry"


def to_pandas(df):
    return df.to_pandas() if hasattr(df, "to_pandas") else df


def to_seconds(series):
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds()
    return pd.to_numeric(series, errors="coerce")


def fetch_race(year: int, rnd: int, name: str) -> pd.DataFrame:
    session = tif1.get_session(year, name, "Qualifying")
    tel = to_pandas(session.get_fastest_laps_tels(by_driver=True))
    if tel is None or len(tel) == 0:
        raise RuntimeError("no telemetry returned")

    # Lap times and teams, when available (nice to have, not essential)
    lap_secs, team_map = {}, {}
    try:
        fastest = to_pandas(session.get_fastest_laps(by_driver=True))
        col = "LapTimeSeconds" if "LapTimeSeconds" in fastest else "LapTime"
        lap_secs = dict(zip(fastest["Driver"], to_seconds(fastest[col])))
    except Exception:
        pass
    try:
        drivers = to_pandas(session.drivers_df)
        team_map = dict(zip(drivers["Driver"], drivers["Team"]))
    except Exception:
        pass

    frames = []
    for drv, g in tel.groupby("Driver"):
        if "LapNumber" in g:                       # one lap per driver
            g = g[g["LapNumber"] == g["LapNumber"].iloc[0]]
        grid = resample_lap(g)
        if grid is None:
            continue
        grid["Year"], grid["Round"], grid["EventName"] = year, rnd, name
        grid["Driver"], grid["Team"] = drv, team_map.get(drv)
        grid["LapTimeSeconds"] = lap_secs.get(drv)
        frames.append(grid)
    if not frames:
        raise RuntimeError("no usable laps after resampling")
    return pd.concat(frames, ignore_index=True)


def main(year: int, rounds: list[int] | None) -> None:
    TEL_DIR.mkdir(parents=True, exist_ok=True)
    events = to_pandas(tif1.get_events(year))
    if "RoundNumber" in events.columns:
        events = events[events["RoundNumber"] > 0]
        todo = list(zip(events["RoundNumber"].astype(int), events["EventName"]))
    else:
        todo = list(enumerate(events["EventName"], start=1))
    if rounds:
        todo = [(r, n) for r, n in todo if r in rounds]

    for rnd, name in todo:
        path = TEL_DIR / f"tel_{year}_R{rnd:02d}.parquet"
        if path.exists():
            print(f"  already have {year} R{rnd} {name}")
            continue
        t0 = time.time()
        try:
            df = fetch_race(year, rnd, name)
        except Exception as exc:
            print(f"  skipped {year} R{rnd} {name}: {type(exc).__name__}: {exc}")
            continue
        df.to_parquet(path, index=False)
        print(f"  loaded {year} R{rnd} {name}: {df['Driver'].nunique()} drivers, "
              f"{len(df):,} rows, {time.time() - t0:.1f}s")

    files = sorted(TEL_DIR.glob(f"tel_{year}_R*.parquet"))
    if not files:
        print("Nothing saved.")
        return
    season = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    out = PROCESSED_DIR / f"telemetry_{year}.parquet"
    season.to_parquet(out, index=False)
    print(f"Saved {out} ({len(season):,} rows, {len(files)} races)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("year", type=int)
    ap.add_argument("--rounds", type=int, nargs="*")
    a = ap.parse_args()
    main(a.year, a.rounds)
