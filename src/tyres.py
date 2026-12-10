"""Tyre degradation analysis: lap cleaning and a per-race degradation model."""
import re

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.config import PROCESSED_DIR

DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]


def load_laps(years: list[int]) -> pd.DataFrame:
    frames = [pd.read_parquet(PROCESSED_DIR / f"laps_{y}.parquet") for y in years]
    return pd.concat(frames, ignore_index=True)


def clean_laps(laps: pd.DataFrame, max_pct: float = 1.07):
    """Keep only laps that say something about tyre wear.

    Removes: missing times, deleted laps, lap 1, in/out laps, anything not under
    green-flag conditions (yellows, SC, VSC, red flags), wet compounds, and laps
    slower than `max_pct` x the race median (spins, traffic, damage).

    Returns (clean_df, funnel_df) where funnel_df shows how many laps each
    step removed, which is worth showing in the write-up.
    """
    df = laps.copy()
    funnel = [("all laps", len(df))]

    def step(label: str, mask: pd.Series) -> None:
        nonlocal df
        df = df[mask]
        funnel.append((label, len(df)))

    step("has lap time", df["LapTimeSeconds"].notna())
    if "Deleted" in df:
        step("not deleted", ~df["Deleted"].eq(True))
    step("not lap 1", df["LapNumber"] > 1)

    pit_cols = [c for c in ("PitInTime", "PitOutTime") if c in df]
    if pit_cols:
        in_out = df[pit_cols].notna().any(axis=1)
        step("not an in/out lap", ~in_out)

    if "TrackStatus" in df:
        step("green flag only", df["TrackStatus"].astype(str).eq("1"))

    step("dry compound", df["Compound"].isin(DRY_COMPOUNDS))
    step("has tyre life", df["TyreLife"].notna())

    race_median = df.groupby(["Year", "Round"])["LapTimeSeconds"].transform("median")
    step(f"within {int(max_pct * 100)}% of race median",
         df["LapTimeSeconds"] <= max_pct * race_median)

    return df.reset_index(drop=True), pd.DataFrame(funnel, columns=["step", "laps"])


def fit_degradation(clean: pd.DataFrame, min_laps: int = 40, min_drivers: int = 5):
    """Estimate degradation (seconds lost per lap of tyre age) per race and compound.

    For each race we fit

        lap_time ~ driver + compound + lap_number + compound:tyre_life

    - driver term: absorbs car and driver pace, so we compare like with like
    - lap_number term: the "fuel and track evolution" trend (cars get faster as
      fuel burns off and the track rubbers in); it is NOT pure fuel effect
    - compound:tyre_life: one degradation slope per compound

    Returns a DataFrame with one row per race x compound. `fresh_offset_s` is the
    compound's fresh-tyre pace relative to the hardest compound in that race.
    """
    rows = []
    for (year, rnd, event), g in clean.groupby(["Year", "Round", "EventName"]):
        counts = g["Compound"].value_counts()
        g = g[g["Compound"].isin(counts[counts >= min_laps].index)]
        if g.empty or g["Driver"].nunique() < min_drivers:
            continue
        try:
            fit = smf.ols(
                "LapTimeSeconds ~ C(Driver) + C(Compound) + LapNumber"
                " + C(Compound):TyreLife",
                data=g,
            ).fit()
        except Exception:
            continue

        trend = fit.params.get("LapNumber", np.nan)

        # Fresh-tyre pace of each compound, relative to the hardest compound present
        # (negative = faster than the hardest compound).
        levels = sorted(g["Compound"].unique())
        raw = {lvl: fit.params.get(f"C(Compound)[T.{lvl}]", 0.0) for lvl in levels}
        hardest = next(c for c in ("HARD", "MEDIUM", "SOFT") if c in raw)
        offsets = {lvl: raw[lvl] - raw[hardest] for lvl in levels}

        for name, coef in fit.params.items():
            m = re.fullmatch(r"C\(Compound\)\[(\w+)\]:TyreLife", name)
            if not m:
                continue
            comp = m.group(1)
            rows.append({
                "Year": year, "Round": rnd, "EventName": event, "Compound": comp,
                "deg_s_per_lap": coef, "std_err": fit.bse[name],
                "fresh_offset_s": offsets[comp],
                "n_laps": int((g["Compound"] == comp).sum()),
                "fuel_trend_s_per_lap": trend,
                "r_squared": fit.rsquared,
            })
    return pd.DataFrame(rows)


def add_fuel_corrected(clean: pd.DataFrame, fits: pd.DataFrame) -> pd.DataFrame:
    """Add `FuelCorrected`: lap time with the race's lap-number trend removed,
    so laps from early and late in the race are comparable."""
    trend = (fits.drop_duplicates(["Year", "Round"])
                 [["Year", "Round", "fuel_trend_s_per_lap"]])
    out = clean.merge(trend, on=["Year", "Round"], how="left")
    out["FuelCorrected"] = (out["LapTimeSeconds"]
                            - out["fuel_trend_s_per_lap"] * out["LapNumber"])
    return out
