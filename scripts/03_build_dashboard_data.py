"""Phase 4 data build: turn the processed data into small files for the dashboard.

Usage:
    python scripts/03_build_dashboard_data.py 2024

Reads  data/processed/laps_<year>.parquet and telemetry_<year>.parquet
Writes app/data/*.parquet and meta.json

The dashboard reads ONLY app/data, so that folder can be committed to GitHub and the
app can run (for example on Streamlit Community Cloud) without the raw data or access
to the F1 servers.
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED_DIR, ROOT  # noqa: E402
from src.strategy import evaluate_races, prepare, race_model, real_stops, team_ranking  # noqa: E402
from src.style import (FEATURES, car_share, car_share_null, cluster_drivers, compute_features,  # noqa: E402
                       driver_profiles, split_half_stability, zscore_within_race)
from src.tyres import add_fuel_corrected, clean_laps, fit_degradation, load_laps  # noqa: E402

OUT = ROOT / "app" / "data"
MIN_RACES = 8


def save(df: pd.DataFrame, name: str) -> None:
    df.to_parquet(OUT / name, index=False)
    print(f"  {name:28s} {len(df):>8,} rows")


def build_tyres_and_strategy(year: int) -> dict:
    laps = load_laps([year])
    clean, funnel = clean_laps(laps)
    fits = fit_degradation(clean)
    save(fits, "tyre_fits.parquet")

    corrected = add_fuel_corrected(clean, fits)
    corrected["RelTime"] = (corrected["FuelCorrected"] - corrected.groupby(
        ["Year", "Round", "Driver", "Compound"])["FuelCorrected"].transform("mean"))
    keep = ["Year", "Round", "EventName", "Driver", "Team", "LapNumber", "Compound",
            "TyreLife", "LapTimeSeconds", "FuelCorrected", "RelTime"]
    save(corrected[[c for c in keep if c in corrected]], "tyre_laps.parquet")

    tables = prepare(laps)
    save(tables.pit_loss, "pit_loss.parquet")
    save(tables.info, "race_info.parquet")
    save(tables.stints, "stints.parquet")

    # lead-lap finishers and their real number of stops
    last = tables.stints.groupby(["Year", "Round", "EventName", "Driver"]).agg(
        last=("EndLap", "max"), Team=("Team", "first")).reset_index()
    stops = real_stops(laps)
    per_driver = (last.merge(stops, on=["Year", "Round", "EventName", "Driver"], how="left")
                      .fillna({"stops": 0}).astype({"stops": int}))
    per_driver = per_driver.merge(tables.info[["Year", "Round", "n_laps"]], on=["Year", "Round"])
    save(per_driver[per_driver["last"] == per_driver["n_laps"]].drop(columns=["last", "n_laps"]),
         "stops.parquet")

    # strategy model inputs per race, so the app can rebuild the optimiser without raw laps
    rows = []
    for (y, rnd, ev), _ in fits.groupby(["Year", "Round", "EventName"]):
        m, reason = race_model(tables, fits, y, rnd)
        if m is None:
            rows.append({"Year": y, "Round": rnd, "EventName": ev, "usable": False, "reason": reason})
            continue
        for comp, p in m["params"].items():
            rows.append({"Year": y, "Round": rnd, "EventName": ev, "usable": True, "reason": "",
                         "n_laps": m["n_laps"], "pit_loss": m["pit_loss"], "trend": m["trend"],
                         "Compound": comp, "offset": p["offset"], "deg": p["deg"], "max_stint": p["max_stint"]})
    save(pd.DataFrame(rows), "race_models.parquet")

    drivers, skipped = evaluate_races(laps, fits, tables)
    save(drivers.assign(Team=drivers["Team"].astype(str)), "strategy_eval.parquet")
    save(skipped if len(skipped) else pd.DataFrame(columns=["Year", "Round", "EventName", "reason"]),
         "strategy_skipped.parquet")

    ranking, _ = team_ranking(drivers, n_boot=5000, min_races=4)
    save(ranking, "team_ranking.parquet")

    return {"laps_raw": int(len(laps)), "laps_clean": int(len(clean)),
            "races": int(laps["Round"].nunique()), "fits": int(len(fits)),
            "strategies": int(len(drivers)), "strategy_races": int(drivers["EventName"].nunique())}


def build_style(year: int) -> dict:
    path = PROCESSED_DIR / f"telemetry_{year}.parquet"
    if not path.exists():
        print("  (no telemetry file found, skipping the driving-style data)")
        return {}
    tel = pd.read_parquet(path)

    small = tel[["Year", "Round", "EventName", "Driver", "Team", "Distance", "Speed", "Throttle",
                 "Brake", "nGear"]].copy()
    for c in ("Distance", "Speed", "Throttle", "nGear"):
        small[c] = small[c].astype("float32")
    save(small, "telemetry.parquet")

    feat = compute_features(tel)
    z = zscore_within_race(feat)
    prof = driver_profiles(z, FEATURES, min_races=MIN_RACES)

    scores, labels, coords, pca = cluster_drivers(prof, FEATURES, k_range=(2, 5))
    k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    prof = prof.assign(cluster=labels[k], pc1=coords[:, 0], pc2=coords[:, 1])
    save(prof.reset_index(), "style_profiles.parquet")
    save(scores, "style_silhouette.parquet")

    cs = car_share(z).set_index("feature")
    null = car_share_null(z, n_perm=500).set_index("feature")
    car = cs.join(null)
    car["excess"] = car["car_share"] - car["null_p95"]
    car["verdict"] = np.select([car["car_share"].isna(), car["excess"] > 0.10, car["excess"] > 0.0],
                               ["no variation", "car-driven", "borderline"], default="not distinguishable")
    save(car.reset_index(), "style_car.parquet")

    stab = split_half_stability(z, FEATURES, k=k, min_races=max(3, MIN_RACES // 2), n_splits=100)
    return {"style_k": k, "style_silhouette": float(scores.set_index("k").loc[k, "silhouette"]),
            "style_stability_median": float(np.median(stab)) if len(stab) else None,
            "style_stability_p10": float(np.percentile(stab, 10)) if len(stab) else None,
            "style_stability_p90": float(np.percentile(stab, 90)) if len(stab) else None,
            "style_drivers": int(len(prof)), "style_pc1_share": float(pca.explained_variance_ratio_[0])}


def main(year: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Building dashboard data for {year} -> {OUT}")
    meta = {"year": year, "built": date.today().isoformat()}
    meta.update(build_tyres_and_strategy(year))
    meta.update(build_style(year))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    total = sum(f.stat().st_size for f in OUT.glob("*")) / 1e6
    print(f"Done. app/data is {total:.1f} MB. Summary: {meta}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2024)
