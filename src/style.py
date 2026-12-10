"""Driving style analysis from qualifying-lap telemetry.

Pipeline: raw lap telemetry -> fixed 10 m distance grid -> per-lap style features
-> z-scores within each race -> per-driver profiles -> clusters.

Because the car shapes every feature, `car_share` estimates how much of each
feature is shared by teammates (car and setup) versus unique to the driver.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

STEP_M = 10.0

FEATURES = [
    "full_throttle_pct",    # share of the lap at (nearly) full throttle
    "brake_pct",            # share of the lap on the brakes
    "coast_pct",            # share with neither throttle nor brake
    "overlap_pct",          # share with brake AND throttle together (trail braking)
    "brake_zones_per_km",   # braking events per km
    "brake_decel_ms2",      # average deceleration while braking
    "throttle_ramp_rate",   # how fast throttle is applied on partial-throttle rises (% per m)
    "throttle_roughness",   # jerkiness of partial throttle (mean |2nd difference|)
    "gear_changes_per_km",  # gear changes per km
]
FEATURE_LABELS = {
    "full_throttle_pct": "Full throttle %", "brake_pct": "Braking %", "coast_pct": "Coasting %",
    "overlap_pct": "Brake-throttle overlap %", "brake_zones_per_km": "Brake zones / km",
    "brake_decel_ms2": "Braking decel (m/s²)", "throttle_ramp_rate": "Throttle ramp rate",
    "throttle_roughness": "Throttle roughness", "gear_changes_per_km": "Gear changes / km",
}


# --------------------------------------------------------------------------
# Raw telemetry -> distance grid
# --------------------------------------------------------------------------
def resample_lap(tel: pd.DataFrame, step: float = STEP_M):
    """Put one lap's telemetry on a fixed distance grid (None if unusable).

    Continuous channels are interpolated; brake and gear hold their last value.
    Comparing at equal distances (not equal times) stops slow corners from being
    over-weighted just because the car spends longer there.
    """
    need = {"Distance", "Speed", "Throttle", "Brake", "nGear"}
    if not need <= set(tel.columns):
        return None
    t = tel.dropna(subset=["Distance", "Speed", "Throttle"]).sort_values("Distance")
    d = t["Distance"].to_numpy(float)
    keep = np.concatenate([[True], np.diff(d) > 0])          # strictly increasing distance
    t, d = t[keep], d[keep]
    if len(t) < 50 or d.max() < 1000:
        return None

    grid = np.arange(0.0, d.max(), step)
    idx = np.clip(np.searchsorted(d, grid, side="right") - 1, 0, len(d) - 1)
    thr = t["Throttle"].to_numpy(float)
    if np.nanmax(thr) <= 1.0 + 1e-9:                          # 0-1 scale -> percent
        thr = thr * 100.0
    out = pd.DataFrame({
        "Distance": grid,
        "Speed": np.interp(grid, d, t["Speed"].to_numpy(float)),
        "Throttle": np.interp(grid, d, thr),
        "Brake": t["Brake"].to_numpy()[idx].astype(bool),
        "nGear": t["nGear"].to_numpy(float)[idx],
    })
    if "RPM" in t:
        out["RPM"] = np.interp(grid, d, t["RPM"].to_numpy(float))
    return out


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def lap_features(g: pd.DataFrame, step: float = STEP_M) -> dict:
    """Style features for one lap on the distance grid."""
    v = g["Speed"].to_numpy(float) / 3.6                       # m/s
    thr = g["Throttle"].to_numpy(float)
    brk = g["Brake"].to_numpy(bool)
    gear = g["nGear"].to_numpy(float)
    n = len(g)
    km = n * step / 1000.0

    full = thr >= 98
    coast = (thr < 2) & ~brk
    overlap = brk & (thr > 5)
    zones = int((brk[1:] & ~brk[:-1]).sum() + (1 if brk[0] else 0))

    decel = -v * np.gradient(v, step)                          # m/s^2, positive when slowing
    braking = decel[brk & (decel > 0)]

    d1 = np.diff(thr)                                          # % per grid step
    mid = (thr[:-1] > 2) & (thr[:-1] < 98) & (thr[1:] > 2) & (thr[1:] < 98)
    rises = d1[mid & (d1 > 0)] / step
    d2 = np.abs(np.diff(thr, 2))
    mid2 = (thr[1:-1] > 2) & (thr[1:-1] < 98)

    return {
        "full_throttle_pct": 100 * full.mean(),
        "brake_pct": 100 * brk.mean(),
        "coast_pct": 100 * coast.mean(),
        "overlap_pct": 100 * overlap.mean(),
        "brake_zones_per_km": zones / km,
        "brake_decel_ms2": float(braking.mean()) if len(braking) else np.nan,
        "throttle_ramp_rate": float(rises.mean()) if len(rises) else np.nan,
        "throttle_roughness": float(d2[mid2].mean()) if mid2.any() else np.nan,
        "gear_changes_per_km": float((np.diff(gear) != 0).sum() / km),
    }


def compute_features(grid_df: pd.DataFrame) -> pd.DataFrame:
    """One row of features per driver per race, from the saved distance-grid telemetry."""
    keys = ["Year", "Round", "EventName", "Driver", "Team"]
    rows = []
    for k, g in grid_df.groupby(keys, observed=True):
        f = lap_features(g.sort_values("Distance"))
        f.update(dict(zip(keys, k)))
        if "LapTimeSeconds" in g:
            f["LapTimeSeconds"] = g["LapTimeSeconds"].iloc[0]
        rows.append(f)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Removing the circuit, measuring the car
# --------------------------------------------------------------------------
def zscore_within_race(feat: pd.DataFrame, cols=FEATURES) -> pd.DataFrame:
    """Express each feature relative to the field in the same race, so a twisty
    circuit and a flowing one become comparable."""
    out = feat.copy()
    grp = out.groupby(["Year", "Round"])[cols]
    out[cols] = (out[cols] - grp.transform("mean")) / grp.transform(lambda s: s.std(ddof=0)).replace(0, np.nan)
    return out


def car_share(z: pd.DataFrame, cols=FEATURES) -> pd.DataFrame:
    """Share of each feature's variation that teammates have in common.

    In a given race teammates share the car and setup. If their z-scores differ
    little compared with the spread across the whole field, the feature is mostly
    a property of the car; if they differ as much as random drivers would, it is
    mostly the driver. Estimated as 1 - (teammate difference variance / 2) / total variance.
    """
    rows = []
    pairs = []
    for _, g in z.groupby(["Year", "Round", "Team"]):
        if len(g) == 2:
            pairs.append(g[cols].to_numpy())
    P = np.array(pairs)                                        # pairs x 2 x features
    for j, c in enumerate(cols):
        total = z[c].var(ddof=0)
        within = np.nanmean((P[:, 0, j] - P[:, 1, j]) ** 2) / 2 if len(P) else np.nan
        share = 1 - within / total if total and np.isfinite(within) else np.nan
        rows.append({"feature": c, "car_share": float(np.clip(share, 0, 1)),
                     "driver_share": float(1 - np.clip(share, 0, 1)), "teammate_pairs": len(P)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Profiles and clusters
# --------------------------------------------------------------------------
def driver_profiles(z: pd.DataFrame, cols=FEATURES, min_races: int = 8) -> pd.DataFrame:
    """Season-average z-scores per driver (drivers with enough races only)."""
    g = z.groupby("Driver")
    prof = g[cols].mean()
    prof["races"] = g.size()
    prof["Team"] = g["Team"].agg(lambda s: s.mode().iat[0])
    return prof[prof["races"] >= min_races].sort_values("Team")


def cluster_drivers(profile: pd.DataFrame, cols, k_range=(2, 5), seed=0):
    """KMeans for a range of k. Returns (scores_df, labels_by_k, pca_coords, pca)."""
    X = StandardScaler().fit_transform(profile[cols].fillna(0))
    scores, labels = [], {}
    for k in range(k_range[0], min(k_range[1], len(X) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)
        labels[k] = km.labels_
        scores.append({"k": k, "silhouette": silhouette_score(X, km.labels_)})
    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X)
    return pd.DataFrame(scores), labels, coords, pca


def split_half_stability(z: pd.DataFrame, cols, k: int, min_races: int = 4, n_splits: int = 50, seed=0):
    """Cluster drivers on a random half of the races, then on the other half, and
    compare the two groupings (adjusted Rand index: 1 = identical, 0 = chance).
    Low values mean the clusters are not a stable property of the drivers."""
    rng = np.random.default_rng(seed)
    races = z[["Year", "Round"]].drop_duplicates().to_numpy()
    out = []
    for _ in range(n_splits):
        perm = rng.permutation(len(races))
        halves = [races[perm[: len(perm) // 2]], races[perm[len(perm) // 2:]]]
        profs = []
        for h in halves:
            keep = z.merge(pd.DataFrame(h, columns=["Year", "Round"]))
            profs.append(driver_profiles(keep, cols, min_races=min_races))
        common = profs[0].index.intersection(profs[1].index)
        if len(common) <= k + 1:
            continue
        labs = []
        for p in profs:
            X = StandardScaler().fit_transform(p.loc[common, cols].fillna(0))
            labs.append(KMeans(n_clusters=k, n_init=10, random_state=0).fit(X).labels_)
        out.append(adjusted_rand_score(labs[0], labs[1]))
    return np.array(out)


def car_share_null(z: pd.DataFrame, cols=FEATURES, n_perm: int = 500, seed: int = 0) -> pd.DataFrame:
    """How much 'car share' appears by chance, for comparison with `car_share`.

    With only about ten teammate pairs (the same pairs in every race), a car share
    of 0.3 or 0.4 can arise by luck. Here drivers are shuffled among the teams
    once per permutation (keeping each driver's team constant across races, like
    the real pairings), and car share is recomputed. A feature only counts as
    car-driven if its real car share is clearly above this null range.
    """
    rng = np.random.default_rng(seed)
    home = z.groupby("Driver")["Team"].agg(lambda s: s.mode().iat[0])
    drivers = home.index.to_numpy()
    labels = home.to_numpy()
    sims = np.full((n_perm, len(cols)), np.nan)
    for i in range(n_perm):
        shuffled = dict(zip(drivers, rng.permutation(labels)))
        zz = z.assign(Team=z["Driver"].map(shuffled))
        sims[i] = car_share(zz, cols)["car_share"].to_numpy()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # features with no variation are all-NaN
        return pd.DataFrame({
            "feature": list(cols),
            "null_mean": np.nanmean(sims, axis=0),
            "null_p95": np.nanpercentile(sims, 95, axis=0),
        })
