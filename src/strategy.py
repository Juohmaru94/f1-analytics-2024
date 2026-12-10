"""Pit stop and race strategy analysis, built on the Phase 1 degradation fits.

Model of a race for one driver (the constant base lap time cancels out when
comparing strategies, so it is left out):

    lap time = fresh_offset(compound) + deg(compound) * tyre_age + fuel_trend * lap_number
    total    = sum of lap times + pit_loss * number_of_stops
"""
import itertools
from collections import namedtuple

import numpy as np
import pandas as pd

SHORT = {"SOFT": "S", "MEDIUM": "M", "HARD": "H"}
RaceTables = namedtuple("RaceTables", "info stints pit_loss")


# --------------------------------------------------------------------------
# Tables built from the raw laps
# --------------------------------------------------------------------------
def race_info(laps: pd.DataFrame) -> pd.DataFrame:
    """Race distance and how disrupted each race was."""
    df = laps.copy()
    status = df["TrackStatus"].astype(str)
    df["neutral"] = status.str.contains("[4567]")  # SC, VSC, red
    df["red"] = status.str.contains("5")           # red flag
    df["wet"] = df["Compound"].isin(["INTERMEDIATE", "WET"])
    out = (df.groupby(["Year", "Round", "EventName"])
             .agg(n_laps=("LapNumber", "max"),
                  neutral_share=("neutral", "mean"),
                  red_share=("red", "mean"),
                  wet_share=("wet", "mean"))
             .reset_index())
    out["n_laps"] = out["n_laps"].astype(int)
    return out


def stint_table(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per driver stint: compound, first lap, last lap, length."""
    d = laps.dropna(subset=["Stint", "Compound"])
    keys = ["Year", "Round", "EventName", "Driver", "Stint"]
    out = (d.groupby(keys, observed=True)
             .agg(Team=("Team", "first"),
                  Compound=("Compound", lambda s: s.mode().iat[0]),
                  StartLap=("LapNumber", "min"),
                  EndLap=("LapNumber", "max"))
             .reset_index())
    out[["StartLap", "EndLap"]] = out[["StartLap", "EndLap"]].astype(int)
    out["Laps"] = out["EndLap"] - out["StartLap"] + 1
    return out


def real_stops(laps: pd.DataFrame) -> pd.DataFrame:
    """Pit stops per driver, ignoring tyre changes made under a red flag.

    A red flag lets everyone change tyres for free, which creates a new stint but
    is not a pit stop in the strategic sense, so stint count minus one overstates
    the number of stops in red-flag races.
    """
    d = laps[laps["PitInTime"].notna() & ~laps["TrackStatus"].astype(str).str.contains("5")]
    return (d.groupby(["Year", "Round", "EventName", "Driver"], observed=True)
              .size().rename("stops").reset_index())


def estimate_pit_loss(laps: pd.DataFrame, window: int = 5, min_stops: int = 5):
    """Time lost to a pit stop, per race.

    For each green-flag stop: (in-lap + out-lap) minus two normal laps, where a
    normal lap is the driver's median clean lap in the `window` laps either side.
    The race value is the median over stops.
    """
    rows = []
    for (year, rnd, event, drv), g in laps.groupby(
            ["Year", "Round", "EventName", "Driver"], observed=True):
        g = g.sort_values("LapNumber")
        t = g.set_index("LapNumber")["LapTimeSeconds"]
        status = g.set_index("LapNumber")["TrackStatus"].astype(str)
        pit_flag = (g["PitInTime"].notna() | g["PitOutTime"].notna()).to_numpy()
        pit_laps = set(g.loc[pit_flag, "LapNumber"])
        normal = t[(status == "1") & ~t.index.isin(pit_laps) & t.notna()]
        for lap in g.loc[g["PitInTime"].notna(), "LapNumber"]:
            out = lap + 1
            if status.get(lap) != "1" or status.get(out) != "1":
                continue
            t_in, t_out = t.get(lap, np.nan), t.get(out, np.nan)
            if np.isnan(t_in) or np.isnan(t_out):
                continue
            ref = normal[((normal.index >= lap - window) & (normal.index < lap))
                         | ((normal.index > out) & (normal.index <= out + window))]
            if len(ref) < 4:
                continue
            loss = t_in + t_out - 2 * ref.median()
            if 5 < loss < 60:
                rows.append({"Year": year, "Round": rnd, "EventName": event, "loss": loss})

    stops = pd.DataFrame(rows)
    if stops.empty:
        return pd.DataFrame(columns=["Year", "Round", "EventName", "pit_loss_s", "n_stops"])
    out = (stops.groupby(["Year", "Round", "EventName"])["loss"]
                .agg(pit_loss_s="median", n_stops="count").reset_index())
    out.loc[out["n_stops"] < min_stops, "pit_loss_s"] = np.nan
    return out


def prepare(laps: pd.DataFrame) -> RaceTables:
    pit = estimate_pit_loss(laps)
    return RaceTables(race_info(laps), stint_table(laps), pit)


# --------------------------------------------------------------------------
# The strategy model
# --------------------------------------------------------------------------
def _stint_cost(n, start, end, offset, deg, trend):
    """Total (base-free) time of a stint of n laps from lap `start` to `end`,
    on a fresh tyre. Closed form of the per-lap formula in the module docstring."""
    return n * offset + deg * n * (n + 1) / 2 + trend * (start + end) * n / 2


def simulate(stints: pd.DataFrame, params: dict, pit_loss: float, trend: float):
    """Model time of an actual strategy (stints with StartLap, EndLap)."""
    total = pit_loss * (len(stints) - 1)
    for r in stints.itertuples():
        p = params[r.Compound]
        total += _stint_cost(r.Laps, r.StartLap, r.EndLap, p["offset"], p["deg"], trend)
    return total


def label(compounds, pit_laps) -> str:
    return "-".join(SHORT.get(c, "?") for c in compounds) + " @ " + ",".join(f"L{int(l)}" for l in pit_laps)


def best_strategies(params, n_laps, pit_loss, trend, min_stint=5, max_stops=3):
    """Search 1..max_stops stop strategies and return the best one per stop count.

    Rules built in: at least two different compounds, every stint at least
    `min_stint` laps, and no stint longer than `max_stint` for its compound (the
    longest stint actually run in that race, so the model is never asked to
    extrapolate beyond observed tyre ages).
    """
    comps = list(params)
    best_per_stops = {}
    for k in range(1, max_stops + 1):
        cand = np.arange(min_stint, n_laps - min_stint + 1)
        if len(cand) < k:
            continue
        combos = np.array(list(itertools.combinations(cand, k)))
        if k > 1:
            combos = combos[(np.diff(combos, axis=1) >= min_stint).all(axis=1)]
        if len(combos) == 0:
            continue
        starts = np.column_stack([np.ones(len(combos), dtype=int), combos + 1])
        ends = np.column_stack([combos, np.full(len(combos), n_laps)])
        lens = ends - starts + 1

        for seq in itertools.product(comps, repeat=k + 1):
            if len(set(seq)) < 2:
                continue
            ok = np.ones(len(combos), dtype=bool)
            for j, c in enumerate(seq):
                ok &= lens[:, j] <= params[c]["max_stint"]
            if not ok.any():
                continue
            total = np.full(ok.sum(), pit_loss * k, dtype=float)
            for j, c in enumerate(seq):
                total += _stint_cost(lens[ok, j], starts[ok, j], ends[ok, j],
                                     params[c]["offset"], params[c]["deg"], trend)
            i = int(total.argmin())
            if k not in best_per_stops or total[i] < best_per_stops[k]["time"]:
                best_per_stops[k] = {"stops": k, "compounds": seq,
                                     "pit_laps": tuple(int(x) for x in combos[ok][i]),
                                     "time": float(total[i])}
    out = pd.DataFrame(best_per_stops.values())
    if out.empty:
        return out
    out["label"] = [label(r.compounds, r.pit_laps) for r in out.itertuples()]
    return out.sort_values("time").reset_index(drop=True)


def pit_window(params, n_laps, pit_loss, trend, first, second, min_stint=5):
    """Total race time for a one-stop first->second strategy at every pit lap."""
    missing = [c for c in (first, second) if c not in params]
    if missing:
        raise ValueError(f"No degradation estimate for {missing} in this race; "
                         f"compounds available: {list(params)}")
    lap = np.arange(min_stint, n_laps - min_stint + 1)
    n1, n2 = lap, n_laps - lap
    a, b = params[first], params[second]
    feasible = (n1 <= a["max_stint"]) & (n2 <= b["max_stint"])
    total = (pit_loss
             + _stint_cost(n1, 1, lap, a["offset"], a["deg"], trend)
             + _stint_cost(n2, lap + 1, n_laps, b["offset"], b["deg"], trend))
    out = pd.DataFrame({"PitLap": lap, "Time": total})[feasible]
    out["Delta"] = out["Time"] - out["Time"].min()
    return out.reset_index(drop=True)


def strategy_window(params, n_laps, pit_loss, trend, compounds, pit_laps, stop=0, min_stint=5):
    """Race time lost for each possible lap of ONE pit stop of a strategy, with the
    other stops held where they are. `stop` is 0-based (0 = the first stop).
    Laps that would need a stint longer than ever run on that compound are dropped."""
    pit_laps = [int(x) for x in pit_laps]
    k = len(pit_laps)
    lo = pit_laps[stop - 1] + min_stint if stop > 0 else min_stint
    hi = pit_laps[stop + 1] - min_stint if stop < k - 1 else n_laps - min_stint
    rows = []
    for lap in range(lo, hi + 1):
        trial = pit_laps.copy()
        trial[stop] = lap
        bounds = [0] + trial + [n_laps]
        total, feasible = pit_loss * k, True
        for j, c in enumerate(compounds):
            start, end = bounds[j] + 1, bounds[j + 1]
            n = end - start + 1
            if n > params[c]["max_stint"]:
                feasible = False
                break
            total += _stint_cost(n, start, end, params[c]["offset"], params[c]["deg"], trend)
        if feasible:
            rows.append((lap, total))
    out = pd.DataFrame(rows, columns=["PitLap", "Time"])
    if not out.empty:
        out["Delta"] = out["Time"] - out["Time"].min()
    return out


# --------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------
def race_model(tables: RaceTables, fits: pd.DataFrame, year: int, rnd: int,
               max_neutral=0.10, max_wet=0.02):
    """Return (model_dict, None) for a usable race, or (None, reason)."""
    ri = tables.info[(tables.info.Year == year) & (tables.info.Round == rnd)].iloc[0]
    f = fits[(fits.Year == year) & (fits.Round == rnd)]
    if ri.red_share > 0.005:
        return None, "red flag (free tyre change breaks the stop count)"
    if ri.neutral_share > max_neutral:
        return None, f"{ri.neutral_share:.0%} of laps under SC/VSC/red flag"
    if ri.wet_share > max_wet:
        return None, "wet-weather laps"
    if (f["deg_s_per_lap"] < 0).any():
        return None, "negative degradation estimate"

    st = tables.stints[(tables.stints.Year == year) & (tables.stints.Round == rnd)]
    longest = st.groupby("Compound")["Laps"].max()
    params = {r.Compound: {"offset": r.fresh_offset_s, "deg": r.deg_s_per_lap,
                           "max_stint": int(longest.get(r.Compound, 0))}
              for r in f.itertuples() if longest.get(r.Compound, 0) > 0}
    if len(params) < 2:
        return None, "fewer than two compounds with a degradation estimate"

    pl = tables.pit_loss
    pl = pl[(pl.Year == year) & (pl.Round == rnd)]["pit_loss_s"]
    pit_loss = float(pl.iloc[0]) if len(pl) and pd.notna(pl.iloc[0]) else float(
        tables.pit_loss["pit_loss_s"].median())
    return {"params": params, "n_laps": int(ri.n_laps), "pit_loss": pit_loss,
            "trend": float(f["fuel_trend_s_per_lap"].iloc[0]), "stints": st}, None


def evaluate_races(laps, fits, tables=None, min_stint=5, max_stops=3):
    """Compare every lead-lap finisher's actual strategy with the model's best.

    Returns (drivers, skipped): one row per driver-race, and the races left out
    with the reason. gap_s is the model-estimated time lost versus the best
    strategy found (never negative: the actual strategy counts as a candidate).
    """
    tables = tables or prepare(laps)
    rows, skipped = [], []
    for (year, rnd, event), _ in fits.groupby(["Year", "Round", "EventName"]):
        m, reason = race_model(tables, fits, year, rnd)
        if m is None:
            skipped.append({"Year": year, "Round": rnd, "EventName": event, "reason": reason})
            continue
        best = best_strategies(m["params"], m["n_laps"], m["pit_loss"], m["trend"],
                               min_stint, max_stops)
        if best.empty:
            skipped.append({"Year": year, "Round": rnd, "EventName": event,
                            "reason": "no feasible strategy found"})
            continue
        top = best.iloc[0]

        for drv, s in m["stints"].groupby("Driver"):
            s = s.sort_values("Stint")
            tiles = (s["StartLap"].iloc[0] == 1 and s["EndLap"].iloc[-1] == m["n_laps"]
                     and (s["StartLap"].iloc[1:].to_numpy() == s["EndLap"].iloc[:-1].to_numpy() + 1).all())
            if not tiles or not s["Compound"].isin(m["params"]).all():
                continue  # retired, lapped, or used a compound we have no estimate for
            actual = simulate(s, m["params"], m["pit_loss"], m["trend"])
            best_time = min(top["time"], actual)
            rows.append({
                "Year": year, "Round": rnd, "EventName": event, "Driver": drv,
                "Team": s["Team"].iloc[0], "stops": len(s) - 1,
                "actual": label(s["Compound"], s["EndLap"].iloc[:-1]),
                "sim_actual": actual, "sim_best": best_time,
                "gap_s": actual - best_time,
                "best": top["label"], "best_stops": int(top["stops"]),
                "pit_loss_s": m["pit_loss"],
            })
    return pd.DataFrame(rows), pd.DataFrame(skipped)


# --------------------------------------------------------------------------
# Team ranking
# --------------------------------------------------------------------------
def team_ranking(drivers: pd.DataFrame, n_boot: int = 5000, min_races: int = 4, seed: int = 0):
    """Rank teams on strategy efficiency, with uncertainty.

    1. Race adjustment: each strategy's gap is measured against the median gap of
       all strategies in the same race, so races where the model disagrees with
       everyone (large gaps for all) do not penalise the teams that happened to
       have more drivers finish on the lead lap there.
    2. Each team's score is the average of its per-race averages, so a race counts
       once per team whether it had one or two cars in the comparison.
    3. Uncertainty comes from resampling RACES with replacement (bootstrap), which
       respects that teammates share strategy and races are the real sample unit.

    Returns (ranking, team_race): `ranking` has one row per team with at least
    `min_races` races; score_s is seconds per race versus the typical driver in
    the same race (negative = better than typical).
    """
    d = drivers.copy()
    d["Team"] = d["Team"].astype(str)
    d["rel_gap"] = d["gap_s"] - d.groupby(["Year", "Round"])["gap_s"].transform("median")
    team_race = (d.groupby(["Team", "Year", "Round"])["rel_gap"].mean().reset_index())

    counts = team_race.groupby("Team").size()
    teams = sorted(counts[counts >= min_races].index)
    if not teams:
        empty = pd.DataFrame(columns=["rank", "Team", "races", "score_s", "ci_low", "ci_high",
                                      "avg_rank", "rank_low", "rank_high"])
        return empty, team_race
    wide = team_race.pivot(index=["Year", "Round"], columns="Team", values="rel_gap")[teams]
    P = wide.to_numpy()
    n_races = len(P)

    point = np.nanmean(P, axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_races, size=(n_boot, n_races))
    boot = np.full((n_boot, len(teams)), np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for b in range(n_boot):
                boot[b] = np.nanmean(P[idx[b]], axis=0)
    ranks = pd.DataFrame(boot).rank(axis=1).to_numpy()

    out = pd.DataFrame({
        "Team": teams,
        "races": [int(counts[t]) for t in teams],
        "score_s": point,
        "ci_low": np.nanpercentile(boot, 2.5, axis=0),
        "ci_high": np.nanpercentile(boot, 97.5, axis=0),
        "avg_rank": np.nanmean(ranks, axis=0),
        "rank_low": np.nanpercentile(ranks, 2.5, axis=0),
        "rank_high": np.nanpercentile(ranks, 97.5, axis=0),
    })
    out["rank"] = out["score_s"].rank().astype(int)
    out = out.sort_values("rank").reset_index(drop=True)
    cols = ["rank", "Team", "races", "score_s", "ci_low", "ci_high", "avg_rank", "rank_low", "rank_high"]
    return out[cols], team_race
