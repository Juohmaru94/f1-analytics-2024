"""F1 Analytics dashboard: tyre wear, race strategy and driving style (one season).

Run from the project root:   streamlit run app/main.py
The app reads only app/data (built by scripts/03_build_dashboard_data.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.strategy import best_strategies, strategy_window  # noqa: E402
from src.style import FEATURE_LABELS, FEATURES  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
COLORS = {"SOFT": "#e8002d", "MEDIUM": "#f5c400", "HARD": "#9a9a9a"}
BLUE, RED = "#1f77b4", "#e8002d"

st.set_page_config(page_title="F1 Analytics", page_icon="🏎️", layout="wide")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@st.cache_resource
def load(name: str):
    p = DATA / name
    return pd.read_parquet(p) if p.exists() else None


@st.cache_resource
def load_meta():
    p = DATA / "meta.json"
    return json.loads(p.read_text()) if p.exists() else None


M = load_meta()
if M is None:
    st.error("No dashboard data found. Build it first:  `python scripts/03_build_dashboard_data.py 2024`")
    st.stop()

fits = load("tyre_fits.parquet")
tyre_laps = load("tyre_laps.parquet")
pit_loss = load("pit_loss.parquet")
info = load("race_info.parquet")
stints = load("stints.parquet")
stops = load("stops.parquet")
race_models = load("race_models.parquet")
strategy = load("strategy_eval.parquet")
skipped = load("strategy_skipped.parquet")
ranking = load("team_ranking.parquet")
profiles = load("style_profiles.parquet")
car = load("style_car.parquet")
telemetry = load("telemetry.parquet")
YEAR = M["year"]


def short(event: str) -> str:
    return event.replace(" Grand Prix", "")


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
race_table = info[["Round", "EventName"]].drop_duplicates().sort_values("Round")
race_labels = {f"R{r:02d}  {short(e)}": (int(r), e) for r, e in race_table.itertuples(index=False)}

st.sidebar.title("🏎️ F1 Analytics")
st.sidebar.caption(f"{YEAR} season")
choice = st.sidebar.selectbox("Race", list(race_labels), help="Used by the Tyres, Strategy and Driving style tabs.")
RND, EVENT = race_labels[choice]
st.sidebar.divider()
st.sidebar.caption(
    "Data: timing and telemetry via the tif1 package (generated with FastF1). "
    "Unofficial project, not affiliated with Formula 1. "
    "All results are model estimates built from public timing data."
)

st.title(f"Formula 1 {YEAR}: tyres, strategy and driving style")
tab_over, tab_tyre, tab_strat, tab_style = st.tabs(["Overview", "Tyres", "Strategy", "Driving style"])


# --------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------
with tab_over:
    c = st.columns(4)
    c[0].metric("Races", M["races"])
    c[1].metric("Race laps analysed", f"{M['laps_clean']:,}", help=f"After cleaning, from {M['laps_raw']:,} raw laps")
    c[2].metric("Tyre wear estimates", M["fits"], help="One per race and compound")
    c[3].metric("Strategies compared", M["strategies"], help=f"Across {M['strategy_races']} races")

    st.subheader("What the data says")
    points = []

    comp = fits.groupby("Compound")["deg_s_per_lap"].agg(["mean", "count"]).reindex(COMPOUNDS).dropna()
    if len(comp):
        parts = " · ".join(f"**{k.title()}** {r['mean']:.3f} s/lap ({int(r['count'])} races)" for k, r in comp.iterrows())
        hard = fits[fits["Compound"] == "HARD"]["deg_s_per_lap"]
        extra = ""
        if len(hard) >= 5 and "SOFT" in comp.index:
            spread = hard.quantile(.9) - hard.quantile(.1)
            gap = comp.loc["SOFT", "mean"] - comp.loc["HARD", "mean"]
            extra = (f" The same hard tyre typically loses between {hard.quantile(.1):.2f} and {hard.quantile(.9):.2f} s per lap "
                     "depending on the circuit")
            extra += (", a spread as large as the gap between the soft and the hard on average, so the track matters at least as much as the compound."
                      if spread >= gap else ".")
        points.append(f"**Tyre wear.** Average degradation: {parts}.{extra}")

    pl = pit_loss.dropna(subset=["pit_loss_s"])
    if len(pl):
        lo, hi = pl.loc[pl["pit_loss_s"].idxmin()], pl.loc[pl["pit_loss_s"].idxmax()]
        points.append(f"**Pit stops.** A stop costs {lo['pit_loss_s']:.1f} s at {short(lo['EventName'])} up to "
                      f"{hi['pit_loss_s']:.1f} s at {short(hi['EventName'])} (median {pl['pit_loss_s'].median():.1f} s).")

    if len(strategy):
        match = (strategy.assign(m=strategy["stops"] == strategy["best_stops"]).groupby("EventName")["m"].mean())
        points.append(f"**Strategy.** In {int((match >= 0.8).sum())} of {len(match)} modelled races, at least 80% of "
                      f"drivers used the number of stops the model rated best. Half of all strategies were within "
                      f"{strategy['gap_s'].median():.1f} s of the model's best over a whole race.")

    if len(ranking):
        worse = ranking[ranking["ci_low"] > 0]["Team"].tolist()
        better = ranking[ranking["ci_high"] < 0]["Team"].tolist()
        top = ranking.iloc[0]
        txt = f"**Teams.** {top['Team']} has the best average ({top['score_s']:+.1f} s per race versus the typical driver)"
        txt += (", and its range excludes zero." if top["ci_high"] < 0 else ", but its range includes zero, so it cannot be shown to be best.")
        if better:
            txt += f" Clearly better than typical: {', '.join(better)}."
        if worse:
            txt += f" Clearly worse than typical: {', '.join(worse)}."
        points.append(txt)

    if car is not None and len(car):
        cd = car[car["verdict"] == "car-driven"]["feature"].map(FEATURE_LABELS).tolist()
        sil = M.get("style_silhouette")
        stab = M.get("style_stability_median")
        t = ("**Driving style.** " + (f"Only {', '.join(cd)} is clearly the car; " if len(cd) == 1 else
             (f"{', '.join(cd)} are clearly the car; " if cd else "No feature is clearly the car; ")))
        if sil is not None and stab is not None:
            structure = "little structure" if sil < 0.25 else ("weak structure" if sil < 0.5 else "clear structure")
            stable = "unstable" if stab < 0.3 else ("partly stable" if stab < 0.7 else "stable")
            t += (f"drivers split into {M['style_k']} groups with {structure} (silhouette {sil:.2f}); the groups are "
                  f"{stable} across halves of the season (agreement {stab:.2f})")
            teams = profiles.groupby("Team")["cluster"].agg(["nunique", "size"])
            teams = teams[teams["size"] >= 2]
            if len(teams):
                t += f", and {int((teams['nunique'] == 1).sum())} of {len(teams)} teams have all their profiled drivers in the same group."
            else:
                t += "."
        points.append(t)

    for p in points:
        st.markdown(f"- {p}")

    with st.expander("How to read this, and what it leaves out"):
        st.markdown(
            "- **Estimates, not measurements.** Tyre wear, strategy gaps and style features come from models fitted to public timing data.\n"
            "- **Strategy gaps are model-estimated time lost.** They ignore traffic, track position and what teams knew at the time.\n"
            "- **Races with red flags, heavy safety car periods or wet laps are left out of the strategy comparison.**\n"
            "- **Driving style comes from one qualifying lap per driver per race**, and the car shapes most features, so it is not pure driver technique.\n"
            "- **Where ranges overlap, the data cannot separate teams or drivers.**"
        )


# --------------------------------------------------------------------------
# Tyres
# --------------------------------------------------------------------------
with tab_tyre:
    st.subheader(f"Tyre degradation: {EVENT}")
    f = fits[fits["Round"] == RND].set_index("Compound").reindex(COMPOUNDS).dropna(subset=["deg_s_per_lap"])
    if f.empty:
        st.info("No degradation estimate for this race (for example wet conditions or too few dry laps).")
    else:
        cols = st.columns(len(f))
        for col, (comp_name, r) in zip(cols, f.iterrows()):
            col.metric(comp_name.title(), f"{r['deg_s_per_lap']:.3f} s/lap",
                       help=f"±{r['std_err']:.3f} (one standard error), from {int(r['n_laps'])} laps. "
                            f"Fresh-tyre pace {r['fresh_offset_s']:+.2f} s versus the hardest compound.")
        d = tyre_laps[tyre_laps["Round"] == RND]
        good = [k for k in COMPOUNDS if (d["Compound"] == k).sum() >= 20 and d.loc[d["Compound"] == k, "TyreLife"].nunique() >= 3]
        d = d[d["Compound"].isin(good)]
        if len(d):
            fig = px.scatter(d, x="TyreLife", y="RelTime", color="Compound", color_discrete_map=COLORS,
                             category_orders={"Compound": COMPOUNDS}, opacity=0.35, trendline="ols",
                             hover_data={"Driver": True, "LapNumber": True, "RelTime": ":.2f"},
                             labels={"TyreLife": "tyre age (laps)", "RelTime": "lap time vs driver's average (s)"})
            fig.update_traces(marker=dict(size=6), selector=dict(mode="markers"))
            fig.update_layout(height=430, margin=dict(t=30, b=10), legend_title_text="")
            st.plotly_chart(fig)
            st.caption("Each dot is a clean race lap with the fuel and track-evolution trend removed, shown relative to that "
                       "driver's own average on that compound. The line is the fitted wear, which is close to (not exactly) the model estimate above.")

    st.subheader("Across the season")
    a, b = st.columns([3, 2])
    heat = (fits.pivot_table(index=["Round", "EventName"], columns="Compound", values="deg_s_per_lap")
                .reindex(columns=COMPOUNDS))
    heat.index = [f"R{r:02d} {short(e)}" for r, e in heat.index]
    fig = px.imshow(heat, text_auto=".3f", aspect="auto", color_continuous_scale="Reds",
                    labels=dict(color="s lost per lap"))
    fig.update_layout(height=620, margin=dict(t=30, b=10), xaxis_title="", yaxis_title="")
    a.markdown("**Degradation by circuit and compound** (seconds lost per lap of tyre age)")
    a.plotly_chart(fig)

    fig = px.box(fits, x="Compound", y="deg_s_per_lap", color="Compound", color_discrete_map=COLORS,
                 category_orders={"Compound": COMPOUNDS}, points="all", hover_data=["EventName"],
                 labels={"deg_s_per_lap": "seconds lost per lap"})
    fig.update_layout(height=400, showlegend=False, margin=dict(t=30, b=10), xaxis_title="")
    b.markdown("**Distribution across races** (one dot per race)")
    b.plotly_chart(fig)
    with b.expander("Reading this chart"):
        st.markdown("Negative values (tyres getting faster with age) are not physical. They signal an estimate the model "
                    "cannot trust, for example when drivers manage pace or conditions change. Compound labels are also "
                    "not comparable between races: Pirelli brings different physical compounds each weekend.")


# --------------------------------------------------------------------------
# Strategy
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def options_for(rnd: int):
    rm = race_models[(race_models["Round"] == rnd) & race_models["usable"]]
    params = {r.Compound: {"offset": r.offset, "deg": r.deg, "max_stint": int(r.max_stint)} for r in rm.itertuples()}
    first = rm.iloc[0]
    return params, int(first["n_laps"]), float(first["pit_loss"]), float(first["trend"]), \
        best_strategies(params, int(first["n_laps"]), float(first["pit_loss"]), float(first["trend"]))


with tab_strat:
    st.subheader("Pit stops and stop counts")
    a, b = st.columns(2)

    pl = pit_loss.dropna(subset=["pit_loss_s"]).sort_values("pit_loss_s")
    fig = go.Figure(go.Bar(
        x=pl["pit_loss_s"], y=[short(e) for e in pl["EventName"]], orientation="h",
        marker_color=[RED if r == RND else "#4c72b0" for r in pl["Round"]],
        customdata=pl["n_stops"], hovertemplate="%{y}: %{x:.1f} s (from %{customdata} stops)<extra></extra>"))
    fig.update_layout(height=620, margin=dict(t=30, b=10), xaxis_title="seconds lost per stop")
    a.markdown("**Time lost per pit stop** (selected race in red)")
    a.plotly_chart(fig)

    share = pd.crosstab([stops["Round"], stops["EventName"]], stops["stops"], normalize="index")
    share = share.sort_index(ascending=False)
    fig = go.Figure()
    palette = px.colors.sequential.Viridis
    for i, n in enumerate(share.columns):
        fig.add_trace(go.Bar(x=share[n], y=[f"R{r:02d} {short(e)}" for r, e in share.index], orientation="h",
                             name=f"{n}-stop", marker_color=palette[min(i * 2, len(palette) - 1)]))
    fig.update_layout(barmode="stack", height=620, margin=dict(t=30, b=10), xaxis_title="share of lead-lap finishers",
                      legend=dict(orientation="h", y=-0.1))
    b.markdown("**Number of stops by race** (real stops only)")
    b.plotly_chart(fig)

    st.subheader(f"Strategy model: {EVENT}")
    rm = race_models[race_models["Round"] == RND]
    if rm.empty:
        st.info("This race has no tyre-wear estimates, so there is no strategy model for it.")
    elif not bool(rm["usable"].iloc[0]):
        st.warning(f"Left out of the strategy model: {rm['reason'].iloc[0]}.")
    else:
        params, n_laps, pit_loss_s, trend, options = options_for(RND)
        if options.empty:
            st.info("No feasible strategy within the stint lengths teams actually ran.")
        else:
            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown(f"**{n_laps} laps · pit stop {pit_loss_s:.1f} s**")
                opt_view = options.assign(vs_best_s=(options["time"] - options["time"].min()).round(1))
                st.dataframe(opt_view[["stops", "label", "vs_best_s"]].rename(
                    columns={"stops": "stops", "label": "best strategy", "vs_best_s": "seconds behind best"}),
                    hide_index=True)
                stop_labels = {f"Best {int(s)}-stop": int(s) for s in options["stops"]}
                nstops = stop_labels[st.selectbox("Strategy to inspect", list(stop_labels))]
                chosen = options[options["stops"] == nstops].iloc[0]
                vary_labels = {f"Stop {i}": i for i in range(1, nstops + 1)}
                vary = vary_labels[st.selectbox("Slide which stop", list(vary_labels))]
            window = strategy_window(params, n_laps, pit_loss_s, trend, chosen["compounds"], chosen["pit_laps"], stop=vary - 1)

            same, other = [], []
            for drv, g in stints[stints["Round"] == RND].sort_values("Stint").groupby("Driver"):
                if len(g) == nstops + 1:
                    (same if tuple(g["Compound"]) == tuple(chosen["compounds"]) else other).append(int(g["EndLap"].iloc[vary - 1]))

            fig = go.Figure()
            inside = window[window["Delta"] <= 1.0]["PitLap"]
            if len(inside):
                fig.add_vrect(x0=inside.min(), x1=inside.max(), fillcolor="#4c72b0", opacity=0.15, line_width=0,
                              annotation_text="within 1 s of best", annotation_position="top left")
            fig.add_trace(go.Scatter(x=window["PitLap"], y=window["Delta"], mode="lines", name="model",
                                     line=dict(color="#4c72b0", width=3)))
            if other:
                fig.add_trace(go.Scatter(x=other, y=[0] * len(other), mode="markers", name="actual, different compound order",
                                         marker=dict(symbol="line-ns-open", size=14, color="#999999", line=dict(width=2))))
            if same:
                fig.add_trace(go.Scatter(x=same, y=[0] * len(same), mode="markers", name="actual, same compound order",
                                         marker=dict(symbol="line-ns-open", size=18, color="black", line=dict(width=2.5))))
            fig.update_layout(height=430, margin=dict(t=40, b=10), xaxis_title="lap of the pit stop",
                              yaxis_title="seconds slower than best pit lap", yaxis_range=[-0.5, 15],
                              title=f"{chosen['label']}: sliding stop {vary}", legend=dict(orientation="h", y=-0.2))
            c2.plotly_chart(fig)
            c2.caption("The model is only allowed stints up to the longest stint actually run on each compound, so "
                       "stop counts that would need longer-lasting tyres are not offered. Ticks mark when real drivers made that stop.")

        st.markdown("**How did each driver's strategy compare with the model's best?**")
        sr = strategy[strategy["Round"] == RND]
        if sr.empty:
            st.info("No lead-lap finisher comparison for this race.")
        else:
            st.dataframe(sr.sort_values("gap_s")[["Driver", "Team", "stops", "actual", "best", "gap_s"]].rename(
                columns={"stops": "stops", "actual": "strategy run", "best": "model's best", "gap_s": "model-estimated time lost (s)"})
                .round({"gap_s": 1}), hide_index=True)

    st.subheader("Strategy efficiency by team")
    if len(ranking):
        r = ranking.sort_values("score_s").reset_index(drop=True)
        fig = go.Figure(go.Scatter(
            x=r["score_s"], y=r["Team"], mode="markers",
            error_x=dict(type="data", symmetric=False, array=r["ci_high"] - r["score_s"], arrayminus=r["score_s"] - r["ci_low"],
                         color="#9db4d6", thickness=3, width=6),
            marker=dict(color="#4c72b0", size=10),
            customdata=np.stack([r["races"], r["rank_low"], r["rank_high"]], axis=-1),
            hovertemplate="%{y}: %{x:+.2f} s per race<br>%{customdata[0]} races · rank range %{customdata[1]:.0f}-%{customdata[2]:.0f}<extra></extra>"))
        fig.add_vline(x=0, line_color="grey")
        fig.update_layout(height=420, margin=dict(t=30, b=10), xaxis_title="seconds per race vs the typical driver in the same race (negative = better)",
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig)
        st.caption("Bars are 95% ranges from resampling races. A team whose bar crosses zero cannot be separated from the field. "
                   "This is model-estimated strategy efficiency, not proof of better decisions.")
    if len(skipped):
        with st.expander("Races left out of the strategy comparison"):
            st.dataframe(skipped[["EventName", "reason"]], hide_index=True)


# --------------------------------------------------------------------------
# Driving style
# --------------------------------------------------------------------------
with tab_style:
    if profiles is None or telemetry is None:
        st.info("Driving-style data not found. Fetch telemetry and rebuild: "
                "`python scripts/02_fetch_telemetry.py 2024` then `python scripts/03_build_dashboard_data.py 2024`.")
    else:
        st.subheader("How drivers differ")
        a, b = st.columns([3, 2])
        pf = profiles.assign(cluster=profiles["cluster"].astype(str))
        fig = px.scatter(pf, x="pc1", y="pc2", color="cluster", text="Driver", hover_data={"Team": True, "races": True, "pc1": False, "pc2": False},
                         color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_traces(textposition="top right", marker=dict(size=12))
        fig.update_layout(height=470, margin=dict(t=30, b=10), xaxis_title="component 1", yaxis_title="component 2")
        a.markdown(f"**Drivers by style** ({M.get('style_k', '?')} groups)")
        a.plotly_chart(fig)
        sil, stab = M.get("style_silhouette"), M.get("style_stability_median")
        if sil is not None and stab is not None:
            a.caption(f"Silhouette {sil:.2f} (weak structure; above about 0.5 would be clear). Cluster agreement between random "
                      f"halves of the season: median {stab:.2f} (1 = identical). Component 1 explains {M.get('style_pc1_share', 0):.0%} of the variation.")

        if car is not None:
            cr = car.dropna(subset=["car_share"]).copy()
            cr["label"] = cr["feature"].map(FEATURE_LABELS)
            fig = go.Figure()
            fig.add_trace(go.Bar(x=cr["car_share"], y=cr["label"], orientation="h", name="observed", marker_color="#4c72b0"))
            fig.add_trace(go.Scatter(x=cr["null_p95"], y=cr["label"], mode="markers", name="chance range (95th pct)",
                                     marker=dict(symbol="line-ns", size=18, color="black", line=dict(width=2))))
            fig.update_layout(height=470, margin=dict(t=30, b=10), xaxis=dict(range=[0, 1], title="share teammates have in common"),
                              yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.2))
            b.markdown("**How much of each feature is the car?**")
            b.plotly_chart(fig)
            b.caption("Only features clearly beyond the black marker count as car-driven. The rest cannot be told apart from chance with about ten teammate pairs.")

        st.subheader("Compare drivers")
        names = profiles["Driver"].tolist()
        default = [d for d in ("VER", "NOR") if d in names] or names[:2]
        picked = st.multiselect("Drivers (up to 4)", names, default=default, max_selections=4)
        a, b = st.columns(2)
        if picked:
            fig = go.Figure()
            labels = [FEATURE_LABELS[f] for f in FEATURES]
            for d in picked:
                row = profiles[profiles["Driver"] == d].iloc[0]
                vals = [row[f] for f in FEATURES]
                fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=labels + labels[:1], name=f"{d} ({row['Team']})", fill="toself", opacity=0.5))
            fig.update_layout(height=470, margin=dict(t=30, b=30), polar=dict(radialaxis=dict(range=[-2.5, 2.5])))
            a.markdown("**Style profile** (z-score versus the field; 0 = average)")
            a.plotly_chart(fig)

        heat = profiles.set_index("Driver")[FEATURES].rename(columns=FEATURE_LABELS)
        fig = px.imshow(heat, color_continuous_scale="RdBu_r", zmin=-2.5, zmax=2.5, aspect="auto", text_auto=".1f")
        fig.update_layout(height=620, margin=dict(t=30, b=10), xaxis_title="", yaxis_title="", coloraxis_showscale=False)
        b.markdown("**All profiled drivers**")
        b.plotly_chart(fig)

        st.subheader(f"Fastest qualifying lap: {EVENT}")
        t = telemetry[telemetry["Round"] == RND]
        avail = sorted(t["Driver"].unique())
        if len(avail) < 2:
            st.info("No telemetry for this race.")
        else:
            d1 = [d for d in ("VER", "NOR") if d in avail] or avail[:2]
            c1, c2 = st.columns(2)
            da = c1.selectbox("Driver A", avail, index=avail.index(d1[0]))
            db = c2.selectbox("Driver B", avail, index=avail.index(d1[1]) if len(d1) > 1 else min(1, len(avail) - 1))
            fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.45, 0.25, 0.15, 0.15])
            for drv, color, brake_row in ((da, RED, 3), (db, BLUE, 4)):
                g = t[t["Driver"] == drv].sort_values("Distance")
                team = g["Team"].iloc[0] if len(g) else ""
                fig.add_trace(go.Scatter(x=g["Distance"], y=g["Speed"], name=f"{drv} ({team})", line=dict(color=color, width=1.8)), row=1, col=1)
                fig.add_trace(go.Scatter(x=g["Distance"], y=g["Throttle"], showlegend=False, line=dict(color=color, width=1.6)), row=2, col=1)
                fig.add_trace(go.Scatter(x=g["Distance"], y=g["Brake"].astype(int), showlegend=False, line=dict(color=color, shape="hv", width=1),
                                         fill="tozeroy"), row=brake_row, col=1)
            fig.update_yaxes(title_text="speed (km/h)", row=1, col=1)
            fig.update_yaxes(title_text="throttle (%)", row=2, col=1)
            fig.update_yaxes(title_text=da, row=3, col=1, tickvals=[0, 1], range=[0, 1.1])
            fig.update_yaxes(title_text=db, row=4, col=1, tickvals=[0, 1], range=[0, 1.1])
            fig.update_xaxes(title_text="distance around the lap (m)", row=4, col=1)
            fig.update_layout(height=640, margin=dict(t=30, b=10), legend=dict(orientation="h", y=1.06))
            st.plotly_chart(fig)
            st.caption("Brake traces show on/off only. Telemetry is sampled a few times a second.")
