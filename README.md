# Formula 1 2024: Tyres, Strategy and Driving Style

An end-to-end data analytics project on the 2024 Formula 1 season: from raw timing and telemetry data to an interactive dashboard.

**[Live dashboard](https://f1-analytics-2024.streamlit.app)** · Python · pandas · statsmodels · scikit-learn · Plotly · Streamlit

![Overview](docs/Screenshots/overview.png)
![Tyres](docs/Screenshots/tyres.png)
![Strategy](docs/Screenshots/strategy.png)
![Driving style](docs/Screenshots/style.png)

## The three questions

| | Question | Method |
|---|---|---|
| **1. Tyres** | How fast does each tyre compound lose pace, and how much does the circuit matter? | Per-race regression of lap time on tyre age, with driver, compound and a fuel/track-evolution trend |
| **2. Strategy** | What does a pit stop cost, and how close did teams get to the best strategy? | Measured pit loss per circuit, a strategy simulator built on the tyre model, and a bootstrapped team ranking |
| **3. Driving style** | Do drivers have recognisable styles, and how much of it is just the car? | Telemetry features from fastest qualifying laps, teammate comparison against a permutation baseline, clustering with a stability test |

## What I found

**Tyres**
- Average degradation was about 0.096 s per lap of tyre age for the soft, 0.067 for the medium and 0.053 for the hard. The spread between circuits is as large as the gap between compounds.
- Japan, China and Bahrain were hardest on the hard tyre (about 0.11 to 0.12 s per lap), with Canada and Qatar the least reliable estimates (affected by weather and pace management).

**Strategy**
- A pit stop costs between 18 s (Spa) and 30 s (Singapore), with a median of about 23 s.
- In 12 of 16 modelled races, at least 80% of drivers used the number of stops the model rated best. Half of all strategies were within about 4.4 s of the model's best over a whole race.
- McLaren led the team ranking and Aston Martin trailed it. Aston Martin was the only team whose range excluded zero; most other teams could not be separated from each other.

**Driving style**
- Only full-throttle share was clearly a property of the car. Most other features could not be told apart from chance with about ten teammate pairs.
- Drivers lie along one braking-and-overlap versus quick-throttle axis. The two groups found are weak (silhouette 0.30), only partly stable across halves of the season (agreement 0.49), and mostly follow teams. I treat them as a descriptive map, not as distinct driver "types".

## Things I checked rather than assumed

- **Red flags** give a free tyre change that looked like a pit stop and produced absurd strategy gaps. Those races are now excluded using the data's own track-status flag.
- **Chance baselines.** With only about ten teammate pairs, "car share" values of 0.3 to 0.4 appear by luck, so every value is compared with a permutation-based chance range.
- **Cluster stability.** Clustering always returns groups, so groups are only reported with a split-half stability score.
- **Estimates with uncertainty.** Team rankings come with 95% ranges from resampling races, and the dashboard says when a team cannot be separated from the field.
- **Synthetic tests.** Each analysis module was tested on generated data where the true answer was known (for example, planted tyre wear rates and driver styles) before it touched real data.

## Limitations

- Strategy gaps are *model-estimated* time lost. They ignore traffic, track position and what teams knew at the time.
- Only lead-lap finishers are compared, which under-samples slower teams.
- Soft-tyre fresh pace is poorly estimated, so conclusions about which compound to start on are unreliable.
- Driving style uses one qualifying lap per driver per race and a brake signal that is only on or off. The car shapes most features.
- One season only.

## Project structure

```
f1-analytics/
├── app/
│   ├── main.py                      # Streamlit dashboard
│   ├── requirements.txt             # dashboard dependencies
│   └── data/                        # small prebuilt files the dashboard reads (committed)
├── notebooks/
│   ├── 01_tyre_degradation.ipynb
│   ├── 02_strategy.ipynb
│   └── 03_driving_style.ipynb
├── scripts/
│   ├── 01_fetch_laps.py             # race laps for a season
│   ├── 02_fetch_telemetry.py        # fastest qualifying laps, on a 10 m distance grid
│   └── 03_build_dashboard_data.py   # builds app/data from the processed data
├── src/
│   ├── tyres.py                     # lap cleaning and degradation model
│   ├── strategy.py                  # pit loss, strategy simulator, team ranking
│   └── style.py                     # telemetry features, car-vs-driver, clustering
├── .streamlit/config.toml
└── requirements.txt
```

## Run it yourself

```bash
conda create -n f1 python=3.11 -y
conda activate f1
pip install -r requirements.txt

python scripts/01_fetch_laps.py 2024
python scripts/02_fetch_telemetry.py 2024
python scripts/03_build_dashboard_data.py 2024
streamlit run app/main.py
```

The first two commands download the data (a few minutes). Then open the notebooks in order, or just run the dashboard. The dashboard reads only `app/data`, so it also runs on a machine that has none of the raw data.

## Data and credits

Timing and telemetry come from the [tif1](https://pypi.org/project/tif1/) package, which serves data generated with [FastF1](https://github.com/theOehrly/Fast-F1) and published by TracingInsights. This is an unofficial project and is not associated with Formula 1, the FIA or any team. All results are estimates derived from public timing data.
