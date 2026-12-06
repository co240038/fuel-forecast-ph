# Philippine Fuel Price Forecast

> **Made by [@co240038](https://github.com/co240038)** — an independent
> portfolio project.

**Live dashboard:** [fuel-forecast-ph.streamlit.app](https://fuel-forecast-ph.streamlit.app/)

An experimental weekly forecast of Philippine DOE pump-price adjustments for
gasoline, diesel, and kerosene. The model estimates the probability of a hike,
rollback, or little/no change, along with an expected adjustment in pesos per
liter.

## What it does

- Collects weekly adjustment notices from the Department of Energy (DOE) and
  market data from public sources.
- Builds a weekly panel and lagged, time-aware features.
- Evaluates forecasts with walk-forward validation and baseline comparisons.
- Provides a Streamlit dashboard with direction probabilities, expected
  adjustments, recent history, and the strongest model feature contributions.

Mean of Platts Singapore (MOPS), a key benchmark for local fuel pricing, is
proprietary. Brent crude is used as a public proxy; the model forecasts weekly
adjustments rather than absolute pump prices. The dashboard's feature
contributions describe the fitted model and should not be read as causal
explanations.

![Live fuel forecast dashboard](assets/dashboard.png)

*Live dashboard screenshot captured 29 Nov 2026, with data through 24 Nov 2026.
This is a point-in-time image; visit the dashboard above for current forecasts.*

## Current status

This is a probabilistic beta, not a dependable pricing or trading signal. In
the checked-in walk-forward results, the gasoline model's direction accuracy is
about **67.2%**, compared with **60.3%** for persistence. The improvement is
not statistically significant (Diebold–Mariano p = 0.507); the train-mean
baseline reaches 65.6%. See
[`data/processed/harness_results.json`](data/processed/harness_results.json)
for the recorded metrics and leakage checks.

## Data sources

| Source | Data | Fetcher |
|---|---|---|
| [DOE price adjustments](https://doe.gov.ph/data-and-prices/liquid-fuels/retail-pump-prices/price-adjustments) | Weekly pump-price adjustment notices and labels | `src/fetch_doe.py` |
| [U.S. Energy Information Administration](https://www.eia.gov/opendata/) | Daily Brent spot prices; an API key is required | `src/fetch_eia.py` |
| [Bangko Sentral ng Pilipinas](https://www.bsp.gov.ph/statistics/external/pesodollar.xlsx) | Daily USD/PHP exchange rates | `src/fetch_bsp_fx.py` |
| [World Bank Pink Sheet](https://thedocs.worldbank.org/en/doc/18675f1d1639c7a34d463f59263ba0a2-0050012025/world-bank-commodities-price-data-the-pink-sheet) | Monthly commodity prices | `src/fetch_worldbank.py` |

DOE labels are extracted from published notices and may be incomplete or noisy,
particularly when notices are unavailable or describe a wider effective price
range. Check the source notices and dataset before relying on an individual
label.

## Run locally

Use Python 3.12. The repository includes a processed weekly panel, so you can
run the tests and dashboard without API credentials or fetching data:

```powershell
git clone https://github.com/co240038/fuel-forecast-ph.git
cd fuel-forecast-ph
py -3.12 -m venv .venv312
.venv312\Scripts\python.exe -m pip install -r requirements.txt
.venv312\Scripts\python.exe -m pytest tests\ -q
.venv312\Scripts\python.exe -m streamlit run app.py
```

To refresh the panel, click **Update data** in the dashboard (runs the full
fetch chain + panel rebuild), or run it manually — create `.env` from
`.env.example` and set `EIA_API_KEY` for Brent data first:

```powershell
Copy-Item .env.example .env
.venv312\Scripts\python.exe src\weekly_update.py
```

`weekly_update.py` runs all fetchers (DOE notices + press releases, market
forecasts, BSP FX, EIA, World Bank) and rebuilds the panel. Individual fetch
failures are tolerated; only a panel-build failure aborts the run.

The dashboard trains on the available panel and displays probabilities for the
next adjustment, recent DOE history, and model feature contributions. Outputs
are experimental forecasts, not pricing or trading advice.
