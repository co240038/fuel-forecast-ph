# Philippine Fuel Price Forecast

> **Made by [@co240038](https://github.com/co240038)** — an independent
> portfolio project.

**Live dashboard:** [fuel-forecast-ph.streamlit.app](https://fuel-forecast-ph.streamlit.app/)

An experimental weekly forecast of Philippine DOE pump-price adjustments for
gasoline, diesel, and kerosene. For each fuel, the model estimates the
probabilities of a hike, rollback, or little/no change, plus an expected
adjustment in pesos per liter. It forecasts **weekly adjustments, not absolute
pump prices**.

## Dashboard

The [live Streamlit dashboard](https://fuel-forecast-ph.streamlit.app/) shows
the next adjustment forecast, recent adjustment history, the model's strongest
feature contributions, any parsed market estimates and their sources, and
recorded forecast results. It also includes a walk-forward model-validation
summary, recent Metro Manila pump prices from GasWatch PH, and downloads of
the model panel and prediction log.

![Live fuel forecast dashboard](assets/dashboard.png)

*Screenshot captured 29 Nov 2026, with data through 24 Nov 2026. This is a
point-in-time image; visit the dashboard above for current forecasts.*

## Model and validation

The production model is a separate multinomial logistic-regression model for
each fuel. It predicts hike, rollback, or flat and calculates an expected
adjustment from probability-weighted historical class averages. Features
include past adjustments, market drivers, calendar effects, and (where
available) fuel-scoped GasWatch pump prices. Recency weighting and its
half-life are selected from past walk-forward performance.

The committed
[`harness_results.json`](data/processed/harness_results.json) reports
expanding-window walk-forward results. In the `prod-auto` variant, direction
accuracy was **63.4% for gasoline**, **61.8% for diesel**, and **56.4% for
kerosene**. For comparison, persistence scored 58.0%, 60.3%, and 62.4%,
respectively. Gasoline's train-mean baseline scored 64.9%; its
Diebold–Mariano comparison with persistence was not significant (p = 0.884).
These recorded results do not establish a reliable predictive edge and can
change when the harness is rerun.

The project tests leakage-safe feature construction and includes walk-forward
comparisons against simple baselines. Model feature contributions describe
the fitted model; they are not causal explanations.

## Data sources and pipeline

| Source | Data used | Fetcher |
|---|---|---|
| [Department of Energy (DOE)](https://doe.gov.ph/data-and-prices/liquid-fuels/retail-pump-prices/price-adjustments) | Published weekly adjustment notices and labels | `src/fetch_doe.py` |
| Philippine news feeds and articles | Reported forecasts and adjustments that can fill gaps before official notices are available | `src/fetch_market.py`, `src/fetch_doe_press.py` |
| [GasWatch PH](https://gaswatchph.com/) | Community-reported Metro Manila weekly pump prices and advisories | `src/fetch_gaswatch.py` |
| [U.S. Energy Information Administration](https://www.eia.gov/opendata/) | Daily Brent spot prices, a public proxy for the proprietary MOPS benchmark | `src/fetch_eia.py` |
| [Bangko Sentral ng Pilipinas](https://www.bsp.gov.ph/statistics/external/pesodollar.xlsx) | Daily USD/PHP exchange rates | `src/fetch_bsp_fx.py` |
| [World Bank Pink Sheet](https://thedocs.worldbank.org/en/doc/18675f1d1639c7a34d463f59263ba0a2-0050012025/related/CMO-Historical-Data-Monthly.xlsx) | Monthly commodity prices | `src/fetch_worldbank.py` |

`src/weekly_update.py` runs the fetchers and then `src/build_panel.py`, which
combines the source data into `data/processed/weekly_panel.csv`. Driver
features are aligned to adjustment dates using information available before
the adjustment; monthly commodity prices use the previous month's data.
News-reported adjustment rows are stopgaps: official DOE rows take precedence
when both sources cover the same fuel and date. GasWatch pump prices remain a
separate dataset; the panel uses them as a leakage-safe, fuel-scoped signal.
Because its history is short, pre-coverage rows use a constant imputation,
not observed weekly pump prices.

The harness in `src/run_harness.py` compares the production model with
persistence and other simple baselines using expanding-window walk-forward
evaluation. It writes `data/processed/harness_results.json`; it is a manual
analysis command and is not part of the scheduled refresh.

## Run locally

Use Python 3.12. The repository includes a processed panel, so the tests and
dashboard can run without fetching data or configuring an API key.

```powershell
git clone https://github.com/co240038/fuel-forecast-ph.git
cd fuel-forecast-ph
py -3.12 -m venv .venv312
.venv312\Scripts\python.exe -m pip install -r requirements.txt
.venv312\Scripts\python.exe -m pytest tests\ -q
.venv312\Scripts\python.exe -m streamlit run app.py
```

To fetch data and rebuild the panel, create `.env` from `.env.example` and
add an EIA API key for fresh Brent data. A free key is available from the
[EIA Open Data API](https://www.eia.gov/opendata/). Without a key, the EIA
fetch is skipped and any previously committed Brent data remains available.

```powershell
Copy-Item .env.example .env
# Add your EIA_API_KEY to .env; do not commit this file.
.venv312\Scripts\python.exe src\weekly_update.py --no-push
```

The updater attempts all fetchers; a fetch failure is logged without stopping
the remaining steps. A panel-build or push failure returns a non-zero status.
It commits and pushes refreshed `data/` by default; use `--no-push` to keep a
manual run local. The dashboard's **Update data** button runs the updater,
while GitHub Actions performs the scheduled cloud refresh.

## Automated updates

- **GitHub Actions:** [`.github/workflows/weekly-update.yml`](.github/workflows/weekly-update.yml)
  runs twice daily (09:00 and 21:00 Asia/Manila) and can also be started
  manually. It refreshes and pushes `data/`; the push updates the deployed
  Streamlit app. Configure `EIA_API_KEY` as a repository secret to refresh
  Brent data in CI.
- **Windows scheduled task:** `data/task_fuel_update.xml` describes the local
  daily 09:00 backup task. Both paths use `src/weekly_update.py`.

The app can display a stale/sync-overdue status when its data is old. A failed
upstream fetch may leave the corresponding committed data unchanged.

## Limitations

- MOPS, a key benchmark for Philippine pump pricing, is proprietary; Brent is
  only a public proxy and may not track MOPS closely.
- DOE notices and parsed news reports can be incomplete or noisy. Some
  summary notices contain staggered company-level tables that are difficult
  to parse; verify unusual or crisis-period labels against source
  announcements.
- News estimates are parsed from public articles and are not official DOE
  forecasts. Official DOE labels supersede news-derived stopgaps on conflict.
- GasWatch PH coverage is recent and limited compared with the historical DOE
  series. Its pump-price data is public data from a separate project; this
  project is not affiliated with or endorsed by GasWatch PH.
- Any “now” pump-price values shown by the dashboard are national-average
  estimates, not quotes for a particular station.
- Forecasts are experimental directional guidance, not pricing or trading
  advice.

## Repository layout

| Path | Contents |
|---|---|
| `app.py` | Streamlit dashboard |
| `src/` | Data fetchers, panel/features, prediction, scoring, and validation |
| `data/raw/` | Committed source datasets and derived labels |
| `data/processed/` | Weekly panel, forecast log, and harness results |
| `assets/dashboard.png` | Dashboard screenshot used above |
| `tests/` | Feature, prediction, harness, leakage, and parser tests |
| `.github/workflows/` | Scheduled GitHub Actions data refresh |

Run the test suite with:

```powershell
.venv312\Scripts\python.exe -m pytest tests\ -q
```
