# Agent / contributor notes — fuel-forecast-ph

Made by [@co240038](https://github.com/co240038).

## Environment

- **Use Python 3.12** — the system Python is 3.14 (msys64) which has no pandas/numpy wheels yet.
- venv lives at `.venv312/` (created from `C:\Users\angel\AppData\Local\Programs\Python\Python312\python.exe`).
- All commands below assume `.venv312/Scripts/python.exe` on Windows (or activate the venv).

## Commands

```bash
.venv312/Scripts/python.exe -m pytest tests/ -q          # tests
.venv312/Scripts/python.exe src/weekly_update.py         # full refresh: all fetchers + panel
.venv312/Scripts/python.exe src/fetch_bsp_fx.py          # USD/PHP daily -> data/raw/
.venv312/Scripts/python.exe src/fetch_worldbank.py       # Pink Sheet monthly
.venv312/Scripts/python.exe src/fetch_doe.py             # DOE notices -> labels (caches PDFs as .txt)
.venv312/Scripts/python.exe src/fetch_eia.py             # needs EIA_API_KEY in .env
.venv312/Scripts/python.exe src/build_panel.py           # -> data/processed/weekly_panel.csv
```

Data refresh is automatic via TWO independent paths:
1. **GitHub Actions** (`.github/workflows/weekly-update.yml`) — runs
   `weekly_update.py` daily at 09:00 Asia/Manila on GitHub's runners and
   pushes `data/` back. This is the primary path; it works even when the
   dev PC is off. Set `EIA_API_KEY` as a repo secret to keep Brent/WTI
   fresh (optional — the committed CSV persists without it).
2. **Windows scheduled task** `fuel-forecast-weekly-update` on the dev PC —
   same script, daily 09:00 local, `StartWhenAvailable` (XML in
   `data/task_fuel_update.xml`). Backup path.

`weekly_update.py` commits + pushes refreshed `data/` by default
(`--no-push` opts out); commits are authored as `co240038` via per-command
`-c` flags, never git config. Before pushing it rebases onto
`origin/master`; if that conflicts (Actions and the PC task fetched
different rows the same day) it soft-resets onto the remote tip,
union-merges the append-only CSVs (`doe_adjustments.csv`,
`market_estimates.csv`), rebuilds the panel and recommits — it can never
be left in a wedged rebase. A lockfile (`data/.update.lock`, gitignored,
3h stale timeout) prevents concurrent local runs; a push failure exits
non-zero so the Actions run shows red. The dashboard's **Update data**
button runs the same script manually (cloud runs can't push — no
credentials). The app shows a "sync overdue" chip if the panel hasn't
been rebuilt in >4 days, i.e. both automation paths are dead.

## Known limitations / next steps

- **DOE label history**: the current DOE site only exposes ~15 recent weekly
  notice PDFs (no pagination). `fetch_doe.py` therefore yields ~15 weeks.
  To backfill 2-3 years:
  1. Re-run `fetch_doe.py` weekly to accumulate labels going forward, and/or
  2. Scrape the Wayback Machine captures of the old DOE `price-watch` /
     `price-adjustment-fuels` pages (old Joomla site, pre-2024 redesign) —
     start from CDX API queries on `www.doe.gov.ph/downstream-oil/*` and
     `www.doe.gov.ph/price-watch*`. Expect rate limiting; be polite.
- **EIA key required** for Brent/WTI (`src/fetch_eia.py` exits without it).
  Until then the panel has FX + commodities + labels only.
- `src/features.py` is leakage-safe by construction; `tests/test_features.py`
  enforces it.
- **Phase-3 harness exists**: `src/run_harness.py [fuel|all]` walk-forward
  evaluates the PRODUCTION model (`predict.train_direction_model`, incl.
  per-fuel GasWatch scoping + recency weighting) vs persistence / zero /
  train-mean / doe-naive baselines — Diebold-Mariano + McNemar tests,
  shuffle-label collapse check, untouched holdout. Writes
  `data/processed/harness_results.json`, which the dashboard renders as the
  "Model validation" section. Variants: `prod-hl52` (fixed half-life) and
  `prod-auto` (per-fold half-life tuning on the fold's train tail). Runtime
  is minutes — run manually, not in CI.

## Data quirks

- `fetch_bsp_fx.py` parses the 'daily' sheet of `pesodollar.xlsx` — a wide
  year-block matrix (day rows x month cols), '..' = missing.
- `fetch_worldbank.py` uses `CMO-Historical-Data-Monthly.xlsx` directly
  (the Pink Sheet landing page is HTML, not the file).
- DOE PDFs: rows are per oil company; product deltas are positional after the
  `Gasoline Diesel Kerosene` header. `extract_deltas` takes the per-position
  mode across rows. NOTE: "summary of prior notice" docs with staggered
  per-company multi-day tables (e.g. Sep-22/Nov-10-2026) mis-parse — verify
  against DOE announcements/news before trusting crisis-period rows.
- **Market-consensus blending** (`predict._market_consensus`): estimates in
  `market_estimates.csv` for the UPCOMING forecast week are published before
  the adjustment, so they're legitimate inputs — `predict_next` blends the
  model's class probabilities toward the street consensus
  (weight = min(0.6, 0.2 + 0.1·n_sources), peak scaled by directional
  agreement) and blends expected_delta likewise. The pre-blend call is kept
  as `model_direction` (scorecard/UI "model differs" tag compares against
  it); `prediction_log.csv` gained `model_dir`, `mkt_weight`, `mkt_mid`
  columns so blended vs pure-model accuracy can be compared going forward.
  Freshness guard: only rows with `published` within 5 days before the
  adjustment count (filters actuals-reports misassigned to the week);
  legacy rows without `published` are kept (they only exist for past
  weeks). Estimates are clustered before aggregating: outlets track the
  same MOPS data so genuine estimates sit within ~₱0.50 — the largest
  cluster wins and lone outliers (usually mis-parsed sentences, e.g. last
  week's actuals quoted as context) are excluded from mid/low/high and
  n_sources, while `agreement` is still scored against ALL rows so a
  genuinely split street stays visible. `fetch_market.py` now writes `published` (article pubDate) on
  every new estimate row.
- **`newswk:*` labels**: `fetch_market.py` also extracts point adjustments
  reported in news (announcements + post-effective-day reports) into
  `doe_adjustments.csv` — this fills weeks before DOE posts official PDFs
  (~2-3 week lag). `build_panel.py` prefers non-`newswk:` rows on conflict;
  official sources overwrite stopgaps automatically. `write_labels` refuses
  (and purges) `newswk:` rows whose `effective_date` is in the future —
  labels are actuals, so a future date is always a forecast sentence
  mis-parsed as an actual (e.g. Monday articles about Tuesday's move).
- **GasWatch PH** (`src/fetch_gaswatch.py`): community fuel-price tracker,
  kept as its OWN dataset — `data/raw/gaswatch_prices.csv` (long format:
  week, scope=metro_avg|brand, brand, fuel=diesel|unleaded, price_php_l)
  built from `js/data.js` PRICE_HISTORY (~12 weeks of station-weighted MM
  averages + per-brand prices). Its ADVISORIES are also run through
  `extract_labels`/`write_labels` as `newswk:gaswatchph` rows — they lose
  to official DOE rows on conflict, so they only fill gaps. Not part of
  market_estimates (those are forecasts; GasWatch is actuals).
  **It IS a model input**: `build_panel.py` merges the metro_avg diesel /
  unleaded (RON91) levels as `gaswatch_*_last`/`_ma4` features, strictly
  before each adjustment date (+1-day right-key shift so same-week prices
  — which already contain that week's adjustment — are never used).
  Pre-coverage rows (before Sep-2026) get a constant fill with the earliest
  observed level (imputation, no per-row signal); the first coverage week
  itself is NaN-dropped to avoid self-leakage.
  **Per-fuel scoping** (`predict.py::GW_SCOPE`): each fuel's model only sees
  its own pump-price signal — gasoline→`gaswatch_unleaded_*`,
  diesel→`gaswatch_diesel_*`, kerosene→`gaswatch_diesel_*` (no kero series;
  diesel is the closest distillate). The other fuel's gaswatch columns are
  dropped from that target's feature set.
- **Effective dates are Tuesdays.** Old notices state Mon–Sun coverage weeks;
  `parse_effective_date` bumps a Monday range-start to the following Tuesday.
  `src/normalize_labels.py` was a one-off migration that fixed ~200 mislabeled
  rows and merged 5 duplicate weeks — re-run it only if new Monday-dated rows
  appear (it is idempotent and preserves conflicting rows for manual review).
