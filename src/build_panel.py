"""Build the weekly panel: one row per DOE adjustment date + pre-adjustment drivers.

LEAKAGE RULE: every driver value for week t is computed from data strictly
BEFORE the adjustment effective date (rolling windows end the prior day).

Inputs (data/raw/):
  doe_adjustments.csv      date,effective_date,fuel,delta_php_l
  eia_crude_daily.csv      date,brent_usd_bbl,wti_usd_bbl
  bsp_usdphp_daily.csv     date,usdphp
  wb_commodities_monthly.csv month,<series...>

Output: data/processed/weekly_panel.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"


def load(name: str) -> pd.DataFrame:
    path = RAW / name
    if not path.exists():
        print(f"  [skip] missing {path} — run the corresponding fetch script first")
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=True)


def weekly_driver_features(daily: pd.DataFrame, date_col: str, val_cols: list[str]) -> pd.DataFrame:
    """Aggregate daily series to weekly features as-of each adjustment date.

    For each target date D, uses only rows with date < D (strictly before the
    adjustment takes effect).
    """
    daily = daily.sort_values(date_col).set_index(date_col)
    # window params shared with features.driver_stats (predict.py) — keep in sync
    from features import DRIVER_MA_WINDOW, DRIVER_MOM_PERIODS, DRIVER_VOL_WINDOW
    out = pd.DataFrame(index=daily.index)
    for col in val_cols:
        s = daily[col].astype(float)
        out[f"{col}_last"] = s
        out[f"{col}_ma4"] = s.rolling(DRIVER_MA_WINDOW, min_periods=1).mean()
        out[f"{col}_mom1w"] = s.pct_change(DRIVER_MOM_PERIODS)
        out[f"{col}_vol4"] = (s.pct_change()
                              .rolling(DRIVER_VOL_WINDOW, min_periods=2).std())
    return out


def asof_merge(features: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """For each adjustment row, take the latest feature row dated before it."""
    feats = features.sort_index()
    idx = feats.index.searchsorted(targets["effective_date"], side="left") - 1
    valid = idx >= 0
    merged = targets.loc[valid].copy()
    merged = pd.concat(
        [merged.reset_index(drop=True), feats.iloc[idx[valid]].reset_index(drop=True)],
        axis=1,
    )
    return merged


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)

    doe = load("doe_adjustments.csv")
    if doe.empty:
        raise SystemExit("No DOE labels yet — run src/fetch_doe.py first.")
    doe["effective_date"] = pd.to_datetime(doe["effective_date"])
    doe = doe.rename(columns={"delta_php_l": "y_delta"})

    # news-reported labels (newswk:*) are stopgaps until the official DOE
    # notice arrives — authoritative rows always win on conflict
    doe["_auth"] = (~doe["source_pdf"].astype(str)
                    .str.startswith("newswk:")).astype(int)
    doe = (doe.sort_values(["effective_date", "fuel", "_auth"],
                           ascending=[True, True, False], kind="stable")
             .drop_duplicates(subset=["effective_date", "fuel"], keep="first")
             .drop(columns="_auth"))

    # Pivot to wide: one row per date, gasoline_delta / diesel_delta / ...
    wide = doe.pivot_table(index="effective_date", columns="fuel", values="y_delta", aggfunc="first")
    wide.columns = [f"y_{c}" for c in wide.columns]
    wide = wide.reset_index()

    # --- crude drivers ---
    eia = load("eia_crude_daily.csv")
    if not eia.empty:
        eia["date"] = pd.to_datetime(eia["date"])
        eia_cols = [c for c in ["brent_usd_bbl", "wti_usd_bbl"] if c in eia.columns]
        feats_eia = weekly_driver_features(eia, "date", eia_cols)
        wide = asof_merge(feats_eia, wide)

    # --- FX driver ---
    fx = load("bsp_usdphp_daily.csv")
    if not fx.empty:
        fx["date"] = pd.to_datetime(fx["date"])
        feats_fx = weekly_driver_features(fx, "date", ["usdphp"])
        wide = asof_merge(feats_fx, wide)

    # --- monthly commodities: merge_asof on month, then ffill weekly ---
    # LEAKAGE FIX: a monthly average for month M includes prices from all of M,
    # including days after an early-month adjustment — and the Pink Sheet for M
    # isn't published until mid-M+1 anyway. Always use the PREVIOUS month's value.
    wb = load("wb_commodities_monthly.csv")
    if not wb.empty and "month" in wb.columns:
        wb["month"] = pd.to_datetime(wb["month"], errors="coerce")
        wb = wb.dropna(subset=["month"]).sort_values("month").set_index("month")
        numeric = wb.select_dtypes(include=[np.number]).ffill()
        wide["_wb_key"] = (wide["effective_date"].dt.to_period("M") - 1).dt.start_time
        wide = pd.merge_asof(
            wide.sort_values("_wb_key"),
            numeric.add_prefix("wb_").rename_axis("month"),
            left_on="_wb_key",
            right_index=True,
            direction="backward",
        ).drop(columns="_wb_key").sort_values("effective_date")
        wb_cols = [c for c in wide.columns if c.startswith("wb_")]
        wide[wb_cols] = wide[wb_cols].ffill()

    # --- GasWatch PH weekly pump prices (actuals, own dataset) ---
    # Only ~12 weeks of real coverage (from Sep-2026); earlier rows get a
    # CONSTANT fill with the earliest observed level — an imputation, not a
    # per-row signal, so it can't leak that week's adjustment. The row AT
    # the first GasWatch week is dropped to NaN instead: its level already
    # reflects that week's adjustment (would be self-leakage).
    gw = load("gaswatch_prices.csv")
    if not gw.empty and "scope" in gw.columns:
        avg = (gw[gw["scope"] == "metro_avg"]
               .pivot_table(index="week", columns="fuel",
                            values="price_php_l", aggfunc="last"))
        if len(avg):
            avg.index = pd.to_datetime(avg.index)
            avg = avg.sort_index()
            gfeatures = pd.DataFrame(index=avg.index)
            for col, name in [("diesel", "gaswatch_diesel"),
                              ("unleaded", "gaswatch_unleaded")]:
                if col in avg.columns:
                    s = avg[col].astype(float)
                    gfeatures[f"{name}_last"] = s
                    gfeatures[f"{name}_ma4"] = (
                        s.rolling(4, min_periods=1).mean())
            if len(gfeatures.columns):
                # merge_asof (NOT asof_merge): asof_merge inner-joins and
                # would drop every panel row before Sep-2026 — GasWatch only
                # covers the last ~12 weeks. merge_asof keeps all rows, NaN
                # where no earlier GasWatch week exists.
                gw_long = (gfeatures.rename_axis("week").reset_index()
                           .sort_values("week"))
                # +1 day on the right key makes the match STRICTLY before:
                # a GasWatch week's prices already contain that week's
                # adjustment, so same-week rows must not see them
                gw_long["week"] = gw_long["week"] + pd.Timedelta(days=1)
                wide = pd.merge_asof(
                    wide.sort_values("effective_date"),
                    gw_long,
                    left_on="effective_date", right_on="week",
                    direction="backward",
                ).drop(columns="week").sort_values("effective_date")
                gw_cols = [c for c in wide.columns
                           if c.startswith("gaswatch_")]
                first_gw = avg.index.min()
                early = wide["effective_date"] < first_gw
                wide.loc[early, gw_cols] = (
                    gfeatures.iloc[0].reindex(gw_cols).values)
                wide.loc[wide["effective_date"] == first_gw,
                         gw_cols] = np.nan

    wide = wide.sort_values("effective_date").reset_index(drop=True)
    wide.to_csv(PROC / "weekly_panel.csv", index=False)
    print(f"Wrote {PROC / 'weekly_panel.csv'}: {wide.shape}")
    print(wide.head())


if __name__ == "__main__":
    main()
