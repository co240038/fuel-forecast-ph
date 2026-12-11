"""Forecast scorecard — grade model vs market estimates against actuals.

Reads:
  data/processed/prediction_log.csv   (model forecasts, appended by predict.log_predictions)
  data/raw/market_estimates.csv       (GMA/industry projections)
  data/raw/doe_adjustments.csv        (actual weekly adjustments = ground truth)

A forecast 'wins' if its predicted direction matches the actual adjustment's
direction (hike > +0.05, rollback < -0.05, else flat).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import direction_label

ROOT = Path(__file__).resolve().parents[1]
PRED_LOG = ROOT / "data" / "processed" / "prediction_log.csv"
MARKET = ROOT / "data" / "raw" / "market_estimates.csv"
ACTUALS = ROOT / "data" / "raw" / "doe_adjustments.csv"


def direction(delta: float, eps: float = 0.05) -> str:
    return direction_label(delta, flat_eps=eps)


def scorecard() -> pd.DataFrame:
    """Return one row per graded (forecast_date, fuel) with correctness flags."""
    if not PRED_LOG.exists() or not ACTUALS.exists():
        return pd.DataFrame()
    pred = pd.read_csv(PRED_LOG)
    act = pd.read_csv(ACTUALS)
    act = act.rename(columns={"effective_date": "forecast_date", "delta_php_l": "actual_delta"})
    # if a key ever has both authoritative and newswk: rows, keep the
    # authoritative one (newswk is a stopgap until DOE publishes)
    act["_auth"] = (~act["source_pdf"].astype(str).str.startswith("newswk:")).astype(int)
    act = (act.sort_values(["forecast_date", "fuel", "_auth"],
                           ascending=[True, True, False], kind="stable")
              .drop_duplicates(subset=["forecast_date", "fuel"], keep="first")
              .drop(columns="_auth"))
    act = act[["forecast_date", "fuel", "actual_delta"]]

    mkt = pd.DataFrame()
    if MARKET.exists():
        mkt = pd.read_csv(MARKET)
        if len(mkt):
            if "quote" not in mkt.columns:
                mkt["quote"] = ""
            mkt = mkt[["forecast_date", "fuel", "est_delta_low",
                       "est_delta_high", "source", "quote"]]

    df = pred.merge(act, on=["forecast_date", "fuel"], how="inner")
    if len(mkt):
        # multiple outlets may estimate the same week — aggregate the range,
        # THEN derive direction from the consensus midpoint (not 'first' row)
        mkt = (mkt.groupby(["forecast_date", "fuel"], as_index=False)
                  .agg(est_delta_low=("est_delta_low", "min"),
                       est_delta_high=("est_delta_high", "max"),
                       source=("source", "first"),
                       quote=("quote", "first")))
        mkt["market_dir"] = mkt.apply(
            lambda r: direction((r["est_delta_low"] + r["est_delta_high"]) / 2), axis=1)
        df = df.merge(mkt, on=["forecast_date", "fuel"], how="left")
    df["actual_dir"] = df["actual_delta"].map(direction)
    df["model_correct"] = df["direction"] == df["actual_dir"]
    if "market_dir" in df:
        df["market_correct"] = df["market_dir"] == df["actual_dir"]
    df = df.sort_values(["forecast_date", "fuel"], ascending=[False, True])
    return df


if __name__ == "__main__":
    print(scorecard().to_string() if len(scorecard()) else "no graded forecasts yet")
