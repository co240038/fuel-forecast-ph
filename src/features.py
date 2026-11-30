"""Feature engineering for the weekly panel — leakage-safe by construction.

Every function here only looks BACKWARD in time. `build_features(df)` expects
the weekly_panel rows sorted by effective_date and returns the same frame with
driver columns; targets (y_*) are never touched.
"""
import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame, date_col: str = "effective_date") -> pd.DataFrame:
    d = pd.to_datetime(df[date_col])
    out = df.copy()
    out["weekofyear"] = d.dt.isocalendar().week.astype(int)
    out["month"] = d.dt.month
    out["quarter"] = d.dt.quarter
    # crude prices often drift with seasonal demand
    out["is_q4"] = (out["quarter"] == 4).astype(int)
    return out


def add_lagged_targets(df: pd.DataFrame, target_cols: list[str], lags: tuple[int, ...] = (1, 2, 4)) -> pd.DataFrame:
    """Lagged *actual* adjustments are legitimate features (known before t).

    NOTE: lag k means the adjustment from k weeks ago — always in the past.
    """
    out = df.copy()
    for col in target_cols:
        for lag in lags:
            out[f"{col}_lag{lag}"] = out[col].shift(lag)
    return out


def add_rolling_target_stats(df: pd.DataFrame, target_cols: list[str], windows: tuple[int, ...] = (4, 8)) -> pd.DataFrame:
    out = df.copy()
    for col in target_cols:
        for w in windows:
            out[f"{col}_rollmean{w}"] = out[col].shift(1).rolling(w, min_periods=1).mean()
            out[f"{col}_rollstd{w}"] = out[col].shift(1).rolling(w, min_periods=2).std()
    return out


def opec_dummy(df: pd.DataFrame, date_col: str = "effective_date") -> pd.Series:
    """Placeholder OPEC-meeting flag.

    Real implementation: maintain a list of OPEC/JMMC meeting dates and mark
    adjustment weeks within +/-2 weeks of a meeting. Meetings are scheduled
    publicly well in advance, so this introduces no lookahead.
    """
    return pd.Series(0, index=df.index, name="opec_near")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("effective_date").reset_index(drop=True)
    target_cols = [c for c in df.columns if c.startswith("y_")]
    out = add_calendar_features(df)
    out = add_lagged_targets(out, target_cols)
    out = add_rolling_target_stats(out, target_cols)
    out["opec_near"] = opec_dummy(out)
    return out


def direction_label(delta: float, flat_eps: float = 0.05) -> str:
    """Map a peso/L delta to hike / rollback / flat."""
    if delta > flat_eps:
        return "hike"
    if delta < -flat_eps:
        return "rollback"
    return "flat"
