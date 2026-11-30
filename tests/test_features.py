import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import build_features, direction_label, add_lagged_targets


def make_panel(n: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2024-01-02", periods=n, freq="7D")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "effective_date": dates,
            "y_gasoline": rng.normal(0, 0.5, n),
            "y_diesel": rng.normal(0, 0.5, n),
            "brent_usd_bbl_ma4": rng.normal(80, 5, n),
            "usdphp_last": rng.normal(56, 1, n),
        }
    )


def test_direction_label():
    assert direction_label(0.5) == "hike"
    assert direction_label(-0.5) == "rollback"
    assert direction_label(0.01) == "flat"
    assert direction_label(-0.01) == "flat"


def test_lagged_targets_are_past_only():
    df = make_panel(20)
    out = add_lagged_targets(df, ["y_gasoline"], lags=(1, 2))
    # row t's lag1 must equal row t-1's actual value
    assert out.loc[5, "y_gasoline_lag1"] == df.loc[4, "y_gasoline"]
    assert out.loc[5, "y_gasoline_lag2"] == df.loc[3, "y_gasoline"]
    # first rows are NaN (no future data invented)
    assert np.isnan(out.loc[0, "y_gasoline_lag1"])


def test_build_features_no_target_leakage():
    """Shuffling future target values must not change features at earlier rows."""
    df = make_panel(30)
    f1 = build_features(df)

    df2 = df.copy()
    df2.loc[20:, "y_gasoline"] = 999.0  # corrupt the future
    f2 = build_features(df2)

    # features at rows 0..18 must be identical (they can't see row 20+)
    feat_cols = [c for c in f1.columns if not c.startswith("y_")]
    pd.testing.assert_frame_equal(
        f1.loc[:18, feat_cols].reset_index(drop=True),
        f2.loc[:18, feat_cols].reset_index(drop=True),
    )


def test_rolling_stats_use_shifted_window():
    """rollmean4 at row t must not include y at row t."""
    df = make_panel(20)
    out = build_features(df)
    col = "y_gasoline_rollmean4"
    if col in out.columns:
        manual = df["y_gasoline"].shift(1).rolling(4, min_periods=1).mean()
        pd.testing.assert_series_equal(out[col], manual, check_names=False)
