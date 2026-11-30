import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from predict import TARGETS, predict_next


def make_panel(n=90):
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-02", periods=n, freq="7D")
    panel = pd.DataFrame(
        {
            "effective_date": dates,
            "brent_usd_bbl_last": rng.normal(80, 5, n),
            "usdphp_last": rng.normal(56, 1, n),
        }
    )
    adjustments = np.tile([-0.8, 0.0, 0.8], n // 3)
    for fuel in TARGETS:
        panel[f"y_{fuel}"] = adjustments + rng.normal(0, 0.1, n)
    return panel


def test_predict_next_returns_consistent_direction_probabilities_and_delta():
    panel = make_panel()
    result = predict_next(panel)

    assert result["last_date"] == panel["effective_date"].max().date().isoformat()
    assert set(result["fuels"]) == set(TARGETS)
    for info in result["fuels"].values():
        assert "error" not in info
        probabilities = info["probabilities"]
        assert set(probabilities) == {"hike", "rollback", "flat"}
        assert sum(probabilities.values()) == pytest.approx(1.0, abs=0.002)
        assert info["direction"] == max(probabilities, key=probabilities.get)

        implied_delta = sum(
            probabilities[label] * info["class_mean_deltas"][label]
            for label in probabilities
        )
        assert info["expected_delta_php_l"] == pytest.approx(implied_delta, abs=0.02)
