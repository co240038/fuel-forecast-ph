"""UI smoke and interaction tests for app.py using Streamlit AppTest."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_app_renders_without_errors_and_switches_fuel():
    fake_fp = {
        "gasoline": (pd.Timestamp("2026-11-24"), 68.69),
        "diesel": (pd.Timestamp("2026-11-24"), 84.44),
        "kerosene": (pd.Timestamp("2026-11-24"), 108.98),
    }
    with (
        patch("dashboard_data.fetch_fuelprice_latest", return_value=fake_fp),
        patch("predict.log_predictions", return_value=0),
    ):
        # predict_next trains + tunes 3 models (~1-3 min) — allow for it
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
        assert not at.exception

        # Switch history chart fuel to Diesel, then deselect (None) to test guard
        seg = at.get("segmented_control")[0]
        seg.set_value("Diesel").run()
        assert not at.exception

        seg.set_value(None).run()
        assert not at.exception

        html_blob = "\n".join(el.value for el in at.html)
        assert "Fuel price outlook" in html_blob
        assert "Gasoline" in html_blob
        assert "Diesel" in html_blob
        assert "Kerosene" in html_blob
        assert "Why the model leans this way" in html_blob
        assert 'rel="noopener noreferrer"' in html_blob
        assert "Directional guidance" in html_blob
        assert "₱.2f" not in "\n".join(str(c.spec) for c in at.get("vega_lite_chart"))
