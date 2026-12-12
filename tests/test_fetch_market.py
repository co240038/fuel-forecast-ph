"""Regression tests for the news-article parser (fetch_market.py).

Fixtures are real cached article texts from data/raw/market_article_cache/
(committed to the repo). Each test pins the expected extraction so future
parser changes can't silently regress — these bugs actually happened:
bullet lists mixing directions, cumulative comparisons leaking in as
forecasts, ABS-CBN's period-less markup, and 'up to' ranges.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fetch_market as fm  # noqa: E402

CACHE = ROOT / "data" / "raw" / "market_article_cache"


def _text(name: str) -> str:
    return (CACHE / name).read_text(encoding="utf-8")


def _fc(name: str, pub: str) -> dict:
    return fm.extract_forecast(_text(name), pub=pd.Timestamp(pub, tz="UTC"))


def _lohi(fc: dict, fuel: str):
    lo, hi, _ = fc[fuel]
    return round(lo, 2), round(hi, 2)


PHILSTAR = "2576135_diesel_kerosene_prices_may_drop_p390_next_week_7dc37e.txt"
ABSCBN_FCST = "5_oil_price_watch_gasoline_prices_may_rise_by_p2_84_l_1137_14622f.txt"
ABSCBN_ACTUALS = "7_oil_price_watch_fuel_price_hikes_set_on_december_8_1049_a4c975.txt"
GMA_D15 = "11_weak_peso_adds_to_gasoline_hike_trims_diesel_rollback_ca5a29.txt"


def test_philstar_bullet_list_mixed_directions():
    """'Gasoline - up P0.13 / Diesel - down P3.90 / Kerosene - down P3.90'
    in one bullet list — direction must bind per fuel, not per sentence."""
    fc = _fc(PHILSTAR, "2026-12-11")
    assert _lohi(fc, "gasoline") == (0.13, 0.13)
    assert _lohi(fc, "diesel") == (-3.9, -3.9)
    assert _lohi(fc, "kerosene") == (-3.9, -3.9)


def test_abscbn_lead_in_plus_bullets():
    """ABS-CBN format: 'Estimated price hike for Dec 8:' lead-in, then
    direction-less 'Fuel — P range' bullets. All three fuels must parse."""
    fc = _fc(ABSCBN_FCST, "2026-12-05")
    assert _lohi(fc, "gasoline") == (2.5, 3.0)
    assert _lohi(fc, "diesel") == (1.0, 1.5)
    assert _lohi(fc, "kerosene") == (0.5, 1.0)


def test_abscbn_actuals_report_yields_point_values():
    """Post-announcement report ('Gasoline P2.90/L ⬆️') — point figures,
    arrow-emoji direction."""
    fc = _fc(ABSCBN_ACTUALS, "2026-12-07")
    assert _lohi(fc, "gasoline") == (2.9, 2.9)
    assert _lohi(fc, "diesel") == (1.3, 1.3)


def test_abscbn_actuals_feed_labels():
    """The same article must also yield label candidates for Dec-8."""
    labels = fm.extract_labels(
        _text(ABSCBN_ACTUALS),
        "Oil Price Watch: Fuel price hikes set on December 8",
        pd.Timestamp("2026-12-07", tz="UTC"))
    got = {(pd.Timestamp(r["effective_date"]).date(), r["fuel"]): r["delta"]
           for r in labels}
    assert got[(pd.Timestamp("2026-12-08").date(), "gasoline")] == 2.9
    assert got[(pd.Timestamp("2026-12-08").date(), "diesel")] == 1.3


def test_gma_range_and_modifier_exclusion():
    """GMA 'up to P0.40' gasoline + 'rollback of P3.30 to P3.50' diesel;
    the 'tempered ... by P0.15' offset must not leak in."""
    fc = _fc(GMA_D15, "2026-12-11")
    assert _lohi(fc, "gasoline") == (0.2, 0.4)
    assert _lohi(fc, "diesel") == (-3.5, -3.3)


def test_cumulative_comparison_not_a_forecast():
    """'diesel P20 higher versus February levels / gasoline P10 more than
    the pre-war rate' — cumulative figures must never become estimates."""
    fc = _fc(ABSCBN_ACTUALS, "2026-12-07")
    for fuel, (lo, hi, _) in fc.items():
        assert hi <= fm.MAX_ADJ
        assert abs(lo) <= fm.MAX_ADJ and abs(hi) <= fm.MAX_ADJ
    # the bogus +10/+20 pair must be gone entirely
    assert not ((fc.get("gasoline") or (0, 0, ""))[1] == 10.0)
    assert not ((fc.get("diesel") or (0, 0, ""))[1] == 20.0)
