"""Dashboard data loaders, formatters, and update-trigger guards.

Keeps data fetching, CSV/JSON parsing, and domain formatting cleanly separated
from Streamlit UI rendering in app.py.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from security import safe_csv_bytes, safe_get, safe_link_url, validate_public_url
from predict import _market_consensus

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
RAW_DIR = DATA_DIR / "raw"

PANEL_CSV = PROC_DIR / "weekly_panel.csv"
PRED_LOG_CSV = PROC_DIR / "prediction_log.csv"
HARNESS_JSON = PROC_DIR / "harness_results.json"
MKT_CSV = RAW_DIR / "market_estimates.csv"
GASWATCH_CSV = RAW_DIR / "gaswatch_prices.csv"
UPDATE_LOCK_FILE = DATA_DIR / ".update.lock"
UPDATE_COOLDOWN_FILE = DATA_DIR / "logs" / ".last_manual_update"

UPDATE_COOLDOWN_SECONDS = 300  # 5-minute cooldown against button hammering

FUEL_META: tuple[tuple[str, str, str], ...] = (
    ("Gasoline", "gasoline", "#d4a94e"),
    ("Diesel", "diesel", "#7fa8c9"),
    ("Kerosene", "kerosene", "#9a8fb8"),
)

# National average pump prices (₱/L) anchored to the week of 2026-11-24,
# source: fuelprice.ph city-weighted national averages (verified 2026-12-11).
PRICE_ANCHORS: dict[str, tuple[float, pd.Timestamp]] = {
    "gasoline": (68.69, pd.Timestamp("2026-11-24")),
    "diesel": (84.44, pd.Timestamp("2026-11-24")),
    "kerosene": (108.98, pd.Timestamp("2026-11-24")),
}

FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "brent_usd_bbl_last": ("Brent crude", "latest"),
    "brent_usd_bbl_ma4": ("Brent crude", "4-wk avg"),
    "brent_usd_bbl_mom1w": ("Brent crude", "1-wk change"),
    "brent_usd_bbl_vol4": ("Brent crude", "4-wk volatility"),
    "usdphp_last": ("USD/PHP", "latest"),
    "usdphp_ma4": ("USD/PHP", "4-wk avg"),
    "usdphp_mom1w": ("USD/PHP", "1-wk change"),
    "usdphp_vol4": ("USD/PHP", "4-wk volatility"),
    "gaswatch_diesel_last": ("GasWatch PH diesel", "latest MM avg"),
    "gaswatch_diesel_ma4": ("GasWatch PH diesel", "4-wk avg"),
    "gaswatch_unleaded_last": ("GasWatch PH unleaded 91", "latest MM avg"),
    "gaswatch_unleaded_ma4": ("GasWatch PH unleaded 91", "4-wk avg"),
    "weekofyear": ("Calendar", "week of year"),
    "month": ("Calendar", "month"),
    "quarter": ("Calendar", "quarter"),
    "is_q4": ("Calendar", "Q4 flag"),
}


@dataclass(frozen=True)
class PanelSummary:
    panel: pd.DataFrame
    last_date: pd.Timestamp
    next_tuesday: pd.Timestamp
    age_days: int
    panel_mtime: pd.Timestamp
    sync_age_days: int
    n_weeks: int


def load_panel(path: Path = PANEL_CSV) -> PanelSummary | None:
    """Load and validate weekly_panel.csv, returning None when missing/invalid."""
    if not path.exists():
        return None
    try:
        panel = pd.read_csv(path, parse_dates=["effective_date"])
    except Exception as exc:
        logger.warning("Failed to load weekly panel: %s", type(exc).__name__)
        return None
    if panel.empty or "effective_date" not in panel.columns:
        return None
    panel["effective_date"] = pd.to_datetime(panel["effective_date"], errors="coerce")
    panel = panel.dropna(subset=["effective_date"]).sort_values("effective_date").reset_index(drop=True)
    if panel.empty:
        return None
    last_date = pd.Timestamp(panel["effective_date"].max())
    age_days = int((pd.Timestamp.today().normalize() - last_date.normalize()).days)
    next_tue = last_date + timedelta(days=(1 - last_date.weekday()) % 7 or 7)
    panel_mtime = pd.Timestamp(path.stat().st_mtime, unit="s")
    sync_age = int((pd.Timestamp.now() - panel_mtime).days)
    return PanelSummary(
        panel=panel,
        last_date=last_date,
        next_tuesday=next_tue,
        age_days=age_days,
        panel_mtime=panel_mtime,
        sync_age_days=sync_age,
        n_weeks=int(panel["effective_date"].nunique()),
    )


def feat_label(name: str) -> tuple[str, str]:
    """Return (display name, sub-label) for a raw feature name."""
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("wb_"):
        return ("World Bank", name[3:].replace(",", "").strip())
    return (name.replace("_", " "), "")


def fetch_fuelprice_latest(timeout: int = 15) -> dict[str, tuple[pd.Timestamp, float]]:
    """Fetch latest city-weighted national pump-price average per fuel from fuelprice.ph."""
    out: dict[str, tuple[pd.Timestamp, float]] = {}
    for key, param in (("gasoline", "ron"), ("diesel", "diesel"), ("kerosene", "kerosene")):
        url = f"https://www.fuelprice.ph/fuel-price-history?fuel={param}"
        try:
            r = safe_get(
                url,
                timeout=timeout,
                allowed_hosts=("fuelprice.ph",),
                allow_http=False,
                max_bytes=5 * 1024 * 1024,
            )
            r.raise_for_status()
            i = r.text.find("var WEEKS")
            if i == -1:
                continue
            j = r.text.find("];", i)
            if j == -1:
                continue
            eq = r.text.find("=", i)
            if eq == -1 or eq >= j:
                continue
            arr = json.loads(r.text[eq + 1 : j + 1])
            valid = [w for w in arr if isinstance(w, dict) and not w.get("gap") and w.get("v") is not None]
            if not valid:
                continue
            wk = valid[-1]
            ts = pd.Timestamp(wk["key"])
            val = float(wk["v"])
            if pd.notna(ts) and pd.notna(val):
                out[key] = (ts, val)
        except (requests.RequestException, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            logger.debug("fuelprice.ph lookup skipped for %s: %s", key, type(exc).__name__)
            continue
    return out


def est_price(
    panel: pd.DataFrame,
    key: str,
    fuelprice_latest: dict[str, tuple[pd.Timestamp, float]] | None = None,
) -> float:
    """Estimated current pump price (₱/L) = latest anchor + cumulative DOE deltas since then."""
    target = f"y_{key}"
    fp = (fuelprice_latest or {}).get(key)
    base_date, base = fp if fp is not None else (PRICE_ANCHORS[key][1], PRICE_ANCHORS[key][0])
    if target not in panel.columns or "effective_date" not in panel.columns:
        return float(base)
    hist = panel.loc[panel["effective_date"] > base_date, ["effective_date", target]].dropna()
    return float(base) + (float(hist[target].sum()) if len(hist) else 0.0)


def extract_source_links(mkt_df: pd.DataFrame) -> list[dict[str, str]]:
    """Extract deduplicated, validated HTTP(S) source links from market rows."""
    if mkt_df.empty or "url" not in mkt_df.columns or "source" not in mkt_df.columns:
        return []
    links: list[dict[str, str]] = []
    for _, row in mkt_df.drop_duplicates(subset=["source"]).iterrows():
        safe_url = safe_link_url(row.get("url"))
        name = str(row.get("source", "")).split(":")[0].strip()
        if safe_url and name:
            links.append({"name": name, "url": safe_url})
    return links


def load_market_estimates(path: Path = MKT_CSV) -> pd.DataFrame:
    """Safely load market_estimates.csv, returning empty DataFrame on missing/corrupt file."""
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        logger.warning("Failed to read market estimates: %s", type(exc).__name__)
        return pd.DataFrame()


def market_estimate(
    fuel: str,
    forecast_date: pd.Timestamp,
    mkt_df: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    """Consensus market estimate for `fuel` in forecast week `forecast_date`.

    Delegates to predict._market_consensus so the card shows the SAME
    freshness-filtered, outlier-clustered consensus the forecast blend
    uses — the old min/max-range midpoint let a single mis-parsed estimate
    flip the displayed direction and the "model differs" tag.
    """
    mkt = mkt_df if mkt_df is not None else load_market_estimates()
    required = {"forecast_date", "fuel", "est_delta_low", "est_delta_high"}
    if mkt.empty or not required.issubset(mkt.columns):
        return None
    cons = _market_consensus(mkt, pd.Timestamp(forecast_date), fuel)
    if cons is None:
        return None
    rows = cons.get("rows")
    if rows is None or rows.empty:
        return None
    src = rows.iloc[0]
    raw_quote = src.get("quote", "")
    quote = "" if pd.isna(raw_quote) else str(raw_quote).strip()
    raw_source = src.get("source", "")
    source = "" if pd.isna(raw_source) else str(raw_source).strip()
    return {
        "low": cons["low"],
        "high": cons["high"],
        "dir": cons["dir"],
        "mid": cons["mid"],
        "n_sources": cons["n_sources"],
        "agreement": cons["agreement"],
        "source": source,
        "quote": quote,
        "links": extract_source_links(rows),
    }


def load_gaswatch_summary(path: Path = GASWATCH_CSV) -> dict[str, Any] | None:
    """Load Metro Manila GasWatch pump prices and week-over-week stats."""
    if not path.exists():
        return None
    try:
        gw = pd.read_csv(path)
    except Exception as exc:
        logger.warning("Failed to read GasWatch CSV: %s", type(exc).__name__)
        return None
    required = {"scope", "week", "fuel", "price_php_l"}
    if gw.empty or not required.issubset(gw.columns):
        return None
    gw = gw.copy()
    gw["price_php_l"] = pd.to_numeric(gw["price_php_l"], errors="coerce")
    metro = gw[gw["scope"] == "metro_avg"].dropna(subset=["week", "fuel", "price_php_l"])
    if metro.empty:
        return None
    avg = (
        metro.pivot_table(index="week", columns="fuel", values="price_php_l", aggfunc="last")
        .sort_index()
    )
    if avg.empty:
        return None
    wk_ts = pd.to_datetime(avg.index[-1], errors="coerce")
    if pd.isna(wk_ts):
        return None

    stats: dict[str, dict[str, float | None]] = {}
    for col in ("diesel", "unleaded"):
        if col not in avg.columns:
            continue
        series = avg[col].dropna()
        if series.empty:
            continue
        cur = float(series.iloc[-1])
        wow = float(cur - series.iloc[-2]) if len(series) > 1 else None
        stats[col] = {"current": cur, "wow": wow}

    chart_df = (
        avg.reset_index()
        .assign(week=lambda d: pd.to_datetime(d["week"], errors="coerce"))
        .dropna(subset=["week"])
        .melt("week", var_name="fuel", value_name="price")
        .dropna(subset=["price"])
    )
    chart_df["fuel"] = chart_df["fuel"].map({"diesel": "Diesel", "unleaded": "Unleaded 91"}).fillna(
        chart_df["fuel"].astype(str)
    )
    age_days = int((pd.Timestamp.now().normalize() - wk_ts.normalize()).days)
    return {
        "latest_week": wk_ts,
        "age_days": age_days,
        "is_stale": age_days > 14,
        "stats": stats,
        "chart_df": chart_df,
    }


def build_scorecard_links_map(mkt_df: pd.DataFrame) -> dict[tuple[str, str], dict[str, str]]:
    """Map (forecast_date, fuel) -> {outlet_name: safe_url} for scorecard verification."""
    links_map: dict[tuple[str, str], dict[str, str]] = {}
    if mkt_df.empty or not {"forecast_date", "fuel", "url", "source"}.issubset(mkt_df.columns):
        return links_map
    for _, r in mkt_df.iterrows():
        safe_url = safe_link_url(r.get("url"))
        if not safe_url:
            continue
        name = str(r.get("source", "")).split(":")[0].strip()
        if not name:
            continue
        key = (str(r["forecast_date"])[:10], str(r["fuel"]))
        links_map.setdefault(key, {}).setdefault(name, safe_url)
    return links_map


def load_backtest_rows(path: Path = HARNESS_JSON) -> tuple[list[dict[str, Any]], int]:
    """Parse harness_results.json into normalized backtest table rows + max fold count."""
    if not path.exists():
        return [], 0
    try:
        hres = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to read harness_results.json: %s", type(exc).__name__)
        return [], 0
    if not isinstance(hres, dict):
        return [], 0

    rows: list[dict[str, Any]] = []
    max_folds = 0
    for tgt, variants in hres.items():
        if not isinstance(variants, dict):
            continue
        fuel = str(tgt).replace("y_", "").capitalize()
        for vname, rec in variants.items():
            if not isinstance(rec, dict):
                continue
            max_folds = max(max_folds, int(rec.get("n_folds") or 0))
            models = rec.get("models") or {}
            model = models.get("model") or {}
            pers = models.get("persistence") or {}
            doe = models.get("doe-naive") or {}
            if not model:
                continue
            m_dir = float(model.get("dir_acc_argmax", model.get("dir_acc", float("nan"))))
            p_dir = float(pers.get("dir_acc", float("nan")))
            d_dir = float(doe.get("dir_acc", float("nan")))
            best_base = max(
                0.0 if pd.isna(p_dir) else p_dir,
                0.0 if pd.isna(d_dir) else d_dir,
            )
            dm = ((rec.get("dm") or {}).get("model") or {}).get("persistence")
            dm_p = float(dm[1]) if isinstance(dm, (list, tuple)) and len(dm) > 1 else float("nan")
            edge = m_dir - best_base if pd.notna(m_dir) else float("nan")
            if pd.isna(edge):
                verdict_key, verdict_label = "unknown", "insufficient data"
            elif edge > 0.02 and pd.notna(dm_p) and dm_p < 0.05:
                verdict_key, verdict_label = "sig", "edge (sig.)"
            elif edge > 0.02:
                verdict_key, verdict_label = "modest", "modest edge (p > 0.05)"
            elif edge < -0.02:
                verdict_key, verdict_label = "below", "below baseline"
            else:
                verdict_key, verdict_label = "baseline", "≈ baseline"
            rows.append({
                "fuel": fuel,
                "variant": str(vname),
                "model_dir_acc": m_dir,
                "persistence_dir_acc": p_dir,
                "doe_naive_dir_acc": d_dir,
                "mae_model": float(model.get("mae", float("nan"))),
                "mae_persist": float(pers.get("mae", float("nan"))),
                "dm_p": dm_p,
                "edge": edge,
                "verdict_key": verdict_key,
                "verdict_label": verdict_label,
            })
    return rows, max_folds


def prepare_history_series(
    panel: pd.DataFrame,
    fuel_name: str,
    next_tuesday: pd.Timestamp,
    fcst: dict[str, Any] | None,
    limit: int = 52,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Build historical adjustment bars + optional next-week forecast point."""
    target = f"y_{fuel_name.lower()}"
    if target not in panel.columns or "effective_date" not in panel.columns:
        return pd.DataFrame(), None
    hist = panel[["effective_date", target]].dropna().tail(limit).copy()
    if hist.empty:
        return hist, None
    hist["week"] = hist["effective_date"].dt.strftime("%b %d, %Y")
    hist["status"] = hist[target].map(
        lambda v: "Hike" if v > 0.05 else "Rollback" if v < -0.05 else "Flat"
    )
    hist["delta"] = hist[target].round(2)
    hist["bar_color"] = hist["delta"].map(
        lambda v: "#d65a4a" if v > 0.05 else "#4e8a63" if v < -0.05 else "#5c606b"
    )
    fcst_pt = None
    if fcst and "expected_delta_php_l" in fcst:
        fcst_pt = pd.DataFrame({
            "effective_date": [pd.Timestamp(next_tuesday)],
            "delta": [float(fcst["expected_delta_php_l"])],
            "week": [f"{next_tuesday:%b %d, %Y} (forecast)"],
            "status": ["Model forecast"],
            "bar_color": ["#d4a94e"],
        })
    return hist, fcst_pt


def download_csv_bytes(path: Path) -> bytes:
    """Return path-validated, formula-sanitized UTF-8 CSV bytes for download."""
    return safe_csv_bytes(path, DATA_DIR)


def update_cooldown_remaining(
    cooldown_seconds: int = UPDATE_COOLDOWN_SECONDS,
    cooldown_file: Path = UPDATE_COOLDOWN_FILE,
    lock_file: Path = UPDATE_LOCK_FILE,
    session_last_ts: float | None = None,
) -> tuple[bool, int, str]:
    """Check whether a manual data update is allowed right now.

    Returns (allowed, remaining_seconds, reason). Enforces both a lockfile check
    and a cross-session + per-session cooldown to prevent hammering.
    """
    if lock_file.exists():
        try:
            age = time.time() - lock_file.stat().st_mtime
            if age < 3 * 3600:
                return False, 0, "An update is already running in the background."
        except OSError:
            pass

    now = time.time()
    last_ts = session_last_ts or 0.0
    if cooldown_file.exists():
        try:
            file_ts = float(cooldown_file.read_text(encoding="utf-8").strip())
            last_ts = max(last_ts, file_ts)
        except (OSError, ValueError):
            pass

    elapsed = now - last_ts
    if last_ts > 0 and elapsed < cooldown_seconds:
        rem = int(cooldown_seconds - elapsed) + 1
        return False, rem, f"Please wait {rem}s before triggering another update."
    return True, 0, ""


def record_manual_update_attempt(cooldown_file: Path = UPDATE_COOLDOWN_FILE) -> float:
    """Persist the timestamp of a manual update trigger for cross-session cooldown."""
    now = time.time()
    try:
        cooldown_file.parent.mkdir(parents=True, exist_ok=True)
        cooldown_file.write_text(f"{now:.3f}", encoding="utf-8")
    except OSError:
        pass
    return now
