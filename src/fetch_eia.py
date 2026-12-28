"""Fetch Brent (RBRTE) and WTI (WTICO) daily spot prices from the EIA API v2.

Requires a free API key: https://www.eia.gov/opendata/
Set it in .env as EIA_API_KEY=... (see .env.example).

Output: data/raw/eia_crude_daily.csv  (date, series, value)
"""
import os
import time
from pathlib import Path

import pandas as pd
import requests

from security import atomic_write_csv, safe_get

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "eia_crude_daily.csv"
BASE = "https://api.eia.gov/v2/petroleum/pri/spt/data/"

# EIA series codes. RBRTE = Brent spot (primary MOPS proxy).
# WTI Cushing spot exists in this route but the facet code varies; add it back
# once verified (candidate codes: WTICO, WTI, RWTC).
SERIES: dict[str, str] = {"RBRTE": "brent_usd_bbl"}


def load_key() -> str:
    """Load EIA_API_KEY from environment or local .env file without logging it."""
    key = os.environ.get("EIA_API_KEY", "").strip()
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped.startswith("EIA_API_KEY="):
                key = stripped.split("=", 1)[1].strip().strip("'\"")
                break
    if not key or key == "your_key_here":
        print(
            "EIA_API_KEY not set — skipping EIA fetch "
            "(Brent/WTI drivers will be stale). "
            "Set it in .env locally or Streamlit secrets on Cloud."
        )
        return ""
    return key


def fetch_series(key: str, code: str, name: str, start: str = "2022-01-01") -> pd.DataFrame:
    """Fetch a daily crude spot series from EIA API v2 without leaking `key`."""
    rows: list[dict] = []
    offset = 0
    while True:
        params: dict[str, object] = {
            "api_key": key,
            "frequency": "daily",
            "data[0]": "value",
            "facets[series][]": code,
            "start": start,
            "length": 5000,
            "offset": offset,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
        }
        data = None
        for attempt in range(4):
            try:
                r = safe_get(
                    BASE,
                    params=params,
                    timeout=90,
                    headers={"User-Agent": requests.utils.default_user_agent()},
                    allowed_hosts=("api.eia.gov",),
                    allow_http=False,
                    allow_redirects=False,
                    redact_query_in_errors=True,
                )
                # do NOT call raise_for_status(): exception message embeds
                # the full URL including ?api_key=... which would leak the key
                if r.status_code != 200:
                    raise RuntimeError(f"EIA HTTP {r.status_code} for {name}")
                payload = r.json()
                data = payload["response"]["data"]
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"EIA fetch failed for {name}: {type(exc).__name__}") from None
                time.sleep(2 * (attempt + 1))
        if not data:
            break
        rows.extend(data)
        if len(data) < 5000:
            break
        offset += 5000
        time.sleep(0.3)  # be polite to the API
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.rename(columns={"period": "date", "value": name})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df[["date", name]].dropna()


def main() -> None:
    key = load_key()
    if not key:
        return
    frames: list[pd.DataFrame] = []
    for code, name in SERIES.items():
        df = fetch_series(key, code, name)
        if not df.empty:
            print(f"{name}: {len(df)} rows, {df['date'].min().date()} -> {df['date'].max().date()}")
        frames.append(df)
        time.sleep(0.5)

    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        print("EIA returned no rows")
        return
    panel = non_empty[0]
    for f in non_empty[1:]:
        panel = panel.merge(f, on="date", how="outer")
    panel = panel.sort_values("date")
    atomic_write_csv(panel, OUT)
    print(f"Wrote {OUT} ({len(panel)} rows)")


if __name__ == "__main__":
    main()
