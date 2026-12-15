"""Fetch GasWatch PH data — its own source, separate from market estimates.

gaswatchph.com is a community fuel-price tracker. Its js/data.js carries:

  - PRICE_HISTORY: weekly station-weighted Metro Manila average pump prices
    (dieselAvg / unleadedAvg) plus per-brand prices, ~12 weeks, updated
    every Tuesday -> data/raw/gaswatch_prices.csv (long format, our own
    'gaswatch' dataset — actual price LEVELS, not forecasts)
  - ADVISORIES: DOE adjustment announcements -> fed through
    fetch_market.extract_labels/write_labels as newswk:gaswatchph rows
    (official DOE rows still win on conflict via build_panel)

Usage:  .venv312/Scripts/python.exe src/fetch_gaswatch.py
"""
from __future__ import annotations

import json
import re
import sys
import urllib.parse
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fetch_market import extract_labels, write_labels  # noqa: E402
from security import atomic_write_csv, safe_get, validate_public_url  # noqa: E402

BASE = "https://gaswatchph.com"
OUT = ROOT / "data" / "raw" / "gaswatch_prices.csv"


def _get(url: str, timeout: int = 30) -> str:
    r = safe_get(
        url,
        timeout=timeout,
        allowed_hosts=("gaswatchph.com",),
        allow_http=False,
        max_bytes=5 * 1024 * 1024,
    )
    r.raise_for_status()
    return r.text


def fetch_data_js() -> str | None:
    """The data.js URL carries a ?v= cache-buster — resolve it from the
    homepage so we always get the current file."""
    try:
        home = _get(BASE + "/")
        m = re.search(r'src=["\']([^"\']*js/data\.js[^"\']*)', home)
        candidate = urllib.parse.urljoin(BASE + "/", m.group(1)) if m else BASE + "/js/data.js"
        url = validate_public_url(
            candidate, allowed_hosts=("gaswatchph.com",), allow_http=False
        )
        return _get(url)
    except Exception as e:
        print(f"gaswatch fetch failed: {type(e).__name__}: {e}")
        return None


def parse_price_history(text: str) -> list[dict]:
    """PRICE_HISTORY is a JS literal (unquoted keys) — chunk each entry by
    its `week:` marker, then regex the fields we need."""
    m = re.search(r"const PRICE_HISTORY\s*=\s*\[(.*)\n\];", text, re.S)
    if not m:
        return []
    body = m.group(1)
    marks = [mm.start() for mm in re.finditer(r'week:\s*"(\d{4}-\d{2}-\d{2})"', body)]
    rows = []
    for i, pos in enumerate(marks):
        end = marks[i + 1] if i + 1 < len(marks) else len(body)
        chunk = body[pos:end]
        week = re.search(r'week:\s*"(\d{4}-\d{2}-\d{2})"', chunk).group(1)

        def _avg(field: str):
            mm = re.search(field + r":\s*([\d.]+)", chunk)
            return float(mm.group(1)) if mm else None

        diesel_avg, unleaded_avg = _avg("dieselAvg"), _avg("unleadedAvg")
        if diesel_avg is not None:
            rows.append({"week": week, "scope": "metro_avg", "brand": "",
                         "fuel": "diesel", "price_php_l": diesel_avg})
        if unleaded_avg is not None:
            rows.append({"week": week, "scope": "metro_avg", "brand": "",
                         "fuel": "unleaded", "price_php_l": unleaded_avg})
        # per-brand objects are the only `{...}` groups inside an entry
        for bm in re.finditer(r"(\w+):\s*\{([^{}]*)\}", chunk):
            brand, inner = bm.group(1), bm.group(2)
            for fuel, val in (("diesel", re.search(r"diesel:\s*([\d.]+)", inner)),
                              ("unleaded", re.search(r"unleaded:\s*([\d.]+)", inner))):
                if val:
                    rows.append({"week": week, "scope": "brand", "brand": brand,
                                 "fuel": fuel, "price_php_l": float(val.group(1))})
    return rows


def parse_advisories(text: str) -> list[dict]:
    """ADVISORIES entries -> {date, title, body} for extract_labels."""
    m = re.search(r"const ADVISORIES\s*=\s*\[(.*?)\n\];", text, re.S)
    if not m:
        return []
    out = []
    for am in re.finditer(
            r'date:\s*"(\d{4}-\d{2}-\d{2})"(.*?)title:\s*"((?:[^"\\]|\\.)*)"'
            r'(.*?)body:\s*"((?:[^"\\]|\\.)*)"', m.group(1), re.S):
        date, _, title, _, body = am.groups()
        try:
            title = json.loads(f'"{title}"')
            body = json.loads(f'"{body}"')
        except Exception:
            pass
        out.append({"date": date, "title": title, "body": body})
    return out


def last_updated(text: str) -> str:
    m = re.search(r'LAST_UPDATED\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else ""


def main() -> int:
    text = fetch_data_js()
    if not text:
        return 1
    print(f"data.js fetched ({len(text)} bytes), "
          f"last updated: {last_updated(text) or '?'}")

    rows = parse_price_history(text)
    if not rows:
        print("no PRICE_HISTORY entries parsed")
        return 1
    new = pd.DataFrame(rows)
    new["source"] = "gaswatchph"
    new["last_updated"] = last_updated(text)
    cols = ["week", "scope", "brand", "fuel", "price_php_l",
            "source", "last_updated"]
    if OUT.exists():
        old = pd.read_csv(OUT)
        merged = pd.concat([old, new[cols]], ignore_index=True)
        # brand reads back as NaN from CSV but '' in fresh rows — normalize
        # or metro_avg rows duplicate every run
        merged["brand"] = merged["brand"].fillna("")
        merged = (merged.drop_duplicates(
            subset=["week", "scope", "brand", "fuel"], keep="last")
            .sort_values(["week", "scope", "brand", "fuel"])
            .reset_index(drop=True))
    else:
        merged = new[cols]
    atomic_write_csv(merged, OUT, sanitize=True)
    weeks = sorted(new["week"].unique())
    print(f"wrote {OUT}: {len(merged)} rows, weeks {weeks[0]}..{weeks[-1]}")

    # advisories -> newswk:gaswatchph label rows (official DOE still wins)
    cands = []
    for adv in parse_advisories(text):
        pub = pd.Timestamp(adv["date"])
        for lr in extract_labels(adv["body"], adv["title"], pub):
            lr["source"] = "gaswatchph"
            cands.append(lr)
        if cands:
            print(f"  advisory {adv['date']}: {adv['title'][:60]}")
    n = write_labels(cands) if cands else 0
    if n:
        print(f"wrote {n} gaswatch-reported label rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
