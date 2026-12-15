"""Backfill DOE weekly price-adjustment labels from the Wayback Machine.

The live DOE site only exposes ~15 recent notice PDFs. The pre-2024 site
published them at predictable URLs:
    doe.gov.ph/sites/default/files/pdf/price_watch/priceadj_fuels_YYYY-<mon>-<d>.pdf

`data/raw/doe_wayback_index.json` holds {ts, url} pairs enumerated from the
Wayback CDX API (~177 candidate PDFs, 2022 -> Mar 2025, ~150 unique weeks).

This script downloads each archived PDF VERY politely (long sleeps, heavy
backoff on HTTP 429), extracts text, and reuses fetch_doe.extract_deltas /
parse_effective_date. Output merges into data/raw/doe_adjustments.csv.

 resumable: already-fetched PDFs are cached under data/raw/doe_pdf_cache/.

Usage:  .venv312/Scripts/python.exe src/fetch_doe_wayback.py
"""
import json
import re
import sys
import time
import urllib.parse
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INDEX = RAW / "doe_wayback_index.json"
PDF_CACHE = RAW / "doe_pdf_cache"
TXT_DIR = RAW / "doe_notices_wb"
OUT_CSV = RAW / "doe_adjustments.csv"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_doe import extract_deltas, parse_effective_date  # noqa: E402
from security import atomic_write_csv, safe_cache_path, safe_get, validate_public_url  # noqa: E402

SLEEP_BETWEEN = 25          # seconds between Wayback requests
MAX_429_RETRIES = 8
BASE_BACKOFF = 90           # seconds; doubles each retry


def wayback_url(ts: str, orig: str) -> str:
    if not re.fullmatch(r"\d{1,14}", str(ts)):
        raise ValueError(f"Invalid Wayback timestamp: {ts!r}")
    safe_orig = validate_public_url(orig, allow_http=True, resolve_dns=False)
    return f"https://web.archive.org/web/{ts}id_/{safe_orig}"


def fetch_pdf(entry: dict) -> bytes | None:
    try:
        url = wayback_url(entry["ts"], entry["url"])
    except (KeyError, ValueError):
        return None
    for attempt in range(MAX_429_RETRIES + 1):
        try:
            r = safe_get(
                url,
                timeout=120,
                headers={"User-Agent": "Mozilla/5.0 (portfolio research)"},
                allowed_hosts=("web.archive.org",),
                allow_http=False,
                max_bytes=25 * 1024 * 1024,
            )
        except (requests.RequestException, ValueError):
            time.sleep(BASE_BACKOFF)
            continue
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            return r.content
        if r.status_code == 429 or r.status_code >= 500:
            wait = BASE_BACKOFF * (2 ** min(attempt, 4))
            print(f"    HTTP {r.status_code}; backing off {wait}s")
            time.sleep(wait)
            continue
        print(f"    HTTP {r.status_code} for {entry['url'].split('/')[-1]}")
        return None
    return None


def pdf_to_text(content: bytes) -> str:
    from pypdf import PdfReader

    return "\n".join((p.extract_text() or "") for p in PdfReader(BytesIO(content)).pages)


MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def date_from_filename(name: str) -> tuple[pd.Timestamp | None, bool]:
    """Return (date, is_range) from names like priceadj_fuels_2023-jan-10.pdf
    or priceadj_fuels_2018_april_02-03.pdf. Range -> second day is usually the
    effectivity, but we flag it so the caller can prefer the body date."""
    fn = urllib.parse.unquote(name).lower()
    m = re.search(r"(20\d\d)[-_]([a-z]{3,9})[-_]?(\d{1,2})(?:[-_](\d{1,2}))?", fn)
    if not m:
        return None, False
    yr, mon, d1, d2 = m.groups()
    month = MONTHS.get(mon[:3])
    if month is None:
        return None, False
    d1, d2 = int(d1), int(d2) if d2 else None
    # '_0'/'_01' dupe suffixes aren't day-ranges; a real range end is > start
    is_range = d2 is not None and d2 > d1
    day = d2 if is_range else d1
    if not (1 <= day <= 31):
        return None, False
    try:
        return pd.Timestamp(int(yr), month, day), is_range
    except ValueError:
        return None, False


def effectivity_from_body(pdf_text: str, year: int | None) -> pd.Timestamp | None:
    """Old-format PDFs repeat '... <Month> <d>  <time> <Month> <d>' per company;
    the second date is the effectivity. Take the first occurrence."""
    pat = re.compile(
        r"([a-z]{3,9})\.?\s+(\d{1,2}),?\s+\d{1,2}:\d{2}\s*[AP]M,?\s+"
        r"(?:\d{1,2}:\d{2}\s*[AP]M,?\s+)?([a-z]{3,9})\.?\s+(\d{1,2})",
        re.IGNORECASE,
    )
    for m in pat.finditer(pdf_text):
        mon = MONTHS.get(m.group(3)[:3].lower())
        if mon is None:
            continue
        yr = year
        if yr is None:
            ym = re.search(r"(20\d\d)", pdf_text[m.start():m.start() + 400])
            yr = int(ym.group(1)) if ym else None
        if yr:
            try:
                return pd.Timestamp(yr, mon, int(m.group(4)))
            except ValueError:
                continue
    return None


def resolve_effective_date(pdf_text: str, name: str) -> pd.Timestamp | None:
    fn_date, is_range = date_from_filename(name)
    body = parse_effective_date(pdf_text, name)
    if is_range:
        # prefer the body's explicit effectivity for ranged filenames
        be = effectivity_from_body(pdf_text, fn_date.year if fn_date is not None else None)
        return be or body or fn_date
    return body or fn_date


def cache_name(orig: str) -> str:
    return safe_cache_path(PDF_CACHE, orig).name


def main() -> None:
    if not INDEX.exists():
        sys.exit(f"missing {INDEX} — regenerate via CDX query first")
    index = json.loads(INDEX.read_text())
    PDF_CACHE.mkdir(parents=True, exist_ok=True)
    TXT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    ok = fail = skip = 0
    for i, entry in enumerate(index, 1):
        pdf_path = safe_cache_path(PDF_CACHE, entry["url"])
        txt_path = safe_cache_path(TXT_DIR, entry["url"], suffix=".txt")
        name = pdf_path.name

        if txt_path.exists():
            pdf_text = txt_path.read_text(encoding="utf-8")
            skip += 1
        else:
            if not pdf_path.exists():
                print(f"[{i}/{len(index)}] fetching {name} ...", flush=True)
                content = fetch_pdf(entry)
                if content is None:
                    fail += 1
                    continue
                pdf_path.write_bytes(content)
                time.sleep(SLEEP_BETWEEN)
            else:
                content = pdf_path.read_bytes()
            try:
                pdf_text = pdf_to_text(content)
            except Exception as e:  # noqa: BLE001
                print(f"    parse failed: {e}")
                fail += 1
                continue
            txt_path.write_text(pdf_text, encoding="utf-8")
            ok += 1

        eff = resolve_effective_date(pdf_text, name)
        deltas = extract_deltas(pdf_text)
        for fuel, delta in deltas.items():
            rows.append({
                "effective_date": eff,
                "fuel": fuel,
                "delta_php_l": delta,
                "source_pdf": "wayback:" + name,
            })
        if not deltas or eff is None:
            print(f"    ! no deltas/date: {name}")

    if rows:
        wb_df = pd.DataFrame(rows)
        wb_df["effective_date"] = pd.to_datetime(wb_df["effective_date"])
        wb_df = wb_df.dropna(subset=["effective_date"])

        if OUT_CSV.exists():
            live = pd.read_csv(OUT_CSV, parse_dates=["effective_date"])
            # live-site rows win on conflicts
            merged = pd.concat([wb_df, live]).drop_duplicates(
                subset=["effective_date", "fuel"], keep="last"
            )
        else:
            merged = wb_df
        merged = merged.sort_values(["effective_date", "fuel"])
        atomic_write_csv(merged, OUT_CSV, sanitize=True)
        print(f"\nWrote {OUT_CSV}: {len(merged)} rows, "
              f"{merged['effective_date'].nunique()} unique weeks "
              f"({merged['effective_date'].min().date()} -> {merged['effective_date'].max().date()})")

    print(f"done: {ok} fetched, {skip} cached, {fail} failed")


if __name__ == "__main__":
    main()
