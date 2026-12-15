"""Scrape DOE weekly pump-price adjustment notices -> labels.

Source: https://doe.gov.ph/data-and-prices/liquid-fuels/retail-pump-prices/price-adjustments
The page lists weekly 'Prior Notice on Price Adjustments' PDFs. Each PDF states
the per-liter adjustment for gasoline, diesel, kerosene, etc. effective the
following week.

Strategy:
  1. Paginate the page (?page=N) collecting PDF links + anchor text.
  2. Parse the effective date range out of the anchor text.
  3. Download each PDF, extract text (pypdf), and regex the adjustment values.
  4. Emit data/raw/doe_adjustments.csv (date, fuel, delta_php_l)
     and data/raw/doe_notices/<file>.txt for anything the parser misses.

NOTE: DOE PDF table layouts vary over time. Rows that fail to parse are kept in
the raw-text dump so nothing is silently lost — inspect and extend the regexes
if coverage gaps appear.
"""
import re
import time
import urllib.parse
from collections import Counter
from io import BytesIO
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from security import atomic_write_csv, safe_cache_path, safe_get, validate_public_url

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TXT_DIR = RAW / "doe_notices"
OUT_CSV = RAW / "doe_adjustments.csv"
PAGE = "https://doe.gov.ph/data-and-prices/liquid-fuels/retail-pump-prices/price-adjustments"
DOE_HOSTS = ("doe.gov.ph",)

MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    )
}

# Manually verified label corrections. Some DOE PDFs ("summary of prior
# notice" docs with staggered per-company multi-day tables, e.g. Sep-22 and
# Nov-10 2026) deterministically mis-parse — the positional delta extractor
# binds values to the wrong fuel columns. These rows are applied AFTER the
# scrape/merge/dedup on every run so automation can never clobber them.
# Values verified against DOE announcements and press reports.
# Format: (effective_date, fuel, delta_php_l, note)
OVERRIDES = [
    ("2026-09-22", "gasoline", 4.88,
     "mode across companies; verified vs DOE announcement + Rappler/Philstar"),
    ("2026-09-22", "diesel", 8.82,
     "6.47 belongs to kerosene, not diesel; verified vs DOE announcement"),
    ("2026-09-22", "kerosene", 6.47,
     "parser drops this row entirely; verified vs DOE announcement"),
    ("2026-11-10", "gasoline", -16.80,
     "parser binds diesel/kerosene values to gasoline; verified vs DOE PR + Rappler/PNA/GMA"),
    ("2026-11-10", "diesel", -4.10,
     "parser emits -3.70 (kerosene value); verified vs DOE PR"),
    ("2026-11-10", "kerosene", -3.70,
     "parser drops this row entirely; verified vs DOE PR"),
    # Dec-1 was announced as RANGES (gas -2.40..-3.90, diesel -1.60..-3.10,
    # kero -1.50..-3.00); companies implemented near the top. fuelprice.ph
    # city-weighted WoW changes are the measured actuals — better ground
    # truth than an arbitrary range bound.
    ("2026-12-01", "gasoline", -3.11, "fuelprice.ph measured WoW change (215 cities)"),
    ("2026-12-01", "diesel", -2.10, "fuelprice.ph measured WoW change (216 cities)"),
    ("2026-12-01", "kerosene", -2.89, "fuelprice.ph measured WoW change (34 cities)"),
]


def collect_pdf_links(max_pages: int = 40) -> list[tuple[str, str]]:
    """Return [(pdf_url, anchor_text)] across paginated listing pages."""
    seen: set[str] = set()
    links: list[tuple[str, str]] = []
    for p in range(1, max_pages + 1):
        url = PAGE if p == 1 else f"{PAGE}?page={p}"
        r = safe_get(url, timeout=60, allowed_hosts=DOE_HOSTS, allow_http=False)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "lxml")
        new = 0
        for a in soup.find_all("a", href=True):
            raw_href = a["href"]
            text = a.get_text(" ", strip=True)
            if ".pdf" not in raw_href.lower().split("?")[0]:
                continue
            resolved = urllib.parse.urljoin(url, raw_href)
            try:
                safe_url = validate_public_url(
                    resolved, allowed_hosts=DOE_HOSTS, allow_http=True, resolve_dns=False
                )
            except ValueError:
                continue
            if safe_url not in seen:
                seen.add(safe_url)
                links.append((safe_url, text))
                new += 1
        print(f"page {p}: {new} new PDF links (total {len(links)})")
        if new == 0:
            break
        time.sleep(0.5)
    return links


def _safe_name(url: str) -> str:
    """Filesystem-safe cache filename derived from a URL."""
    return safe_cache_path(TXT_DIR, url).name


def _effectivity(d: pd.Timestamp) -> pd.Timestamp:
    """DOE adjustments take effect Tuesday. Notices state a Mon-Sun coverage
    week ('for the week july 3-9') whose range START is Monday — bump a Monday
    start to the following Tuesday. Tuesday-and-later starts are unchanged."""
    return d + pd.Timedelta(days=1) if d.dayofweek == 0 else d


def parse_effective_date(*texts: str) -> pd.Timestamp | None:
    """Extract the adjustment effective date.

    Prefers the notice body's 'For the week <Mon> <d>-<Mon> <d>, <yyyy>' line
    (always has a year, handles cross-month ranges like 'Sep 29-October 5'),
    then falls back to the anchor text patterns.
    """
    body = " ".join(texts).lower()
    # 'for the week september 29-october 5, 2026' / 'august 11-17, 2026'
    m = re.search(
        r"for the week\s+([a-z]+)\.?\s+(\d{1,2})\s*[-–]\s*(?:([a-z]+)\.?\s+)?(\d{1,2}),?\s+(\d{4})",
        body,
    )
    if m:
        mon1, d1, _mon2, _d2, yr = m.groups()
        try:
            month = MONTHS[mon1[:3]]
            # effective date = the Tuesday inside the stated week
            return _effectivity(pd.Timestamp(int(yr), month, int(d1)))
        except (KeyError, ValueError):
            pass

    # anchor-text fallbacks (require a 4-digit year)
    pats = [
        r"(?:as of\s+)?([a-z]{3,9})\.?\s+(\d{1,2})\s*[-–]\s*(\d{1,2}),?\s+(\d{4})",
        r"(\d{1,2})\s*[-–]\s*(\d{1,2})\s+([a-z]{3,9})\.?\s+(\d{4})",
        r"([a-z]{3,9})\.?\s+(\d{1,2})\s*[-–]\s*(\d{1,2})\s+(\d{4})",
        r"(\d{4})\s+([a-z]{3,9})\.?\s+(\d{1,2})\s*[-–]\s*(?:([a-z]{3,9})\.?\s+)?(\d{1,2})",
    ]
    for pat in pats:
        m = re.search(pat, body)
        if not m:
            continue
        g = m.groups()
        try:
            if g[0].isdigit() and len(g[0]) == 4:  # year-first
                yr, mon, d1 = int(g[0]), MONTHS[g[1][:3]], int(g[2])
            elif g[0].isdigit():  # day-first
                d1, d2, mon, yr = int(g[0]), int(g[1]), MONTHS[g[2][:3]], int(g[3])
            else:  # month-first
                mon, d1, d2, yr = MONTHS[g[0][:3]], int(g[1]), int(g[2]), int(g[3])
            return _effectivity(pd.Timestamp(yr, mon, d1))
        except (KeyError, ValueError, IndexError):
            continue
    return None


POSITIONAL_PRODUCTS = ["gasoline", "diesel", "kerosene", "auto_lpg", "lpg"]


def extract_deltas(pdf_text: str) -> dict[str, float]:
    """Pull per-fuel peso-per-liter adjustments out of notice text.

    DOE notice PDFs have a 'Gasoline Diesel Kerosene' header followed by one
    row per oil company; each row ends with the deltas in that column order.
    pypdf flattens each row to a single line like:
      'Shell 9:24 AM August 10 6:00 AM August 11 -4.70 -4.30 -4.90'
    We take the decimals on each AM/PM line as positional product deltas and
    return the per-position mode across all company rows (robust to the odd
    company that adjusts differently or misses a product).
    """
    from collections import Counter

    rows: list[list[float]] = []
    for line in pdf_text.splitlines():
        if "AM" not in line and "PM" not in line:
            continue
        nums = [float(n) for n in re.findall(r"[+-]?\d+\.\d{1,2}", line)]
        # keep plausible centavo adjustments only
        nums = [n for n in nums if -8 < n < 8]
        if nums:
            rows.append(nums)
    if not rows:
        return extract_deltas_prose(pdf_text)

    deltas: dict[str, float] = {}
    max_len = max(len(r) for r in rows)
    for pos in range(min(max_len, len(POSITIONAL_PRODUCTS))):
        vals = [r[pos] for r in rows if len(r) > pos]
        if vals:
            deltas[POSITIONAL_PRODUCTS[pos]] = Counter(vals).most_common(1)[0][0]
    if deltas:
        return deltas
    return extract_deltas_prose(pdf_text)


def extract_deltas_prose(pdf_text: str) -> dict[str, float]:
    """Older DOE notices (pre-table-format) state adjustments in prose:

        (P0.75) for gasoline
        (P2.80)/lit for diesel
        (P2.10)/lit for kerosene

    Parenthesised P-values are negative (rollbacks); bare P-values positive.
    Multiple oil companies repeat the same numbers -> take the per-fuel mode.
    """
    from collections import Counter

    found: dict[str, list[float]] = {"gasoline": [], "diesel": [], "kerosene": []}
    pat = re.compile(
        r"(\(P\d+\.\d+\)|P\d+\.\d+)\s*(?:/lit)?\s*for\s+(gasoline|diesel|kerosene)",
        re.IGNORECASE,
    )
    for m in pat.finditer(pdf_text):
        raw, fuel = m.group(1), m.group(2).lower()
        val = float(re.search(r"\d+\.\d+", raw).group())
        if raw.startswith("("):
            val = -val
        found[fuel].append(val)
    return {
        fuel: Counter(vals).most_common(1)[0][0]
        for fuel, vals in found.items()
        if vals
    }


def main() -> None:
    from pypdf import PdfReader
    from io import BytesIO

    RAW.mkdir(parents=True, exist_ok=True)
    TXT_DIR.mkdir(exist_ok=True)
    links = collect_pdf_links()
    rows = []

    for url, text in links:
        txt_path = safe_cache_path(TXT_DIR, url, suffix=".txt")
        name = _safe_name(url)
        try:
            if txt_path.exists():  # cache: don't re-download PDFs
                pdf_text = txt_path.read_text(encoding="utf-8")
            else:
                resp = safe_get(
                    url,
                    timeout=60,
                    allowed_hosts=DOE_HOSTS,
                    allow_http=True,
                    max_bytes=20 * 1024 * 1024,
                )
                resp.raise_for_status()
                reader = PdfReader(BytesIO(resp.content))
                pdf_text = "\n".join((p.extract_text() or "") for p in reader.pages)
                txt_path.write_text(pdf_text, encoding="utf-8")
        except Exception as e:  # noqa: BLE001 - log and keep going
            print(f"  ! PDF failed {name}: {type(e).__name__}: {e}")
            continue
        eff = parse_effective_date(pdf_text, text)
        deltas = extract_deltas(pdf_text)
        for fuel, delta in deltas.items():
            rows.append({"effective_date": eff, "fuel": fuel, "delta_php_l": delta, "source_pdf": name})
        if not deltas:
            print(f"  ? no deltas parsed: {name} ({text[:60]})")
        time.sleep(0.3)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["effective_date"] = pd.to_datetime(df["effective_date"])
        df = df.dropna(subset=["effective_date"])
        # merge with existing labels — this script only owns the rows it just
        # scraped; wayback/news/cms rows must survive re-runs
        if OUT_CSV.exists():
            old = pd.read_csv(OUT_CSV, parse_dates=["effective_date"])
            old = old[~old["source_pdf"].astype(str).isin(set(df["source_pdf"]))]
            df = pd.concat([old, df])
        df = (df.drop_duplicates(subset=["effective_date", "fuel"], keep="last")
                .sort_values(["effective_date", "fuel"]))
        # apply verified overrides last — they beat every scraped row
        for eff, fuel, delta, note in OVERRIDES:
            eff_ts = pd.Timestamp(eff)
            df = df[~((df["effective_date"] == eff_ts) & (df["fuel"] == fuel))]
            df = pd.concat([df, pd.DataFrame([{
                "effective_date": eff_ts, "fuel": fuel,
                "delta_php_l": delta, "source_pdf": f"manual:{note[:80]}",
            }])], ignore_index=True)
        df = df.sort_values(["effective_date", "fuel"]).reset_index(drop=True)
        atomic_write_csv(df, OUT_CSV, sanitize=True)
        print(f"Wrote {OUT_CSV}: {len(df)} rows, {df['effective_date'].nunique()} weeks")
    else:
        print("No deltas extracted — check data/raw/doe_notices/ and refine extract_deltas().")


if __name__ == "__main__":
    main()
