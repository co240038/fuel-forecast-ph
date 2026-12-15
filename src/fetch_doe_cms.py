"""Fetch DOE 'Summary of Prior Notice on Price Adjustments' PDFs from the
Liferay CMS (prod-cms.doe.gov.ph) — official weekly fuel-adjustment tables
that cover periods the live price-adjustments page and Wayback don't.

Slug families observed:
  website-posting-<m>-<d>-<yy>itmsfuel-pdf        (effective Tuesday)
  website-posting-itmsfuel-<month>-<d1>-<d2>-pdf  (Mon-Sun week range)
  website-posting-itmsfuel-<mon1>-<d1>-<mon2>-<d2>-pdf  (cross-month)

Downloads PDFs into data/raw/doe_pdf_cache/, extracts text into
data/raw/doe_notices_cms/, parses with fetch_doe.extract_deltas /
parse_effective_date, and merges into data/raw/doe_adjustments.csv.
Resumable via the .txt cache.

Usage:  .venv312/Scripts/python.exe src/fetch_doe_cms.py [start] [end]
        defaults: every Tuesday 2025-01-07 .. today
"""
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
PDF_CACHE = RAW / "doe_pdf_cache"
TXT_DIR = RAW / "doe_notices_cms"
OUT_CSV = RAW / "doe_adjustments.csv"
BASE = "https://prod-cms.doe.gov.ph/documents/d/guest/"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_doe import extract_deltas, parse_effective_date  # noqa: E402
from security import atomic_write_csv, safe_cache_path, safe_get  # noqa: E402

MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]
SLEEP = 1.2


def candidate_slugs(tue: pd.Timestamp) -> list[str]:
    """Slug guesses for the adjustment effective on Tuesday `tue`."""
    mon, day, yr = tue.month, tue.day, tue.year
    yy = f"{yr % 100:02d}"
    out = [f"website-posting-{mon}-{day}-{yy}itmsfuel-pdf"]
    # Mon-Sun range containing the Tuesday
    mon_d = tue - pd.Timedelta(days=1)
    sun_d = tue + pd.Timedelta(days=5)
    if mon_d.month == sun_d.month:
        out.append(f"website-posting-itmsfuel-{MONTHS[mon_d.month-1]}-{mon_d.day}-{sun_d.day}-pdf")
    else:
        out.append(
            f"website-posting-itmsfuel-{MONTHS[mon_d.month-1]}-{mon_d.day}-"
            f"{MONTHS[sun_d.month-1]}-{sun_d.day}-pdf")
    # also try the 'as of <date>' style seen in search results
    out.append(f"website-posting-itmsfuel-{MONTHS[mon-1]}-{day}-{yy}-pdf")
    return out


def fetch_pdf(slug: str) -> bytes | None:
    url = BASE + urllib.parse.quote(slug)
    try:
        r = safe_get(
            url,
            timeout=60,
            allowed_hosts=("prod-cms.doe.gov.ph", "doe.gov.ph"),
            allow_http=False,
            max_bytes=20 * 1024 * 1024,
        )
    except (requests.RequestException, ValueError):
        return None
    if r.status_code == 200 and r.content[:4] == b"%PDF":
        return r.content
    return None


def pdf_to_text(content: bytes) -> str:
    from pypdf import PdfReader

    return "\n".join((p.extract_text() or "") for p in PdfReader(BytesIO(content)).pages)


_CMS_PAIR = re.compile(
    r"(?P<paren>\()?\s*P?\s*(?P<amt>-?\d+\.\d{1,2})\s*\)?\s*/\s*lit\s+for\s+"
    r"(?P<fuel>gasoline|diesel|kerosene)",
    re.IGNORECASE,
)


def extract_deltas_cms(text: str) -> dict[str, float]:
    """CMS 'Prior Notice' tables repeat 'P<x>/lit for <fuel>' per company row.
    Take the per-fuel mode (companies occasionally differ). Sign: explicit
    minus in the PDF wins; otherwise use doc-level direction words."""
    from collections import Counter

    vals: dict[str, list[float]] = {"gasoline": [], "diesel": [], "kerosene": []}
    for m in _CMS_PAIR.finditer(text):
        v = float(m.group("amt"))
        if m.group("paren"):  # '(P0.70)/lit' = rollback in DOE convention
            v = -abs(v)
        vals[m.group("fuel").lower()].append(v)
    if not any(vals.values()):
        return {}
    low = text.lower()
    doc_sign = 0
    if re.search(r"rollback|decrease|reduction|lower", low):
        doc_sign = -1
    elif re.search(r"increase|hike|adjustment", low):
        doc_sign = 1
    out = {}
    for fuel, vs in vals.items():
        if not vs:
            continue
        mode = Counter(vs).most_common(1)[0][0]
        # explicit negative amounts keep their sign; positive magnitudes get
        # the doc-level direction (these summaries rarely print '-P0.60')
        out[fuel] = mode if mode < 0 else abs(mode) * (doc_sign or 1)
    return out


def effective_date_cms(text: str, fallback: pd.Timestamp) -> pd.Timestamp:
    """Each company row lists '<received time>, <Mon> <d>' then
    '<effectivity time>, <Mon> <d>' — the SECOND date of each pair is the
    effectivity. Companies file days late, so a plain max() over all dates
    picks up received dates and lands the label a week late. Take the mode
    of pair-second dates; fall back to the mode of all dates."""
    from collections import Counter

    MONTHS3 = {m[:3]: i + 1 for i, m in enumerate(MONTHS)}
    year_m = re.search(r"\b(20\d\d)\b", text)
    year = int(year_m.group(1)) if year_m else fallback.year

    def _ts(mon3: str, day: str) -> pd.Timestamp | None:
        mon = MONTHS3.get(mon3.lower()[:3])
        if mon is None:
            return None
        try:
            return pd.Timestamp(year, mon, int(day))
        except ValueError:
            return None

    pair = re.compile(
        r"\d{1,2}:\d{2}\s*[AP]M\.?\s*,?\s+([a-z]{3,9})\.?\s+(\d{1,2})"
        r"\s*,?\s*\d{1,2}:\d{2}\s*[AP]M\.?\s*,?\s+([a-z]{3,9})\.?\s+(\d{1,2})",
        re.I,
    )
    eff = [t for m in pair.finditer(text)
           if (t := _ts(m.group(3), m.group(4))) is not None]
    if eff:
        return Counter(eff).most_common(1)[0][0]

    dates = [t for m in re.finditer(
        r"\d{1,2}:\d{2}\s*[AP]M\.?\s*,?\s+([a-z]{3,9})\.?\s+(\d{1,2})", text, re.I)
        if (t := _ts(m.group(1), m.group(2))) is not None]
    if dates:
        return Counter(dates).most_common(1)[0][0]
    return fallback


_FLOATS = r"(-?\d+\.\d+)"
_WEEK_RANGE = re.compile(
    r"itmsfuel-([a-z]+)-(\d{1,2})-(?:([a-z]+)-(\d{1,2})|(?:(\d{1,2})))-pdf"
)
_MON3 = {m[:3]: i + 1 for i, m in enumerate(MONTHS)}


def week_tuesday_from_name(name: str) -> pd.Timestamp | None:
    """'website-posting-itmsfuel-april-21-27-pdf' -> Tue 2026-04-21.
    Doc weeks run Tuesday..Monday; the first date is the effective Tuesday."""
    m = _WEEK_RANGE.search(name)
    if not m:
        return None
    mon = _MON3.get(m.group(1)[:3])
    if mon is None:
        return None
    # year: infer from file context — all crisis docs are 2026; caller may
    # override. Use 2026 if month/day plausible else None.
    try:
        return pd.Timestamp(2026, mon, int(m.group(2)))
    except ValueError:
        return None


def _nums(line: str) -> list[float]:
    return [float(x) for x in re.findall(_FLOATS, line)]


def extract_deltas_cms_week(text: str, tue: pd.Timestamp) -> dict[str, float]:
    """Parse 'Summary of Prior Notice ... for the week <Tue>-<Mon>' docs.

    Two extraction layouts appear:
      A) staggered daily rows (time/date/effectivity/values) ending in a
         standalone TOTAL triple per company -> median of totals.
      B) inline rows 'Caltex 4:32 PM April 19 6:00 AM April 21 -3.41 -24.94'
         -> keep rows whose LAST date == the week's Tuesday.
    Values are signed (negative = rollback). 2-number rows = gasoline+diesel
    (kerosene dropped); 3-number = gasoline+diesel+kerosene.
    """
    candidates: list[tuple[float, float, float | None]] = []
    lines = [l.strip() for l in text.splitlines() if l.strip()]

    # --- layout B: inline company rows containing a date == Tuesday -------
    for l in lines:
        if not re.search(r"[A-Za-z]", l):
            continue
        if not re.search(_FLOATS, l):
            continue
        # last 'Month D' date on the line is the effectivity
        dates = re.findall(r"([A-Za-z]+)\.?\s+(\d{1,2})\b", l)
        if not dates:
            continue
        last_mon, last_day = dates[-1]
        if _MON3.get(last_mon[:3].lower()) != tue.month or int(last_day) != tue.day:
            continue
        nums = _nums(l)
        if len(nums) < 2:
            continue
        # trailing 2-3 floats are the adjustments; earlier floats are times
        # like '6.01'? times are H:MM so won't match \d+\.\d+ — safe.
        vals = nums[-3:] if len(nums) >= 3 else nums[-2:]
        g = vals[0]
        d = vals[1]
        k = vals[2] if len(vals) == 3 else None
        candidates.append((g, d, k))

    # --- layout A: standalone TOTAL triples (values line after values) -----
    # Only used when the doc has NO inline company rows — in mixed docs the
    # daily-section pairs get misread as totals.
    if not candidates:
        prev_values = False
        for l in lines:
            is_vals = bool(re.fullmatch(r"-?[\d.\s]+", l)) and 2 <= len(_nums(l)) <= 3
            named_vals = bool(
                re.search(r"[A-Za-z]", l)
                and re.search(rf"{_FLOATS}\s+{_FLOATS}(\s+{_FLOATS})?\s*$", l)
                and not re.search(r"\d{1,2}:\d{2}", l)  # not a time row
            )
            if is_vals and prev_values:
                nums = _nums(l)
                vals = nums[-3:] if len(nums) >= 3 else nums[-2:]
                candidates.append((vals[0], vals[1], vals[2] if len(vals) == 3 else None))
            if named_vals:
                nums = _nums(l)
                vals = nums[-3:] if len(nums) >= 3 else nums[-2:]
                candidates.append((vals[0], vals[1], vals[2] if len(vals) == 3 else None))
            prev_values = is_vals or named_vals

    if not candidates:
        return {}
    from collections import Counter

    out = {}
    for idx, fuel in enumerate(("gasoline", "diesel", "kerosene")):
        vs = [c[idx] for c in candidates if c[idx] is not None]
        if vs:
            out[fuel] = Counter(round(v, 2) for v in vs).most_common(1)[0][0]
    return out


def main() -> None:
    start = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp("2025-01-07")
    end = pd.Timestamp(sys.argv[2]) if len(sys.argv) > 2 else pd.Timestamp.today().normalize()
    PDF_CACHE.mkdir(parents=True, exist_ok=True)
    TXT_DIR.mkdir(parents=True, exist_ok=True)

    rows, found = [], 0
    tue = start
    while tue <= end:
        if tue.weekday() != 1:  # Tuesdays only
            tue += pd.Timedelta(days=1)
            continue
        hit = None
        for slug in candidate_slugs(tue):
            pdf_path = safe_cache_path(PDF_CACHE, slug + ".pdf")
            txt_path = safe_cache_path(TXT_DIR, slug + ".txt")
            if txt_path.exists():
                hit = (slug, txt_path.read_text(encoding="utf-8"))
                break
            if not pdf_path.exists():
                content = fetch_pdf(slug)
                time.sleep(SLEEP)
                if content is None:
                    continue
                pdf_path.write_bytes(content)
            else:
                content = pdf_path.read_bytes()
            try:
                text = pdf_to_text(content)
            except Exception as e:  # noqa: BLE001
                print(f"    parse failed {slug}: {e}")
                break
            txt_path.write_text(text, encoding="utf-8")
            hit = (slug, text)
            break
        if hit:
            slug, text = hit
            eff = effective_date_cms(text, tue)
            deltas = extract_deltas_cms(text)
            if deltas:
                found += 1
                for fuel, delta in deltas.items():
                    rows.append({"effective_date": pd.Timestamp(eff), "fuel": fuel,
                                 "delta_php_l": delta, "source_pdf": "cms:" + slug})
                print(f"  + {pd.Timestamp(eff).date()} {slug[:60]} -> {deltas}")
            else:
                print(f"  ? {slug[:60]} no deltas parsed")
        tue += pd.Timedelta(days=7)

    # --- pass 2: weekly 'for the week <Tue>-<Mon>' summary docs -----------
    # These cover the Mar–Jul 2026 crisis period with official per-company
    # totals (staggered daily adjustments summed per company).
    week_rows = []
    for txt in sorted(TXT_DIR.glob("*itmsfuel-*-pdf.txt")):
        tue = week_tuesday_from_name(txt.name)
        if tue is None:
            continue
        text = txt.read_text(encoding="utf-8")
        deltas = extract_deltas_cms_week(text, tue)
        if not deltas:
            print(f"  ? week doc no deltas: {txt.name}")
            continue
        for fuel, delta in deltas.items():
            week_rows.append({"effective_date": tue, "fuel": fuel,
                              "delta_php_l": delta, "source_pdf": "cmsweek:" + txt.name})
        print(f"  + week {tue.date()} {txt.name[:55]} -> {deltas}")
    if week_rows:
        rows.extend(week_rows)

    if rows:
        new = pd.DataFrame(rows)
        if OUT_CSV.exists():
            old = pd.read_csv(OUT_CSV, parse_dates=["effective_date"])
            merged = pd.concat([old, new]).drop_duplicates(
                subset=["effective_date", "fuel"], keep="first")
        else:
            merged = new
        merged = merged.sort_values(["effective_date", "fuel"])
        atomic_write_csv(merged, OUT_CSV, sanitize=True)
        print(f"\nmerged -> {OUT_CSV}: {len(merged)} rows, "
              f"{merged['effective_date'].nunique()} weeks")
    print(f"done: {found} weeks filled from CMS")


if __name__ == "__main__":
    main()
