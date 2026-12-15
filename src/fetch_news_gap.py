"""Bridge the DOE gap (Apr 2025 -> Aug 2026) using news-article labels.

DOE stopped publishing weekly adjustment PDFs around the site migration;
GMA News (and similar outlets) publish the same per-liter adjustments every
week in prose. This script:

  1. reads article URLs from data/raw/news_articles.csv (url, outlet)
  2. fetches each article, extracts the effective Tuesday + per-fuel deltas
  3. merges results into data/raw/doe_adjustments.csv
     (source_pdf = 'news:<outlet>:<url>')

Parser is best-effort and OUTLET-AGNOSTIC: it looks for sentences binding a
fuel name to a peso amount with hike/rollback context. Always eyeball
src/doe_notices_news/*.txt for misses before trusting coverage.
"""
import re
import sys
import time
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from security import atomic_write_csv, safe_cache_path, safe_get, url_cache_slug

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ARTICLES_CSV = RAW / "news_articles.csv"
TXT_DIR = RAW / "doe_notices_news"
OUT_CSV = RAW / "doe_adjustments.csv"

MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"])}

UP_WORDS = ("hike", "hiked", "hiking", "increase", "increased", "increasing", "raising",
            "raise", "raised", "go up", "going up", "rise", "risen", "climb", "jump")
DOWN_WORDS = ("rollback", "roll back", "rolled back", "rolling back", "lower", "lowering",
              "decrease", "decreased", "decreasing", "drop", "dropping", "cut", "ease",
              "reduce", "slash", "slashed", "dip", "fall", "fell", "retreat", "down")


def fetch_article(url: str) -> str:
    r = safe_get(
        url,
        timeout=60,
        headers={"User-Agent": "Mozilla/5.0 (portfolio research)"},
        allow_http=True,
        max_bytes=10 * 1024 * 1024,
    )
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    # prefer article body
    body = soup.find("article") or soup.find("main") or soup.body
    return body.get_text(" ", strip=True) if body else soup.get_text(" ", strip=True)


def effective_date(text: str) -> pd.Timestamp | None:
    """Find 'take effect ... Tuesday, April 22' (year often omitted in the
    effectivity clause; recover it from 'Published <Mon> <d>, <yyyy>' or any
    20xx in the article)."""
    # year: prefer 'Published ... 20xx', else first 20xx in text
    year = None
    pm = re.search(r"published[^.]*?(20\d\d)", text, re.IGNORECASE)
    if pm:
        year = int(pm.group(1))
    if year is None:
        ym = re.search(r"\b(20\d\d)\b", text)
        year = int(ym.group(1)) if ym else None
    if year is None:
        return None

    pats = [
        r"(?:take effect|effective|starting|start|implement|beginning|begin|set|scheduled)"
        r".{0,120}?"
        r"(?:tuesday|wednesday)[,.]?\s+([a-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?",
        r"(?:tuesday|wednesday)[,.]?\s+([a-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d\d)",
    ]
    for pat in pats:
        m = re.search(pat, text, re.IGNORECASE | re.DOTALL)
        if m:
            mon = MONTHS.get(m.group(1).lower()[:9])
            if mon:
                try:
                    return pd.Timestamp(year, mon, int(m.group(2)))
                except ValueError:
                    continue
    return None


# sentences that must NEVER contribute labels: forecasts, history, YTD totals
SKIP_TERMS = (
    "last week", "previous week", "year-to-date", "ytd", "net increase",
    "net decrease", "cumulative", "as of", "projected", "expected", "forecast",
    "estimate", "over p", "more or less", "will be expecting", "anticipated",
)


_UP_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in UP_WORDS) + r")\b")
_DOWN_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in DOWN_WORDS) + r")\b")


def _last_direction_before(text: str, pos: int) -> int | None:
    """Nearest hike/rollback verb before `pos` (word-boundary matched —
    'ease' must not match inside 'increase')."""
    prefix = text[:pos]
    ups = [m.end() for m in _UP_RE.finditer(prefix)]
    dns = [m.end() for m in _DOWN_RE.finditer(prefix)]
    if not ups and not dns:
        return None
    return 1 if (ups[-1] if ups else -1) > (dns[-1] if dns else -1) else -1


def extract_deltas_news(text: str) -> dict[str, float]:
    """Extract per-fuel weekly deltas from news prose.

    Anchors on '<fuel> ... by P<num>' bindings inside announcement sentences,
    sign from the nearest preceding direction verb. Skips forecast/history/
    YTD sentences entirely.
    """
    from collections import Counter

    # Work on the whole text, not naive sentence splits — news copy is full of
    # 'Inc.'/'a.m.' periods that break sentence tokenisation. For each
    # '<fuel> by P<num>' binding we inspect a local window instead.
    low = " " + text.lower() + " "
    found: dict[str, list[float]] = {"gasoline": [], "diesel": [], "kerosene": []}
    # variant A: '<fuel> ... by P<num>'  (sign from nearest preceding verb)
    # variant B: '<fuel> down/up P<num>' (per-company list format, e.g. GMA
    #   July-2025 tropical-cyclone roundup) — direction word is explicit.
    binds = []
    amt = r"(?:up\s+to|as\s+much\s+as|more\s+or\s+less)?\s*p?\s?(\d+\.\d{1,2})"
    for m in re.finditer(
        r"(gasoline|diesel|kerosene)\s+(?:of\s+)?(?:those\s+of\s+)?by\s+" + amt,
        low, re.IGNORECASE,
    ):
        binds.append((m.start(), m.end(), m.group(1), float(m.group(2)), None))
    for m in re.finditer(
        r"(gasoline|diesel|kerosene)\s+(down|up)\s+p?\s?(\d+\.\d{1,2})",
        low, re.IGNORECASE,
    ):
        sign = -1 if m.group(2) == "down" else 1
        binds.append((m.start(), m.end(), m.group(1), float(m.group(3)), sign))
    # variant C: 'gasoline prices ... will decrease by P3.01' — up to 80 chars
    # between fuel name and 'by <amt>' (skips YTD/history via SKIP_TERMS ctx)
    for m in re.finditer(
        r"(gasoline|diesel|kerosene)\b[^.\n]{0,80}?\b(?:by|of)\s+" + amt,
        low, re.IGNORECASE,
    ):
        binds.append((m.start(), m.end(), m.group(1), float(m.group(2)), None))
    # variant D: list format 'Gasoline: - P4.43 per liter' / 'Diesel: + P18.80'
    for m in re.finditer(
        r"(gasoline|diesel|kerosene)\s*:\s*([+\-\u2013\u2014]?)\s*p?\s?(\d+\.\d{1,2})",
        low, re.IGNORECASE,
    ):
        sign = -1 if m.group(2) == "-" else (1 if m.group(2) == "+" else None)
        binds.append((m.start(), m.end(), m.group(1), float(m.group(3)), sign))
    for start, end, fuel, val, explicit in sorted(binds):
        # tight skip window: forecast/history phrases sit right next to their
        # numbers; announcement sentences are hundreds of chars away from the
        # article intro's 'expected/projected' hedging.
        ctx = low[max(0, start - 120) : end + 40]
        if any(t in ctx for t in SKIP_TERMS):
            continue
        # direction verb may sit between fuel and amount ('kerosene prices
        # will increase by P1.77') -> search up to the amount's end
        sign = explicit if explicit is not None else _last_direction_before(low, end)
        if sign == -1:
            val = -val
        elif sign is None:
            continue  # no direction context -> don't guess
        found[fuel].append(round(val, 2))
    return {f: Counter(v).most_common(1)[0][0] for f, v in found.items() if v}


def main() -> None:
    if not ARTICLES_CSV.exists():
        sys.exit(f"missing {ARTICLES_CSV} — create with columns: url,outlet")
    arts = pd.read_csv(ARTICLES_CSV).drop_duplicates("url")
    TXT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in arts.iterrows():
        url, outlet = str(row["url"]), str(row.get("outlet", "news"))
        txt_path = safe_cache_path(TXT_DIR, f"{url_cache_slug(url)}.txt")
        try:
            if txt_path.exists():
                text = txt_path.read_text(encoding="utf-8")
            else:
                text = fetch_article(url)
                txt_path.write_text(text, encoding="utf-8")
                time.sleep(1.0)
        except Exception as e:  # noqa: BLE001
            print(f"  ! fetch failed {url}: {e}")
            continue
        eff = effective_date(text)
        deltas = extract_deltas_news(text)
        if eff is None or not deltas:
            print(f"  ? incomplete {outlet} {url[-60:]} date={eff} deltas={deltas}")
            continue
        for fuel, delta in deltas.items():
            rows.append({"effective_date": eff, "fuel": fuel, "delta_php_l": delta,
                         "source_pdf": f"news:{outlet}"})
        print(f"  + {eff.date()} {outlet}: {deltas}")

    if rows:
        new = pd.DataFrame(rows)
        new["effective_date"] = pd.to_datetime(new["effective_date"])
        if OUT_CSV.exists():
            old = pd.read_csv(OUT_CSV, parse_dates=["effective_date"])
            # existing (DOE PDF) rows win on conflict; news only fills gaps
            merged = pd.concat([old, new]).drop_duplicates(
                subset=["effective_date", "fuel"], keep="first")
        else:
            merged = new
        merged = merged.sort_values(["effective_date", "fuel"])
        atomic_write_csv(merged, OUT_CSV, sanitize=True)
        print(f"\nmerged -> {OUT_CSV}: {len(merged)} rows, "
              f"{merged['effective_date'].nunique()} weeks")


if __name__ == "__main__":
    main()
