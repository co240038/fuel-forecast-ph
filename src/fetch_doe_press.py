"""Fetch DOE press-release fuel adjustments (post-crisis announcement channel).

DOE now announces weekly adjustments via press releases on doe.gov.ph instead
of (or before) posting PDFs. This script:

1. Queries Google News RSS for `site:doe.gov.ph` fuel/price articles (last 21d).
2. Tries to resolve Google News redirect links to real doe.gov.ph URLs.
3. Parses the article for per-litre deltas and the effective week.
4. Appends rows to data/raw/doe_adjustments.csv (source `press:doe`).

Manual mode (when auto-resolution fails — Google changes this often):
    .venv312/Scripts/python.exe src/fetch_doe_press.py --url "https://doe.gov.ph/..."

Discovery only (report what DOE has announced recently):
    .venv312/Scripts/python.exe src/fetch_doe_press.py --discover
"""
from __future__ import annotations

import argparse
import html as ihtml
import json
import re
import sys
import time
import urllib.parse
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fetch_news_gap import extract_deltas_news, effective_date  # noqa: E402

LABELS = ROOT / "data" / "raw" / "doe_adjustments.csv"
CACHE = ROOT / "data" / "raw" / "doe_press_cache"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"}
GN_RSS = ("https://news.google.com/rss/search?q=site%3Adoe.gov.ph+"
          "(fuel+OR+gasoline+OR+diesel+OR+%22price+adjustment%22)&hl=en-PH&gl=PH&ceid=PH:en")
SLEEP = 1.5

FUEL_WORDS = re.compile(r"fuel|gasoline|diesel|kerosene|oil|price", re.I)
PRICE_WORDS = re.compile(r"rollback|roll back|price adjustment|fuel price|"
                         r"gasoline|diesel|increase|decrease|hike", re.I)


def discover_rss(days_query: str = "") -> list[dict]:
    """Return [{title, pubDate, gn_url}] for recent DOE articles via Google News."""
    q = GN_RSS + days_query
    r = None
    for attempt in range(3):
        r = requests.get(q, timeout=30, headers=UA)
        if r.status_code != 429:
            break
        time.sleep(20 * (attempt + 1))
    r.raise_for_status()
    out = []
    for item in re.findall(r"<item>(.*?)</item>", r.text, re.S):
        title = ihtml.unescape(re.search(r"<title>(.*?)</title>", item, re.S).group(1))
        link = re.search(r"<link>(.*?)</link>", item, re.S).group(1)
        pub = re.search(r"<pubDate>(.*?)</pubDate>", item, re.S)
        src = re.search(r'<source url="([^"]+)"', item)
        if src and "doe.gov.ph" not in src.group(1):
            continue
        out.append({"title": title, "gn_url": link,
                    "pubDate": pub.group(1) if pub else "", "url": ""})
    return out


def resolve_gn_url(gn_url: str) -> str | None:
    """Resolve a news.google.com/articles/ URL to the publisher URL.

    Tries (a) HTTP redirect, (b) batchexecute RPC with page signature.
    Returns None on failure — Google changes this frequently.
    """
    try:
        r = requests.get(gn_url, timeout=30, headers=UA, allow_redirects=True)
        if "doe.gov.ph" in r.url:
            return r.url
        art = gn_url.split("/articles/")[1].split("?")[0]
        sg = re.search(r'data-n-a-sg="([^"]+)"', r.text)
        ts = re.search(r'data-n-a-ts="([^"]+)"', r.text)
        if not (sg and ts):
            return None
        ctx = ["en-PH", "PH", ["FINANCE_TOP_INDICES", "WEB_TEST_1_0_0"], None, None, 1, 1,
               "US:en", None, 180, None, None, None, None, None, 0, None, None,
               [int(ts.group(1)), None]]
        inner = ["garturlreq",
                 [[ctx, "en-PH", "PH", 1, [2, 3, 4, 8], 1, 0, "655000234", 0, 0, None, 0]],
                 sg.group(1), int(ts.group(1)), art]
        freq = json.dumps([[["Fbv4je", json.dumps(inner), None, "generic"]]])
        rr = requests.post(
            "https://news.google.com/_/DotsSplashUi/data/batchexecute",
            params={"rpcids": "Fbv4je"}, headers={**UA, "Content-Type":
            "application/x-www-form-urlencoded;charset=UTF-8"},
            data={"f.req": freq}, timeout=30)
        for u in re.findall(r'https?://[^"\\\]]+', rr.text):
            if "doe.gov.ph" in u:
                return u
    except requests.RequestException:
        return None
    return None


def article_text(url: str) -> str:
    """Fetch (or read cached) plain text of a DOE press-release page."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", url.rstrip("/").split("/")[-1])[:80]
    cache = CACHE / f"{slug}.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8", errors="replace")
    r = requests.get(url, timeout=30, headers=UA)
    r.raise_for_status()
    raw = re.sub(r"<script.*?</script>|<style.*?</style>", "", r.text, flags=re.S)
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw))
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(text, encoding="utf-8")
    time.sleep(SLEEP)
    return text


def extract_deltas_press(text: str) -> dict[str, float]:
    """Parse DOE press-release delta sentences into {fuel: signed_php_l}.

    Handles the template "with gasoline dropping by P3.00 per liter, diesel by
    P2.60, and kerosene by P1.60" where later fuels inherit the direction verb.
    Uses the FIRST mention of each fuel (the lead sentence) to avoid sign flips
    from later paragraphs.
    """
    out: dict[str, float] = {}
    head = text[:4000]
    for fuel in ("gasoline", "diesel", "kerosene"):
        m = re.search(rf"\b{fuel}\b", head, re.I)
        if not m:
            continue
        # amount shortly after the fuel name (allowing 'by/of' and peso sign)
        seg = head[m.end():m.end() + 140]
        amt = re.search(r"(?:by|of)?\s*[₱P]?\s*(\d+\.\d{1,2})", seg, re.I)
        if not amt:
            continue
        window = head[max(0, m.start() - 100):m.end() + 160].lower()
        # \b required: "increase"/"decrease" contain "ease" — without word
        # boundaries a hike announcement reads as both up and down and is skipped
        down = bool(re.search(r"\b(dropping|decreas\w*|fall\w*|ease\w*|down|"
                              r"lower\w*|reduce\w*|rollback|roll back|"
                              r"slashed|cuts?)\b", window))
        up = bool(re.search(r"\b(increase\w*|rise\w*|hike\w*|go(?:es)? up|"
                            r"climb\w*|raise\w*|jump\w*)\b", window))
        if down == up:
            continue
        out[fuel] = -float(amt.group(1)) if down else float(amt.group(1))
    return out


def press_effective(text: str) -> pd.Timestamp | None:
    """'for 24-31 November 2026' / 'for November 24, 2026' -> that Tuesday."""
    months = ("january|february|march|april|may|june|july|august|"
              "september|october|november|december")
    m = re.search(rf"for\s+(\d{{1,2}})\s*[-–]\s*(\d{{1,2}})\s+({months})\s+(\d{{4}})",
                  text, re.I)
    if m:
        mon = ["january","february","march","april","may","june","july","august",
               "september","october","november","december"].index(m.group(3).lower()) + 1
        d = pd.Timestamp(int(m.group(4)), mon, int(m.group(1)))
        return d + pd.Timedelta(days=(1 - d.weekday()) % 7)
    m = re.search(rf"for\s+({months})\s+(\d{{1,2}}),?\s+(\d{{4}})", text, re.I)
    if m:
        mon = ["january","february","march","april","may","june","july","august",
               "september","october","november","december"].index(m.group(1).lower()) + 1
        d = pd.Timestamp(int(m.group(3)), mon, int(m.group(2)))
        return d + pd.Timedelta(days=(1 - d.weekday()) % 7)
    return effective_date(text)


def article_rows(url: str) -> tuple[list[dict], pd.Timestamp | None]:
    """Return ({fuel, delta} rows, effective Tuesday) for a press-release URL."""
    text = article_text(url)
    deltas = extract_deltas_press(text) or extract_deltas_news(text + " " + url)
    eff = press_effective(text)
    rows = [{"fuel": f, "delta": d} for f, d in deltas.items()]
    return rows, eff


def append_labels(rows: list[dict], eff: pd.Timestamp, source: str) -> int:
    """Append to doe_adjustments.csv, skipping dates/fuels already present (DOE wins)."""
    existing = pd.read_csv(LABELS) if LABELS.exists() else pd.DataFrame(
        columns=["effective_date", "fuel", "delta_php_l", "source_pdf"])
    have = set(zip(existing["effective_date"], existing["fuel"]))
    added = 0
    needs_header = (not LABELS.exists()) or LABELS.stat().st_size == 0
    with LABELS.open("a", encoding="utf-8") as f:
        if needs_header:
            f.write("effective_date,fuel,delta_php_l,source_pdf\n")
        for r in rows:
            key = (str(eff.date()), r["fuel"])
            if key in have:
                continue
            f.write(f"{eff.date()},{r['fuel']},{r['delta']:.2f},{source}\n")
            have.add(key)
            added += 1
    return added


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="Direct DOE press-release URL to parse")
    ap.add_argument("--discover", action="store_true",
                    help="Only list recently discovered DOE articles")
    args = ap.parse_args()

    if args.url:
        rows, eff = article_rows(args.url)
        if not rows or eff is None:
            print("no deltas/date parsed from", args.url)
            return 1
        n = append_labels(rows, eff, f"press:{args.url.split('/')[-1][:40]}")
        print(f"added {n} label rows effective {eff.date()}")
        return 0

    articles = discover_rss()
    fuel_articles = [a for a in articles if PRICE_WORDS.search(a["title"])]
    # only fresh announcements — DOE posts the adjustment release ~5 days
    # before it takes effect; skip anything older than 16 days
    cutoff = pd.Timestamp.today() - pd.Timedelta(days=16)
    fresh = []
    for a in fuel_articles:
        try:
            pub = pd.Timestamp(a["pubDate"]).tz_localize(None)
        except Exception:
            continue
        if pub >= cutoff:
            fresh.append(a)
    print(f"{len(articles)} DOE articles in RSS, {len(fresh)} fresh fuel-related")
    if args.discover:
        for a in fresh[:15]:
            print(f"  {a['pubDate'][:16]:<18} {a['title'][:90]}")
        return 0

    added_total = 0
    for a in fresh[:8]:
        real = resolve_gn_url(a["gn_url"])
        if not real:
            print(f"  [skip] could not resolve: {a['title'][:70]}")
            continue
        try:
            rows, eff = article_rows(real)
        except Exception as e:
            print(f"  [err] {real}: {e}")
            continue
        if not rows or eff is None:
            print(f"  [skip] no deltas/date in {real}")
            continue
        n = append_labels(rows, eff, f"press:{real.split('/')[-1][:40]}")
        print(f"  [+{n}] {eff.date()} {a['title'][:60]}")
        added_total += n
        time.sleep(SLEEP)
    print(f"done — {added_total} new label rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
