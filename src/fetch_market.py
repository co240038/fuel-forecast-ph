"""Fetch market/industry fuel-price forecasts into market_estimates.csv.

Sources: Bing News RSS (works without keys) -> resolves apiclick redirects ->
parses PH news articles (GMA, Philstar, Manila Bulletin) for projected weekly
adjustments like "rollback of up to P3.50/liter" or "hike of P1.50-2.00".

Rows appended to data/raw/market_estimates.csv:
    forecast_date,fuel,est_delta_low,est_delta_high,source,note

forecast_date = the coming Tuesday after the article's pubDate (adjustments
are announced ~Sun/Mon for Tuesday effectivity).

Usage:  .venv312/Scripts/python.exe src/fetch_market.py [--days 10]
"""
from __future__ import annotations

import argparse
import html as ihtml
import re
import sys
import time
import urllib.parse
from email.utils import parsedate_to_datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "data" / "raw" / "market_estimates.csv"
CACHE = ROOT / "data" / "raw" / "market_article_cache"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"}

RSS_QUERIES = [
    "fuel price rollback Philippines",
    "oil price hike Philippines",
    "gasoline diesel price adjustment Philippines",
]

PH_OUTLETS = ("gmanetwork.com", "philstar.com", "mb.com.ph", "manilabulletin.com",
              "pna.gov.ph", "businessworld.ph", "tribune.net.ph", "cnnphilippines.com",
              "philnews.ph", "news.abs-cbn.com", "inquirer.net", "rappler.com")
SKIP = re.compile(r"obituary|festival|holiday|weather|earthquake|typhoon|celebrity|"
                  r"showbiz|movie|song|concert|sport|basketball|box office|"
                  r"how to|recipe|horoscope", re.I)

DIRECTION_DOWN = re.compile(r"rollback|roll back|decrease|decline|drop|ease|"
                            r"reduce|lower|cut|slashed|cheaper|fall", re.I)
DIRECTION_UP = re.compile(r"hike|increase|rise|raise|go up|climb|surge|"
                          r"more expensive|higher", re.I)
FUEL_RE = re.compile(r"gasoline|diesel|kerosene", re.I)


def next_tuesday(pub) -> pd.Timestamp:
    d = pd.Timestamp(pub).normalize()
    return d + pd.Timedelta(days=(1 - d.weekday()) % 7 or 7)


def rss_items() -> list[dict]:
    out = []
    for q in RSS_QUERIES:
        u = ("https://www.bing.com/news/search?format=rss&count=20&setlang=en&q="
             + urllib.parse.quote(q))
        try:
            r = requests.get(u, timeout=30, headers=UA)
            r.raise_for_status()
        except requests.RequestException:
            continue
        for it in re.findall(r"<item>(.*?)</item>", r.text, re.S):
            title = ihtml.unescape(re.search(r"<title>(.*?)</title>", it, re.S).group(1))
            link = ihtml.unescape(re.search(r"<link>(.*?)</link>", it, re.S).group(1))
            desc_m = re.search(r"<description>(.*?)</description>", it, re.S)
            desc = re.sub(r"<[^>]+>", " ", ihtml.unescape(desc_m.group(1))) if desc_m else ""
            pub = re.search(r"<pubDate>(.*?)</pubDate>", it, re.S)
            try:
                pub_dt = parsedate_to_datetime(pub.group(1)) if pub else None
            except Exception:
                pub_dt = None
            out.append({"title": title, "link": link, "desc": desc,
                        "pub": pub_dt, "outlet": "", "query": q})
        time.sleep(1.0)
    # dedupe by link
    seen, uniq = set(), []
    for it in out:
        if it["link"] not in seen:
            seen.add(it["link"])
            uniq.append(it)
    return uniq


def resolve_link(link: str) -> str | None:
    """bing apiclick -> publisher URL (follow redirect)."""
    try:
        r = requests.get(link, timeout=30, headers=UA, allow_redirects=True)
        return r.url
    except requests.RequestException:
        return None


def article_text(url: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", url.split("/")[-2] if url.endswith("/")
                  else url.split("/")[-1])[:80]
    cache = CACHE / f"{slug}.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8", errors="replace")
    r = requests.get(url, timeout=30, headers=UA)
    r.raise_for_status()
    raw = re.sub(r"<script.*?</script>|<style.*?</style>", "", r.text, flags=re.S)
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw))
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(text, encoding="utf-8")
    time.sleep(1.0)
    return text


# amount patterns: "P3.50", "P 3 to 3.50", "up to P3", "P1.50 to P2.00"
_AMT = r"(?:₱|P\.?|PHP\s*)?\s*(\d+(?:\.\d{1,2})?)"


def _amounts(seg: str) -> list[float]:
    return [float(x) for x in re.findall(_AMT, seg)][:4]


def extract_forecast(text: str) -> dict[str, tuple[float, float, str]]:
    """Extract projected per-fuel deltas -> {fuel: (low, high, quote)}.

    Looks for sentences containing direction words + peso amounts near fuel
    names. Handles 'up to P3.50', 'P1.50 to P2.00', 'P3-3.50'. The quote is
    the source sentence, trimmed, for attribution in the scorecard.
    """
    out: dict[str, tuple[float, float, str]] = {}
    head = text
    for fm in FUEL_RE.finditer(head):
        fuel = fm.group(0).lower()
        if fuel in out:
            continue
        seg = head[max(0, fm.start() - 200):fm.end() + 250]
        # skip non-projection contexts
        if re.search(r"last week|previous|year-to-date|ytd|since |cumulative|"
                     r"net increase of|total", seg, re.I):
            continue
        down = bool(DIRECTION_DOWN.search(seg))
        up = bool(DIRECTION_UP.search(seg))
        if down == up:
            continue
        # find amount(s): prefer 'P<x> to P<y>' or 'P<x>-P<y>' or 'up to P<x>'
        rng = re.search(r"(?:₱|P\.?|PHP\s*)?(\d+\.\d{1,2}|\d+)\s*(?:to|–|-|—)\s*"
                        r"(?:₱|P\.?|PHP\s*)?(\d+\.\d{1,2}|\d+)", seg)
        up_to = re.search(r"up to\s*(?:₱|P\.?|PHP\s*)?(\d+\.\d{1,2}|\d+)", seg, re.I)
        single = re.search(r"(?:₱|P\.?|PHP\s*)?(\d+\.\d{1,2})", seg)
        if rng:
            lo, hi = sorted((float(rng.group(1)), float(rng.group(2))))
        elif up_to:
            hi = float(up_to.group(1))
            lo = hi * 0.5  # 'up to X' — lower bound unknown, use half as floor
        elif single:
            lo = hi = float(single.group(1))
        else:
            continue
        sign = -1 if down else 1
        a, b = sign * lo, sign * hi
        # quote = body sentence with fuel + amount + direction + 'liter/pump'
        sent = re.split(r"(?<=[.!?])\s+", head)
        cands = [s.strip() for s in sent
                 if fuel in s.lower() and re.search(r"\d+\.\d", s)
                 and re.search(r"liter|litre|pump|/l\b", s, re.I)
                 and (DIRECTION_DOWN.search(s) or DIRECTION_UP.search(s))]
        # prefer compact body sentences over nav/title run-ons
        short = [c for c in cands if len(c) < 500]
        quote = (short[0] if short else cands[0]) if cands else seg.strip()
        # window around forecast phrasing inside long run-on candidates
        fm2 = re.search(r"(?:expected|forecast|projected|seen|estimated|"
                        r"place[sd]? the|loom)[^.!?]{0,280}", quote, re.I)
        if fm2 and len(quote) > 400:
            quote = fm2.group(0)
        # window around the first peso amount to avoid nav/title run-ons
        am = re.search(r"(?:₱|P\.?|PHP\s*)?\d+\.\d{1,2}", quote)
        if am:
            ws = max(0, am.start() - 120)
            quote = quote[ws:am.end() + 120]
        quote = re.sub(r"\s+", " ", quote).strip(" |-")[:220]
        out[fuel] = (min(a, b), max(a, b), quote)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=10)
    args = ap.parse_args()

    items = rss_items()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=args.days)
    cand = []
    for it in items:
        if not it["pub"] or it["pub"] < cutoff:
            continue
        title_desc = it["title"] + " " + it["desc"]
        if SKIP.search(title_desc) or not FUEL_RE.search(title_desc):
            continue
        if not any(o in it["link"] for o in PH_OUTLETS):
            pass  # apiclick hides outlet; resolve anyway, check after
        cand.append(it)
    print(f"{len(items)} RSS items, {len(cand)} fuel-related candidates")

    rows = []
    for it in cand[:10]:
        real = resolve_link(it["link"])
        if not real or not any(o in real for o in PH_OUTLETS):
            print(f"  [skip] unresolved/non-PH: {it['title'][:70]}")
            continue
        try:
            text = article_text(real)
        except Exception as e:
            print(f"  [err] {real}: {e}")
            continue
        fc = extract_forecast(text)
        if not fc:
            print(f"  [skip] no forecast deltas: {it['title'][:70]}")
            continue
        tue = next_tuesday(it["pub"])
        outlet = re.sub(r"https?://(www\.)?", "", real).split("/")[0]
        for fuel, (lo, hi, quote) in fc.items():
            rows.append({
                "forecast_date": str(tue.date()), "fuel": fuel,
                "est_delta_low": round(lo, 2), "est_delta_high": round(hi, 2),
                "source": f"{outlet}:{it['title'][:40]}",
                "quote": quote, "note": "auto-parsed"})
        print(f"  [+] {tue.date()} {dict((k, f'{v[0]:+.1f}..{v[1]:+.1f}') for k, v in fc.items())} <- {it['title'][:60]}")
        time.sleep(1.0)

    if not rows:
        print("no new estimates")
        return 0
    new = pd.DataFrame(rows)
    if OUT.exists():
        old = pd.read_csv(OUT)
        merged = pd.concat([old, new], ignore_index=True)
        merged = merged.drop_duplicates(subset=["forecast_date", "fuel", "source"], keep="last")
    else:
        merged = new
    merged.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(merged)} rows total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
