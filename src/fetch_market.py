"""Fetch market/industry fuel-price forecasts into market_estimates.csv.

Sources: outlet RSS feeds (GMA, PhilStar, Manila Bulletin, Rappler — fresher
than search indexes) + Bing News RSS (works without keys, covers ABS-CBN,
Inquirer, PhilNews, etc; their feeds are bot-blocked) -> resolves apiclick
redirects -> parses PH news articles for projected weekly adjustments like
"rollback of up to P3.50/liter" or "hike of P1.50-2.00".

Rows appended to data/raw/market_estimates.csv:
    forecast_date,fuel,est_delta_low,est_delta_high,source,note,url,published

forecast_date = the coming Tuesday after the article's pubDate (adjustments
are announced ~Sun/Mon for Tuesday effectivity). `published` stores that
pubDate (YYYY-MM-DD) so consumers can filter estimates by freshness and
distinguish forecasts from post-effective actuals reports.

Usage:  .venv312/Scripts/python.exe src/fetch_market.py [--days 10]
"""
from __future__ import annotations

import argparse
import html as ihtml
import json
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

from security import (  # noqa: E402
    DEFAULT_USER_AGENT,
    atomic_write_csv,
    dedupe_authoritative_labels,
    safe_cache_path,
    safe_get,
    url_cache_slug,
    validate_public_url,
)

OUT = ROOT / "data" / "raw" / "market_estimates.csv"
CACHE = ROOT / "data" / "raw" / "market_article_cache"
UA = {"User-Agent": DEFAULT_USER_AGENT}

RSS_QUERIES = [
    "fuel price rollback Philippines",
    "oil price hike Philippines",
    "gasoline diesel price adjustment Philippines",
    "DOE fuel price adjustment Philippines",
]

# Direct outlet RSS feeds — these surface articles hours before Bing News
# indexes them. ABS-CBN/Inquirer feeds are bot-blocked (403), so those
# outlets are still covered via the Bing queries above.
DIRECT_FEEDS = [
    # GMA News (data.gmanetwork.com serves per-section RSS)
    "https://data.gmanetwork.com/gno/rss/money/feed.xml",
    "https://data.gmanetwork.com/gno/rss/money/economy/feed.xml",
    "https://data.gmanetwork.com/gno/rss/money/motoring/feed.xml",
    "https://data.gmanetwork.com/gno/rss/news/nation/feed.xml",
    "https://data.gmanetwork.com/gno/rss/publicaffairs/feed.xml",
    # PhilStar
    "https://www.philstar.com/rss/business",
    "https://www.philstar.com/rss/nation",
    # Manila Bulletin
    "https://mb.com.ph/rss/articles",
    # Rappler
    "https://www.rappler.com/business/feed/",
    "https://www.rappler.com/nation/feed/",
    # Bulatlat / SunStar / PressOne / BusinessWorld / Mindanews / Newsline
    "https://www.bulatlat.com/feed/",
    "https://www.sunstar.com.ph/feed",
    "https://pressone.ph/feed/",
    "https://www.bworldonline.com/feed/",
    "https://www.mindanews.com/feed/",
    "https://newsline.ph/feed/",
]

PH_OUTLETS = ("gmanetwork.com", "philstar.com", "mb.com.ph", "manilabulletin.com",
              "pna.gov.ph", "businessworld.ph", "tribune.net.ph",
              "philnews.ph", "abs-cbn.com", "inquirer.net", "rappler.com",
              "bulatlat.com", "sunstar.com.ph", "pressone.ph",
              "bworldonline.com", "mindanews.com", "newsline.ph",
              "tempo.com.ph", "onenews.ph")
SKIP = re.compile(r"obituary|festival|holiday|weather|earthquake|typhoon|celebrity|"
                  r"showbiz|movie|song|concert|sport|basketball|box office|"
                  r"price tracker|price monitor|"
                  r"how to|recipe|horoscope", re.I)

# word boundaries are REQUIRED: "increase"/"decrease" contain "ease",
# "surprise" contains "rise" — without \b every hike sentence also counts
# as a rollback and gets skipped or mis-parsed
DIRECTION_DOWN = re.compile(r"\b(rollback|roll back|decrease|decline|drops?|"
                            r"ease|eases|reduce|lower|cuts?|slashed|cheaper|"
                            r"falls?|fall|go(?:es)? down|going down|dips?|"
                            r"retreat|fell|fallen)\b|⬇|🔽|▼", re.I)
DIRECTION_UP = re.compile(r"\b(hike|hikes|increase|increases|rise|rises|"
                          r"raise|raises|go up|going up|climb|climbs|surge|"
                          r"surges|jump|jumps|soar|soars|gains?|more "
                          r"expensive|higher|up(?!\s+to))\b|⬆|🔼|▲", re.I)
FUEL_RE = re.compile(r"gasoline|diesel|kerosene", re.I)

# sentences that describe a MODIFIER of an estimate ("temper the expected
# diesel rollback by P0.15") — the amount is an offset, not the adjustment
MODIFIER = re.compile(
    r"(temper\w*|offset\w*|trim\w*|shave\w*|soften\w*|eas\w*\s+off|"
    r"reduce[sd]?|cut(?:s)?\s+(?:the\s+)?(?:expected|forecast)).{0,50}"
    r"\bby\b", re.I)


def _amt_span_for_fuel(s: str, fuel: str):
    """-> (start, end, lo, hi, kind) for the amount bound to THIS fuel mention,
    or None.

    Two real-world patterns:
      A) amount-first: 'P1.50 per liter for gasoline' — the amount sits
         before a 'for/of/on <fuel>' connector
      B) fuel-first: 'gasoline by P2.50 to P3.50' — first amount after
         the fuel mention (bounded window so we don't wander off)
    """
    m = re.search(r"(?:" + AMT_TXT + r")[a-zA-Z\s/]{0,25}?"
                  r"\b(?:for|of|on)\s+" + fuel + r"\b", s, re.I)
    if m:
        amt = _amounts_in(m.group(0))
        if amt and amt[1] <= MAX_ADJ:
            return (*m.span(), *amt)
    fm = re.search(fuel, s, re.I)
    if not fm:
        return None
    ms = _amount_matches(s[fm.end():fm.end() + 150])
    if not ms:
        return None
    m = min(ms, key=lambda x: x[0])
    if m[3] <= MAX_ADJ:
        return (fm.end() + m[0], fm.end() + m[1], m[2], m[3], m[4])
    return None


def _fuel_direction(s: str, fuel: str):
    """Direction bound to THIS fuel's amount: -1 down, +1 up, None ambiguous.

    Bullet lists mix directions per fuel ('Gasoline - up P0.13 ... Diesel -
    down P3.90') with no punctuation between clauses, so direction is the
    directional word NEAREST the amount _amt_for_fuel binds to this fuel.
    A capped 'up to P<x>' with no direction word still means an increase
    ('rollback of up to' already has its direction word)."""
    sp = _amt_span_for_fuel(s, fuel)
    if sp is None:
        return None
    a0, a1 = sp[0], sp[1]
    best = {}
    for rx, d in ((DIRECTION_DOWN, -1), (DIRECTION_UP, 1)):
        for m in rx.finditer(s):
            gap = max(0, a0 - m.end(), m.start() - a1)
            if gap <= 120 and (d not in best or gap < best[d]):
                best[d] = gap
    if set(best) == {-1}:
        return -1
    if set(best) == {1}:
        return 1
    if not best:
        pre = s[max(0, a0 - 30):a0]
        if re.search(r"up\s+to\s*(?:₱|P\.?|PHP\s*)?$", pre, re.I):
            return 1
        return None
    # both directions nearby — the clearly nearer one wins, else ambiguous
    (dd, gd), (du, gu) = sorted(((d, g) for d, g in best.items()),
                                key=lambda x: x[1])
    return dd if gd * 2 <= gu else None


def next_tuesday(pub) -> pd.Timestamp:
    d = pd.Timestamp(pub).normalize()
    return d + pd.Timedelta(days=(1 - d.weekday()) % 7 or 7)


def _rss_field(it: str, tag: str) -> str:
    """Extract one <tag> from an RSS <item>, stripping CDATA wrappers."""
    m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", it, re.S)
    if not m:
        return ""
    s = re.sub(r"<!\[CDATA\[(.*?)\]\]>", r"\1", m.group(1), flags=re.S)
    return ihtml.unescape(s).strip()


def _parse_feed(text: str) -> list[dict]:
    items = []
    for it in re.findall(r"<item>(.*?)</item>", text, re.S):
        title = _rss_field(it, "title")
        link = _rss_field(it, "link")
        desc = re.sub(r"<[^>]+>", " ", _rss_field(it, "description"))
        pub = _rss_field(it, "pubDate") or _rss_field(it, "dc:date")
        try:
            pub_dt = parsedate_to_datetime(pub) if pub else None
        except Exception:
            pub_dt = None
        items.append({"title": title, "link": link, "desc": desc,
                      "pub": pub_dt, "outlet": "", "query": "direct"})
    return items


def rss_items() -> list[dict]:
    out = []
    for q in RSS_QUERIES:
        u = ("https://www.bing.com/news/search?format=rss&count=20&setlang=en&q="
             + urllib.parse.quote(q))
        try:
            r = safe_get(u, timeout=30, headers=UA, allowed_hosts=("bing.com",), allow_http=False)
            r.raise_for_status()
            out.extend(_parse_feed(r.text))
        except (requests.RequestException, ValueError):
            continue
        time.sleep(1.0)
    # outlet RSS feeds — fresher than Bing's index
    for u in DIRECT_FEEDS:
        try:
            r = safe_get(u, timeout=30, headers=UA, allowed_hosts=PH_OUTLETS, allow_http=False)
            if r.status_code == 200 and "<item" in r.text:
                out.extend(_parse_feed(r.text))
        except (requests.RequestException, ValueError):
            pass
        time.sleep(0.8)
    # dedupe by link
    seen, uniq = set(), []
    for it in out:
        if it["link"] and it["link"] not in seen:
            seen.add(it["link"])
            uniq.append(it)
    return uniq


ABS_CBN_AUTHOR = "https://www.abs-cbn.com/author/alvin-elchico"


def abs_cbn_author_items() -> list[dict]:
    """Alvin Elchico's ABS-CBN author page — his 'Oil Price Watch' forecasts
    are published same-day, hours before Bing indexes them (and ABS-CBN's
    RSS feeds are bot-blocked). The page is a Next.js app; the article list
    lives in the __NEXT_DATA__ JSON payload."""
    try:
        r = safe_get(
            ABS_CBN_AUTHOR, timeout=30, headers=UA,
            allowed_hosts=("abs-cbn.com",), allow_http=False,
        )
        r.raise_for_status()
        m = re.search(
            r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>',
            r.text, re.S)
        if not m:
            return []
        data = json.loads(m.group(1))
    except Exception:  # noqa: BLE001 - author page is best-effort
        return []

    def walk(o):
        if isinstance(o, dict):
            if "slugline_url" in o and "slugline" in o:
                yield o
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)

    items, seen = [], set()
    for it in walk(data):
        slug = str(it.get("slugline_url") or "")
        if not slug or slug in seen:
            continue
        seen.add(slug)
        pub = None
        for k in ("createdDateFull", "updatedDateFull"):
            try:
                ts = pd.Timestamp(it.get(k))
                if ts is not pd.NaT:
                    pub = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
                    break
            except Exception:
                continue
        items.append({
            "title": str(it.get("slugline") or it.get("title") or ""),
            "link": "https://www.abs-cbn.com/" + slug.lstrip("/"),
            # tags carry fuel keywords even when the title doesn't
            # ("Oil Price Watch: Fuel price hikes set on December 8")
            "desc": " ".join(str(it.get(k) or "")
                             for k in ("abstract", "tags")),
            "pub": pub, "outlet": "abs-cbn.com", "query": "author-page",
        })
    return items


def resolve_link(link: str) -> str | None:
    """bing apiclick -> publisher URL (follow redirect safely)."""
    try:
        r = safe_get(
            link,
            timeout=30,
            headers=UA,
            allowed_hosts=("bing.com", *PH_OUTLETS),
            redirect_allowed_hosts=None,  # validate public IP + http(s) on every hop
            allow_http=True,
        )
        return validate_public_url(r.url, allowed_hosts=PH_OUTLETS, allow_http=True)
    except (requests.RequestException, ValueError):
        return None


def article_text(url: str) -> str:
    safe_url = validate_public_url(url, allowed_hosts=PH_OUTLETS, allow_http=True)
    slug = url_cache_slug(safe_url)
    cache = safe_cache_path(CACHE, f"{slug}.txt")
    if cache.exists():
        return cache.read_text(encoding="utf-8", errors="replace")
    r = safe_get(safe_url, timeout=30, headers=UA, allowed_hosts=PH_OUTLETS, allow_http=True)
    r.raise_for_status()
    raw = re.sub(r"<script.*?</script>|<style.*?</style>", "", r.text, flags=re.S)
    # block-level tags are sentence boundaries — without this, outlets like
    # ABS-CBN (bullets with no terminal periods) glue the whole article into
    # one >800-char run-on that the forecast parser skips entirely
    raw = re.sub(r"</(?:p|div|li|h[1-6]|section|article|aside|figcaption|"
                 r"td|th|ul|ol|blockquote)\s*>", ". ", raw, flags=re.I)
    raw = re.sub(r"<br\s*/?>", ". ", raw, flags=re.I)
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw))
    text = ihtml.unescape(text)
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(text, encoding="utf-8")
    time.sleep(1.0)
    return text


# amount patterns: "P3.50", "P 3 to 3.50", "up to P3", "P1.50 to P2.00"
_AMT = r"(?:₱|P\.?|PHP\s*)?\s*(\d+(?:\.\d{1,2})?)"


# sentences describing PAST adjustments — their peso figures are last week's
# actuals, not this week's forecast, and must never feed the estimate
PAST_REF = re.compile(
    r"last week|previous|earlier|followed|prior|ytd|year-to-date|cumulative|"
    r"net (increase|decrease)|total (increase|decrease)|implemented|"
    r"since the (conflict|war|start)|"
    r"remained\s+(?:lower|higher)\s+than|levels?\s+before\s+the|"
    r"before\s+the\s+\w+\s+rollbacks?|"
    r"versus|\bvs\.?\b|compared (?:to|with)|pre[- ]war|"
    r"years? ago|months? ago|"
    r"[–—-]\s*rollback\s+P\d", re.I)  # '– rollback P1.50' recap-table style

MONTHS3 = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun",
     "jul", "aug", "sep", "oct", "nov", "dec"])}
_MON = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun[el]?|"
        r"jul[y]?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?)\.?")


def _explicit_dates(sent: str, ref: pd.Timestamp) -> list[pd.Timestamp]:
    """'Month D' / 'D Month' (optional year) dates in a sentence."""
    out = []
    pats = [
        r"(" + _MON + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b\s*,?\s*(20\d\d)?",
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + _MON + r")\b\s*,?\s*(20\d\d)?",
    ]
    for pi, pat in enumerate(pats):
        for m in re.finditer(pat, sent, re.I):
            g = m.groups()
            if pi == 0:
                mon_s, day_s, yr_s = g[0], g[1], g[2]
            else:
                day_s, mon_s, yr_s = g[0], g[1], g[2]
            try:
                mon = MONTHS3[mon_s[:3].lower()]
                yr = int(yr_s) if yr_s else ref.year
                d = pd.Timestamp(yr, mon, int(day_s))
            except (KeyError, ValueError):
                continue
            # year rollover: 'January 5' in late December means next year
            if d > ref + pd.Timedelta(days=20):
                d = d - pd.DateOffset(years=1)
            elif d < ref - pd.Timedelta(days=340):
                d = d + pd.DateOffset(years=1)
            out.append(d)
    return out


def _heuristic_tuesday(pub: pd.Timestamp) -> pd.Timestamp:
    """The adjustment Tuesday an article most likely refers to:
    Mon -> tomorrow, Tue -> today, Wed-Sun -> this week's Tuesday."""
    d = pub.normalize()
    if d.weekday() == 0:
        return d + pd.Timedelta(days=1)
    if d.weekday() == 1:
        return d
    return d - pd.Timedelta(days=d.weekday() - 1)


def _tuesdays_in(lo: pd.Timestamp, hi: pd.Timestamp) -> list[pd.Timestamp]:
    return [t for t in pd.date_range(lo, hi) if t.weekday() == 1]


# sentences that mark a RECAP of an already-reported adjustment rather than
# this week's forecast — dropped for forecast parsing when pub is known
FORECAST_MARK = re.compile(
    r"\b(expected|forecast|projected|projection|outlook|estimate[sd]?|"
    r"anticipate[sd]?|may (?:rise|increase|go up|climb|surge|jump)|"
    r"could (?:rise|increase|go up|jump)|might|seen)\b", re.I)

# context proving an amount is an announced/implemented figure, not a guess
ACTUAL_MARK = re.compile(
    r"\b(implement\w*|effective|in effect|went into effect|"
    r"roll(?:ed|s)?\s+back|hike[sd]?|increase[sd]?|decrease[sd]?|"
    r"rose|rose by|climbed|jumped|surged|went up|went down|"
    r"as of|on tuesday|starting|this week|last week|announced|"
    r"computation|per DOE|according to (?:the )?DOE)\b", re.I)


def _sentence_tuesday(sent: str, base: pd.Timestamp,
                      pub: pd.Timestamp) -> pd.Timestamp:
    """Resolve which adjustment Tuesday a sentence refers to. Relative week
    words shift the heuristic; explicit dates override it.

    A date RANGE ('Nov 17-23', 'Dec 8 to 14') brackets exactly one
    adjustment Tuesday — use it. A single date maps to the nearest Tuesday
    (articles say 'effective Dec 8', 'as of Dec 13', etc.)."""
    sl = sent.lower()
    b = base
    if "last week" in sl:
        b -= pd.Timedelta(days=7)
    elif "next week" in sl:
        b += pd.Timedelta(days=7)
    dates = sorted(set(_explicit_dates(sent, pub)))
    if not dates:
        return b
    if len(dates) >= 2 and (dates[-1] - dates[0]).days <= 10:
        cands = _tuesdays_in(dates[0], dates[-1])
    else:
        d = dates[0]
        cands = _tuesdays_in(d - pd.Timedelta(days=3),
                             d + pd.Timedelta(days=3))
    if not cands:
        return min(_tuesdays_in(b - pd.Timedelta(days=10),
                                b + pd.Timedelta(days=10)),
                   key=lambda t: (abs((t - b).days), t))
    return min(cands, key=lambda t: (abs((t - b).days), t))


def _sentences(text: str) -> list[str]:
    # decimals like "P1.50" have no space after the point, so splitting on
    # sentence-end + whitespace is safe — BUT month abbreviations ("Nov.")
    # end in a period too and would orphan the day number into the next
    # fragment, losing the date context for that clause
    text = re.sub(r"\b(jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.",
                  r"\1", text, flags=re.I)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text)
            if s.strip(" .")]


def _amounts_in(txt: str):
    """-> (lo, hi, kind) or None. kind: range > single > up_to."""
    rng = re.search(r"(?:₱|P\.?|PHP\s*)?(\d+\.\d{1,2}|\d+)\s*"
                    r"(?:to|–|-|—)\s*(?:₱|P\.?|PHP\s*)?"
                    r"(\d+\.\d{1,2}|\d+)", txt)
    if rng:
        return (*sorted((float(rng.group(1)), float(rng.group(2)))), "range")
    up_to = re.search(r"up to\s*(?:₱|P\.?|PHP\s*)?(\d+\.\d{1,2}|\d+)",
                      txt, re.I)
    if up_to:
        hi = float(up_to.group(1))
        return (hi * 0.5, hi, "up_to")  # floor unknown, half as guess
    # single amounts need a peso prefix or a decimal — bare integers like
    # "2026" or "24" are dates/list numbers, not prices
    single = re.search(r"(?:₱|P\.?|PHP\s*)(\d+(?:\.\d{1,2})?)", txt)
    if single:
        return (float(single.group(1)),) * 2 + ("single",)
    single = re.search(r"(\d+\.\d{1,2})", txt)
    if single:
        return (float(single.group(1)),) * 2 + ("single",)
    return None


def _amount_matches(s: str) -> list[tuple[int, int, float, float, str]]:
    """All (start, end, lo, hi, kind) amount matches in a sentence,
    with range matches suppressing the singles inside them."""
    ms = []
    for m in re.finditer(
            r"(?:₱|P\.?|PHP\s*)?(\d+\.\d{1,2}|\d+)\s*(?:to|–|-|—)\s*"
            r"(?:₱|P\.?|PHP\s*)?(\d+\.\d{1,2}|\d+)", s):
        lo, hi = sorted((float(m.group(1)), float(m.group(2))))
        if hi <= MAX_ADJ:  # weekly adjustments are far below this; bigger = junk
            ms.append((m.start(), m.end(), lo, hi, "range"))
    for m in re.finditer(r"up to\s*(?:₱|P\.?|PHP\s*)?(\d+\.\d{1,2}|\d+)",
                         s, re.I):
        hi = float(m.group(1))
        if hi <= MAX_ADJ:
            ms.append((m.start(), m.end(), hi * 0.5, hi, "up_to"))
    covered = [(a, b) for a, b, *_ , k in ms if k == "range"]
    for m in re.finditer(r"(?:₱|P\.?|PHP\s*)(\d+(?:\.\d{1,2})?)", s):
        if any(a <= m.start() < b for a, b in covered):
            continue
        v = float(m.group(1))
        if v <= MAX_ADJ:
            ms.append((m.start(), m.end(), v, v, "single"))
    for m in re.finditer(r"(?<![\d.])(\d+\.\d{1,2})(?![\d])", s):
        if any(a <= m.start() < b for a, b in covered):
            continue
        v = float(m.group(1))
        if v <= MAX_ADJ:
            ms.append((m.start(), m.end(), v, v, "single"))
    return ms


_NUM = r"\d+(?:\.\d{1,2})?"
# largest weekly adjustment on record is ~P21 (Apr-2026 crisis); anything
# bigger is a pump-price level or junk, not an adjustment
MAX_ADJ = 25.0
AMT_TXT = (rf"(?:₱|PHP\s*|P\.?)?{_NUM}\s*(?:to|–|-|—)\s*"
           rf"(?:₱|PHP\s*|P\.?)?{_NUM}"
           rf"|up\s+to\s+(?:₱|PHP\s*|P\.?)?{_NUM}"
           rf"|(?:₱|PHP\s*|P\.?)\d+(?:\.\d{{1,2}})?"
           rf"|(?<![\d.])\d+\.\d{{1,2}}(?![\d])")


def _amt_for_fuel(s: str, fuel: str):
    """The amount bound to THIS fuel's mention in sentence s, or None."""
    sp = _amt_span_for_fuel(s, fuel)
    return sp[2:] if sp is not None else None


def _merge_bullets(sents: list[str]) -> list[str]:
    """Glue bare 'Fuel — Px' bullet sentences onto the previous sentence when
    that sentence carries direction/date context. ABS-CBN lists adjustments
    as a lead-in plus one bullet per fuel; the bullets alone have amounts but
    no direction or date words, so per-sentence parsing loses them."""
    merged = []
    for s in sents:
        if (merged and len(s) < 150
                and re.match(r"^\W*(?:gasoline|diesel|kerosene)\b", s, re.I)
                and _amount_matches(s)
                and (DIRECTION_UP.search(merged[-1])
                     or DIRECTION_DOWN.search(merged[-1])
                     or FORECAST_MARK.search(merged[-1])
                     or ACTUAL_MARK.search(merged[-1]))):
            merged[-1] += " " + s
        else:
            merged.append(s)
    return merged


def extract_forecast(text: str, pub=None,
                     require_mark: bool = False) -> dict[str, tuple[float, float, str]]:
    """Extract projected per-fuel deltas -> {fuel: (low, high, quote)}.

    Sentence-scoped: amounts are only taken from sentences that contain a
    direction word, and sentences describing past adjustments are dropped
    entirely — this prevents last week's actuals or cumulative totals from
    being misread as this week's forecast. When `pub` (article pubDate) is
    given, sentences whose explicit dates ALL fall well before publication
    are recaps of old adjustments and are dropped too.
    """
    pub_d = None
    if pub is not None:
        pub_d = pd.Timestamp(pub)
        if pub_d.tzinfo is not None:
            pub_d = pub_d.tz_localize(None)
        pub_d = pub_d.normalize()
    out: dict[str, tuple[float, float, str]] = {}
    sents = []
    for s in _sentences(text):
        if PAST_REF.search(s) or MODIFIER.search(s):
            continue
        if require_mark and not FORECAST_MARK.search(s):
            continue
        if pub_d is not None and not re.search(r"next week|coming|upcoming", s, re.I):
            dates = _explicit_dates(s, pub_d)
            # every explicit date >5 days before pub => recap of an old week
            if dates and max(dates) < pub_d - pd.Timedelta(days=5):
                continue
        sents.append(s)

    # ABS-CBN style: a direction-marked lead-in ('Estimated price hike for
    # Dec 8:') followed by fuel bullets ('Diesel — P1.00 - P1.50'). Glue
    # bare fuel bullets onto the previous context-bearing sentence so its
    # direction/date words can reach their amounts.
    sents = _merge_bullets(sents)

    KIND_RANK = {"range": 0, "single": 1, "up_to": 2}
    for fuel in ("gasoline", "diesel", "kerosene"):
        if fuel in out:
            continue
        cands = []
        for s in sents:
            if fuel not in s.lower() or len(s) > 800:
                # >800 chars = nav/tag run-on sentences, not article body
                continue
            d = _fuel_direction(s, fuel)
            if d is None:
                continue
            amt = _amt_for_fuel(s, fuel)
            if amt is None:
                continue
            lo, hi, kind = amt
            cands.append((KIND_RANK[kind], len(s), s, (lo, hi, kind), d < 0))
        if not cands:
            continue
        # best = explicit range first, then single, then 'up to'; ties ->
        # SHORTEST sentence (titles/nav blurbs are compact)
        _, _, quote, (lo, hi, _), down = min(cands, key=lambda c: (c[0], c[1]))
        sign = -1 if down else 1
        a, b = sign * lo, sign * hi
        quote = re.sub(r"\s+", " ", quote).strip()[:220]
        out[fuel] = (min(a, b), max(a, b), quote)
    return out


def extract_labels(text: str, title: str, pub,
                   require_date: bool = False) -> list[dict]:
    """Point adjustments reported by news -> DOE-label candidates.

    Unlike extract_forecast (ranges = street estimates), labels need the
    single announced/implemented figure ("Gasoline P2.90/L", "diesel rose
    P1.30"). Accepts:
      - 'single' amounts anywhere (P2.90 is unambiguous)
      - 'up_to' amounts only in implemented/announced context
    Ranges are never labels. Returns [{effective_date, fuel, delta, quote}].
    """
    if pub is None:
        return []
    pub_d = pd.Timestamp(pub)
    if pub_d.tzinfo is not None:
        pub_d = pub_d.tz_localize(None)
    pub_d = pub_d.normalize()
    base = _heuristic_tuesday(pub_d)
    kept = [s for s in _sentences(title + ". " + text)
            if not (len(s) > 800 or FORECAST_MARK.search(s)
                    or MODIFIER.search(s) or PAST_REF.search(s))]
    rows = []
    for s in _merge_bullets(kept):
        tue = _sentence_tuesday(s, base, pub_d)
        if abs((tue - pub_d).days) > 21:
            continue  # stale recap, not a current/recent adjustment
        has_date = bool(_explicit_dates(s, pub_d))
        marked = bool(ACTUAL_MARK.search(s))
        if require_date and not has_date:
            continue
        for fuel in ("gasoline", "diesel", "kerosene"):
            d = _fuel_direction(s, fuel)
            if d is None:
                continue
            amt = _amt_for_fuel(s, fuel)
            if amt is None:
                continue
            lo, hi, kind = amt
            if kind == "range":
                continue
            # 'single' (P2.90) is specific enough to trust when the sentence
            # is dated or marked as announced/implemented; 'up_to' needs the
            # same — undated, unmarked figures are usually recaps or nav junk
            if not (has_date or marked):
                continue
            v = hi if kind == "up_to" else lo
            rows.append({"effective_date": tue, "fuel": fuel,
                         "delta": round(d * v, 2),
                         "quote": re.sub(r"\s+", " ", s).strip()[:200]})
    return rows


LABELS = ROOT / "data" / "raw" / "doe_adjustments.csv"


def write_labels(cands: list[dict]) -> int:
    """Aggregate per-article label candidates into doe_adjustments.csv.

    Multiple outlets report the same adjustment — keep the largest cluster
    of agreeing values (±0.20) so one sloppy parse can't corrupt the label.
    Rows are tagged
    source_pdf='newswk:...' and lose to any authoritative (DOE PDF/press/CMS)
    row for the same key (enforced in build_panel and here on rewrite).
    """
    today = pd.Timestamp.now().normalize()
    # labels record ACTUAL adjustments — purge any future-dated newswk rows
    # left by forecast sentences mis-parsed as actuals
    if LABELS.exists():
        prev = pd.read_csv(LABELS, parse_dates=["effective_date"])
        is_nw_prev = prev["source_pdf"].astype(str).str.startswith("newswk:")
        stale = is_nw_prev & (prev["effective_date"] > today)
        if stale.any():
            atomic_write_csv(prev[~stale], LABELS)
    if not cands:
        return 0
    df = pd.DataFrame(cands)
    # same guard on the write path: a future effective_date is always a
    # forecast mis-parsed as an actual (e.g. Monday articles about Tuesday)
    df = df[df["effective_date"] <= today]
    if df.empty:
        return 0
    # market consensus per (forecast_date, fuel) — independent evidence used
    # to break ties between disagreeing label clusters
    cons = {}
    if OUT.exists():
        for _, r in pd.read_csv(OUT).iterrows():
            cons.setdefault(pd.Timestamp(r["forecast_date"]), {})[r["fuel"]] = (
                float(r["est_delta_low"]), float(r["est_delta_high"]))
    agg_rows = []
    for (tue, fuel), g in df.groupby(["effective_date", "fuel"]):
        # cluster values within 0.20 — outlets report the same adjustment,
        # so the biggest agreeing cluster wins; ties break toward the
        # market-consensus range, then toward the median
        vals = sorted(g["delta"].unique())
        med = float(g["delta"].median())
        cb = cons.get(pd.Timestamp(tue), {}).get(fuel)
        best, best_key = None, None
        for v in vals:
            cg = g[(g["delta"] - v).abs() <= 0.20]
            mean = float(cg["delta"].mean())
            cdist = 0.0
            if cb:
                lo, hi = cb
                if mean < lo - 0.15:
                    cdist = lo - 0.15 - mean
                elif mean > hi + 0.15:
                    cdist = mean - (hi + 0.15)
            key = (cg["source"].nunique(), -cdist, -abs(mean - med))
            if best_key is None or key > best_key:
                best_key, best = key, cg
        agg_rows.append({
            "effective_date": tue, "fuel": fuel,
            "delta_php_l": round(float(best["delta"].mean()), 2),
            "source_pdf": "newswk:" + "+".join(sorted(g["source"].unique()))[:120],
        })
    agg = pd.DataFrame(agg_rows)
    if LABELS.exists():
        old = pd.read_csv(LABELS, parse_dates=["effective_date"])
    else:
        old = pd.DataFrame(columns=["effective_date", "fuel",
                                    "delta_php_l", "source_pdf"])
    new_keys = set(zip(agg["effective_date"], agg["fuel"]))
    is_nw = old["source_pdf"].astype(str).str.startswith("newswk:")
    # refresh: drop stale newswk rows for keys we're rewriting
    old = old[~(is_nw & old.apply(
        lambda r: (r["effective_date"], r["fuel"]) in new_keys, axis=1))]
    merged = pd.concat([old, agg], ignore_index=True)
    merged = (
        dedupe_authoritative_labels(merged)
        .sort_values(["effective_date", "fuel"])
        .reset_index(drop=True)
    )
    atomic_write_csv(merged, LABELS, sanitize=True)
    return len(agg)


FUELPRICE_URL = "https://www.fuelprice.ph/fuel-price-next-week"


def fuelprice_text() -> str | None:
    """fuelprice.ph's next-week page is server-rendered and packs three
    things into one document: the coming week's industry estimates, the
    current week's announced actuals, and several weeks of past adjustments.
    Returns plain text, or None on failure."""
    try:
        r = safe_get(
            FUELPRICE_URL, headers=UA, timeout=20,
            allowed_hosts=("fuelprice.ph",), allow_http=False,
        )
        if r.status_code != 200:
            return None
        h = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", r.text)
        h = re.sub(r"(?s)<[^>]+>", " ", h)
        return ihtml.unescape(re.sub(r"\s+", " ", h)).strip()
    except (requests.RequestException, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=10)
    args = ap.parse_args()

    # author-page items first — freshest, straight from the source
    items = abs_cbn_author_items() + rss_items()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=args.days)
    cand = []
    for it in items:
        if not it["pub"] or it["pub"] < cutoff:
            continue
        title_desc = it["title"] + " " + it["desc"]
        if SKIP.search(title_desc) or not FUEL_RE.search(title_desc):
            continue
        # apiclick links hide the outlet — resolve first, filter on real URL below
        cand.append(it)
    print(f"{len(items)} RSS items, {len(cand)} fuel-related candidates")

    rows = []
    label_cands = []
    for it in cand[:30]:
        real = resolve_link(it["link"])
        if not real:
            print(f"  [skip] unresolved/non-PH: {it['title'][:70]}")
            continue
        try:
            text = article_text(real)
        except Exception as e:
            print(f"  [err] {real}: {type(e).__name__}: {e}")
            continue
        outlet = urllib.parse.urlsplit(real).hostname or ""
        if outlet.startswith("www."):
            outlet = outlet[4:]
        fc = extract_forecast(text, pub=it["pub"])
        for lr in extract_labels(text, it["title"], it["pub"]):
            lr["source"] = outlet
            label_cands.append(lr)
        if not fc:
            print(f"  [skip] no forecast deltas: {it['title'][:70]}")
            continue
        tue = next_tuesday(it["pub"])
        pub_d = it["pub"].date().isoformat() if it["pub"] is not None else ""
        for fuel, (lo, hi, quote) in fc.items():
            rows.append({
                "forecast_date": str(tue.date()), "fuel": fuel,
                "est_delta_low": round(lo, 2), "est_delta_high": round(hi, 2),
                "source": f"{outlet}:{it['title'][:40]}",
                "quote": quote, "note": "auto-parsed", "url": real,
                "published": pub_d})
        print(f"  [+] {tue.date()} {dict((k, f'{v[0]:+.1f}..{v[1]:+.1f}') for k, v in fc.items())} <- {it['title'][:60]}")
        time.sleep(1.0)

    # fuelprice.ph — dedicated tracker. Its page mixes forecast estimates
    # with announced actuals, so estimates require forecast wording and
    # labels require an explicit date (undated sentences resolve to the
    # wrong week on this page).
    fp = fuelprice_text()
    if fp:
        today = pd.Timestamp.now().normalize()
        fc = extract_forecast(fp, pub=today, require_mark=True)
        for lr in extract_labels(fp, "fuelprice.ph weekly tracker", today,
                                 require_date=True):
            lr["source"] = "fuelprice.ph"
            label_cands.append(lr)
        if fc:
            tue = next_tuesday(today)
            for fuel, (lo, hi, quote) in fc.items():
                rows.append({
                    "forecast_date": str(tue.date()), "fuel": fuel,
                    "est_delta_low": round(lo, 2),
                    "est_delta_high": round(hi, 2),
                    "source": "fuelprice.ph:next-week",
                    "quote": quote, "note": "auto-parsed", "url": FUELPRICE_URL,
                    "published": str(today.date())})
            print(f"  [+] {tue.date()} fuelprice.ph "
                  f"{dict((k, f'{v[0]:+.1f}..{v[1]:+.1f}') for k, v in fc.items())}")

    n_lab = write_labels(label_cands)
    if n_lab:
        print(f"wrote {n_lab} news-reported label rows -> {LABELS}")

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
    atomic_write_csv(merged, OUT, sanitize=True)
    print(f"wrote {OUT} ({len(merged)} rows total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
