"""fuel-forecast-ph — weekly DOE pump-price adjustment forecaster.

Run:  .venv312/Scripts/python.exe -m streamlit run app.py
"""
import html as ihtml
import json
import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="fuel-forecast-ph", page_icon=None, layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown('<meta http-equiv="refresh" content="600">', unsafe_allow_html=True)

# ---------- design system ----------
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
  html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .stApp {
    background:
      radial-gradient(1200px 500px at 80% -10%, rgba(212,169,78,0.05), transparent 60%),
      #0b0c0f;
    color: #e8e6e3;
  }
  #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; }
  .block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1180px; }

  /* ---------- header ---------- */
  .eyebrow { font-size: 0.68rem; letter-spacing: 0.24em; text-transform: uppercase;
             color: #7d766a; margin-bottom: 0.55rem; font-weight: 500; }
  .eyebrow b { color: #d4a94e; font-weight: 600; }
  .title { font-size: 2rem; font-weight: 700; letter-spacing: -0.02em;
           color: #f4f1ea; line-height: 1.1; margin-bottom: 0.3rem; }
  .sub { font-size: 0.82rem; color: #8a8578; margin-bottom: 1.4rem; }

  .chip-row { display: flex; flex-wrap: nowrap; gap: 0.45rem; align-items: center;
              justify-content: space-between; width: 100%; margin-bottom: 1.6rem; }
  @media (max-width: 820px) {
    .chip-row { flex-wrap: wrap; justify-content: flex-start; }
  }
  .chip { display: inline-flex; align-items: center; gap: 0.45rem;
          font-size: 0.70rem; color: #b5b0a4; background: #14161b;
          border: 1px solid #26292f; border-radius: 999px; padding: 0.32rem 0.75rem;
          white-space: nowrap; }
  .chip .k { color: #6b675f; font-size: 0.60rem; letter-spacing: 0.12em;
             text-transform: uppercase; }
  .chip .v { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: #e8e6e3; }
  .chip.warn { border-color: rgba(214,154,90,.45); color: #d9a86a; }
  .chip .dot-live { width: 6px; height: 6px; border-radius: 50%;
                    background: #6ea078; display: inline-block; }
  .mono { font-family: 'IBM Plex Mono', monospace; }

  /* ---------- cards ---------- */
  .fuel-pill { display: inline-flex; align-items: center; gap: 0.5rem;
               font-size: 0.7rem; font-weight: 600; letter-spacing: 0.14em;
               text-transform: uppercase; color: #cfcabf; }
  .fuel-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block;
              box-shadow: 0 0 8px 0 currentColor; }
  .dir-badge { display: inline-block; font-size: 0.66rem; font-weight: 600;
               letter-spacing: 0.14em; text-transform: uppercase;
               padding: 0.26rem 0.65rem; border-radius: 999px; }
  .dir-up   { background: rgba(214,90,74,.13);  color: #e8907f; border: 1px solid rgba(214,90,74,.32); }
  .dir-down { background: rgba(110,160,120,.13); color: #8fc79b; border: 1px solid rgba(110,160,120,.32); }
  .dir-flat { background: rgba(150,150,150,.11); color: #a8a49b; border: 1px solid rgba(150,150,150,.28); }

  .hero { font-family: 'IBM Plex Mono', monospace; font-size: 2.1rem; font-weight: 600;
          color: #f4f1ea; line-height: 1; font-variant-numeric: tabular-nums;
          letter-spacing: -0.02em; }
  .hero.up { color: #e8907f; } .hero.down { color: #8fc79b; } .hero.flat { color: #a8a49b; }
  .hero-label { font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase;
                color: #6b675f; margin-top: 0.35rem; }

  .price-compare { display: flex; background: #101216; border: 1px solid #23262d;
                   border-radius: 10px; overflow: hidden; margin-top: 1.1rem; }
  .price-cell { flex: 1; padding: 0.7rem 0.9rem; }
  .price-cell + .price-cell { border-left: 1px solid #23262d; }
  .price-cell .pl { font-size: 0.6rem; letter-spacing: 0.14em; text-transform: uppercase;
                    color: #6b675f; margin-bottom: 0.25rem; }
  .price-cell .pv { font-family: 'IBM Plex Mono', monospace; font-size: 1.05rem;
                    font-weight: 500; color: #e8e6e3; font-variant-numeric: tabular-nums; }
  .price-cell.next .pv { color: #d4a94e; }
  .price-cell .pd { font-size: 0.62rem; color: #6b675f; margin-top: 0.2rem;
                    font-variant-numeric: tabular-nums; }

  /* segmented probability bar */
  .probbar { display: flex; height: 8px; border-radius: 999px; overflow: hidden;
             background: #1b1e24; margin-top: 1.1rem; }
  .probbar .seg-hike    { background: #d65a4a; }
  .probbar .seg-rollback{ background: #4e8a63; }
  .probbar .seg-flat    { background: #4a4d55; }
  .prob-legend { display: flex; gap: 1rem; margin-top: 0.5rem; flex-wrap: wrap; }
  .prob-legend .li { display: inline-flex; align-items: center; gap: 0.4rem;
                     font-size: 0.68rem; color: #9a958a; }
  .prob-legend .sw { width: 8px; height: 8px; border-radius: 2px; display: inline-block; }
  .prob-legend .lv { font-family: 'IBM Plex Mono', monospace; color: #d8d4c8;
                     font-variant-numeric: tabular-nums; }

  /* market consensus */
  .mkt-box { margin-top: 1.1rem; padding: 0.75rem 0.85rem; border-radius: 10px;
             background: rgba(212,169,78,0.05); border: 1px solid rgba(212,169,78,0.16); }
  .mkt-range { font-family: 'IBM Plex Mono', monospace; font-size: 0.95rem;
               font-weight: 500; color: #e8d9ae; font-variant-numeric: tabular-nums; }
  .mkt-links { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.55rem; }
  .mkt-link { font-size: 0.66rem; letter-spacing: 0.06em; text-transform: uppercase;
              color: #c8a24a; text-decoration: none; border: 1px solid rgba(200,162,74,0.35);
              border-radius: 999px; padding: 0.2rem 0.6rem; background: rgba(200,162,74,0.07);
              transition: background .15s; }
  a.mkt-link:hover { background: rgba(200,162,74,0.16); }
  .mkt-quote { margin-top: 0.6rem; font-size: 0.72rem; line-height: 1.55; color: #8d887c;
               font-style: italic; border-left: 2px solid rgba(200,162,74,0.3);
               padding-left: 0.7rem; }
  .mkt-agree { font-size: 0.58rem; letter-spacing: 0.1em; text-transform: uppercase;
               padding: 0.15rem 0.5rem; border-radius: 999px; white-space: nowrap; }
  .mkt-agree.yes { color: #8fc79b; border: 1px solid rgba(110,160,120,0.35);
                   background: rgba(110,160,120,0.08); }
  .mkt-agree.no  { color: #d9a86a; border: 1px solid rgba(214,154,90,0.35);
                   background: rgba(214,154,90,0.08); }

  /* drivers */
  .drivers { margin-top: 1.15rem; border-top: 1px solid #1f2229; padding-top: 0.8rem; }
  .drivers-title { font-size: 0.62rem; letter-spacing: 0.16em; text-transform: uppercase;
                   color: #6b675f; margin-bottom: 0.55rem; }
  .driver { display: flex; align-items: baseline; justify-content: space-between;
            gap: 0.6rem; padding: 0.28rem 0; font-size: 0.76rem; }
  .driver .fname { color: #b5b1a8; }
  .driver .fname .tech { display: block; font-family: 'IBM Plex Mono', monospace;
                         font-size: 0.6rem; color: #5f5b53; margin-top: 0.1rem; }
  .driver .c { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
               font-variant-numeric: tabular-nums; white-space: nowrap; }
  .driver .c.pos { color: #d98a7c; } .driver .c.neg { color: #8fc79b; }

  .card-foot { margin-top: auto; padding-top: 0.9rem; font-size: 0.68rem;
               color: #5f5b53; line-height: 1.5; }
  .justify { text-align: justify; }
  .muted { color: #8a8578; }

  /* ---------- sections ---------- */
  .section-label { font-size: 0.7rem; letter-spacing: 0.22em; text-transform: uppercase;
                   color: #8a8578; margin: 2.4rem 0 0.9rem; font-weight: 600; }
  .forecast-date { font-family: 'IBM Plex Mono', monospace; color: #d4a94e; }

  .empty-state { border: 1px dashed #2a2d34; border-radius: 14px; padding: 2.2rem 1.5rem;
                 text-align: center; color: #8a8578; }
  .empty-state .ic { font-size: 1.6rem; color: #5f5b53; display: block; margin-bottom: 0.6rem; }
  .empty-state .t { font-size: 0.85rem; color: #b5b1a8; font-weight: 600; margin-bottom: 0.3rem; }
  .empty-state .d { font-size: 0.76rem; line-height: 1.6; max-width: 460px;
                    margin: 0 auto; }

  .callout-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
  @media (max-width: 820px) { .callout-grid { grid-template-columns: 1fr; } }
  .callout { background: #121419; border: 1px solid #23262d; border-radius: 12px;
             padding: 1.1rem 1.25rem; }
  .callout h4 { font-size: 0.68rem; letter-spacing: 0.16em; text-transform: uppercase;
                color: #8a8578; margin: 0 0 0.7rem; font-weight: 600; }
  .callout ul { margin: 0; padding-left: 1.1rem; }
  .callout li { font-size: 0.78rem; color: #a5a094; line-height: 1.65; margin-bottom: 0.35rem; }

  /* scorecard */
  .score-wrap { overflow-x: auto; }
  .score-table { width: 100%; border-collapse: collapse; font-size: 0.78rem; }
  .score-table th { font-size: 0.6rem; letter-spacing: 0.14em; text-transform: uppercase;
                    color: #6b675f; text-align: left; padding: 0.45rem 0.7rem;
                    border-bottom: 1px solid #23262d; font-weight: 600; white-space: nowrap; }
  .score-table td { padding: 0.55rem 0.7rem; border-bottom: 1px solid #1c1f26;
                    color: #b5b1a8; vertical-align: top; }
  .score-table tr:last-child td { border-bottom: none; }
  .score-table .mono { font-family: 'IBM Plex Mono', monospace;
                       font-variant-numeric: tabular-nums; }
  .score-table .src-links { display: flex; flex-wrap: wrap; gap: 0.3rem; margin-top: 0.35rem; }
  .score-table .res-ok { color: #8fc79b; font-weight: 600; }
  .score-table .res-miss { color: #d98a7c; font-weight: 600; }
  .score-table .quote-cell { font-size: 0.7rem; color: #8d887c; font-style: italic;
                             max-width: 340px; line-height: 1.5; }

  /* gaswatch pump prices */
  .gaswatch-stat .gs-l { font-size: 0.62rem; letter-spacing: 0.12em;
                         text-transform: uppercase; color: #6b675f; }
  .gaswatch-stat .gs-v { font-family: 'IBM Plex Mono', monospace;
                         font-size: 1.5rem; font-weight: 600; color: #e8e4d8;
                         font-variant-numeric: tabular-nums; margin-top: 0.2rem; }
  .gaswatch-stat .gs-u { font-size: 0.75rem; color: #8a8578; font-weight: 400; }
  .gaswatch-stat .gs-d { font-family: 'IBM Plex Mono', monospace;
                         font-size: 0.68rem; margin-top: 0.15rem; min-height: 0.9rem; }
  .callout li b { color: #d8d4c8; font-weight: 600; }
  .callout .mono { color: #c8a24a; }

  .stButton>button { background: #171a20; color: #e8e6e3; border: 1px solid #2c2f36;
                     border-radius: 8px; font-size: 0.78rem; min-height: 2.4rem; }
  .stButton>button:hover { border-color: #d4a94e; color: #d4a94e; }
  .stAlert { border-radius: 10px; }
  [data-testid="stDataFrame"] { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

PANEL = ROOT / "data" / "processed" / "weekly_panel.csv"
if not PANEL.exists():
    st.error("Panel missing — run `src/build_panel.py` first.")
    st.stop()

panel = pd.read_csv(PANEL, parse_dates=["effective_date"])
last_date = pd.Timestamp(panel["effective_date"].max())
age_days = (pd.Timestamp.today().normalize() - last_date).days
next_tue = last_date + timedelta(days=(1 - last_date.weekday()) % 7 or 7)
panel_mtime = pd.Timestamp(PANEL.stat().st_mtime, unit="s")

# ---------- header ----------
st.markdown('<div class="eyebrow">made by <b>co240038</b> · weekly adjustment forecaster</div>',
            unsafe_allow_html=True)
st.markdown('<div class="title">Fuel price outlook</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub">Forecast for the DOE adjustment effective '
            f'<span class="forecast-date">{next_tue:%A, %B %d, %Y}</span></div>',
            unsafe_allow_html=True)

# ---------- controls + status chips ----------
hc1, hc2 = st.columns([1, 4])
with hc1:
    update_clicked = st.button(
        "Update data", width="stretch",
        help="Fetch DOE + market + BSP + EIA, rebuild panel. Runs locally "
             "only — the scheduled sync handles GitHub/Streamlit Cloud.")
with hc2:
    chips = [
        ("next adjustment", f"{next_tue:%a, %b %d}"),
        ("data as of", f"{last_date:%b %d, %Y} · {age_days}d ago"),
        ("data sync", "2× daily · 9AM/9PM PH"),
        ("last synced", f"{panel_mtime:%b %d, %H:%M}"),
    ]
    chip_html = "".join(
        f'<span class="chip"><span class="k">{k}</span>'
        f'<span class="v">{v}</span></span>' for k, v in chips)
    sync_age = (pd.Timestamp.now() - panel_mtime).days
    if sync_age > 4 or age_days > 8:
        why = (f"sync overdue ({sync_age}d)" if sync_age > 4
               else "data may be stale")
        chip_html += ('<span class="chip warn"><span class="k">status</span>'
                      f'<span class="v">{why}</span></span>')
    st.markdown(f'<div class="chip-row">{chip_html}</div>', unsafe_allow_html=True)

if update_clicked:
    env = dict(os.environ)
    try:
        if st.secrets.get("EIA_API_KEY"):
            env["EIA_API_KEY"] = st.secrets["EIA_API_KEY"]
    except Exception:
        pass
    with st.status("Updating data — fetching DOE, market, BSP, EIA…", expanded=True) as status:
        rc = subprocess.call(
            [sys.executable, "src/weekly_update.py"],
            cwd=ROOT, env=env)
        if rc == 0:
            status.update(label="Update complete — reloading", state="complete")
            st.rerun()
        else:
            status.update(label="Update failed — see terminal output", state="error")

# ---------- predictions ----------
@st.cache_data(show_spinner=False)
def _run_models(p: pd.DataFrame) -> dict:
    from predict import predict_next
    return predict_next(p)


with st.spinner("Running models…"):
    from predict import log_predictions
    pred = _run_models(panel)
    log_predictions(pred)

fuel_meta = [("Gasoline", "gasoline", "#d4a94e"), ("Diesel", "diesel", "#7fa8c9"),
             ("Kerosene", "kerosene", "#9a8fb8")]
# National average pump prices (₱/L) anchored to the week of 2026-11-24,
# source: fuelprice.ph city-weighted national averages (verified 2026-12-11:
# gasoline 91 = 68.69, diesel = 84.44, kerosene = 108.98).
PRICE_ANCHORS = {
    "gasoline": (68.69, pd.Timestamp("2026-11-24")),
    "diesel": (84.44, pd.Timestamp("2026-11-24")),
    "kerosene": (108.98, pd.Timestamp("2026-11-24")),
}
DIR_CLASS = {"hike": "dir-up", "rollback": "dir-down", "flat": "dir-flat"}
DIR_TEXT = {"hike": "Increase", "rollback": "Decrease", "flat": "Steady"}
HERO_CLS = {"hike": "up", "rollback": "down", "flat": "flat"}

# human-readable labels for raw feature names
FEATURE_LABELS = {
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


def feat_label(name: str) -> tuple[str, str]:
    """Return (display name, sub-label) for a raw feature name."""
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("wb_"):
        return ("World Bank", name[3:].replace(",", "").strip())
    return (name.replace("_", " "), "")


@st.cache_data(ttl=21600, show_spinner=False)
def _fuelprice_latest() -> dict:
    """Latest city-weighted national pump-price average per fuel, parsed
    from fuelprice.ph's public history pages — anchors the 'current price'
    estimate so it tracks reality instead of drifting from a manual base."""
    out = {}
    for key, param in [("gasoline", "ron"), ("diesel", "diesel"),
                       ("kerosene", "kerosene")]:
        try:
            r = requests.get(
                "https://www.fuelprice.ph/fuel-price-history"
                f"?fuel={param}",
                headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            i = r.text.find("var WEEKS")
            j = r.text.find("];", i)
            arr = json.loads(r.text[r.text.find("=", i) + 1:j + 1])
            wk = [w for w in arr
                  if not w.get("gap") and w.get("v") is not None][-1]
            out[key] = (pd.Timestamp(wk["key"]), float(wk["v"]))
        except Exception:
            continue
    return out


def est_price(key: str) -> float:
    """Estimated current pump price (₱/L) = latest fuelprice.ph national
    average + cumulative DOE deltas since that week. Falls back to the
    manual PRICE_ANCHORS base if fuelprice.ph is unreachable."""
    target = f"y_{key}"
    fp = _fuelprice_latest().get(key)
    base_date, base = fp if fp is not None else (
        PRICE_ANCHORS[key][1], PRICE_ANCHORS[key][0])
    hist = panel.loc[panel["effective_date"] > base_date,
                     ["effective_date", target]].dropna()
    return base + (float(hist[target].sum()) if len(hist) else 0.0)


MKT_CSV = ROOT / "data" / "raw" / "market_estimates.csv"


def market_estimate(fuel: str, fdate) -> dict | None:
    """Consensus market estimate for `fuel` in forecast week `fdate`."""
    if not MKT_CSV.exists():
        return None
    mkt = pd.read_csv(MKT_CSV)
    mkt = mkt[(mkt["forecast_date"] == str(fdate.date())) & (mkt["fuel"] == fuel)]
    mkt = mkt.dropna(subset=["est_delta_low", "est_delta_high"])
    if mkt.empty:
        return None
    lo, hi = mkt["est_delta_low"].min(), mkt["est_delta_high"].max()
    src = mkt.iloc[0]
    links = []
    if "url" in mkt.columns:
        for _, r in mkt.drop_duplicates(subset=["source"]).iterrows():
            u = str(r.get("url", ""))
            name = str(r.get("source", "")).split(":")[0].strip()
            if u.startswith(("http://", "https://")) and name:
                links.append({"name": name, "url": u})
    return {"low": lo, "high": hi,
            "dir": "rollback" if (lo + hi) / 2 < -0.05 else
                   "hike" if (lo + hi) / 2 > 0.05 else "flat",
            "source": str(src.get("source", "")),
            "quote": str(src.get("quote", "")),
            "links": links}


cols = st.columns(3, gap="medium")
for col, (label, key, dot) in zip(cols, fuel_meta):
    info = pred["fuels"].get(key, {})
    with col:
        card = st.container(border=True, height="stretch")
        with card:
            st.markdown(
                f'<span class="fuel-pill"><span class="fuel-dot" '
                f'style="background:{dot};color:{dot}"></span>{label}</span>',
                unsafe_allow_html=True)
            if "direction" not in info:
                st.markdown('<div class="card-foot">insufficient data</div>',
                            unsafe_allow_html=True)
                continue
            d = info["direction"]
            delta = info["expected_delta_php_l"]
            sign = "+" if delta >= 0 else "−"
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:0.6rem;margin-top:0.7rem">'
                f'<span class="dir-badge {DIR_CLASS.get(d, "dir-flat")}">'
                f'{DIR_TEXT.get(d, d)}</span></div>',
                unsafe_allow_html=True)
            st.markdown(
                f'<div class="hero {HERO_CLS.get(d, "flat")}" '
                f'style="margin-top:0.8rem">{sign}{abs(delta):.2f}</div>'
                f'<div class="hero-label">₱/L expected change</div>',
                unsafe_allow_html=True)

            probs = info["probabilities"]
            cur = est_price(key)
            nxt = cur + delta
            st.markdown(
                '<div class="price-compare">'
                '<div class="price-cell"><div class="pl">Now</div>'
                f'<div class="pv">₱{cur:.2f}</div>'
                '<div class="pd">national avg est.</div></div>'
                '<div class="price-cell next"><div class="pl">Next est.</div>'
                f'<div class="pv">₱{nxt:.2f}</div>'
                f'<div class="pd">{sign}{abs(delta):.2f} ₱/L</div></div>'
                '</div>', unsafe_allow_html=True)

            ph, pr, pf = (probs.get("hike", 0), probs.get("rollback", 0),
                          probs.get("flat", 0))
            st.markdown(
                '<div class="probbar">'
                f'<div class="seg-hike" style="width:{ph:.1%}"></div>'
                f'<div class="seg-rollback" style="width:{pr:.1%}"></div>'
                f'<div class="seg-flat" style="width:{pf:.1%}"></div>'
                '</div>'
                '<div class="prob-legend">'
                f'<span class="li"><span class="sw" style="background:#d65a4a"></span>'
                f'hike <span class="lv">{ph:.0%}</span></span>'
                f'<span class="li"><span class="sw" style="background:#4e8a63"></span>'
                f'rollback <span class="lv">{pr:.0%}</span></span>'
                f'<span class="li"><span class="sw" style="background:#4a4d55"></span>'
                f'flat <span class="lv">{pf:.0%}</span></span>'
                '</div>', unsafe_allow_html=True)

            mkt = market_estimate(key, next_tue)
            if mkt:
                arrow = {"rollback": "↓", "hike": "↑", "flat": "→"}.get(mkt["dir"], "→")
                # compare street vs the PRE-BLEND model call — after blending
                # the headline direction would trivially agree with itself.
                # When a blend was applied, label it "base model" so it's
                # clear which call is being compared.
                blended = bool(info.get("market_blend"))
                who = "base model" if blended else "model"
                pure_dir = info.get("model_direction", d)
                agree = mkt["dir"] == pure_dir
                agree_html = (
                    f'<span class="mkt-agree {"yes" if agree else "no"}">'
                    f'{who} {"agrees" if agree else "differs"}</span>')
                # quote/source/url come from scraped news CSVs — escape before
                # unsafe_allow_html or a hostile page could inject markup
                links_html = "".join(
                    f'<a class="mkt-link" href="{ihtml.escape(l["url"], quote=True)}" '
                    f'target="_blank" rel="noopener">'
                    f'{ihtml.escape(l["name"])}</a>' for l in mkt["links"])
                if not links_html:
                    links_html = (f'<span class="mkt-link" '
                                  f'style="border-style:dashed">'
                                  f'{ihtml.escape(mkt["source"].split(":")[0])}</span>')
                blend_html = ""
                if info.get("market_blend"):
                    mb = info["market_blend"]
                    blend_html = (
                        f'<div style="font-size:0.68rem;color:#8a8578;'
                        f'margin-top:0.25rem">blended into forecast '
                        f'({mb["weight"]:.0%} weight · '
                        f'{mb["n_sources"]} sources · '
                        f'base model said {pure_dir})</div>')
                st.markdown(
                    f'<div class="mkt-box">'
                    f'<div style="font-size:0.62rem;letter-spacing:0.14em;'
                    f'text-transform:uppercase;color:#8a8578">market consensus</div>'
                    f'<div class="mkt-range" style="margin-top:0.3rem;'
                    f'display:flex;align-items:center;justify-content:space-between;gap:0.6rem">'
                    f'<span>{arrow} ₱{mkt["low"]:+.2f} to ₱{mkt["high"]:+.2f} /L</span>'
                    f'{agree_html}</div>'
                    f'{blend_html}'
                    f'<div class="mkt-links">{links_html}</div>'
                    + (f'<div class="mkt-quote">“{ihtml.escape(mkt["quote"][:170])}”</div>'
                       if mkt["quote"] else "")
                    + '</div>', unsafe_allow_html=True)

            drivers = info.get("top_drivers", [])[:4]
            if drivers:
                rows_html = ""
                for drv in drivers:
                    fname, sub = feat_label(drv["feature"])
                    c = drv["contribution"]
                    cls = "pos" if c > 0 else "neg"
                    arrow_d = "hike" if c > 0 else "rollback"
                    sub_html = (f'<span class="tech">{drv["feature"]}</span>'
                                if sub or drv["feature"] not in FEATURE_LABELS
                                else "")
                    rows_html += (
                        f'<div class="driver"><span class="fname">{fname}'
                        + (f' <span style="color:#6b675f">· {sub}</span>' if sub else "")
                        + sub_html + '</span>'
                        f'<span class="c {cls}">{arrow_d} {c:+.2f}</span></div>')
                st.markdown(
                    f'<div class="drivers"><div class="drivers-title">'
                    f'why the model leans this way</div>{rows_html}</div>',
                    unsafe_allow_html=True)

            hl = info.get("recency_half_life_weeks")
            hl_txt = ("uniform weights" if hl is None
                      else f"{hl:.0f}w recency decay")
            va = info.get("tuning_val_accuracy")
            va_txt = f" · tuning acc {va:.0%}" if va is not None else ""
            st.markdown(
                '<div class="card-foot">'
                f'{info["n_train_weeks"]} weeks trained · {hl_txt}{va_txt} · '
                f'directional confidence, not certainty</div>',
                unsafe_allow_html=True)

# ---------- gaswatch pump prices ----------
GW_CSV = ROOT / "data" / "raw" / "gaswatch_prices.csv"
if GW_CSV.exists():
    gw = pd.read_csv(GW_CSV)
    avg = (gw[gw["scope"] == "metro_avg"]
           .pivot_table(index="week", columns="fuel",
                        values="price_php_l", aggfunc="last")
           .sort_index())
    if len(avg):
        wk = str(avg.index[-1])
        wk_lbl = pd.Timestamp(wk).strftime("%b %d")

        def _stat(col, name):
            cur = avg[col].iloc[-1] if col in avg else None
            if cur is None or pd.isna(cur):
                return ""
            d = ""
            if len(avg) > 1:
                old = avg[col].iloc[-2]
                if pd.notna(old):
                    d = (f'<span class="gaswatch-d " '
                         f'style="color:{"#8fc79b" if cur-old<0 else "#d98a7c"}">'
                         f'{cur-old:+.2f} w/w</span>')
            return (f'<div class="gaswatch-stat"><div class="gs-l">{name}</div>'
                    f'<div class="gs-v">₱{cur:.2f}<span class="gs-u">/L</span></div>'
                    f'<div class="gs-d">{d}</div></div>')

        chart_df = (avg.reset_index()
                    .assign(week=lambda d: pd.to_datetime(d["week"]))
                    .melt("week", var_name="fuel", value_name="price"))
        chart_df["fuel"] = chart_df["fuel"].map(
            {"diesel": "Diesel", "unleaded": "Unleaded 91"})
        gchart = (alt.Chart(chart_df)
                  .mark_line(point=True, strokeWidth=2)
                  .encode(x=alt.X("week:T", title=None,
                                  axis=alt.Axis(format="%b %d", labelAngle=0)),
                          y=alt.Y("price:Q", title="₱/L", axis=alt.Axis(format=".2f")),
                          color=alt.Color("fuel:N",
                                          scale=alt.Scale(
                                              domain=["Diesel", "Unleaded 91"],
                                              range=["#d98a7c", "#7fa8c9"]),
                                          legend=alt.Legend(title=None)),
                          tooltip=[alt.Tooltip("week:T", format="%b %d, %Y"),
                                   "fuel:N", alt.Tooltip("price:Q", title="₱/L",
                                                         format=".2f")])
                  .properties(height=180)
                  .configure_view(strokeWidth=0)
                  .configure_axis(gridColor="#23262d", domainColor="#2a2d34",
                                  tickColor="#2a2d34", labelColor="#8a8578")
                  .configure_legend(labelColor="#b5b1a8", titleColor="#8a8578"))
        age = (pd.Timestamp.now().normalize() - pd.Timestamp(wk)).days
        stale = (' · <span style="color:#d98a7c">upstream data '
                 f'{age}d old — GasWatch may have stopped updating</span>'
                 if age > 14 else '')
        st.markdown(
            '<div class="section-label">Pump prices · GasWatch PH</div>',
            unsafe_allow_html=True)
        with st.container(border=True):
            hc1, hc2 = st.columns([3, 2], gap="medium")
            with hc1:
                st.markdown(
                    '<div style="display:flex;gap:2rem;flex-wrap:wrap">'
                    + _stat("diesel", "Diesel · Metro Manila avg")
                    + _stat("unleaded", "Unleaded 91 · Metro Manila avg")
                    + '</div>'
                    f'<div class="card-foot" style="padding-top:0.6rem">'
                    f'week of {wk_lbl} · station-weighted average · '
                    f'<a href="https://gaswatchph.com/" target="_blank" '
                    f'rel="noopener" style="color:#c8a24a">open live station '
                    f'map ↗</a>{stale}</div>'
                    '<div style="margin-top:0.7rem;font-size:0.66rem;'
                    'color:#5f5b53;line-height:1.5">'
                    'Prices and history are GasWatch PH\u2019s public data, used '
                    'here only as an extra input to improve this forecasting '
                    'model \u2014 I am not affiliated with or endorsed by '
                    'GasWatch PH.</div>',
                    unsafe_allow_html=True)
            with hc2:
                st.altair_chart(gchart, width="stretch")

# ---------- scorecard ----------
st.markdown('<div class="section-label">Forecast scorecard</div>',
            unsafe_allow_html=True)
from scoreboard import scorecard
show = scorecard()
with st.container(border=True):
    if show.empty:
        st.markdown(
            '<div class="empty-state">'
            '<span class="ic">◷</span>'
            '<div class="t">No graded forecasts yet</div>'
            '<div class="d">Every time this page loads, the model’s call for the '
            'next adjustment is logged to <span class="mono">prediction_log.csv</span>. '
            'Once DOE announces the actual change, the forecast, the market '
            'consensus, and reality are graded side by side here — and each new '
            'label retrains the model automatically.</div></div>',
            unsafe_allow_html=True)
    else:
        graded = show[show["model_correct"].notna()]
        if len(graded):
            m_acc = graded["model_correct"].mean()
            st.markdown(
                f'<div style="font-size:0.85rem;color:#b5b1a8;margin-bottom:1rem">'
                f'Model direction accuracy on announced weeks: '
                f'<span class="mono" style="color:#d4a94e;font-weight:600">'
                f'{m_acc:.0%}</span> '
                f'({int(graded["model_correct"].sum())}/{len(graded)})</div>',
                unsafe_allow_html=True)
        show["model_est"] = show.apply(
            lambda r: f"{r['direction']} {r['expected_delta']:+.2f}", axis=1)
        show["actual"] = show["actual_delta"].map(lambda v: f"{v:+.2f}")

        show["model_result"] = show["model_correct"].map(
            {True: "correct", False: "miss"})
        show["market_result"] = show.get("market_correct", pd.Series(dtype=object)).map(
            {True: "correct", False: "miss"}).fillna("—")

        # source links: every market_estimates row carries the article URL it
        # was parsed from — surface them so each graded week is verifiable
        links_map = {}
        if MKT_CSV.exists():
            _m = pd.read_csv(MKT_CSV)
            for _, r in _m.iterrows():
                u = str(r.get("url", ""))
                if not u.startswith(("http://", "https://")):
                    continue
                name = str(r.get("source", "")).split(":")[0].strip()
                if not name:
                    continue
                key = (str(r["forecast_date"])[:10], r["fuel"])
                links_map.setdefault(key, {}).setdefault(name, u)

        def _links_cell(r):
            items = links_map.get((str(r["forecast_date"])[:10], r["fuel"]), {})
            if not items:
                return ""
            return ('<div class="src-links">' + "".join(
                f'<a class="mkt-link" href="{ihtml.escape(u, quote=True)}" '
                f'target="_blank" rel="noopener">{ihtml.escape(n)}</a>'
                for n, u in items.items()) + "</div>")

        def _res_cell(v):
            if v == "correct":
                return '<span class="res-ok">correct</span>'
            if v == "miss":
                return '<span class="res-miss">miss</span>'
            return "—"

        def _num(v):
            try:
                return f"{float(v):+.1f}"
            except (TypeError, ValueError):
                return "—"

        rows_html = []
        for _, r in show.iterrows():
            mkt_html = "—"
            if pd.notna(r.get("market_dir")):
                rng = (f"({_num(r['est_delta_low'])} to "
                       f"{_num(r['est_delta_high'])})")
                mkt_html = (f"{ihtml.escape(str(r['market_dir']))} {rng}"
                            + _links_cell(r))
            q = r.get("quote")
            quote = "" if pd.isna(q) else str(q)
            quote_html = (f'<div class="quote-cell">'
                          f'“{ihtml.escape(quote[:140])}”</div>'
                          if pd.notna(r.get("market_dir"))
                          and quote.strip() else "—")
            rows_html.append(
                "<tr>"
                f'<td class="mono">{ihtml.escape(str(r["forecast_date"])[:10])}</td>'
                f'<td style="text-transform:capitalize">{ihtml.escape(str(r["fuel"]))}</td>'
                f'<td class="mono">{ihtml.escape(str(r["actual"]))}</td>'
                f'<td class="mono">{ihtml.escape(str(r["model_est"]))}</td>'
                f'<td>{_res_cell(r["model_result"])}</td>'
                f'<td>{mkt_html}</td>'
                f'<td>{_res_cell(r["market_result"])}</td>'
                f'<td>{quote_html}</td>'
                "</tr>")
        st.markdown(
            '<div class="score-wrap"><table class="score-table">'
            '<thead><tr><th>week</th><th>fuel</th><th>actual</th>'
            '<th>model est.</th><th>model</th><th>market est. · sources</th>'
            '<th>market</th><th>source quote</th></tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody></table></div>',
            unsafe_allow_html=True)
        st.markdown('<div class="card-foot">Actuals come from DOE adjustment '
                    'labels; the model retrains on them automatically each run, so '
                    'every announced week improves future forecasts.</div>',
                    unsafe_allow_html=True)

# ---------- backtest validation ----------
st.markdown('<div class="section-label">Model validation · walk-forward backtest</div>',
            unsafe_allow_html=True)
HARNESS_JSON = ROOT / "data" / "processed" / "harness_results.json"
with st.container(border=True):
    if not HARNESS_JSON.exists():
        st.markdown(
            '<div class="empty-state"><span class="ic">⌁</span>'
            '<div class="t">No backtest results yet</div>'
            '<div class="d">Run <span class="mono">src/run_harness.py</span> to '
            'walk-forward the production model against baselines.</div></div>',
            unsafe_allow_html=True)
    else:
        hres = json.loads(HARNESS_JSON.read_text())
        vrows = []
        for tgt, variants in hres.items():
            fuel = tgt.replace("y_", "").capitalize()
            for vname, r in variants.items():
                m = r.get("models", {})
                model, pers, doe = (m.get("model", {}), m.get("persistence", {}),
                                    m.get("doe-naive", {}))
                if not model:
                    continue
                m_dir = model.get("dir_acc_argmax", model.get("dir_acc", float("nan")))
                best_base = max(pers.get("dir_acc", 0), doe.get("dir_acc", 0))
                dm = r.get("dm", {}).get("model", {}).get("persistence")
                dm_p = dm[1] if dm else float("nan")
                edge = m_dir - best_base
                if edge > 0.02 and dm_p < 0.05:
                    verdict = '<span class="res-ok">edge (sig.)</span>'
                elif edge > 0.02:
                    verdict = '<span style="color:#d4a94e">modest edge</span>'
                elif edge < -0.02:
                    verdict = '<span class="res-miss">below baseline</span>'
                else:
                    verdict = "≈ baseline"
                vrows.append(
                    f"<tr><td style='text-transform:capitalize'>{ihtml.escape(fuel)}</td>"
                    f"<td class='mono'>{ihtml.escape(vname)}</td>"
                    f"<td class='mono'>{m_dir:.0%}</td>"
                    f"<td class='mono'>{pers.get('dir_acc', float('nan')):.0%}</td>"
                    f"<td class='mono'>{doe.get('dir_acc', float('nan')):.0%}</td>"
                    f"<td class='mono'>{model.get('mae', float('nan')):.2f}</td>"
                    f"<td class='mono'>{pers.get('mae', float('nan')):.2f}</td>"
                    f"<td>{verdict}</td></tr>")
        if vrows:
            st.markdown(
                '<div class="score-wrap"><table class="score-table">'
                '<thead><tr><th>fuel</th><th>setup</th><th>model dir acc</th>'
                '<th>persistence</th><th>doe-naive</th><th>MAE model</th>'
                '<th>MAE persist</th><th>verdict</th></tr></thead>'
                f'<tbody>{"".join(vrows)}</tbody></table></div>',
                unsafe_allow_html=True)
            n_folds = max(r.get("n_folds", 0) for v in hres.values() for r in v.values())
            st.markdown(
                '<div class="card-foot">Expanding-window walk-forward over '
                f'up to {n_folds} out-of-sample weeks per fuel. Direction acc = '
                'argmax-class accuracy; baselines refit each fold. '
                'Leakage checks: shuffle-label collapse + untouched holdout '
                '(see harness_results.json).</div>',
                unsafe_allow_html=True)

# ---------- history ----------
st.markdown('<div class="section-label">Adjustment history</div>',
            unsafe_allow_html=True)
fuel_pick = st.segmented_control(
    "Fuel", ["Gasoline", "Diesel", "Kerosene"],
    default="Gasoline", label_visibility="collapsed")
target = f"y_{fuel_pick.lower()}"
hist = panel[["effective_date", target]].dropna().tail(52).copy()
hist["week"] = hist["effective_date"].dt.strftime("%b %d")
hist["status"] = hist[target].map(
    lambda v: "hike" if v > 0.05 else "rollback" if v < -0.05 else "flat")
hist["delta"] = hist[target].round(2)
hist["bar_color"] = hist["delta"].map(
    lambda v: "#d65a4a" if v > 0.05 else "#4e8a63" if v < -0.05 else "#4a4d55")

# forecast marker: model's call for next_tue, if available for this fuel
fcst = pred["fuels"].get(fuel_pick.lower(), {})
fcst_pt = None
if "expected_delta_php_l" in fcst:
    fcst_pt = pd.DataFrame({
        "effective_date": [pd.Timestamp(next_tue)],
        "delta": [float(fcst["expected_delta_php_l"])],
        "week": ["fcst"], "status": ["forecast"],
        "bar_color": ["#d4a94e"]})

bar = alt.Chart(hist).mark_bar(cornerRadius=2).encode(
    x=alt.X("effective_date:T", title=None, axis=alt.Axis(format="%b %d", labelAngle=0,
                                                         labelColor="#8a8578",
                                                         labelFontSize=9,
                                                         domainColor="#2c2f36",
                                                         tickColor="#2c2f36")),
    y=alt.Y("delta:Q", title="₱/L", axis=alt.Axis(
        gridColor="#23262d", labelColor="#8a8578", labelFontSize=9,
        domainColor="#2c2f36", tickColor="#2c2f36")),
    color=alt.Color("bar_color:N", scale=None, legend=None),
    tooltip=[alt.Tooltip("week:N", title="Week"),
             alt.Tooltip("delta:Q", title="Adjustment (₱/L)", format="+.2f"),
             alt.Tooltip("status:N", title="Direction")],
)
rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#3a3d44", strokeWidth=1).encode(y="y:Q")
chart = bar + rule
if fcst_pt is not None:
    fcst_layer = alt.Chart(fcst_pt).mark_point(
        shape="diamond", size=110, color="#d4a94e", filled=False,
        strokeWidth=2).encode(
        x=alt.X("effective_date:T", title=None),
        y=alt.Y("delta:Q", title=None),
        tooltip=[alt.Tooltip("week:N", title="Week"),
                 alt.Tooltip("delta:Q", title="Forecast (₱/L)", format="+.2f"),
                 alt.Tooltip("status:N", title="Status")])
    chart = chart + fcst_layer
chart = chart.properties(height=240).configure_view(
    strokeWidth=0, continuousHeight=240)
st.altair_chart(
    chart, width="stretch",
    alt=f"Weekly {fuel_pick.lower()} price adjustments, last 52 weeks, "
        f"with model forecast for {next_tue:%b %d}")

# ---------- data downloads ----------
with st.container(horizontal=True, horizontal_alignment="right"):
    st.caption("raw data")
    st.download_button(
        "weekly_panel.csv", PANEL.read_bytes(), "weekly_panel.csv",
        "text/csv", width="content",
        help="Full feature panel used to train the models")
    st.download_button(
        "prediction_log.csv",
        (ROOT / "data" / "processed" / "prediction_log.csv").read_bytes()
        if (ROOT / "data" / "processed" / "prediction_log.csv").exists() else b"",
        "prediction_log.csv", "text/csv", width="content",
        help="Every forecast the model has logged, for grading")

# ---------- method & caveats ----------
st.markdown('<div class="section-label">Method &amp; caveats</div>',
            unsafe_allow_html=True)
panel_weeks = panel["effective_date"].nunique()
st.markdown(f"""
<div class="callout-grid">
  <div class="callout">
    <h4>Model</h4>
    <ul>
      <li>Multinomial logistic regression over <b>hike / rollback / flat</b>,
          one model per fuel.</li>
      <li>Walk-forward evaluation on <span class="mono">{panel_weeks} weeks</span>
          of DOE adjustment labels ({panel['effective_date'].min():%b %Y} –
          {panel['effective_date'].max():%b %Y}).</li>
      <li>Features: Brent crude, USD/PHP, World Bank commodity prices,
          GasWatch PH Metro Manila pump prices, calendar effects.</li>
      <li>Walk-forward backtest (see above): gasoline direction accuracy
          ≈ <b>63–65%</b> vs ≈ 58% persistence; diesel ≈ baselines;
          kerosene trails baselines on direction but wins on magnitude.</li>
    </ul>
  </div>
  <div class="callout">
    <h4>Caveats &amp; limits</h4>
    <ul>
      <li>Edge over baselines is <b>not statistically significant</b>
          (Diebold-Mariano / McNemar p &gt; 0.05 throughout); treat
          direction calls as weak-signal guidance.</li>
      <li>Kerosene's direction model currently underperforms simple
          baselines out-of-sample — its magnitude estimates are still
          better than persistence.</li>
      <li>Mid-2026 labels derive partly from news ranges under the
          EO 110 emergency — noisier ground truth.</li>
      <li>“Now” pump prices are national-average estimates anchored to
          fuelprice.ph, not your local station.</li>
      <li>GasWatch PH pump prices are that project's public data — I am
          not affiliated with or endorsed by them; the data is collected
          only to improve this model.</li>
      <li>Forecasts are directional guidance, not investment advice.</li>
    </ul>
  </div>
</div>
""", unsafe_allow_html=True)
