"""fuel-forecast-ph — weekly DOE pump-price adjustment forecaster.

Run:  .venv312/Scripts/python.exe -m streamlit run app.py
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dashboard_data import (  # noqa: E402
    FUEL_META,
    HARNESS_JSON,
    PANEL_CSV,
    PRED_LOG_CSV,
    PanelSummary,
    build_scorecard_links_map,
    download_csv_bytes,
    est_price,
    feat_label,
    fetch_fuelprice_latest,
    load_backtest_rows,
    load_gaswatch_summary,
    load_market_estimates,
    load_panel,
    market_estimate,
    prepare_history_series,
    record_manual_update_attempt,
    update_cooldown_remaining,
)
from predict import log_predictions, predict_next  # noqa: E402
from scoreboard import scorecard  # noqa: E402
from security import safe_html_text, safe_link_url  # noqa: E402

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Fuel price outlook · co240038",
    page_icon=":material/local_gas_station:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- design system (dark + gold/orange accent, WCAG AA contrast) ----------
st.html(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
  html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .stApp {
    background:
      radial-gradient(1200px 500px at 80% -10%, rgba(212,169,78,0.06), transparent 60%),
      #0b0c0f;
    color: #e8e6e3;
  }
  .block-container { max-width: 1200px; }
  .mono { font-family: 'IBM Plex Mono', monospace; font-variant-numeric: tabular-nums; }

  /* Focus states for keyboard navigation */
  a:focus-visible, summary:focus-visible, button:focus-visible, [tabindex]:focus-visible {
    outline: 2px solid #d4a94e !important;
    outline-offset: 2px !important;
    border-radius: 6px;
  }

  /* Header */
  .eyebrow {
    font-size: 0.72rem; letter-spacing: 0.2em; text-transform: uppercase;
    color: #a59f92; margin-bottom: 0.45rem; font-weight: 500;
  }
  .eyebrow b { color: #e0b85c; font-weight: 600; }
  .page-title {
    font-size: clamp(1.65rem, 2.5vw, 2.15rem); font-weight: 700;
    letter-spacing: -0.02em; color: #f6f3ec; line-height: 1.12; margin: 0 0 0.35rem;
  }
  .sub { font-size: 0.88rem; color: #b5b0a4; margin-bottom: 1.15rem; }
  .forecast-date { font-family: 'IBM Plex Mono', monospace; color: #e0b85c; font-weight: 600; }

  /* Metadata chips */
  .chip-row {
    display: flex; flex-wrap: nowrap; gap: 0.36rem; align-items: center;
    justify-content: space-between; width: 100%; margin: 0;
  }
  @media (max-width: 960px) {
    .chip-row { flex-wrap: wrap; justify-content: flex-start; }
  }
  .chip {
    display: inline-flex; align-items: center; gap: 0.38rem;
    font-size: 0.68rem; line-height: 1.25; color: #d6d1c6; background: #14171d;
    border: 1px solid #2b2f38; border-radius: 999px; padding: 0.36rem 0.62rem;
    white-space: nowrap;
  }
  .chip .k {
    color: #9e988b; font-size: 0.58rem; letter-spacing: 0.09em; text-transform: uppercase;
  }
  .chip .v { font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; color: #f0ece3; }
  .chip.warn {
    border-color: rgba(224,168,78,0.55); background: rgba(224,168,78,0.09); color: #f0c97d;
  }
  .chip.warn .k, .chip.warn .v { color: #f0c97d; }

  /* Honest uncertainty strip */
  .uncertainty-banner {
    display: flex; flex-wrap: wrap; gap: 0.65rem 1.25rem; align-items: center;
    background: #13151b; border: 1px solid #2c2f38; border-left: 3px solid #d4a94e;
    border-radius: 10px; padding: 0.7rem 1rem; margin: 0.65rem 0 1.25rem;
    font-size: 0.8rem; color: #cfc9bc; line-height: 1.45;
  }
  .uncertainty-banner strong { color: #f0ece3; }
  .unc-tag {
    display: inline-flex; align-items: center; gap: 0.35rem;
    font-size: 0.68rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    padding: 0.2rem 0.55rem; border-radius: 999px;
    background: rgba(212,169,78,0.14); color: #e8c46d; border: 1px solid rgba(212,169,78,0.35);
    white-space: nowrap;
  }
  .unc-tag.warn {
    background: rgba(217,138,124,0.14); color: #f0a89b; border-color: rgba(217,138,124,0.4);
  }

  /* Fuel cards */
  .card-head {
    display: flex; align-items: center; justify-content: space-between;
    gap: 0.6rem; flex-wrap: wrap;
  }
  .fuel-pill {
    display: inline-flex; align-items: center; gap: 0.5rem;
    font-size: 0.76rem; font-weight: 600; letter-spacing: 0.14em;
    text-transform: uppercase; color: #e8e3d9;
  }
  .fuel-dot {
    width: 9px; height: 9px; border-radius: 50%; display: inline-block;
    box-shadow: 0 0 8px 0 currentColor;
  }
  .dir-badge {
    display: inline-flex; align-items: center; gap: 0.32rem;
    font-size: 0.7rem; font-weight: 600; letter-spacing: 0.1em;
    text-transform: uppercase; padding: 0.26rem 0.68rem; border-radius: 999px;
  }
  .dir-up   { background: rgba(214,90,74,0.16);  color: #f3a698; border: 1px solid rgba(214,90,74,0.42); }
  .dir-down { background: rgba(110,160,120,0.16); color: #a1d9ad; border: 1px solid rgba(110,160,120,0.42); }
  .dir-flat { background: rgba(160,160,165,0.14); color: #c4c0b8; border: 1px solid rgba(160,160,165,0.36); }

  .hero-block {
    margin-top: 0.85rem; padding: 0.75rem 0.9rem; border-radius: 10px;
    background: #101217; border: 1px solid #242730;
  }
  .hero-block.up   { border-color: rgba(214,90,74,0.35); background: rgba(214,90,74,0.06); }
  .hero-block.down { border-color: rgba(110,160,120,0.35); background: rgba(110,160,120,0.06); }
  .hero-row { display: flex; align-items: baseline; justify-content: space-between; gap: 0.5rem; }
  .hero {
    font-family: 'IBM Plex Mono', monospace; font-size: 2.25rem; font-weight: 600;
    color: #f4f1ea; line-height: 1; font-variant-numeric: tabular-nums; letter-spacing: -0.02em;
  }
  .hero.up { color: #f3a698; } .hero.down { color: #a1d9ad; } .hero.flat { color: #c4c0b8; }
  .hero-unit { font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem; color: #b5b0a4; }
  .hero-label {
    font-size: 0.7rem; letter-spacing: 0.1em; text-transform: uppercase;
    color: #a59f92; margin-top: 0.35rem;
  }

  .price-compare {
    display: flex; background: #101216; border: 1px solid #252831;
    border-radius: 10px; overflow: hidden; margin-top: 0.85rem;
  }
  .price-cell { flex: 1; padding: 0.68rem 0.85rem; }
  .price-cell + .price-cell { border-left: 1px solid #252831; }
  .price-cell .pl {
    font-size: 0.65rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: #9e988b; margin-bottom: 0.22rem;
  }
  .price-cell .pv {
    font-family: 'IBM Plex Mono', monospace; font-size: 1.05rem; font-weight: 600;
    color: #f0ece3; font-variant-numeric: tabular-nums;
  }
  .price-cell.next .pv { color: #e0b85c; }
  .price-cell .pd { font-size: 0.68rem; color: #9e988b; margin-top: 0.18rem; }

  /* Probability bar */
  .prob-wrap { margin-top: 0.95rem; }
  .prob-head {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 0.67rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: #9e988b; margin-bottom: 0.38rem;
  }
  .probbar {
    display: flex; height: 11px; border-radius: 999px; overflow: hidden;
    background: #1b1e25; border: 1px solid #272b34;
  }
  .probbar .seg-hike     { background: #d65a4a; }
  .probbar .seg-rollback { background: #4e8a63; }
  .probbar .seg-flat     { background: #5a5e69; }
  .prob-grid {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.35rem; margin-top: 0.45rem;
  }
  .prob-item {
    display: flex; align-items: center; justify-content: space-between; gap: 0.25rem;
    background: #101217; border: 1px solid #22252d; border-radius: 6px;
    padding: 0.24rem 0.45rem; font-size: 0.7rem; color: #b5b0a4;
  }
  .prob-item .lbl { display: inline-flex; align-items: center; gap: 0.28rem; white-space: nowrap; }
  .prob-item .lv {
    font-family: 'IBM Plex Mono', monospace; color: #f0ece3; font-weight: 600;
    font-variant-numeric: tabular-nums;
  }

  /* Market consensus */
  .mkt-box {
    margin-top: 0.95rem; padding: 0.75rem 0.85rem; border-radius: 10px;
    background: rgba(212,169,78,0.06); border: 1px solid rgba(212,169,78,0.22);
  }
  .mkt-box.empty {
    background: #101217; border: 1px dashed #282c34; color: #9e988b;
  }
  .mkt-title {
    font-size: 0.66rem; letter-spacing: 0.14em; text-transform: uppercase; color: #b8b2a5;
  }
  .mkt-range {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.95rem; font-weight: 600;
    color: #f2e4bc; font-variant-numeric: tabular-nums;
    margin-top: 0.3rem; display: flex; align-items: center;
    justify-content: space-between; gap: 0.5rem; flex-wrap: wrap;
  }
  .mkt-links { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-top: 0.55rem; }
  .mkt-link {
    display: inline-block; font-size: 0.68rem; letter-spacing: 0.05em; text-transform: uppercase;
    color: #e0b85c; text-decoration: none; border: 1px solid rgba(224,184,92,0.42);
    border-radius: 999px; padding: 0.18rem 0.58rem; background: rgba(224,184,92,0.09);
    transition: background .15s, border-color .15s;
  }
  a.mkt-link:hover { background: rgba(224,184,92,0.2); border-color: #e0b85c; }
  .mkt-quote {
    margin-top: 0.55rem; font-size: 0.74rem; line-height: 1.5; color: #b0aa9d;
    font-style: italic; border-left: 2px solid rgba(224,184,92,0.4); padding-left: 0.65rem;
  }
  .mkt-agree {
    font-size: 0.64rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    padding: 0.18rem 0.52rem; border-radius: 999px; white-space: nowrap;
  }
  .mkt-agree.yes { color: #a1d9ad; border: 1px solid rgba(110,160,120,0.45); background: rgba(110,160,120,0.12); }
  .mkt-agree.no  { color: #f0c97d; border: 1px solid rgba(214,154,90,0.45); background: rgba(214,154,90,0.12); }

  /* Quote expanders — the "…" continues the quote inline; expanding reveals
     only the remainder of the text, not the whole quote again */
  details.quote-exp summary {
    cursor: pointer; color: #e0b85c; font-size: inherit;
    display: inline; list-style: none;
  }
  details.quote-exp summary::-webkit-details-marker { display: none; }
  details.quote-exp summary:hover { text-decoration: underline; }
  details.quote-exp .full-q { color: inherit; }

  /* Drivers */
  .drivers { margin-top: 1rem; border-top: 1px solid #23262f; padding-top: 0.8rem; }
  .drivers-title {
    font-size: 0.66rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: #9e988b; margin-bottom: 0.55rem;
  }
  .driver-row { padding: 0.38rem 0; border-bottom: 1px solid #181b22; }
  .driver-row:last-child { border-bottom: none; }
  .driver-top {
    display: flex; align-items: baseline; justify-content: space-between; gap: 0.5rem;
    font-size: 0.78rem;
  }
  .driver-name { color: #dcd7cc; font-weight: 500; }
  .driver-sub { color: #9e988b; font-weight: 400; }
  .driver-tech {
    display: block; font-family: 'IBM Plex Mono', monospace;
    font-size: 0.66rem; color: #8f897d; margin-top: 0.08rem;
  }
  .driver-val {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; font-weight: 600;
    font-variant-numeric: tabular-nums; white-space: nowrap;
  }
  .driver-val.pos { color: #f3a698; }
  .driver-val.neg { color: #a1d9ad; }
  .impact-track {
    height: 4px; background: #1a1d24; border-radius: 999px;
    overflow: hidden; margin-top: 0.28rem;
  }
  .impact-fill { height: 100%; border-radius: 999px; }
  .impact-fill.pos { background: #d65a4a; }
  .impact-fill.neg { background: #4e8a63; }

  .card-foot {
    margin-top: auto; padding-top: 0.85rem; font-size: 0.72rem;
    color: #969083; line-height: 1.5;
  }

  /* Sections */
  .section-label {
    font-size: 0.74rem; letter-spacing: 0.2em; text-transform: uppercase;
    color: #b5b0a4; margin: 2.1rem 0 0.85rem; font-weight: 600;
  }
  .empty-state {
    border: 1px dashed #2e323b; border-radius: 14px; padding: 2rem 1.5rem;
    text-align: center; color: #a59f92;
  }
  .empty-state .ic { font-size: 1.6rem; color: #9e988b; display: block; margin-bottom: 0.5rem; }
  .empty-state .t { font-size: 0.9rem; color: #e8e3d9; font-weight: 600; margin-bottom: 0.3rem; }
  .empty-state .d { font-size: 0.8rem; line-height: 1.6; max-width: 500px; margin: 0 auto; }

  /* Tables (Scorecard + Backtest) */
  .kpi-strip {
    display: flex; flex-wrap: wrap; gap: 0.85rem 1.75rem; align-items: baseline;
    margin-bottom: 0.9rem; padding-bottom: 0.75rem; border-bottom: 1px solid #22252e;
  }
  .kpi-item .kl {
    font-size: 0.65rem; letter-spacing: 0.12em; text-transform: uppercase; color: #9e988b;
  }
  .kpi-item .kv {
    font-family: 'IBM Plex Mono', monospace; font-size: 1.05rem; font-weight: 600;
    color: #f0ece3; margin-top: 0.1rem;
  }
  .kpi-item .kv.gold { color: #e0b85c; }

  .score-wrap { overflow-x: auto; }
  .score-table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
  .score-table th {
    font-size: 0.66rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: #9e988b; text-align: left; padding: 0.55rem 0.75rem;
    border-bottom: 1px solid #2a2e38; font-weight: 600; white-space: nowrap;
  }
  .score-table th.num, .score-table td.num { text-align: right; }
  .score-table th.ctr, .score-table td.ctr { text-align: center; }
  .score-table td {
    padding: 0.68rem 0.75rem; border-bottom: 1px solid #1d2028;
    color: #d6d1c6; vertical-align: top;
  }
  .score-table tbody tr:hover td { background: rgba(255,255,255,0.02); }
  .score-table tr:last-child td { border-bottom: none; }
  .score-table .src-links { display: flex; flex-wrap: wrap; gap: 0.3rem; margin-top: 0.35rem; }
  .score-table .quote-cell {
    font-size: 0.74rem; color: #b0aa9d; font-style: italic;
    max-width: 340px; min-width: 190px; line-height: 1.5;
  }

  .status-pill {
    display: inline-flex; align-items: center; gap: 0.28rem;
    font-size: 0.68rem; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase;
    padding: 0.18rem 0.55rem; border-radius: 999px; white-space: nowrap;
  }
  .status-pill.ok   { color: #a1d9ad; background: rgba(110,160,120,0.14); border: 1px solid rgba(110,160,120,0.38); }
  .status-pill.miss { color: #f3a698; background: rgba(214,90,74,0.14); border: 1px solid rgba(214,90,74,0.38); }
  .status-pill.warn { color: #f0c97d; background: rgba(214,154,90,0.14); border: 1px solid rgba(214,154,90,0.38); }
  .status-pill.flat { color: #c4c0b8; background: rgba(150,150,150,0.12); border: 1px solid rgba(150,150,150,0.3); }

  /* GasWatch stats */
  .gaswatch-stat .gs-l {
    font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase; color: #9e988b;
  }
  .gaswatch-stat .gs-v {
    font-family: 'IBM Plex Mono', monospace; font-size: 1.55rem; font-weight: 600;
    color: #f2eee5; font-variant-numeric: tabular-nums; margin-top: 0.2rem;
  }
  .gaswatch-stat .gs-u { font-size: 0.78rem; color: #a59f92; font-weight: 400; }
  .gaswatch-stat .gs-d {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem;
    margin-top: 0.18rem; min-height: 1rem;
  }

  /* Method & caveats */
  .callout-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
  @media (max-width: 820px) { .callout-grid { grid-template-columns: 1fr; } }
  .callout {
    background: #121419; border: 1px solid #262a33; border-radius: 12px; padding: 1.1rem 1.25rem;
  }
  .callout h4 {
    font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: #b5b0a4; margin: 0 0 0.7rem; font-weight: 600;
  }
  .callout ul { margin: 0; padding-left: 1.1rem; }
  .callout li { font-size: 0.8rem; color: #c4beb2; line-height: 1.65; margin-bottom: 0.35rem; }
  .callout li b { color: #f0ece3; font-weight: 600; }
  .callout .mono { color: #e0b85c; }

  @media (max-width: 640px) {
    .prob-grid { grid-template-columns: 1fr; }
    .hero { font-size: 1.9rem; }
  }
</style>
"""
)

DIR_META = {
    "hike": ("dir-up", "up", "▲", "Increase (Hike)"),
    "rollback": ("dir-down", "down", "▼", "Decrease (Rollback)"),
    "flat": ("dir-flat", "flat", "■", "Steady (Flat)"),
}


@st.cache_data(ttl=3600, max_entries=8, show_spinner=False)
def _run_models(p: pd.DataFrame) -> dict[str, Any]:
    return predict_next(p)


@st.cache_data(ttl=21600, max_entries=8, show_spinner=False)
def _cached_fuelprice_latest() -> dict[str, tuple[pd.Timestamp, float]]:
    return fetch_fuelprice_latest(timeout=15)


def _render_source_links_html(links: list[dict[str, str]], fallback_source: str = "") -> str:
    """Render safe external source pills with strict http(s) + noopener noreferrer."""
    pills = []
    for link in links:
        safe_url = safe_link_url(link.get("url"))
        if not safe_url:
            continue
        name = safe_html_text(link.get("name", ""))
        pills.append(
            f'<a class="mkt-link" href="{safe_html_text(safe_url)}" '
            f'target="_blank" rel="noopener noreferrer" '
            f'aria-label="Open source article on {name} (opens in new tab)">'
            f"{name} ↗</a>"
        )
    if pills:
        return "".join(pills)
    if fallback_source:
        return (
            f'<span class="mkt-link" style="border-style:dashed">'
            f"{safe_html_text(fallback_source.split(':')[0])}</span>"
        )
    return ""


def _render_quote_html(quote: str, limit: int = 120) -> str:
    """Render a quote truncated at `limit` chars. Expanding reveals only the
    remainder — the part that didn't fit — continuing the same quotation
    instead of repeating the whole quote."""
    clean = quote.strip()
    if not clean:
        return "—"
    if len(clean) <= limit:
        return f"“{safe_html_text(clean)}”"
    short = safe_html_text(clean[:limit].rstrip())
    rest = safe_html_text(clean[limit:].lstrip())
    return (
        f"“{short}"
        f'<details class="quote-exp"><summary title="Show rest of quote">…</summary>'
        f'<span class="full-q"> {rest}</span></details>'
        f"”"
    )


def _render_fuel_card(
    label: str,
    key: str,
    dot: str,
    info: dict[str, Any],
    summary: PanelSummary,
    fuelprice_latest: dict[str, tuple[pd.Timestamp, float]],
    mkt_df: pd.DataFrame,
    kero_underperforms: bool,
) -> None:
    """Render one balanced, accessible fuel forecast card."""
    card = st.container(border=True, height="stretch")
    with card:
        if "direction" not in info:
            st.html(
                f'<div class="card-head">'
                f'<span class="fuel-pill"><span class="fuel-dot" aria-hidden="true" '
                f'style="background:{safe_html_text(dot)};color:{safe_html_text(dot)}"></span>'
                f"{safe_html_text(label)}</span></div>"
                f'<div class="card-foot">{"Model unavailable for this fuel." if info.get("error") else "Insufficient training weeks."}</div>'
            )
            return

        d = str(info["direction"])
        badge_cls, hero_cls, dir_icon, dir_label = DIR_META.get(d, ("dir-flat", "flat", "■", d.title()))
        delta = float(info["expected_delta_php_l"])
        sign = "+" if delta >= 0 else "−"

        probs = info["probabilities"]
        ph, pr, pf = (
            float(probs.get("hike", 0.0)),
            float(probs.get("rollback", 0.0)),
            float(probs.get("flat", 0.0)),
        )
        cur = est_price(summary.panel, key, fuelprice_latest)
        nxt = cur + delta

        # Market consensus block (or consistent empty placeholder for visual balance)
        mkt = market_estimate(key, summary.next_tuesday, mkt_df)
        if mkt:
            arrow = {"rollback": "▼", "hike": "▲", "flat": "■"}.get(mkt["dir"], "■")
            agree = mkt["dir"] == d
            agree_html = (
                f'<span class="mkt-agree {"yes" if agree else "no"}">'
                f'{"✓ Model agrees" if agree else "≠ Model differs"}</span>'
            )
            links_html = _render_source_links_html(mkt["links"], mkt["source"])
            blend_html = ""
            if info.get("market_blend"):
                mb = info["market_blend"]
                stats_note = (
                    f' · stats-only call: {safe_html_text(info["model_direction"])}'
                    if info.get("model_direction")
                    else ""
                )
                blend_html = (
                    f'<div style="font-size:0.72rem;color:#b0aa9d;margin-top:0.25rem">'
                    f'Blends {float(mb["weight"]):.0%} street consensus '
                    f'({int(mb["n_sources"])} sources{stats_note})</div>'
                )
            quote_html = (
                f'<div class="mkt-quote">{_render_quote_html(mkt["quote"], limit=135)}</div>'
                if mkt["quote"]
                else ""
            )
            mkt_block = (
                f'<div class="mkt-box">'
                f'<div class="mkt-title">Market consensus</div>'
                f'<div class="mkt-range">'
                f'<span>{arrow} ₱{mkt["low"]:+.2f} to ₱{mkt["high"]:+.2f} /L</span>'
                f"{agree_html}</div>"
                f"{blend_html}"
                f'<div class="mkt-links">{links_html}</div>'
                f"{quote_html}</div>"
            )
        else:
            mkt_block = (
                '<div class="mkt-box empty">'
                '<div class="mkt-title">Market consensus</div>'
                '<div style="font-size:0.76rem;margin-top:0.35rem">'
                "No street estimates parsed for this week yet — model call is stats-only."
                "</div></div>"
            )

        # Top drivers with diverging impact magnitude bars
        drivers = info.get("top_drivers", [])[:4]
        drivers_html = ""
        if drivers:
            max_abs = max((abs(float(drv["contribution"])) for drv in drivers), default=1.0) or 1.0
            rows_html = ""
            for drv in drivers:
                feat_id = str(drv["feature"])
                fname, sub = feat_label(feat_id)
                c = float(drv["contribution"])
                cls = "pos" if c > 0 else "neg"
                icon_d = "▲" if c > 0 else "▼"
                dir_word = "hike" if c > 0 else "rollback"
                width_pct = min(100.0, max(6.0, (abs(c) / max_abs) * 100.0))
                sub_span = f' <span class="driver-sub">· {safe_html_text(sub)}</span>' if sub else ""
                rows_html += (
                    '<div class="driver-row">'
                    '<div class="driver-top">'
                    f'<span><span class="driver-name">{safe_html_text(fname)}</span>{sub_span}'
                    f'<span class="driver-tech">{safe_html_text(feat_id)}</span></span>'
                    f'<span class="driver-val {cls}">{icon_d} {dir_word} {c:+.2f}</span>'
                    "</div>"
                    f'<div class="impact-track" aria-hidden="true">'
                    f'<div class="impact-fill {cls}" style="width:{width_pct:.1f}%"></div>'
                    "</div></div>"
                )
            drivers_html = (
                '<div class="drivers"><div class="drivers-title">'
                f"Why the model leans this way</div>{rows_html}</div>"
            )

        hl = info.get("recency_half_life_weeks")
        hl_txt = "uniform weights" if hl is None else f"{float(hl):.0f}w decay"
        va = info.get("tuning_val_accuracy")
        va_txt = f" · tuning acc {float(va):.0%}" if va is not None else ""
        kero_warn = (
            ' · <span style="color:#f0c97d">⚠ trails direction baselines</span>'
            if key == "kerosene" and kero_underperforms
            else ""
        )

        st.html(
            f'<div class="card-head">'
            f'<span class="fuel-pill"><span class="fuel-dot" aria-hidden="true" '
            f'style="background:{safe_html_text(dot)};color:{safe_html_text(dot)}"></span>'
            f"{safe_html_text(label)}</span>"
            f'<span class="dir-badge {badge_cls}">'
            f'<span aria-hidden="true">{dir_icon}</span> {safe_html_text(dir_label)}</span>'
            "</div>"
            f'<div class="hero-block {hero_cls}">'
            '<div class="hero-row">'
            f'<span class="hero {hero_cls}">{sign}{abs(delta):.2f}</span>'
            '<span class="hero-unit">₱/L</span></div>'
            '<div class="hero-label">Expected weekly adjustment</div>'
            "</div>"
            '<div class="price-compare">'
            '<div class="price-cell"><div class="pl">Est. now</div>'
            f'<div class="pv">₱{cur:.2f}</div>'
            '<div class="pd">national avg est.</div></div>'
            '<div class="price-cell next"><div class="pl">Est. next</div>'
            f'<div class="pv">₱{nxt:.2f}</div>'
            f'<div class="pd">{sign}{abs(delta):.2f} ₱/L</div></div>'
            "</div>"
            '<div class="prob-wrap">'
            '<div class="prob-head"><span>Class probabilities</span>'
            '<span class="mono">sum = 100%</span></div>'
            f'<div class="probbar" role="img" '
            f'aria-label="{safe_html_text(label)} probabilities: Hike {ph:.0%}, Rollback {pr:.0%}, Flat {pf:.0%}">'
            f'<div class="seg-hike" style="width:{ph:.1%}"></div>'
            f'<div class="seg-rollback" style="width:{pr:.1%}"></div>'
            f'<div class="seg-flat" style="width:{pf:.1%}"></div>'
            "</div>"
            '<div class="prob-grid">'
            f'<div class="prob-item"><span class="lbl" style="color:#f3a698">▲ Hike</span>'
            f'<span class="lv">{ph:.0%}</span></div>'
            f'<div class="prob-item"><span class="lbl" style="color:#a1d9ad">▼ Cut</span>'
            f'<span class="lv">{pr:.0%}</span></div>'
            f'<div class="prob-item"><span class="lbl" style="color:#c4c0b8">■ Flat</span>'
            f'<span class="lv">{pf:.0%}</span></div>'
            "</div></div>"
            f"{mkt_block}"
            f"{drivers_html}"
            '<div class="card-foot">'
            f'{int(info["n_train_weeks"])} wks trained · {safe_html_text(hl_txt)}'
            f"{safe_html_text(va_txt)} · directional confidence, not certainty{kero_warn}"
            "</div>"
        )


def _format_scorecard_row(
    r: pd.Series,
    links_map: dict[tuple[str, str], dict[str, str]],
) -> str:
    """Format one scorecard row with clear badges, aligned numbers, and expandable quotes."""
    fdate = str(r.get("forecast_date", ""))[:10]
    fuel = str(r.get("fuel", ""))
    actual_val = pd.to_numeric(r.get("actual_delta"), errors="coerce")
    actual_txt = f"{actual_val:+.2f}" if pd.notna(actual_val) else "—"

    exp_val = pd.to_numeric(r.get("expected_delta"), errors="coerce")
    exp_dir = str(r.get("direction", ""))
    dir_glyph = {"hike": "▲", "rollback": "▼", "flat": "■"}.get(exp_dir, "")
    model_est_txt = f"{dir_glyph} {exp_dir} {exp_val:+.2f}" if pd.notna(exp_val) else (exp_dir or "—")

    def _badge(flag: Any) -> str:
        if flag is True:
            return '<span class="status-pill ok"><span aria-hidden="true">✓</span> Correct</span>'
        if flag is False:
            return '<span class="status-pill miss"><span aria-hidden="true">✕</span> Miss</span>'
        return '<span class="status-pill flat">—</span>'

    def _num(v: Any) -> str:
        val = pd.to_numeric(v, errors="coerce")
        return f"{val:+.2f}" if pd.notna(val) else "—"

    mkt_html = "—"
    if pd.notna(r.get("market_dir")):
        mdir = str(r["market_dir"])
        mglyph = {"hike": "▲", "rollback": "▼", "flat": "■"}.get(mdir, "")
        rng = f"({_num(r.get('est_delta_low'))} to {_num(r.get('est_delta_high'))})"
        links = [{"name": n, "url": u} for n, u in links_map.get((fdate, fuel), {}).items()]
        links_html = f'<div class="src-links">{_render_source_links_html(links)}</div>' if links else ""
        mkt_html = f"{mglyph} {safe_html_text(mdir)} <span class='mono'>{safe_html_text(rng)}</span>{links_html}"

    q = r.get("quote")
    quote = "" if pd.isna(q) else str(q)
    quote_html = (
        f'<div class="quote-cell">{_render_quote_html(quote, limit=110)}</div>'
        if pd.notna(r.get("market_dir")) and quote.strip()
        else "—"
    )
    return (
        "<tr>"
        f'<td class="mono">{safe_html_text(fdate)}</td>'
        f'<td style="text-transform:capitalize;font-weight:500">{safe_html_text(fuel)}</td>'
        f'<td class="mono num">{safe_html_text(actual_txt)}</td>'
        f'<td class="mono num">{safe_html_text(model_est_txt)}</td>'
        f'<td class="ctr">{_badge(r.get("model_correct"))}</td>'
        f"<td>{mkt_html}</td>"
        f'<td class="ctr">{_badge(r.get("market_correct"))}</td>'
        f"<td>{quote_html}</td>"
        "</tr>"
    )


def _format_backtest_row(row: dict[str, Any]) -> str:
    """Format one walk-forward backtest comparison row."""
    def _pct(v: float) -> str:
        return f"{v:.0%}" if pd.notna(v) else "—"

    def _mae(v: float) -> str:
        return f"{v:.2f}" if pd.notna(v) else "—"

    vkey = row["verdict_key"]
    vlabel = safe_html_text(row["verdict_label"])
    if vkey == "sig":
        verdict = f'<span class="status-pill ok">✓ {vlabel}</span>'
    elif vkey == "modest":
        verdict = f'<span class="status-pill warn">◆ {vlabel}</span>'
    elif vkey == "below":
        verdict = f'<span class="status-pill miss">⚠ {vlabel}</span>'
    else:
        verdict = f'<span class="status-pill flat">{vlabel}</span>'

    return (
        f"<tr><td style='text-transform:capitalize;font-weight:500'>{safe_html_text(row['fuel'])}</td>"
        f"<td class='mono'>{safe_html_text(row['variant'])}</td>"
        f"<td class='mono num'>{_pct(row['model_dir_acc'])}</td>"
        f"<td class='mono num'>{_pct(row['persistence_dir_acc'])}</td>"
        f"<td class='mono num'>{_pct(row['doe_naive_dir_acc'])}</td>"
        f"<td class='mono num'>{_mae(row['mae_model'])}</td>"
        f"<td class='mono num'>{_mae(row['mae_persist'])}</td>"
        f"<td class='ctr'>{verdict}</td></tr>"
    )


def _handle_manual_update() -> None:
    """Run weekly_update.py with cooldown, lock check, timeout, and clean feedback."""
    allowed, _rem, reason = update_cooldown_remaining(
        session_last_ts=st.session_state.get("last_manual_update_ts")
    )
    if not allowed:
        st.warning(reason, icon=":material/schedule:")
        return

    st.session_state["last_manual_update_ts"] = record_manual_update_attempt()
    env = dict(os.environ)
    try:
        if st.secrets.get("EIA_API_KEY"):
            env["EIA_API_KEY"] = str(st.secrets["EIA_API_KEY"])
    except Exception:
        pass

    with st.status("Updating data — fetching DOE, market, BSP, EIA…", expanded=True) as status:
        st.write("Running source fetchers and rebuilding `weekly_panel.csv`…")
        try:
            proc = subprocess.run(
                [sys.executable, "src/weekly_update.py", "--fail-if-locked"],
                cwd=ROOT,
                env=env,
                timeout=300,
                capture_output=True,
                text=True,
                check=False,
            )
        except subprocess.TimeoutExpired:
            status.update(label="Update timed out after 5 minutes — please retry later", state="error")
            return
        except OSError as exc:
            logger.error("Failed to launch weekly_update: %s", type(exc).__name__)
            status.update(label="Unable to start update process", state="error")
            return

        if proc.returncode == 0:
            _run_models.clear()
            _cached_fuelprice_latest.clear()
            status.update(label="Update complete — reloading dashboard", state="complete")
            st.toast("Data updated successfully", icon=":material/check_circle:")
            st.rerun()
        elif proc.returncode == 2:
            status.update(label="Another update is already in progress", state="error")
        else:
            logger.warning("weekly_update exited with code %s", proc.returncode)
            status.update(
                label="Update finished with errors — check server logs (existing data preserved)",
                state="error",
            )


# ---------- load panel ----------
summary = load_panel(PANEL_CSV)
if summary is None:
    st.error("Weekly panel missing or unreadable — run `src/build_panel.py` first.", icon=":material/error:")
    st.stop()

panel = summary.panel
last_date = summary.last_date
next_tue = summary.next_tuesday

# ---------- header ----------
st.html(
    '<div class="eyebrow">made by <b>co240038</b> · weekly adjustment forecaster</div>'
    '<h1 class="page-title">Fuel price outlook</h1>'
    '<div class="sub">Experimental directional forecast for the Philippine DOE adjustment effective '
    f'<span class="forecast-date">{safe_html_text(f"{next_tue:%A, %B %d, %Y}")}</span></div>'
)

# ---------- controls + status chips ----------
ctrl_col, chips_col = st.columns([1.1, 5.2], vertical_alignment="center")
with ctrl_col:
    allowed, rem_s, cooldown_reason = update_cooldown_remaining(
        session_last_ts=st.session_state.get("last_manual_update_ts")
    )
    btn_label = "Update data" if allowed else f"Cooldown ({rem_s}s)"
    update_clicked = st.button(
        btn_label,
        key="btn_update_data",
        icon=":material/sync:",
        width="stretch",
        disabled=not allowed,
        help=(
            cooldown_reason
            if not allowed
            else "Fetch DOE, market news, BSP FX, GasWatch, and EIA, then rebuild the panel. "
                 "Runs locally; GitHub Actions handles the 2× daily cloud sync."
        ),
    )
with chips_col:
    chips = [
        ("next adjustment", f"{next_tue:%a, %b %d}"),
        ("data as of", f"{last_date:%b %d, %Y} · {summary.age_days}d ago"),
        ("schedule", "2× daily · 9AM/9PM PH"),
        ("last synced", f"{summary.panel_mtime:%b %d, %H:%M}"),
    ]
    chip_html = "".join(
        f'<span class="chip"><span class="k">{safe_html_text(k)}</span>'
        f'<span class="v">{safe_html_text(v)}</span></span>'
        for k, v in chips
    )
    if summary.sync_age_days > 4 or summary.age_days > 8:
        why = f"sync overdue ({summary.sync_age_days}d)" if summary.sync_age_days > 4 else "panel may be stale"
        chip_html += (
            '<span class="chip warn"><span class="k">status</span>'
            f'<span class="v">⚠ {safe_html_text(why)}</span></span>'
        )
    st.html(f'<div class="chip-row" role="status" aria-label="Data sync status">{chip_html}</div>')

if update_clicked:
    _handle_manual_update()

# ---------- load predictions, market estimates, gaswatch, backtest ----------
with st.spinner("Training per-fuel models…"):
    try:
        pred = _run_models(panel)
    except Exception as exc:
        logger.error("Prediction run failed: %s", type(exc).__name__)
        st.error("Unable to generate forecasts from the current panel.", icon=":material/error:")
        st.stop()
    try:
        log_predictions(pred)
    except OSError as exc:
        logger.warning("Could not write prediction_log.csv: %s", type(exc).__name__)

fuelprice_latest = _cached_fuelprice_latest()
mkt_df = load_market_estimates()
gw = load_gaswatch_summary()
bt_rows, n_folds = load_backtest_rows(HARNESS_JSON)
kero_underperforms = any(
    r["fuel"].lower() == "kerosene" and r["verdict_key"] == "below" for r in bt_rows
)

# ---------- honest uncertainty & stale-data callout ----------
stale_notes = []
if summary.sync_age_days > 4 or summary.age_days > 8:
    stale_notes.append(f"Panel is {summary.age_days}d old (last synced {summary.panel_mtime:%b %d}).")
if gw is not None and gw["is_stale"]:
    stale_notes.append(f"GasWatch PH upstream data is {gw['age_days']}d old.")

stale_badge = (
    f'<span class="unc-tag warn">⚠ Stale input: {safe_html_text(" ".join(stale_notes))}</span>'
    if stale_notes
    else ""
)
st.html(
    '<div class="uncertainty-banner" role="note" aria-label="Forecast reliability caveat">'
    '<span class="unc-tag">Directional guidance · not certainty</span>'
    "<span>Backtest edge over simple baselines is <strong>not statistically significant</strong> "
    "(Diebold-Mariano / McNemar p &gt; 0.05). "
    "<strong>Kerosene</strong> direction currently trails simple baselines out-of-sample "
    "(magnitude MAE remains stronger).</span>"
    f"{stale_badge}"
    "</div>"
)

# ---------- three balanced fuel cards ----------
cols = st.columns(3, gap="medium")
for col, (label, key, dot) in zip(cols, FUEL_META):
    info = pred.get("fuels", {}).get(key, {})
    with col:
        _render_fuel_card(
            label, key, dot, info, summary, fuelprice_latest, mkt_df, kero_underperforms
        )

# ---------- gaswatch pump prices ----------
if gw is not None:
    wk_lbl = gw["latest_week"].strftime("%b %d, %Y")

    def _stat(col: str, name: str) -> str:
        s = gw["stats"].get(col)
        if not s:
            return ""
        cur = s["current"]
        wow = s["wow"]
        d = ""
        if wow is not None:
            color = "#a1d9ad" if wow < 0 else "#f3a698"
            arrow = "▼" if wow < 0 else "▲"
            d = f'<span style="color:{color}">{arrow} {wow:+.2f} w/w</span>'
        else:
            d = '<span style="color:#9e988b">No prior week</span>'
        return (
            f'<div class="gaswatch-stat"><div class="gs-l">{safe_html_text(name)}</div>'
            f'<div class="gs-v">₱{cur:.2f}<span class="gs-u">/L</span></div>'
            f'<div class="gs-d">{d}</div></div>'
        )

    chart_df = gw["chart_df"]
    st.html('<div class="section-label">Pump prices · GasWatch PH</div>')
    with st.container(border=True):
        if gw["is_stale"]:
            st.warning(
                f"Upstream data is {int(gw['age_days'])}d old — GasWatch PH may have stopped updating. "
                "The model holds the last observed pump-price level until fresh data arrives.",
                icon=":material/warning:",
                title="Stale upstream feed",
            )
        gw_c1, gw_c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
        with gw_c1:
            stats_html = _stat("diesel", "Diesel · Metro Manila avg") + _stat(
                "unleaded", "Unleaded 91 · Metro Manila avg"
            )
            st.html(
                f'<div style="display:flex;gap:2.2rem;flex-wrap:wrap">{stats_html}</div>'
                f'<div class="card-foot" style="padding-top:0.75rem">'
                f"Week of {safe_html_text(wk_lbl)} · station-weighted average · "
                '<a href="https://gaswatchph.com/" target="_blank" '
                'rel="noopener noreferrer" style="color:#e0b85c">Open live station map ↗</a>'
                "</div>"
                '<div style="margin-top:0.65rem;font-size:0.74rem;color:#969083;line-height:1.5">'
                "Prices and history are GasWatch PH\u2019s public data, used here only as an extra "
                "model input \u2014 not affiliated with or endorsed by GasWatch PH.</div>"
            )
        with gw_c2:
            if chart_df.empty:
                st.info("Pump-price history is currently empty.", icon=":material/show_chart:")
            else:
                gchart = (
                    alt.Chart(chart_df)
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x=alt.X(
                            "week:T",
                            title="Week",
                            axis=alt.Axis(format="%b %d", labelAngle=0, labelOverlap=True),
                        ),
                        y=alt.Y(
                            "price:Q",
                            title="Pump price (₱/L)",
                            scale=alt.Scale(zero=False, padding=10),
                            axis=alt.Axis(format=".2f"),
                        ),
                        color=alt.Color(
                            "fuel:N",
                            scale=alt.Scale(
                                domain=["Diesel", "Unleaded 91"],
                                range=["#f3a698", "#7fa8c9"],
                            ),
                            legend=alt.Legend(title=None, orient="top"),
                        ),
                        tooltip=[
                            alt.Tooltip("week:T", format="%b %d, %Y", title="Week"),
                            alt.Tooltip("fuel:N", title="Fuel"),
                            alt.Tooltip("price:Q", title="Price (₱/L)", format=".2f"),
                        ],
                    )
                    .properties(height=210)
                    .configure_view(strokeWidth=0)
                    .configure_axis(
                        gridColor="#23262d",
                        domainColor="#2a2d34",
                        tickColor="#2a2d34",
                        labelColor="#b5b0a4",
                        titleColor="#9e988b",
                    )
                    .configure_legend(labelColor="#d6d1c6", titleColor="#9e988b")
                )
                st.altair_chart(
                    gchart,
                    width="stretch",
                    alt="Metro Manila weekly pump price line chart from GasWatch PH for Diesel and Unleaded 91",
                )

# ---------- scorecard ----------
st.html('<div class="section-label">Forecast scorecard</div>')
show = scorecard()
with st.container(border=True):
    if show.empty:
        st.html(
            '<div class="empty-state">'
            '<span class="ic" aria-hidden="true">◷</span>'
            '<div class="t">No graded forecasts yet</div>'
            '<div class="d">Each time this page loads, the next adjustment call is logged to '
            '<span class="mono">prediction_log.csv</span>. Once DOE publishes the actual change, '
            "the model, street consensus, and reality are graded side by side here.</div></div>"
        )
    else:
        graded = show[show["model_correct"].notna()]
        m_hits = int(graded["model_correct"].sum()) if len(graded) else 0
        m_acc = float(graded["model_correct"].mean()) if len(graded) else float("nan")

        mkt_kpi = ""
        if "market_correct" in show.columns and show["market_correct"].notna().any():
            mgr = show[show["market_correct"].notna()]
            mk_hits = int(mgr["market_correct"].sum())
            mk_acc = float(mgr["market_correct"].mean())
            mkt_kpi = (
                f'<div class="kpi-item"><div class="kl">Market consensus acc.</div>'
                f'<div class="kv">{mk_acc:.0%} <span style="font-size:0.8rem;color:#9e988b">'
                f"({mk_hits}/{len(mgr)})</span></div></div>"
            )

        st.html(
            '<div class="kpi-strip">'
            f'<div class="kpi-item"><div class="kl">Graded calls</div>'
            f'<div class="kv">{len(graded)}</div></div>'
            f'<div class="kpi-item"><div class="kl">Model direction acc.</div>'
            f'<div class="kv gold">{f"{m_acc:.0%}" if pd.notna(m_acc) else "—"} '
            f'<span style="font-size:0.8rem;color:#9e988b">({m_hits}/{len(graded)})</span></div></div>'
            f"{mkt_kpi}</div>"
        )

        links_map = build_scorecard_links_map(mkt_df)
        rows_html = [_format_scorecard_row(r, links_map) for _, r in show.iterrows()]
        st.html(
            '<div class="score-wrap" tabindex="0" role="region" aria-label="Forecast scorecard table">'
            '<table class="score-table">'
            '<thead><tr><th scope="col">Week</th><th scope="col">Fuel</th>'
            '<th scope="col" class="num">Actual (₱/L)</th><th scope="col" class="num">Model est.</th>'
            '<th scope="col" class="ctr">Model</th><th scope="col">Market est. · sources</th>'
            '<th scope="col" class="ctr">Market</th><th scope="col">Source quote</th></tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody></table></div>'
            '<div class="card-foot">Actuals come from DOE adjustment labels; models retrain automatically '
            "as each announced week is added.</div>"
        )

# ---------- backtest validation ----------
st.html('<div class="section-label">Model validation · walk-forward backtest</div>')
with st.container(border=True):
    if not bt_rows:
        st.html(
            '<div class="empty-state"><span class="ic" aria-hidden="true">⌁</span>'
            '<div class="t">No backtest results yet</div>'
            '<div class="d">Run <span class="mono">src/run_harness.py</span> to '
            "walk-forward evaluate the production model against baselines.</div></div>"
        )
    else:
        vrows = [_format_backtest_row(row) for row in bt_rows]
        st.html(
            '<div class="score-wrap" tabindex="0" role="region" aria-label="Walk-forward backtest results table">'
            '<table class="score-table">'
            '<thead><tr><th scope="col">Fuel</th><th scope="col">Setup</th>'
            '<th scope="col" class="num">Model acc</th><th scope="col" class="num">Persistence</th>'
            '<th scope="col" class="num">DOE-naive</th><th scope="col" class="num">MAE model</th>'
            '<th scope="col" class="num">MAE persist</th><th scope="col" class="ctr">Verdict</th></tr></thead>'
            f'<tbody>{"".join(vrows)}</tbody></table></div>'
            '<div class="card-foot">Expanding-window walk-forward over '
            f"up to {n_folds} out-of-sample weeks per fuel. Direction acc = argmax-class accuracy; "
            "baselines refit each fold. Diebold-Mariano p &gt; 0.05 across all setups; "
            "leakage checks (shuffle-label collapse + untouched holdout) recorded in "
            '<span class="mono">harness_results.json</span>.</div>'
        )

# ---------- history ----------
st.html('<div class="section-label">Adjustment history</div>')
fuel_pick = st.segmented_control(
    "Select fuel for historical adjustment chart",
    ["Gasoline", "Diesel", "Kerosene"],
    default="Gasoline",
    key="history_fuel_pick",
    label_visibility="collapsed",
)
if not fuel_pick:
    fuel_pick = "Gasoline"

fcst = pred.get("fuels", {}).get(fuel_pick.lower(), {})
hist, fcst_pt = prepare_history_series(panel, fuel_pick, next_tue, fcst)

with st.container(border=True):
    if hist.empty:
        st.info(f"No historical adjustment data available for {fuel_pick}.", icon=":material/bar_chart:")
    else:
        color_domain = ["Hike", "Rollback", "Flat", "Model forecast"]
        color_range = ["#d65a4a", "#4e8a63", "#5c606b", "#d4a94e"]
        bar = alt.Chart(hist).mark_bar(cornerRadius=2).encode(
            x=alt.X(
                "effective_date:T",
                title="Effective Tuesday",
                axis=alt.Axis(format="%b %d, %y", labelAngle=0, labelOverlap=True),
            ),
            y=alt.Y(
                "delta:Q",
                title="Adjustment (₱/L)",
                axis=alt.Axis(format="+.2f"),
            ),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=color_domain, range=color_range),
                legend=alt.Legend(title="Direction", orient="top"),
            ),
            tooltip=[
                alt.Tooltip("week:N", title="Effective date"),
                alt.Tooltip("status:N", title="Direction"),
                alt.Tooltip("delta:Q", title="Adjustment (₱/L)", format="+.2f"),
            ],
        )
        rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#4a4e58", strokeWidth=1).encode(y="y:Q")
        chart = bar + rule
        if fcst_pt is not None:
            fcst_layer = alt.Chart(fcst_pt).mark_point(
                shape="diamond", size=140, filled=True, stroke="#0b0c0f", strokeWidth=1.5
            ).encode(
                x=alt.X("effective_date:T", title=None),
                y=alt.Y("delta:Q", title=None),
                color=alt.Color(
                    "status:N",
                    scale=alt.Scale(domain=color_domain, range=color_range),
                    legend=alt.Legend(title="Direction", orient="top"),
                ),
                tooltip=[
                    alt.Tooltip("week:N", title="Effective date"),
                    alt.Tooltip("status:N", title="Status"),
                    alt.Tooltip("delta:Q", title="Forecast (₱/L)", format="+.2f"),
                ],
            )
            chart = chart + fcst_layer
        chart = (
            chart.properties(height=270)
            .configure_view(strokeWidth=0)
            .configure_axis(
                gridColor="#23262d",
                domainColor="#2c2f36",
                tickColor="#2c2f36",
                labelColor="#b5b0a4",
                titleColor="#9e988b",
            )
            .configure_legend(labelColor="#d6d1c6", titleColor="#9e988b")
        )
        st.altair_chart(
            chart,
            width="stretch",
            alt=f"Weekly {fuel_pick.lower()} price adjustments over the last 52 weeks with next-week forecast marker",
        )

# ---------- data downloads ----------
with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
    st.caption("Sanitized CSV exports")
    st.download_button(
        "weekly_panel.csv",
        download_csv_bytes(PANEL_CSV),
        "weekly_panel.csv",
        "text/csv",
        key="dl_weekly_panel",
        icon=":material/download:",
        width="content",
        help="Full feature panel used to train the models (formula-injection sanitized)",
    )
    st.download_button(
        "prediction_log.csv",
        download_csv_bytes(PRED_LOG_CSV),
        "prediction_log.csv",
        "text/csv",
        key="dl_prediction_log",
        icon=":material/download:",
        width="content",
        help="Every forecast the model has logged, for grading (formula-injection sanitized)",
    )

# ---------- method & caveats ----------
st.html('<div class="section-label">Method &amp; caveats</div>')
st.html(
    f"""
<div class="callout-grid">
  <div class="callout">
    <h4>Model</h4>
    <ul>
      <li>Multinomial logistic regression over <b>hike / rollback / flat</b>, one model per fuel.</li>
      <li>Walk-forward evaluation on <span class="mono">{summary.n_weeks} weeks</span>
          of DOE adjustment labels ({panel['effective_date'].min():%b %Y} –
          {panel['effective_date'].max():%b %Y}).</li>
      <li>Features: Brent crude, USD/PHP, World Bank commodity prices,
          GasWatch PH Metro Manila pump prices, calendar effects.</li>
      <li>Walk-forward backtest: gasoline direction accuracy ≈ <b>63–65%</b> vs ≈ 58% persistence;
          diesel ≈ baselines; kerosene trails baselines on direction but wins on magnitude.</li>
    </ul>
  </div>
  <div class="callout">
    <h4>Caveats &amp; limits</h4>
    <ul>
      <li>Edge over baselines is <b>not statistically significant</b>
          (Diebold-Mariano / McNemar p &gt; 0.05 throughout); treat direction calls as weak-signal guidance.</li>
      <li>Kerosene's direction model currently underperforms simple baselines out-of-sample —
          its magnitude estimates remain better than persistence.</li>
      <li>Mid-2026 labels derive partly from news ranges under the EO 110 emergency — noisier ground truth.</li>
      <li>“Now” pump prices are national-average estimates anchored to fuelprice.ph, not your local station.</li>
      <li>GasWatch PH pump prices are that project's public data — not affiliated with or endorsed by them.</li>
      <li>Forecasts are experimental directional guidance, not financial or trading advice.</li>
    </ul>
  </div>
</div>
"""
)
