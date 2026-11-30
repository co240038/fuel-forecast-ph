"""Repair labels for DOE PDFs that are actually 'Summary of Prior Notice'
weekly tables (inline 'Company time date time date v1 v2 v3' rows).

fetch_doe.extract_deltas expects the classic DOE notice layout and
mis-assigns columns on these docs. This pass re-parses every cached notice
containing 'Summary of Prior Notice' with fetch_doe_cms.extract_deltas_cms_week
and rewrites doe_adjustments.csv.

Usage:  .venv312/Scripts/python.exe src/repair_cms_labels.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TXT_DIR = RAW / "doe_notices"
OUT_CSV = RAW / "doe_adjustments.csv"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_doe_cms import extract_deltas_cms_week, MONTHS, _MON3  # noqa: E402


def week_tuesday(text: str, name: str) -> pd.Timestamp | None:
    """'For the week November 10-16, 2026' -> Tue Nov 10 (doc weeks are
    Tue..Mon). Fall back to filename dates, then to max effectivity date's
    Tuesday."""
    m = re.search(r"for the week\s+([a-z]+)\.?\s+(\d{1,2})\s*-\s*\d{1,2},?\s*(20\d\d)",
                  text, re.IGNORECASE)
    if m:
        mon = _MON3.get(m.group(1)[:3].lower())
        if mon:
            try:
                return pd.Timestamp(int(m.group(3)), mon, int(m.group(2)))
            except ValueError:
                pass
    # effectivity dates: '6:00 AM November 10' -> take the Tuesday on/after
    dates = []
    for dm in re.finditer(r"([A-Za-z]+)\.?\s+(\d{1,2})\b", text):
        mon = _MON3.get(dm.group(1)[:3].lower())
        if mon:
            for yr in (2026, 2025, 2024):
                try:
                    dates.append(pd.Timestamp(yr, mon, int(dm.group(2))))
                    break
                except ValueError:
                    continue
    if dates:
        d = max(dates)
        return d - pd.Timedelta(days=(d.weekday() - 1) % 7)
    return None


def main() -> None:
    fixed = 0
    rows = []
    for txt in sorted(TXT_DIR.glob("*.txt")):
        text = txt.read_text(encoding="utf-8", errors="replace")
        if "summary of prior notice" not in text.lower():
            continue
        tue = week_tuesday(text, txt.name)
        if tue is None:
            print(f"  ? no week date: {txt.name}")
            continue
        deltas = extract_deltas_cms_week(text, tue)
        if not deltas:
            print(f"  ? no deltas: {txt.name}")
            continue
        src = txt.name[: -len(".txt")]  # source_pdf stores name without .txt
        # source_pdf in csv is the PDF filename (url-encoded), txt adds .txt
        src_pdf = re.sub(r"\.txt$", "", txt.name)
        for fuel, delta in deltas.items():
            rows.append({"effective_date": tue, "fuel": fuel,
                         "delta_php_l": delta, "source_pdf": src_pdf})
        print(f"  + {tue.date()} {txt.name[:60]} -> {deltas}")
        fixed += 1

    if not rows:
        print("nothing to repair")
        return
    new = pd.DataFrame(rows)
    new["effective_date"] = pd.to_datetime(new["effective_date"])
    srcs = set(new["source_pdf"])
    old = pd.read_csv(OUT_CSV, parse_dates=["effective_date"])
    old = old[~old["source_pdf"].isin(srcs)]
    merged = (pd.concat([old, new])
                .drop_duplicates(subset=["effective_date", "fuel"], keep="last")
                .sort_values(["effective_date", "fuel"]))
    merged.to_csv(OUT_CSV, index=False)
    print(f"\nrepaired {fixed} docs -> {OUT_CSV}: {len(merged)} rows, "
          f"{merged['effective_date'].nunique()} weeks")


if __name__ == "__main__":
    main()
