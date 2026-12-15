"""Fetch the World Bank Commodity Price Data (the 'Pink Sheet') monthly XLSX.

Source file: CMO-Historical-Data-Monthly.xlsx (linked from the Pink Sheet page)
Sheet 'Monthly Prices': row 4 = commodity names, row 5 = units,
data from row 6 with periods like '1960M01' in column 0.

Output: data/raw/wb_commodities_monthly.csv  (month, <series...>)
"""
from io import BytesIO
from pathlib import Path

import pandas as pd

from security import atomic_write_csv, safe_get

ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://thedocs.worldbank.org/en/doc/"
    "18675f1d1639c7a34d463f59263ba0a2-0050012025/"
    "related/CMO-Historical-Data-Monthly.xlsx"
)
OUT = ROOT / "data" / "raw" / "wb_commodities_monthly.csv"

# Series worth keeping for fuel-price drivers (substring match, case-insensitive)
WANTED = [
    "crude oil, average",
    "crude oil, brent",
    "crude oil, wti",
    "natural gas",
    "coal",
    "gold",
    "total index",
    "energy index",
    "non-energy",
]


def main() -> None:
    r = safe_get(
        URL,
        timeout=120,
        allowed_hosts=("thedocs.worldbank.org",),
        allow_http=False,
        max_bytes=50 * 1024 * 1024,
    )
    r.raise_for_status()
    xls = pd.ExcelFile(BytesIO(r.content))
    df = pd.read_excel(xls, sheet_name="Monthly Prices", header=4)
    df.columns = [str(c).strip() for c in df.columns]

    period_col = df.columns[0]
    df = df.rename(columns={period_col: "period"})
    # keep only real data rows: 'YYYYMmm' in period col
    df = df[df["period"].astype(str).str.match(r"^\d{4}M\d{2}$", na=False)]
    df["month"] = pd.to_datetime(df["period"], format="%YM%m", errors="coerce")
    df = df.dropna(subset=["month"]).sort_values("month")

    # keep wanted commodity columns + month
    keep = ["month"] + [
        c for c in df.columns
        if any(w in c.lower() for w in WANTED)
    ]
    out = df[keep].copy()
    for c in out.columns:
        if c != "month":
            out[c] = pd.to_numeric(out[c], errors="coerce")

    atomic_write_csv(out, OUT)
    print(f"Wrote {OUT}: {len(out)} months, {len(out.columns)-1} series, {out['month'].min().date()} -> {out['month'].max().date()}")


if __name__ == "__main__":
    main()
