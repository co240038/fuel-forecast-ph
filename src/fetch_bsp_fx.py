"""Fetch USD/PHP daily exchange rate from the Bangko Sentral ng Pilipinas.

Source: https://www.bsp.gov.ph/statistics/external/pesodollar.xlsx
The 'daily' sheet is a wide matrix: year blocks, columns = months,
rows = day-of-month. Values '..' are missing.

Output: data/raw/bsp_usdphp_daily.csv  (date, usdphp)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from security import atomic_write_csv, safe_get

ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.bsp.gov.ph/statistics/external/pesodollar.xlsx"
OUT = ROOT / "data" / "raw" / "bsp_usdphp_daily.csv"
XLSX = ROOT / "data" / "raw" / "pesodollar.xlsx"


def parse_daily_sheet(xls: pd.ExcelFile) -> pd.DataFrame:
    raw = pd.read_excel(xls, sheet_name="daily", header=None)
    records = []
    i = 0
    while i < len(raw):
        row = raw.iloc[i]
        # year marker: col 0 is a 4-digit year
        first = row.iloc[0]
        if isinstance(first, (int, float)) and not pd.isna(first) and 1900 <= int(first) <= 2100:
            year = int(first)
            # next row should be 'Day', month names...
            hdr = raw.iloc[i + 1]
            months = {str(hdr.iloc[j]).strip().lower()[:3]: j for j in range(1, len(hdr)) if pd.notna(hdr.iloc[j])}
            j = i + 2
            while j < len(raw):
                r = raw.iloc[j]
                day = r.iloc[0]
                if not (isinstance(day, (int, float)) and not pd.isna(day) and 1 <= int(day) <= 31):
                    break
                for mon, col in months.items():
                    val = r.iloc[col] if col < len(r) else np.nan
                    if pd.notna(val) and str(val).strip() not in ("..", "n.a."):
                        try:
                            month_num = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"].index(mon) + 1
                            records.append((pd.Timestamp(year, month_num, int(day)), float(val)))
                        except (ValueError, KeyError):
                            pass
                j += 1
            i = j
        else:
            i += 1
    df = pd.DataFrame(records, columns=["date", "usdphp"]).drop_duplicates("date")
    return df.sort_values("date").reset_index(drop=True)


def main() -> None:
    r = safe_get(
        URL,
        timeout=60,
        headers={"User-Agent": requests.utils.default_user_agent()},
        allowed_hosts=("bsp.gov.ph",),
        allow_http=False,
        max_bytes=25 * 1024 * 1024,
    )
    r.raise_for_status()
    XLSX.parent.mkdir(parents=True, exist_ok=True)
    XLSX.write_bytes(r.content)

    xls = pd.ExcelFile(XLSX)
    df = parse_daily_sheet(xls)
    atomic_write_csv(df, OUT)
    print(f"Wrote {OUT} ({len(df)} rows, {df['date'].min().date()} -> {df['date'].max().date()})")


if __name__ == "__main__":
    main()
