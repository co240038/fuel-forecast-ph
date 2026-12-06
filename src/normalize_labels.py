"""Normalize DOE label effective dates to the real adjustment day (Tuesday).

Root cause: old DOE 'Prior Notice' PDFs state a Mon-Sun coverage week
('for the week july 3-9, 2023') and several fetchers took the range START
(Monday) as the effective date. DOE adjustments actually take effect the
following TUESDAY. The same week was sometimes archived under two PDFs,
producing duplicate rows one day apart (Mon + Tue) with identical deltas.

This pass:
  1. Shifts Monday-dated rows forward one day -> Tuesday.
  2. Drops rows that collide on (effective_date, fuel) with an identical
     delta (true duplicates — keeps the originally-Tuesday row).
  3. LEAVES conflicting collisions untouched: if a shifted Monday row would
     collide with a DIFFERENT delta, both rows are kept at their original
     dates. Those are ambiguous (possible special/holiday adjustments or
     CMS mis-parses) and are reported for manual review rather than guessed.

Safe to re-run: already-Tuesday rows are untouched; Tuesday is idempotent.

Usage:  .venv312/Scripts/python.exe src/normalize_labels.py [--dry-run]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "raw" / "doe_adjustments.csv"


def normalize(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return (normalized_df, report_lines). Pure function — testable."""
    df = df.copy()
    df["effective_date"] = pd.to_datetime(df["effective_date"])
    is_mon = df["effective_date"].dt.day_of_week == 0
    date_str = df["effective_date"].dt.strftime("%Y-%m-%d")

    # index of rows that would occupy each (date, fuel) WITHOUT shifting
    occupants: dict[tuple[str, str], list[int]] = {}
    for i, (d, f) in enumerate(zip(date_str, df["fuel"])):
        occupants.setdefault((d, f), []).append(i)

    new_date = df["effective_date"].copy()
    report: list[str] = []
    n_shift = n_dup = 0
    for i in df.index[is_mon]:
        tgt = (df.at[i, "effective_date"] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        f = df.at[i, "fuel"]
        delta = df.at[i, "delta_php_l"]
        others = [j for j in occupants.get((tgt, f), []) if j != i]
        if not others:
            new_date.at[i] += pd.Timedelta(days=1)
            n_shift += 1
        elif all(abs(df.at[j, "delta_php_l"] - delta) < 0.005 for j in others):
            # identical delta already sits on the target Tuesday — this row
            # is a duplicate of that adjustment; shift it so dedupe merges them
            new_date.at[i] += pd.Timedelta(days=1)
            n_shift += 1
            n_dup += 1
            report.append(
                f"  dup {tgt} {f}: {delta} "
                f"({df.at[i, 'source_pdf']} == {df.at[others[0], 'source_pdf']})")
        else:
            report.append(
                f"  CONFLICT kept at {df.at[i, 'effective_date'].date()} {f} "
                f"{delta} vs {tgt} "
                f"{[round(df.at[j, 'delta_php_l'], 2) for j in others]} "
                f"— manual review")

    df["effective_date"] = new_date
    # dedupe: prefer originally-Tuesday rows, then non-wayback sources
    df["_pref"] = ((~is_mon).astype(int) * 2
                   + (~df["source_pdf"].astype(str).str.startswith("wayback"))
                   .astype(int))
    before = len(df)
    df = (df.sort_values(["_pref", "source_pdf"], ascending=[False, True])
            .drop_duplicates(subset=["effective_date", "fuel"], keep="first")
            .sort_values(["effective_date", "fuel"])
            .drop(columns="_pref"))
    report.insert(0, f"rows {before} -> {len(df)} "
                      f"({before - len(df)} removed: {n_dup} dup rows merged, "
                      f"{n_shift} Monday dates shifted to Tuesday)")
    return df.reset_index(drop=True), report


def main() -> int:
    dry = "--dry-run" in sys.argv
    df = pd.read_csv(LABELS)
    out, report = normalize(df)
    print("\n".join(report))
    if dry:
        print("\n[dry-run] not writing")
        return 0
    out.to_csv(LABELS, index=False)
    print(f"\nwrote {LABELS}: {len(out)} rows, "
          f"{out['effective_date'].nunique()} weeks "
          f"({out['effective_date'].min()} -> {out['effective_date'].max()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
