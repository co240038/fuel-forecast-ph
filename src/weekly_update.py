"""Weekly label accumulator — run every week (Task Scheduler, see AGENTS.md).

Fetches the newest DOE price-adjustment PDFs, rebuilds the labels CSV and the
weekly panel. Safe to run repeatedly: PDFs are cached as .txt in
data/raw/doe_notices/.

Usage:  .venv312/Scripts/python.exe src/weekly_update.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

STEPS = [
    ["src/fetch_doe.py"],
    ["src/fetch_doe_press.py"],
    ["src/fetch_market.py"],
    ["src/fetch_bsp_fx.py"],
    ["src/fetch_eia.py"],
    ["src/fetch_worldbank.py"],
    ["src/build_panel.py"],
]


def main() -> int:
    failed = []
    for args in STEPS:
        print(f"\n=== {' '.join(args)} ===")
        rc = subprocess.call([str(PY), *args], cwd=ROOT)
        if rc != 0:
            print(f"step failed ({rc}): {args}", file=sys.stderr)
            failed.append(" ".join(args))
    if failed:
        print(f"\nweekly_update finished with failures: {failed}", file=sys.stderr)
        # still rebuild the panel below if build_panel itself succeeded;
        # a nonzero rc here only matters if the LAST step (build_panel) failed
    print("\nweekly_update complete")
    return 0 if "src/build_panel.py" not in failed else 1


if __name__ == "__main__":
    sys.exit(main())
