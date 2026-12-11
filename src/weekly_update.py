"""Weekly label accumulator — run every week (Task Scheduler, see AGENTS.md).

Fetches the newest DOE price-adjustment PDFs + news-reported adjustments,
rebuilds the labels CSV and the weekly panel, then commits and pushes the
refreshed data/ files so Streamlit Cloud stays in sync.

Safe to run repeatedly: PDFs/articles are cached under data/raw/.

Usage:  .venv312/Scripts/python.exe src/weekly_update.py [--no-push]
"""
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOG_DIR = ROOT / "data" / "logs"
LOG_FILE = LOG_DIR / "weekly_update.log"

STEPS = [
    ["src/fetch_doe.py"],
    ["src/fetch_doe_press.py"],
    ["src/fetch_market.py"],
    ["src/fetch_bsp_fx.py"],
    ["src/fetch_eia.py"],
    ["src/fetch_worldbank.py"],
    ["src/build_panel.py"],
]

GIT_IDENT = ["-c", "user.name=co240038",
             "-c", "user.email=co240038@users.noreply.github.com"]


class _Tee:
    """Mirror stdout/stderr to the console and the log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s: str) -> None:
        for st in self.streams:
            st.write(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()


def _git(*args: str) -> int:
    return subprocess.call(["git", *args], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def push_data() -> None:
    """Commit refreshed data/ files and push — keeps Streamlit Cloud in sync."""
    _git("add", "data/")
    if _git("diff", "--cached", "--quiet") == 0:
        print("no data changes to commit")
        return
    rc = _git(*GIT_IDENT, "commit", "-m", "Weekly data refresh")
    if rc != 0:
        print("git commit failed — data updated locally only", file=sys.stderr)
        return
    # rebase onto remote first — GitHub Actions may have pushed its own
    # refresh while this run was fetching
    _git("pull", "--rebase", "--autostash")
    if _git("push") == 0:
        print("data refresh committed and pushed")
    else:
        print("git push failed — commit is local, push manually", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-push", action="store_true",
                    help="skip the automatic git commit/push of data/")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_FILE.open("a", encoding="utf-8")
    log.write(f"\n{'=' * 60}\nweekly_update {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    log.flush()
    sys.stdout = _Tee(sys.__stdout__, log)
    sys.stderr = _Tee(sys.__stderr__, log)

    failed = []
    for step in STEPS:
        print(f"\n=== {' '.join(step)} ===")
        rc = subprocess.call([str(PY), *step], cwd=ROOT)
        if rc != 0:
            print(f"step failed ({rc}): {step}", file=sys.stderr)
            failed.append(" ".join(step))
    if failed:
        print(f"\nweekly_update finished with failures: {failed}", file=sys.stderr)
    print("\nweekly_update complete")

    if "src/build_panel.py" not in failed and not args.no_push:
        push_data()
    return 0 if "src/build_panel.py" not in failed else 1


if __name__ == "__main__":
    sys.exit(main())
