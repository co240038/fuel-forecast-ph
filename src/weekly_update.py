"""Weekly label accumulator — run every week (Task Scheduler, see AGENTS.md).

Fetches the newest DOE price-adjustment PDFs + news-reported adjustments,
rebuilds the labels CSV and the weekly panel, then commits and pushes the
refreshed data/ files so Streamlit Cloud stays in sync.

Safe to run repeatedly: PDFs/articles are cached under data/raw/.

Usage:  .venv312/Scripts/python.exe src/weekly_update.py [--no-push]
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOG_DIR = ROOT / "data" / "logs"
LOG_FILE = LOG_DIR / "weekly_update.log"
LOCK_FILE = ROOT / "data" / ".update.lock"
LOCK_STALE_S = 3 * 3600

STEPS = [
    ["src/fetch_doe.py"],
    ["src/fetch_doe_press.py"],
    ["src/fetch_market.py"],
    ["src/fetch_gaswatch.py"],
    ["src/fetch_bsp_fx.py"],
    ["src/fetch_eia.py"],
    ["src/fetch_worldbank.py"],
    ["src/build_panel.py"],
]

GIT_IDENT = ["-c", "user.name=co240038",
             "-c", "user.email=co240038@users.noreply.github.com"]

# Append-only CSVs that both this script and GitHub Actions can extend on
# the same day — on a rebase conflict these get union-merged so neither
# side's rows are lost. UNION_KEYS dedupes on the business key (not raw
# lines) so a row rewritten differently on both sides can't duplicate.
APPEND_CSVS = ["data/raw/doe_adjustments.csv", "data/raw/market_estimates.csv"]
UNION_KEYS = {
    "data/raw/doe_adjustments.csv": ["effective_date", "fuel"],
    "data/raw/market_estimates.csv": ["forecast_date", "fuel", "source"],
}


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


STEP_TIMEOUT_S = 600


def _git(*args: str) -> int:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
            check=False,
        )
        return res.returncode
    except subprocess.TimeoutExpired:
        return 1


def _union_csv(rel: str) -> None:
    """Merge origin/master's version of an append-only CSV into the
    worktree file. Worktree rows win key conflicts (this run fetched the
    freshest data); remote-only keys are appended."""
    p = ROOT / rel
    if not p.exists() or rel not in UNION_KEYS:
        return
    try:
        remote = subprocess.check_output(
            ["git", "show", f"origin/master:{rel}"], cwd=ROOT,
            text=True, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        return
    import io

    import pandas as pd
    keys = UNION_KEYS[rel]
    local = pd.read_csv(p, dtype=str).fillna("")
    rem = pd.read_csv(io.StringIO(remote), dtype=str).fillna("")
    merged = (pd.concat([local, rem], ignore_index=True)
              .drop_duplicates(subset=keys, keep="first"))
    merged.to_csv(p, index=False)


def _push_failed() -> int:
    print("git push failed — commit is local, will retry next run",
          file=sys.stderr)
    return 1


def push_data() -> int:
    """Commit refreshed data/ files and push — keeps Streamlit Cloud in sync.

    Rebases onto origin/master first (GitHub Actions may have pushed its own
    refresh while this run was fetching). If the rebase conflicts, every
    data/ file is regenerable, so instead of hand-resolving we soft-reset
    onto the remote tip, union the append-only CSVs, rebuild the panel and
    recommit — nothing is ever left in a wedged rebase state.
    """
    _git("add", "data/")
    if _git("diff", "--cached", "--quiet") == 0:
        print("no data changes to commit")
        return 0
    if _git(*GIT_IDENT, "commit", "-m", "Weekly data refresh") != 0:
        print("git commit failed — data updated locally only", file=sys.stderr)
        return 1
    _git("fetch", "origin")
    if _git("rev-parse", "--verify", "origin/master") != 0:
        return 0 if _git("push", "-u", "origin", "master") == 0 else _push_failed()
    if _git("rebase", "origin/master") == 0:
        return 0 if _git("push", "origin", "HEAD") == 0 else _push_failed()
    print("rebase conflict — rebuilding on top of remote tip",
          file=sys.stderr)
    _git("rebase", "--abort")
    _git("reset", "--soft", "origin/master")
    for rel in APPEND_CSVS:
        _union_csv(rel)
    try:
        build_res = subprocess.run(
            [str(PY), "src/build_panel.py"], cwd=ROOT, timeout=STEP_TIMEOUT_S, check=False
        )
        if build_res.returncode != 0:
            print("panel rebuild after merge failed", file=sys.stderr)
            return 1
    except subprocess.TimeoutExpired:
        print("panel rebuild after merge timed out", file=sys.stderr)
        return 1
    _git("add", "data/")
    if _git("diff", "--cached", "--quiet") == 0:
        print("merged state identical to remote — nothing to push")
        return 0
    if _git(*GIT_IDENT, "commit", "-m",
            "Weekly data refresh (merged with concurrent remote update)") != 0:
        return 1
    if _git("push", "origin", "HEAD") == 0:
        print("data refresh committed and pushed (merged remote update)")
        return 0
    return _push_failed()


def _acquire_lock() -> bool:
    """Single-instance guard — the scheduled task, the dashboard button and
    a manual run must not fetch/commit concurrently."""
    try:
        fd = os.open(LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            if time.time() - LOCK_FILE.stat().st_mtime > LOCK_STALE_S:
                LOCK_FILE.unlink()
                return _acquire_lock()
        except OSError:
            pass
        return False
    except OSError:
        return True  # can't create the lock — don't block the update


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-push", action="store_true",
                    help="skip the automatic git commit/push of data/")
    ap.add_argument("--fail-if-locked", action="store_true",
                    help="exit non-zero if another update is already running")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as log:
        log.write(f"\n{'=' * 60}\nweekly_update {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        log.flush()
        orig_out, orig_err = sys.stdout, sys.stderr
        sys.stdout = _Tee(sys.__stdout__, log)
        sys.stderr = _Tee(sys.__stderr__, log)
        try:
            if not _acquire_lock():
                print("another weekly_update is already running — exiting")
                return 2 if args.fail_if_locked else 0
            try:
                return _run(args)
            finally:
                try:
                    LOCK_FILE.unlink()
                except OSError:
                    pass
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err


def _run(args) -> int:
    failed = []
    for step in STEPS:
        print(f"\n=== {' '.join(step)} ===")
        try:
            res = subprocess.run([str(PY), *step], cwd=ROOT, timeout=STEP_TIMEOUT_S, check=False)
            rc = res.returncode
        except subprocess.TimeoutExpired:
            print(f"step timed out ({STEP_TIMEOUT_S}s): {step}", file=sys.stderr)
            rc = 124
        if rc != 0:
            print(f"step failed ({rc}): {step}", file=sys.stderr)
            failed.append(" ".join(step))
    if failed:
        print(f"\nweekly_update finished with failures: {failed}", file=sys.stderr)
    print("\nweekly_update complete")

    if "src/build_panel.py" in failed:
        return 1
    if not args.no_push:
        return push_data()
    return 0


if __name__ == "__main__":
    sys.exit(main())
