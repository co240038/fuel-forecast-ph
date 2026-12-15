"""Security and data-handling regression tests for Phase 1 hardening."""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import dashboard_data as dd  # noqa: E402
import security  # noqa: E402


def test_validate_public_url_blocks_ssrf_and_allowlist_bypasses():
    # Schemes and credentials
    with pytest.raises(ValueError):
        security.validate_public_url("file:///etc/passwd", resolve_dns=False)
    with pytest.raises(ValueError):
        security.validate_public_url("javascript:alert(1)", resolve_dns=False)
    with pytest.raises(ValueError):
        security.validate_public_url("https://user:pass@gmanetwork.com/news", resolve_dns=False)

    # Substring allowlist bypass attempts must fail
    outlets = ("gmanetwork.com", "doe.gov.ph")
    with pytest.raises(ValueError):
        security.validate_public_url(
            "https://evil.com/gmanetwork.com/story", allowed_hosts=outlets, resolve_dns=False
        )
    with pytest.raises(ValueError):
        security.validate_public_url(
            "https://gmanetwork.com.evil.com/story", allowed_hosts=outlets, resolve_dns=False
        )
    with pytest.raises(ValueError):
        security.validate_public_url(
            "http://169.254.169.254/latest/meta-data/?gmanetwork.com",
            allowed_hosts=outlets,
            resolve_dns=True,
        )

    # Loopback / private / link-local IPs must fail
    for bad_ip in ("http://127.0.0.1/", "http://10.0.0.1/", "http://192.168.1.1/", "http://[::1]/"):
        with pytest.raises(ValueError):
            security.validate_public_url(bad_ip, resolve_dns=True)

    # Valid subdomain matches
    assert (
        security.validate_public_url(
            "https://www.gmanetwork.com/news/story/", allowed_hosts=outlets, resolve_dns=False
        )
        == "https://www.gmanetwork.com/news/story/"
    )


def test_safe_link_url_allows_only_http_https():
    assert security.safe_link_url("https://doe.gov.ph/test") == "https://doe.gov.ph/test"
    assert security.safe_link_url("http://doe.gov.ph/test") == "http://doe.gov.ph/test"
    assert security.safe_link_url("javascript:alert(1)") is None
    assert security.safe_link_url("data:text/html,<script>1</script>") is None
    assert security.safe_link_url(None) is None
    assert security.safe_link_url(float("nan")) is None


def test_safe_cache_path_and_resolve_prevent_traversal(tmp_path: Path):
    base = tmp_path / "cache"
    base.mkdir()
    p1 = security.safe_cache_path(base, "https://doe.gov.ph/../../etc/passwd?x=1", suffix=".txt")
    assert p1.parent == base.resolve()
    assert p1.name == "passwd.txt"

    p2 = security.safe_cache_path(base, "..")
    assert p2.parent == base.resolve()

    outside = tmp_path / "secret.csv"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(ValueError):
        security.safe_csv_bytes(outside, base)


def test_csv_formula_injection_neutralizes_formulas_but_preserves_negative_numbers(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    df = pd.DataFrame(
        {
            "=BAD_HEADER": ["=CMD('calc')", "+1+1", "-cmd|'/C calc'!A0", "@SUM(1,1)", "-3.11", "safe text"],
            "delta": [-1.89, 0.36, -0.11, 0.0, 2.5, -10.25],
        }
    )
    df.to_csv(csv_path, index=False)
    raw = security.safe_csv_bytes(csv_path, tmp_path).decode("utf-8")
    out = pd.read_csv(io.StringIO(raw))

    assert "'=BAD_HEADER" in out.columns
    col = out["'=BAD_HEADER"].tolist()
    assert col[0] == "'=CMD('calc')"
    assert col[1] == "'+1+1"
    assert col[2] == "'-cmd|'/C calc'!A0"
    assert col[3] == "'@SUM(1,1)"
    assert str(col[4]) == "-3.11"
    assert col[5] == "safe text"
    assert out["delta"].iloc[0] == pytest.approx(-1.89)


def test_safe_html_text_escapes_script_tags():
    escaped = security.safe_html_text('<script>alert("xss")</script>')
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
    assert "&quot;" in escaped


def test_update_cooldown_and_lock_guard(tmp_path: Path):
    lock_file = tmp_path / ".update.lock"
    cooldown_file = tmp_path / ".last_manual_update"

    allowed, rem, _ = dd.update_cooldown_remaining(
        cooldown_seconds=300, cooldown_file=cooldown_file, lock_file=lock_file
    )
    assert allowed and rem == 0

    ts = dd.record_manual_update_attempt(cooldown_file=cooldown_file)
    allowed2, rem2, msg2 = dd.update_cooldown_remaining(
        cooldown_seconds=300, cooldown_file=cooldown_file, lock_file=lock_file, session_last_ts=ts
    )
    assert not allowed2
    assert 1 <= rem2 <= 301
    assert "wait" in msg2.lower()

    lock_file.write_text("1234", encoding="utf-8")
    allowed3, _, msg3 = dd.update_cooldown_remaining(
        cooldown_seconds=300, cooldown_file=cooldown_file, lock_file=lock_file
    )
    assert not allowed3
    assert "already running" in msg3.lower()


def test_stale_and_missing_gaswatch_handled_gracefully(tmp_path: Path):
    assert dd.load_gaswatch_summary(tmp_path / "missing.csv") is None

    gw_csv = tmp_path / "gw.csv"
    old_week = (pd.Timestamp.now().normalize() - pd.Timedelta(days=21)).strftime("%Y-%m-%d")
    pd.DataFrame(
        [
            {"week": old_week, "scope": "metro_avg", "brand": "", "fuel": "diesel", "price_php_l": 84.44},
        ]
    ).to_csv(gw_csv, index=False)

    summary = dd.load_gaswatch_summary(gw_csv)
    assert summary is not None
    assert summary["age_days"] >= 21
    assert summary["is_stale"] is True
    assert "diesel" in summary["stats"]
    assert "unleaded" not in summary["stats"]
