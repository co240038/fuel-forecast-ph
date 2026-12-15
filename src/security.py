"""Shared security, HTTP, path, CSV, and HTML safety utilities."""
from __future__ import annotations

import csv
import hashlib
import html as ihtml
import io
import ipaddress
import logging
import os
import re
import socket
import tempfile
import urllib.parse
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import requests

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_MAX_DEFAULT_BYTES = 15 * 1024 * 1024  # 15 MiB safety cap per response
_MAX_REDIRECTS = 5


def _is_public_ip(ip_str: str) -> bool:
    """Return True only if `ip_str` is a globally routable public IP address."""
    try:
        ip = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return False
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


def _host_matches_allowlist(host: str, allowed_hosts: Iterable[str]) -> bool:
    """Strict domain match (exact host or subdomain), never a substring check."""
    host_l = host.lower().rstrip(".")
    for raw in allowed_hosts:
        allowed = raw.lower().strip().lstrip(".").rstrip(".")
        if not allowed:
            continue
        if host_l == allowed or host_l.endswith("." + allowed):
            return True
    return False


def validate_public_url(
    url: str,
    *,
    allowed_hosts: Sequence[str] | None = None,
    allow_http: bool = True,
    resolve_dns: bool = True,
) -> str:
    """Validate that `url` is a safe external HTTP(S) URL targeting a public IP.

    Raises ValueError on invalid schemes, embedded credentials, control chars,
    host-allowlist mismatches, unresolvable hosts, or non-public IPs (SSRF).
    """
    if not isinstance(url, str):
        raise ValueError("URL must be a string")
    cleaned = url.strip()
    if not cleaned or _CONTROL_CHARS_RE.search(cleaned):
        raise ValueError("URL is empty or contains control characters")

    parsed = urllib.parse.urlsplit(cleaned)
    schemes = ("http", "https") if allow_http else ("https",)
    if parsed.scheme.lower() not in schemes:
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("URLs with embedded credentials are not allowed")
    host = parsed.hostname
    if not host:
        raise ValueError("URL is missing a hostname")

    if allowed_hosts is not None and not _host_matches_allowlist(host, allowed_hosts):
        raise ValueError(f"Host {host!r} is not in allowlist")

    if resolve_dns:
        # Check literal IP first; otherwise resolve all A/AAAA records
        try:
            if not _is_public_ip(host):
                raise ValueError(f"Non-public IP address rejected: {host!r}")
        except ValueError as literal_err:
            # Not a literal IP (or rejected literal IP)
            try:
                ipaddress.ip_address(host.split("%", 1)[0])
            except ValueError:
                port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
                try:
                    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
                except OSError as exc:
                    raise ValueError(f"DNS resolution failed for {host!r}") from exc
                if not infos:
                    raise ValueError(f"No DNS records returned for {host!r}")
                for info in infos:
                    addr = info[4][0]
                    if not _is_public_ip(addr):
                        raise ValueError(f"Resolved non-public IP {addr!r} for {host!r}")
            else:
                raise literal_err

    return parsed.geturl()


def safe_link_url(url: object) -> str | None:
    """Validate a URL for rendering in UI hyperlinks (http/https only, no DNS)."""
    if url is None:
        return None
    s = str(url).strip()
    if not s or s.lower() == "nan":
        return None
    try:
        return validate_public_url(s, allow_http=True, resolve_dns=False)
    except ValueError:
        return None


def safe_get(
    url: str,
    *,
    timeout: int = 30,
    headers: dict[str, str] | None = None,
    params: dict[str, object] | None = None,
    allowed_hosts: Sequence[str] | None = None,
    redirect_allowed_hosts: Sequence[str] | None = None,
    allow_http: bool = True,
    max_bytes: int = _MAX_DEFAULT_BYTES,
    allow_redirects: bool = True,
    redact_query_in_errors: bool = False,
) -> requests.Response:
    """Perform an SSRF-safe, size-bounded, TLS-verified HTTP GET request.

    Validates the initial URL and every redirect hop against public IP rules
    and optional host allowlists before connecting.
    """
    current_url = validate_public_url(
        url, allowed_hosts=allowed_hosts, allow_http=allow_http, resolve_dns=True
    )
    req_headers = {"User-Agent": DEFAULT_USER_AGENT, **(headers or {})}
    req_params = params

    for hop in range(_MAX_REDIRECTS + 1):
        try:
            resp = requests.get(
                current_url,
                params=req_params,
                headers=req_headers,
                timeout=timeout,
                allow_redirects=False,
                stream=True,
                verify=True,
            )
        except requests.RequestException as exc:
            if redact_query_in_errors:
                raise RuntimeError(f"HTTP GET failed ({type(exc).__name__})") from None
            raise

        # Params only belong to the initial request
        req_params = None

        if allow_redirects and resp.is_redirect and "location" in resp.headers:
            resp.close()
            if hop >= _MAX_REDIRECTS:
                raise requests.TooManyRedirects(f"Exceeded {_MAX_REDIRECTS} redirects")
            loc = urllib.parse.urljoin(current_url, resp.headers["location"])
            hop_hosts = redirect_allowed_hosts if redirect_allowed_hosts is not None else allowed_hosts
            current_url = validate_public_url(
                loc, allowed_hosts=hop_hosts, allow_http=allow_http, resolve_dns=True
            )
            continue

        content_len = resp.headers.get("Content-Length")
        if content_len:
            try:
                if int(content_len) > max_bytes:
                    resp.close()
                    raise ValueError(f"Response Content-Length {content_len} exceeds {max_bytes} bytes")
            except ValueError as exc:
                if "exceeds" in str(exc):
                    raise

        chunks: list[bytes] = []
        total = 0
        try:
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Response body exceeds {max_bytes} bytes")
                chunks.append(chunk)
            resp._content = b"".join(chunks)
        finally:
            resp.close()
        return resp

    raise requests.TooManyRedirects(f"Exceeded {_MAX_REDIRECTS} redirects")


def safe_cache_path(base_dir: Path, raw_name: str, *, suffix: str = "") -> Path:
    """Resolve a sanitized single-component filename strictly inside `base_dir`."""
    decoded = urllib.parse.unquote(str(raw_name)).split("?")[0].split("#")[0]
    leaf = decoded.rstrip("/").split("/")[-1] or "item"
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", leaf).strip(".")
    if not clean or clean in {".", ".."}:
        clean = "item_" + hashlib.sha256(str(raw_name).encode("utf-8")).hexdigest()[:8]
    if suffix and not clean.endswith(suffix):
        clean = clean + suffix
    base_resolved = base_dir.resolve()
    target = (base_resolved / clean).resolve()
    if not target.is_relative_to(base_resolved):
        raise ValueError(f"Path traversal detected for {raw_name!r}")
    return target


def url_cache_slug(url: str, *, max_len: int = 70) -> str:
    """Deterministic, path-safe cache slug from the last two URL segments + hash."""
    parsed = urllib.parse.urlsplit(url)
    parts = [p for p in parsed.path.split("/") if p]
    base = "_".join(parts[-2:]) if len(parts) >= 2 else (parts[-1] if parts else "article")
    clean = re.sub(r"[^A-Za-z0-9]+", "_", base).strip("_")[:max_len] or "article"
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
    return f"{clean}_{digest}"


def safe_resolve_in_dir(base_dir: Path, path: Path) -> Path:
    """Ensure `path` resolves inside `base_dir` (prevents path traversal)."""
    base_resolved = base_dir.resolve()
    target = path.resolve()
    if not target.is_relative_to(base_resolved):
        raise ValueError(f"Path {path} escapes allowed directory {base_dir}")
    return target


def _is_plain_number(text: str) -> bool:
    """Return True if `text` is a finite numeric literal (e.g. '-3.11')."""
    try:
        val = float(text)
    except ValueError:
        return False
    return pd.notna(val) and abs(val) != float("inf")


def sanitize_csv_cell(value: object) -> object:
    """Neutralize CSV/spreadsheet formula injection on non-numeric strings."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return value
    if isinstance(value, (int, float, bool)):
        return value
    s = str(value)
    if not s:
        return s
    stripped = s.lstrip(" ")
    if stripped.startswith(_FORMULA_PREFIXES) and not _is_plain_number(stripped):
        return "'" + s
    return s


def sanitize_csv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with headers and string cells formula-neutralized."""
    out = df.copy()
    out.columns = [str(sanitize_csv_cell(str(c))) for c in out.columns]
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].map(sanitize_csv_cell)
    return out


def safe_csv_bytes(path: Path, allowed_dir: Path) -> bytes:
    """Read a CSV inside `allowed_dir` and return formula-safe UTF-8 CSV bytes."""
    safe_path = safe_resolve_in_dir(allowed_dir, path)
    if not safe_path.exists():
        return b""
    buf = io.StringIO()
    with safe_path.open("r", encoding="utf-8", errors="replace", newline="") as src:
        reader = csv.reader(src)
        writer = csv.writer(buf, lineterminator="\n")
        for row in reader:
            writer.writerow([sanitize_csv_cell(cell) for cell in row])
    return buf.getvalue().encode("utf-8")


def atomic_write_csv(df: pd.DataFrame, path: Path, *, sanitize: bool = False) -> None:
    """Write `df` to `path` atomically via a temp file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = sanitize_csv_dataframe(df) if sanitize else df
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".csv", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            out.to_csv(f, index=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def dedupe_authoritative_labels(
    df: pd.DataFrame,
    *,
    date_col: str = "effective_date",
    fuel_col: str = "fuel",
    source_col: str = "source_pdf",
) -> pd.DataFrame:
    """Deduplicate label rows on (date, fuel), letting authoritative DOE rows beat newswk: rows."""
    out = df.copy()
    out["_auth"] = (~out[source_col].astype(str).str.startswith("newswk:")).astype(int)
    out = (
        out.sort_values([date_col, fuel_col, "_auth"], ascending=[True, True, False], kind="stable")
        .drop_duplicates(subset=[date_col, fuel_col], keep="first")
        .drop(columns="_auth")
    )
    return out


def safe_html_text(value: object) -> str:
    """Escape any value for safe HTML text/attribute interpolation."""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return ihtml.escape(str(value), quote=True)
