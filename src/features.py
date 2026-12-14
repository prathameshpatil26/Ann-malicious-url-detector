"""Deterministic, zero-network URL feature extraction (24 static lexical features).

Every function here is pure string/lexical parsing. No DNS lookups, no WHOIS,
no HTTP requests are ever performed, which keeps per-URL latency well under 5 ms
and makes the extractor safe to call on untrusted input at inference time.

``tldextract`` is instantiated with ``suffix_list_urls=None`` so it only ever
consults its bundled offline Public Suffix List snapshot.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import parse_qsl, urlsplit

import numpy as np
import tldextract

# ---------------------------------------------------------------------------
# Feature schema
# ---------------------------------------------------------------------------

FEATURE_NAMES: list[str] = [
    # Group 1 - Lexical & Ratios (9)
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "digit_count",
    "digit_ratio",
    "letter_ratio",
    "special_char_ratio",
    "uppercase_ratio",
    # Group 2 - Structural & Domain (8)
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "subdomain_depth",
    "query_param_count",
    "uses_https",
    "has_port",
    # Group 3 - Information-Theoretic (3)
    "url_shannon_entropy",
    "hostname_shannon_entropy",
    "path_shannon_entropy",
    # Group 4 - Obfuscation & Security (4)
    "has_ip_address",
    "has_at_or_double_slash",
    "suspicious_tld_flag",
    "sensitive_keyword_count",
]

N_FEATURES: int = len(FEATURE_NAMES)

#: Ablation groups. Dropping one group per run yields the four ablation models.
FEATURE_GROUPS: dict[str, list[str]] = {
    "lexical": FEATURE_NAMES[0:9],
    "structural": FEATURE_NAMES[9:17],
    "entropy": FEATURE_NAMES[17:20],
    "obfuscation": FEATURE_NAMES[20:24],
}

#: TLDs that are heavily abused for free/throwaway phishing infrastructure.
SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "zip", "mov", "tk", "ml", "ga", "cf", "gq", "xyz", "top", "click",
        "link", "country", "stream", "gdn", "men", "party", "review", "trade",
        "webcam", "date", "download", "faith", "racing", "win", "bid",
        "science", "loan", "work", "kim", "cricket", "ren", "pw", "rest",
        "icu", "cam", "cyou", "buzz", "monster", "quest", "online", "site",
        "website", "store", "shop", "host", "fun", "space", "live", "life",
    }
)

#: Brand / credential-harvesting keywords typical of phishing pages.
SENSITIVE_KEYWORDS: tuple[str, ...] = (
    "login", "verify", "update", "secure", "bank",
    "account", "signin", "confirm", "paypal", "wp-admin",
)

# Characters that are neither alphanumeric nor ordinary URL separators.
_STRUCTURAL_CHARS = frozenset("./-")

_HEX_PART_RE = re.compile(r"^0[xX][0-9a-fA-F]+$")
_DIGIT_PART_RE = re.compile(r"^[0-9]+$")

# Offline-only extractor: never touches the network for the suffix list.
_TLD_EXTRACT = tldextract.TLDExtract(suffix_list_urls=None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _shannon_entropy(text: str) -> float:
    """Shannon entropy in bits/char. Returns 0.0 for an empty string."""
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return float(-sum((c / total) * math.log2(c / total) for c in counts.values()))


def _ratio(numerator: int, denominator: int) -> float:
    """Division-by-zero-safe ratio."""
    return float(numerator) / float(denominator) if denominator else 0.0


def _strip_scheme(url: str) -> str:
    """Remove a leading ``scheme://`` (or ``scheme:``) so ``//`` checks are safe."""
    idx = url.find("://")
    if idx == -1:
        head, sep, _ = url.partition(":")
        if sep and " " not in head and head.isascii():
            return url[len(head) + 1 :]
        return url
    return url[idx + 3 :]


def _is_ip_like_host(host: str) -> bool:
    """True for IPv4/IPv6 literals *and* hex / decimal / octal obfuscated IPs.

    Attackers routinely encode an IP as ``0xC0.0xA8.0x01.0x01`` or the single
    decimal ``2130706433`` to defeat naive hostname blocklists, so all three
    encodings are recognised here.
    """
    if not host:
        return False

    candidate = host.strip().lower()
    if candidate.startswith("[") and candidate.endswith("]"):  # IPv6 literal
        candidate = candidate[1:-1]

    try:
        ipaddress.ip_address(candidate)
        return True
    except ValueError:
        pass

    # Single-token decimal or hex form: 2130706433 / 0xC0A80101
    if "." not in candidate:
        if not (_DIGIT_PART_RE.match(candidate) or _HEX_PART_RE.match(candidate)):
            return False
        try:
            value = int(candidate, 16) if _HEX_PART_RE.match(candidate) else int(candidate, 10)
        except ValueError:
            return False
        # A 32-bit IPv4 value must fit in four octets; longer digit strings are
        # ordinary numeric hostnames, not decimal IP literals.
        return 0 <= value <= 0xFFFFFFFF

    # Dotted form where each label is decimal, octal or hex.
    parts = candidate.split(".")
    if not 2 <= len(parts) <= 4:
        return False
    for part in parts:
        if not part:
            return False
        if _HEX_PART_RE.match(part):
            continue
        if _DIGIT_PART_RE.match(part):
            if int(part, 8 if part.startswith("0") and len(part) > 1 else 10) > 255:
                return False
            continue
        return False
    return True


def _host_without_port(netloc: str) -> str:
    """Drop ``user:pass@`` and ``:port`` from a netloc, returning the bare host."""
    host = netloc.rpartition("@")[2]
    if host.startswith("["):  # IPv6 literal
        end = host.find("]")
        return host[: end + 1] if end != -1 else host
    return host.partition(":")[0]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_features(url: str) -> dict[str, float]:
    """Extract the 24 ordered static features from a single URL string.

    Guarantees: the returned dict has exactly the keys in :data:`FEATURE_NAMES`,
    every value is a finite ``float``, and no network I/O is performed.
    """
    if url is None:
        url = ""
    if not isinstance(url, str):
        url = str(url)
    url = url.strip()

    # Edge-case rule: a URL without a scheme is parsed as if it were http://,
    # otherwise urlsplit() treats the whole string as a path and no hostname
    # is recovered. uses_https stays 0.0 in that case.
    has_scheme = "://" in url
    parse_target = url if has_scheme else "http://" + url

    try:
        parts = urlsplit(parse_target)
    except ValueError:
        parts = urlsplit("http://invalid")

    scheme = (parts.scheme or "").lower()
    netloc = parts.netloc or ""
    path = parts.path or ""
    query = parts.query or ""
    fragment = parts.fragment or ""

    hostname = _host_without_port(netloc).lower()
    uses_https = 1.0 if scheme == "https" else 0.0
    # urlsplit().port raises ValueError for a non-numeric port, which would
    # crash the whole extractor on hostile input. Read it defensively instead.
    try:
        port = parts.port
    except ValueError:
        port = None
    has_port = 1.0 if (":" in netloc.rpartition("@")[2] and not hostname.startswith("[")) or port else 0.0

    # --- structural / domain -------------------------------------------------
    extracted = _TLD_EXTRACT(hostname) if hostname else None
    if hostname and _is_ip_like_host(hostname):
        subdomain_depth = 0.0
        suffix = ""
    elif extracted is not None:
        subdomain_labels = [lbl for lbl in extracted.subdomain.split(".") if lbl]
        subdomain_depth = float(len(subdomain_labels))
        suffix = (extracted.suffix or "").lower()
    else:
        subdomain_depth = 0.0
        suffix = ""

    if query:
        pairs = [p for p in query.split("&") if p.strip()]
        query_param_count = float(len(pairs))
    else:
        query_param_count = 0.0

    suspicious_tld = 0.0
    if suffix:
        last_label = suffix.rpartition(".")[2]
        if suffix in SUSPICIOUS_TLDS or last_label in SUSPICIOUS_TLDS:
            suspicious_tld = 1.0

    # --- obfuscation ---------------------------------------------------------
    schemeless = _strip_scheme(url)
    has_at_or_double_slash = 1.0 if ("@" in schemeless or "//" in schemeless) else 0.0

    haystack = f"{hostname}{path}?{query}#{fragment}".lower()
    sensitive_keyword_count = float(sum(1 for kw in SENSITIVE_KEYWORDS if kw in haystack))

    # --- lexical & ratios ----------------------------------------------------
    url_length = float(len(url))
    digit_count = float(sum(c.isdigit() for c in url))
    letter_count = sum(c.isalpha() for c in url)
    special_count = sum(
        1 for c in url if not c.isalnum() and c not in _STRUCTURAL_CHARS
    )
    upper_count = sum(c.isupper() for c in url)

    features = {
        "url_length": url_length,
        "hostname_length": float(len(hostname)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "digit_count": digit_count,
        "digit_ratio": _ratio(int(digit_count), len(url)),
        "letter_ratio": _ratio(letter_count, len(url)),
        "special_char_ratio": _ratio(special_count, len(url)),
        "uppercase_ratio": _ratio(upper_count, len(url)),
        "dot_count": float(url.count(".")),
        "hyphen_count": float(url.count("-")),
        "underscore_count": float(url.count("_")),
        "slash_count": float(url.count("/")),
        "subdomain_depth": subdomain_depth,
        "query_param_count": query_param_count,
        "uses_https": uses_https,
        "has_port": has_port,
        "url_shannon_entropy": _shannon_entropy(url),
        "hostname_shannon_entropy": _shannon_entropy(hostname),
        "path_shannon_entropy": _shannon_entropy(path),
        "has_ip_address": 1.0 if _is_ip_like_host(hostname) else 0.0,
        "has_at_or_double_slash": has_at_or_double_slash,
        "suspicious_tld_flag": suspicious_tld,
        "sensitive_keyword_count": sensitive_keyword_count,
    }

    # Defensive: never emit NaN/Inf, and keep the key order canonical.
    return {name: _finite(features[name]) for name in FEATURE_NAMES}


def _finite(value: float) -> float:
    value = float(value)
    return value if math.isfinite(value) else 0.0


def extract_features_batch(urls: list[str]) -> np.ndarray:
    """Vectorised helper returning an ``(N, 24)`` float32 feature matrix."""
    if urls is None:
        urls = []
    matrix = np.zeros((len(urls), N_FEATURES), dtype=np.float32)
    for row, url in enumerate(urls):
        feats = extract_features(url)
        for col, name in enumerate(FEATURE_NAMES):
            matrix[row, col] = feats[name]
    return matrix


def feature_indices(group: str) -> list[int]:
    """Column indices of a named :data:`FEATURE_GROUPS` entry (ablation helper)."""
    names = FEATURE_GROUPS[group]
    return [FEATURE_NAMES.index(n) for n in names]


def indices_without_group(group: str) -> list[int]:
    """Column indices remaining after dropping one ablation group."""
    dropped = set(feature_indices(group))
    return [i for i in range(N_FEATURES) if i not in dropped]


__all__ = [
    "FEATURE_NAMES",
    "FEATURE_GROUPS",
    "N_FEATURES",
    "SENSITIVE_KEYWORDS",
    "SUSPICIOUS_TLDS",
    "extract_features",
    "extract_features_batch",
    "feature_indices",
    "indices_without_group",
]
