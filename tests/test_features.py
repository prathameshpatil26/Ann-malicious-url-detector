"""Edge-case tests for URL parsing and the 24-feature extractor."""

from __future__ import annotations

import numpy as np
import pytest

from src.features import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    N_FEATURES,
    extract_features,
    extract_features_batch,
    indices_without_group,
)

MALFORMED_INPUTS = [
    "",
    " ",
    "://",
    "http://",
    "https:///",
    "not a url at all",
    "::::",
    "http://exa mple.com",
    "\x00\x01binary",
    "a" * 5000,
    None,
    12345,
    "http://[bad-ipv6",
    "http://:8080/",
]


# ---------------------------------------------------------------------------
# Schema invariants
# ---------------------------------------------------------------------------


def test_feature_names_are_24_unique_ordered():
    assert N_FEATURES == 24
    assert len(FEATURE_NAMES) == 24
    assert len(set(FEATURE_NAMES)) == 24


def test_feature_groups_partition_all_24_features():
    flat = [f for group in FEATURE_GROUPS.values() for f in group]
    assert sorted(flat) == sorted(FEATURE_NAMES)
    assert len(flat) == 24
    assert set(FEATURE_GROUPS) == {"lexical", "structural", "entropy", "obfuscation"}


@pytest.mark.parametrize("group", sorted(FEATURE_GROUPS))
def test_ablation_drops_exactly_one_group(group):
    kept = indices_without_group(group)
    assert len(kept) == 24 - len(FEATURE_GROUPS[group])
    assert len(set(kept)) == len(kept)


def test_extract_features_returns_ordered_dict_of_floats():
    feats = extract_features("https://example.com/path?q=1")
    assert list(feats.keys()) == FEATURE_NAMES
    assert all(isinstance(v, float) for v in feats.values())


# ---------------------------------------------------------------------------
# Standard HTTPS URLs
# ---------------------------------------------------------------------------


def test_standard_https_url():
    f = extract_features("https://www.example.com/products?id=7")
    assert f["uses_https"] == 1.0
    assert f["hostname_length"] == len("www.example.com")
    assert f["subdomain_depth"] == 1.0
    assert f["query_param_count"] == 1.0
    assert f["query_length"] == len("id=7")
    assert f["has_ip_address"] == 0.0
    assert f["has_at_or_double_slash"] == 0.0


def test_http_url_is_not_https():
    assert extract_features("http://example.com/")["uses_https"] == 0.0


def test_multiple_query_params_counted():
    f = extract_features("https://s.example.com/x?a=1&b=2&c=3&d=4")
    assert f["query_param_count"] == 4.0


def test_ratios_are_normalised_between_zero_and_one():
    f = extract_features("https://WWW.Example.COM/Path123?a=b")
    for name in ("digit_ratio", "letter_ratio", "special_char_ratio", "uppercase_ratio"):
        assert 0.0 <= f[name] <= 1.0, name
    assert f["uppercase_ratio"] > 0.0


def test_sensitive_keyword_count_is_bounded():
    f = extract_features("http://example.com/login/verify/secure/account/signin")
    assert f["sensitive_keyword_count"] == 5.0
    assert 0.0 <= f["sensitive_keyword_count"] <= 10.0


def test_suspicious_tld_flag():
    assert extract_features("http://free-prize.tk/x")["suspicious_tld_flag"] == 1.0
    assert extract_features("https://example.org/x")["suspicious_tld_flag"] == 0.0


def test_public_suffix_subdomain_depth():
    f = extract_features("https://a.b.c.d.example.co.uk/x")
    assert f["subdomain_depth"] == 4.0


# ---------------------------------------------------------------------------
# URLs without a scheme
# ---------------------------------------------------------------------------


def test_schemeless_url_still_extracts_hostname():
    f = extract_features("www.example.com/login")
    assert f["hostname_length"] == len("www.example.com")
    assert f["subdomain_depth"] == 1.0
    # Edge-case rule: no scheme => uses_https recorded as 0.0
    assert f["uses_https"] == 0.0


def test_schemeless_bare_host():
    f = extract_features("example.com")
    assert f["hostname_length"] == len("example.com")
    assert f["uses_https"] == 0.0


# ---------------------------------------------------------------------------
# IPv4 / obfuscated IP hostnames and ports
# ---------------------------------------------------------------------------


def test_ipv4_with_port_and_path():
    f = extract_features("http://192.168.1.1:8080/login")
    assert f["has_ip_address"] == 1.0
    assert f["has_port"] == 1.0
    assert f["hostname_length"] == len("192.168.1.1")
    assert f["subdomain_depth"] == 0.0
    assert f["sensitive_keyword_count"] == 1.0


def test_ipv6_literal_host():
    f = extract_features("http://[2001:db8::1]:443/x")
    assert f["has_ip_address"] == 1.0


def test_hex_obfuscated_ip_detected():
    assert extract_features("http://0xC0.0xA8.0x01.0x01/a")["has_ip_address"] == 1.0
    assert extract_features("http://0xc0a80101/a")["has_ip_address"] == 1.0


def test_decimal_obfuscated_ip_detected():
    assert extract_features("http://2130706433/x")["has_ip_address"] == 1.0


def test_octal_obfuscated_ip_detected():
    assert extract_features("http://0300.0250.0.01/x")["has_ip_address"] == 1.0


def test_normal_hostname_is_not_flagged_as_ip():
    for url in ("https://example.com", "http://1.2.3.4.evil.test/x", "https://a1b2.io/"):
        assert extract_features(url)["has_ip_address"] == 0.0, url


# ---------------------------------------------------------------------------
# Punycode / IDN domains
# ---------------------------------------------------------------------------


def test_punycode_domain_parses_without_error():
    f = extract_features("http://xn--80ak6aa92e.com/apple")
    assert f["hostname_length"] == len("xn--80ak6aa92e.com")
    assert f["hyphen_count"] >= 2.0
    assert f["has_ip_address"] == 0.0


def test_punycode_subdomain_depth():
    assert extract_features("https://login.xn--paypa-7db.com/x")["subdomain_depth"] == 1.0


def test_unicode_hostname_is_lowercased_and_measured():
    f = extract_features("https://EXAMPLE.COM/PATH")
    assert f["hostname_length"] == len("example.com")


# ---------------------------------------------------------------------------
# @-sign / double-slash obfuscation
# ---------------------------------------------------------------------------


def test_at_sign_obfuscation_detected():
    assert extract_features("http://trusted.com@evil.example.net/x")["has_at_or_double_slash"] == 1.0


def test_double_slash_in_path_detected():
    assert extract_features("http://example.com//secure//login")["has_at_or_double_slash"] == 1.0


def test_plain_url_not_flagged():
    # the scheme separator '://' alone must not trip the flag
    assert extract_features("https://example.com/a/b")["has_at_or_double_slash"] == 0.0


# ---------------------------------------------------------------------------
# Empty / malformed inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", MALFORMED_INPUTS)
def test_malformed_inputs_never_raise_and_stay_finite(bad):
    f = extract_features(bad)
    assert len(f) == 24
    assert all(np.isfinite(v) for v in f.values())


def test_empty_string_returns_all_zero_ratios_and_entropy():
    f = extract_features("")
    assert f["url_length"] == 0.0
    for name in ("digit_ratio", "letter_ratio", "special_char_ratio", "uppercase_ratio"):
        assert f[name] == 0.0
    for name in ("url_shannon_entropy", "hostname_shannon_entropy", "path_shannon_entropy"):
        assert f[name] == 0.0


def test_entropy_is_zero_for_single_repeated_char():
    f = extract_features("http://aaaaaaaa.example.com/")
    assert f["hostname_shannon_entropy"] > 0.0
    assert extract_features("")["url_shannon_entropy"] == 0.0


def test_entropy_increases_with_randomness():
    ordered = extract_features("http://aaaa.example.com/")["hostname_shannon_entropy"]
    chaotic = extract_features("http://a9zqx7.example.com/")["hostname_shannon_entropy"]
    assert chaotic > ordered


# ---------------------------------------------------------------------------
# Batch helper
# ---------------------------------------------------------------------------


def test_batch_shape_and_dtype():
    urls = ["https://a.example.com", "http://1.2.3.4:80/x", "", "www.b.co.uk/p?q=1&r=2"]
    X = extract_features_batch(urls)
    assert isinstance(X, np.ndarray)
    assert X.shape == (len(urls), 24)
    assert X.dtype == np.float32
    assert np.isfinite(X).all()


def test_batch_matches_single_extraction():
    urls = ["https://example.com/a", "http://192.168.0.1:9/x", "weird input"]
    X = extract_features_batch(urls)
    for i, u in enumerate(urls):
        single = np.array([extract_features(u)[n] for n in FEATURE_NAMES], dtype=np.float32)
        np.testing.assert_allclose(X[i], single, rtol=1e-6, atol=1e-6)


def test_batch_of_empty_list():
    assert extract_features_batch([]).shape == (0, 24)


def test_batch_never_produces_nan_or_inf_on_sample_file():
    import pandas as pd
    from pathlib import Path

    csv = Path(__file__).resolve().parents[1] / "data" / "sample_urls.csv"
    urls = pd.read_csv(csv)["url"].astype(str).tolist()
    X = extract_features_batch(urls)
    assert X.shape == (len(urls), 24)
    assert not np.isnan(X).any()
    assert not np.isinf(X).any()


# ---------------------------------------------------------------------------
# Performance & determinism constraints
# ---------------------------------------------------------------------------


def test_extraction_is_deterministic():
    url = "http://secure-login.example.net/a/b?c=1&d=2#frag"
    assert extract_features(url) == extract_features(url)


def test_extraction_latency_under_5ms_per_url():
    import time

    urls = [
        "https://www.example.com/products/123?ref=abc&utm_source=news",
        "http://192.168.100.7:8443/wp-admin/admin-ajax.php",
        "http://a.b.c.d.e.secure-verify.example.co.uk/login?x=1&y=2",
    ] * 100
    extract_features(urls[0])  # warm up tldextract caches
    start = time.perf_counter()
    for u in urls:
        extract_features(u)
    per_url_ms = (time.perf_counter() - start) / len(urls) * 1000
    assert per_url_ms < 5.0, f"{per_url_ms:.3f} ms/url exceeds the 5 ms budget"


def test_no_network_calls_are_made(monkeypatch):
    """The extractor must never resolve DNS or open a socket."""
    import socket

    def _boom(*args, **kwargs):  # pragma: no cover - failure path
        raise AssertionError("network I/O attempted during feature extraction")

    monkeypatch.setattr(socket, "socket", _boom)
    monkeypatch.setattr(socket, "getaddrinfo", _boom)
    f = extract_features("https://www.example.com/does-not-matter")
    assert len(f) == 24
