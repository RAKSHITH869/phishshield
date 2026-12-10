"""
Advanced URL Feature Extraction & Stage 1 Heuristic Analyzer for PhishShield.

All lexical/structural analysis is strictly static (DSA string inspection).
No HTTP requests are ever made to the submitted website itself.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse


FEATURE_NAMES: list[str] = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "path_depth",
    "num_digits",
    "digit_ratio",
    "num_special_chars",
    "num_percent",
    "num_question_marks",
    "num_equals",
    "num_ampersands",
    "subdomain_count",
    "has_ip_address",
    "has_at_symbol",
    "has_double_slash_redirect",
    "is_https",
    "has_suspicious_tld",
    "is_shortened_url",
    "is_free_hosting",
    "has_suspicious_extension",
    "has_suspicious_path_segment",
    "has_long_hex_or_random_token",
    "has_embedded_domain_in_path",
    "suspicious_keyword_count",
    "brand_impersonation_signal",
    "lookalike_brand_signal",
    "has_punycode",
    "has_non_standard_port",
    "hostname_entropy",
    "path_entropy",
]

SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "xyz",
        "top",
        "click",
        "work",
        "zip",
        "mov",
        "loan",
        "buzz",
        "icu",
        "rest",
        "cam",
        "surf",
        "quest",
        "cfd",
        "pw",
        "su",
        "club",
        "cc",
    }
)

URL_SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rb.gy",
        "cutt.ly",
        "shorturl.at",
        "tiny.cc",
        "rebrand.ly",
    }
)

FREE_HOSTING_DOMAINS: frozenset[str] = frozenset(
    {
        "000webhostapp.com",
        "blogspot.com",
        "weebly.com",
        "wixsite.com",
        "wordpress.com",
        "firebaseapp.com",
        "web.app",
        "herokuapp.com",
        "netlify.app",
        "vercel.app",
        "pages.dev",
        "workers.dev",
        "duckdns.org",
        "ddns.net",
        "no-ip.org",
        "ngrok.io",
        "ngrok-free.app",
        "glitch.me",
        "trycloudflare.com",
        "s3.amazonaws.com",
        "storage.googleapis.com",
    }
)

SUSPICIOUS_EXTENSIONS: tuple[str, ...] = (
    ".php",
    ".exe",
    ".apk",
    ".scr",
    ".bat",
    ".cmd",
    ".cgi",
    ".asp",
    ".aspx",
    ".html",
    ".htm",
)

SUSPICIOUS_PATH_SEGMENTS: tuple[str, ...] = (
    "wp-content",
    "wp-includes",
    "wp-admin",
    "cgi-bin",
    "cycgi-bin",
    "validation",
    "webscr",
    ".well-known",
    "cmd=",
    "redirect",
    "outdated_page",
    "failed-login",
)

SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "login",
    "signin",
    "sign-in",
    "verify",
    "verification",
    "validation",
    "update",
    "secure",
    "account",
    "banking",
    "confirm",
    "password",
    "credential",
    "wallet",
    "recover",
    "suspend",
    "suspended",
    "unlock",
    "billing",
    "invoice",
    "webscr",
    "auth",
    "security",
    "validate",
    "otp",
    "kyc",
    "free",
    "gift",
    "followers",
    "claim",
    "payment",
    "alert",
    "reset",
    "prize",
    "winner",
    "bonus",
    "urgent",
    "expire",
    "limited",
)

PROTECTED_BRANDS: tuple[str, ...] = (
    "paypal",
    "google",
    "apple",
    "microsoft",
    "amazon",
    "netflix",
    "facebook",
    "instagram",
    "chase",
    "bankofamerica",
    "wellsfargo",
    "hdfc",
    "icici",
    "sbi",
    "paytm",
    "github",
    "linkedin",
    "dropbox",
    "office365",
    "outlook",
    "whatsapp",
    "binance",
    "coinbase",
    "skype",
    "adobe",
    "dhl",
    "fedex",
    "usps",
    "ups",
    "steam",
    "discord",
    "roblox",
    "yahoo",
    "hsbc",
    "barclays",
    "ebay",
    "spotify",
    "docusign",
    "zoom",
    "telegram",
    "metamask",
)

TWO_PART_PUBLIC_SUFFIXES: frozenset[str] = frozenset(
    {
        "co.uk",
        "org.uk",
        "ac.uk",
        "gov.uk",
        "com.au",
        "net.au",
        "org.au",
        "co.in",
        "org.in",
        "ac.in",
        "gov.in",
        "edu.in",
        "co.jp",
        "co.nz",
        "com.br",
        "com.sg",
    }
)

SPECIAL_CHAR_PATTERN = re.compile(r"[?=&%@!~+$,;\-]")
VALID_HOST_LABEL_PATTERN = re.compile(r"^[a-z0-9_](?:[a-z0-9_-]{0,61}[a-z0-9_])?$")
HEX_TOKEN_PATTERN = re.compile(r"(?<![a-z0-9])[0-9a-f]{16,}(?![a-z0-9])")
EMBEDDED_DOMAIN_PATTERN = re.compile(
    r"(?:https?://|[a-z0-9-]+\.(?:com|net|org|co\.uk|ru|de|fr|it|br|in|info|biz)(?:/|$|\?))"
)


@dataclass(frozen=True)
class ParsedURL:
    """Normalized representation of a user-submitted URL."""

    original_input: str
    normalized_url: str
    scheme: str
    scheme_explicit: bool
    hostname: str
    username: str
    port: int | None
    path: str
    query: str
    registrable_domain: str
    tld: str


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _is_ip_hostname(hostname: str) -> bool:
    """Check whether the hostname is an IPv4/IPv6 literal or hex/int IP obfuscation."""
    if not hostname:
        return False
    cleaned = hostname.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        pass
    if re.fullmatch(r"0x[0-9a-f]+", cleaned) or re.fullmatch(r"\d{8,10}", cleaned):
        return True
    return False


def _extract_domain_parts(hostname: str) -> tuple[str, str, int]:
    """Return (registrable_domain, tld, subdomain_count) for a hostname."""
    if not hostname or _is_ip_hostname(hostname):
        return hostname, "", 0

    parts = [part for part in hostname.split(".") if part]
    if len(parts) < 2:
        return hostname, "", 0

    tld = parts[-1]
    last_two = f"{parts[-2]}.{parts[-1]}"
    if last_two in TWO_PART_PUBLIC_SUFFIXES and len(parts) >= 3:
        registrable_domain = f"{parts[-3]}.{last_two}"
        subdomain_count = max(0, len(parts) - 3)
    else:
        registrable_domain = last_two
        subdomain_count = max(0, len(parts) - 2)

    return registrable_domain, tld, subdomain_count


def normalize_and_parse_url(raw_url: str) -> ParsedURL:
    """Validate and normalize a URL string without performing any network calls."""
    if not isinstance(raw_url, str):
        raise ValueError("URL must be a text string.")

    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("Please enter a website URL to analyze.")

    if any(ch.isspace() for ch in cleaned):
        raise ValueError("URLs cannot contain spaces. Please enter a single valid URL.")

    has_explicit_scheme = bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned))
    if re.match(r"^(javascript|data|vbscript|file):", cleaned, re.IGNORECASE):
        raise ValueError("Unsupported or unsafe URI scheme. Enter an http:// or https:// URL.")

    candidate = cleaned if has_explicit_scheme else f"http://{cleaned}"
    parsed = urlparse(candidate)

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme '{scheme}'. Only http and https URLs are supported.")

    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        raise ValueError("Could not find a valid domain name in the URL.")

    if not _is_ip_hostname(hostname):
        if "." not in hostname:
            raise ValueError("Please enter a complete domain name (for example, example.com).")
        labels = hostname.split(".")
        if any(not VALID_HOST_LABEL_PATTERN.match(label) for label in labels):
            raise ValueError("The domain name contains invalid characters or formatting.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("The URL contains an invalid port number.") from exc

    registrable_domain, tld, _ = _extract_domain_parts(hostname)
    return ParsedURL(
        original_input=cleaned,
        normalized_url=candidate,
        scheme=scheme,
        scheme_explicit=has_explicit_scheme,
        hostname=hostname,
        username=(parsed.username or "").lower(),
        port=port,
        path=parsed.path or "",
        query=parsed.query or "",
        registrable_domain=registrable_domain,
        tld=tld,
    )


def _normalize_lookalike_variants(text: str) -> list[str]:
    """Generate canonical letter variants from leetspeak/homoglyph text."""
    base = text.lower()
    common = (
        base.replace("0", "o")
        .replace("3", "e")
        .replace("4", "a")
        .replace("5", "s")
        .replace("7", "t")
        .replace("8", "b")
        .replace("$", "s")
        .replace("@", "a")
        .replace("rn", "m")
        .replace("vv", "w")
    )
    variants = {common.replace("1", "l"), common.replace("1", "i")}
    return list(variants)


def _is_edit_distance_one(source: str, target: str) -> bool:
    """Return True if source and target differ by exactly one edit or adjacent swap."""
    if source == target:
        return False
    len_s, len_t = len(source), len(target)
    if abs(len_s - len_t) > 1:
        return False

    if len_s == len_t:
        diffs = [i for i, (a, b) in enumerate(zip(source, target)) if a != b]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2:
            i, j = diffs
            return j == i + 1 and source[i] == target[j] and source[j] == target[i]
        return False

    shorter, longer = (source, target) if len_s < len_t else (target, source)
    i = j = 0
    found_diff = False
    while i < len(shorter) and j < len(longer):
        if shorter[i] != longer[j]:
            if found_diff:
                return False
            found_diff = True
            j += 1
        else:
            i += 1
            j += 1
    return True


def _has_long_random_or_hex_token(path_and_query: str) -> bool:
    """Detect long hex hashes or high-entropy random alphanumeric tokens in path/query."""
    lowered = path_and_query.lower()
    if HEX_TOKEN_PATTERN.search(lowered):
        return True
    tokens = [tok for tok in re.split(r"[/=?&._-]+", lowered) if tok]
    for tok in tokens:
        if len(tok) >= 24 and any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok):
            if shannon_entropy(tok) >= 3.4:
                return True
    return False


def detect_url_cues(parsed: ParsedURL) -> dict[str, Any]:
    """Identify matched suspicious keywords, brand impersonation, lookalikes, and path cues."""
    url_lower = parsed.normalized_url.lower()
    host = parsed.hostname
    registrable_domain, _, subdomain_count = _extract_domain_parts(host)
    domain_stem = registrable_domain.split(".")[0] if registrable_domain else ""
    path_and_query = f"{parsed.path}{'?' + parsed.query if parsed.query else ''}".lower()

    subdomain_part = ""
    if subdomain_count > 0:
        host_prefix = host[: -(len(registrable_domain) + 1)] if host.endswith(registrable_domain) else ""
        subdomain_part = re.sub(r"^www\.", "", host_prefix)

    matched_keywords = [kw for kw in SUSPICIOUS_KEYWORDS if kw in url_lower]
    matched_path_segments = [seg for seg in SUSPICIOUS_PATH_SEGMENTS if seg in path_and_query]
    matched_extensions = [
        ext for ext in SUSPICIOUS_EXTENSIONS if parsed.path.lower().endswith(ext) or f"{ext}?" in path_and_query
    ]

    impersonated_brands: list[str] = []
    lookalike_matches: list[str] = []
    host_tokens = [tok for tok in re.split(r"[^a-z0-9]+", f"{parsed.username} {host}") if tok]

    for brand in PROTECTED_BRANDS:
        in_userinfo_or_path = brand in parsed.username or brand in path_and_query
        in_foreign_subdomain = brand in subdomain_part and domain_stem != brand
        in_domain_but_not_official = brand in domain_stem and domain_stem != brand
        if in_userinfo_or_path or in_foreign_subdomain or in_domain_but_not_official:
            if brand not in impersonated_brands:
                impersonated_brands.append(brand)

        if domain_stem != brand:
            for token in host_tokens:
                if token == brand:
                    continue
                normalized_forms = _normalize_lookalike_variants(token)
                leetspeak_hit = any(brand in form for form in normalized_forms)
                typo_hit = len(brand) >= 5 and len(token) >= 5 and _is_edit_distance_one(token, brand)
                if leetspeak_hit or typo_hit:
                    label = f"{token} (~{brand})"
                    if label not in lookalike_matches:
                        lookalike_matches.append(label)

    return {
        "matched_keywords": matched_keywords,
        "matched_path_segments": matched_path_segments,
        "matched_extensions": matched_extensions,
        "impersonated_brands": impersonated_brands,
        "lookalike_matches": lookalike_matches,
    }


def extract_features(raw_url: str) -> tuple[ParsedURL, dict[str, float | int]]:
    """Extract numeric URL features matching FEATURE_NAMES."""
    parsed = normalize_and_parse_url(raw_url)
    url_lower = parsed.normalized_url.lower()
    host = parsed.hostname

    registrable_domain, tld, subdomain_count = _extract_domain_parts(host)
    after_scheme = parsed.normalized_url.split("://", 1)[1]
    path_and_query = f"{parsed.path}{'?' + parsed.query if parsed.query else ''}"
    path_and_query_lower = path_and_query.lower()

    num_digits = sum(ch.isdigit() for ch in url_lower)
    url_length = len(parsed.normalized_url)
    digit_ratio = round(num_digits / url_length, 4) if url_length else 0.0
    path_depth = len([seg for seg in parsed.path.split("/") if seg])

    cues = detect_url_cues(parsed)
    has_non_standard_port = int(parsed.port is not None and parsed.port not in {80, 443})
    is_free_hosting = int(
        registrable_domain in FREE_HOSTING_DOMAINS
        or any(host.endswith(f".{free_dom}") or host == free_dom for free_dom in FREE_HOSTING_DOMAINS)
    )

    features: dict[str, float | int] = {
        "url_length": url_length,
        "hostname_length": len(host),
        "path_length": len(parsed.path),
        "query_length": len(parsed.query),
        "num_dots": url_lower.count("."),
        "num_hyphens": host.count("-"),
        "num_underscores": url_lower.count("_"),
        "num_slashes": path_and_query.count("/"),
        "path_depth": path_depth,
        "num_digits": num_digits,
        "digit_ratio": digit_ratio,
        "num_special_chars": len(SPECIAL_CHAR_PATTERN.findall(after_scheme)),
        "num_percent": after_scheme.count("%"),
        "num_question_marks": after_scheme.count("?"),
        "num_equals": after_scheme.count("="),
        "num_ampersands": after_scheme.count("&"),
        "subdomain_count": subdomain_count,
        "has_ip_address": int(_is_ip_hostname(host)),
        "has_at_symbol": int("@" in after_scheme),
        "has_double_slash_redirect": int("//" in path_and_query),
        "is_https": int(parsed.scheme == "https"),
        "has_suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "is_shortened_url": int(host in URL_SHORTENERS or registrable_domain in URL_SHORTENERS),
        "is_free_hosting": is_free_hosting,
        "has_suspicious_extension": int(bool(cues["matched_extensions"])),
        "has_suspicious_path_segment": int(bool(cues["matched_path_segments"])),
        "has_long_hex_or_random_token": int(_has_long_random_or_hex_token(path_and_query_lower)),
        "has_embedded_domain_in_path": int(bool(EMBEDDED_DOMAIN_PATTERN.search(path_and_query_lower))),
        "suspicious_keyword_count": len(cues["matched_keywords"]),
        "brand_impersonation_signal": int(bool(cues["impersonated_brands"])),
        "lookalike_brand_signal": int(bool(cues["lookalike_matches"])),
        "has_punycode": int("xn--" in host),
        "has_non_standard_port": has_non_standard_port,
        "hostname_entropy": round(shannon_entropy(host), 4),
        "path_entropy": round(shannon_entropy(path_and_query_lower), 4),
    }
    return parsed, features


def feature_vector(features: dict[str, float | int]) -> list[float]:
    """Convert a feature dictionary into an ordered vector matching FEATURE_NAMES."""
    missing = [name for name in FEATURE_NAMES if name not in features]
    if missing:
        raise ValueError(
            f"Missing extracted feature(s) for FEATURE_NAMES: {', '.join(missing)}"
        )
    return [float(features[name]) for name in FEATURE_NAMES]


def evaluate_rules(
    parsed: ParsedURL,
    features: dict[str, float | int],
    domain_age_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Stage 1 Rule-Based Heuristic Assessment (including optional RDAP domain age).

    Returns a normalized rule risk score (0-100) and human-readable explanations.
    """
    score = 0
    signals: list[dict[str, str]] = []
    cues = detect_url_cues(parsed)

    def add_signal(points: int, severity: str, title: str, detail: str) -> None:
        nonlocal score
        score += points
        signals.append({"severity": severity, "title": title, "detail": detail})

    if features["has_ip_address"]:
        add_signal(
            30,
            "high",
            "IP Address Used as Domain",
            f"Hostname '{parsed.hostname}' is a raw/obfuscated IP address instead of a standard domain name.",
        )

    if features["has_at_symbol"]:
        add_signal(
            25,
            "high",
            "'@' Symbol Detected in URL",
            "Browsers ignore text before '@' in authority sections, which attackers use to disguise the true host.",
        )

    if features["lookalike_brand_signal"]:
        matches_text = ", ".join(cues["lookalike_matches"][:3])
        add_signal(
            32,
            "high",
            "Lookalike Brand Spelling Variation",
            f"Domain contains suspicious lookalike spelling ({matches_text}) resembling a known brand.",
        )

    if features["brand_impersonation_signal"]:
        brands_text = ", ".join(cues["impersonated_brands"][:3])
        add_signal(
            25,
            "high",
            "Possible Brand Impersonation Pattern",
            f"Protected brand keyword ({brands_text}) appears outside its official domain ('{parsed.registrable_domain}').",
        )

    if features["has_embedded_domain_in_path"]:
        add_signal(
            20,
            "high",
            "Domain Name Embedded in URL Path",
            "A domain name or nested URL appears inside the path/query, a common phishing camouflage technique.",
        )

    if features["is_free_hosting"]:
        add_signal(
            22,
            "high",
            "Free Hosting / Dynamic DNS Platform",
            f"Host '{parsed.hostname}' uses a free hosting or dynamic DNS platform frequently abused for phishing pages.",
        )

    if features["has_long_hex_or_random_token"]:
        add_signal(
            18,
            "medium",
            "Long Hex Hash or Randomized Token in Path",
            "Path or query contains a long hexadecimal hash or randomized tracking string common in phishing kits.",
        )

    if features["has_suspicious_path_segment"]:
        segs = ", ".join(cues["matched_path_segments"][:3])
        add_signal(
            16,
            "medium",
            f"Suspicious Path Pattern ({segs})",
            f"URL path contains '{segs}', commonly observed in compromised-site and phishing URLs.",
        )

    if features["has_suspicious_extension"]:
        exts = ", ".join(cues["matched_extensions"][:2])
        # Higher weight if paired with HTTP or suspicious keywords/path depth
        pts = 12 if (not features["is_https"] or features["suspicious_keyword_count"] > 0 or features["path_depth"] >= 3) else 6
        sev = "medium" if pts >= 12 else "low"
        add_signal(
            pts,
            sev,
            f"Script/Page Extension in Path ({exts})",
            f"URL targets '{exts}'; compromised websites frequently host phishing kits under script paths.",
        )

    if features["has_punycode"]:
        add_signal(
            22,
            "high",
            "Punycode / Homograph Domain ('xn--')",
            "Internationalized domain encoding can mimic legitimate brand characters visually.",
        )

    if features["has_suspicious_tld"]:
        add_signal(
            18,
            "medium",
            f"High-Risk Top-Level Domain (.{parsed.tld})",
            f"The '.{parsed.tld}' TLD is frequently abused for disposable phishing campaigns.",
        )

    if features["is_shortened_url"]:
        add_signal(
            15,
            "medium",
            "URL Shortener Detected",
            "Shortened links obscure the final destination host and require extra caution.",
        )

    if parsed.scheme_explicit and not features["is_https"]:
        add_signal(
            14,
            "medium",
            "Unencrypted HTTP Connection",
            "URL explicitly uses 'http://' instead of encrypted 'https://'.",
        )
    elif not parsed.scheme_explicit:
        signals.append(
            {
                "severity": "info",
                "title": "No Scheme Entered",
                "detail": "No 'http://' or 'https://' prefix was provided; normalized for static inspection.",
            }
        )

    if features["subdomain_count"] >= 3:
        add_signal(
            18,
            "high",
            f"Excessive Subdomains ({features['subdomain_count']})",
            "Deep subdomain nesting is often used to push the real domain out of sight.",
        )
    elif features["subdomain_count"] == 2:
        add_signal(
            8,
            "low",
            "Multiple Subdomain Levels (2)",
            "URL contains nested subdomains before the primary domain.",
        )

    if features["num_hyphens"] >= 3:
        add_signal(
            15,
            "medium",
            f"Multiple Hyphens in Domain ({features['num_hyphens']})",
            "Phishing domains frequently combine words with hyphens (e.g., 'secure-login-verify').",
        )
    elif features["num_hyphens"] >= 2:
        add_signal(
            8,
            "low",
            f"Hyphenated Domain ({features['num_hyphens']} hyphens)",
            "Domain contains multiple hyphens.",
        )

    kw_count = int(features["suspicious_keyword_count"])
    kw_preview = ", ".join(cues["matched_keywords"][:5])
    if kw_count >= 3:
        add_signal(
            22,
            "high",
            f"Multiple Suspicious Keywords ({kw_count})",
            f"URL contains multiple phishing/lure keywords ({kw_preview}).",
        )
    elif kw_count == 2:
        add_signal(
            14,
            "medium",
            f"Suspicious Keywords Detected ({kw_count})",
            f"URL contains sensitive or lure terms ({kw_preview}).",
        )
    elif kw_count == 1:
        add_signal(
            8,
            "low",
            f"Sensitive Action Keyword ({kw_preview})",
            f"URL contains '{kw_preview}'; verify the domain carefully.",
        )

    if features["url_length"] > 90 or features["path_depth"] >= 5:
        add_signal(
            14,
            "medium",
            f"Long or Deeply Nested URL ({features['url_length']} chars, depth {features['path_depth']})",
            "Long URLs or deep directory structures can hide deceptive parameters.",
        )
    elif features["url_length"] > 70:
        add_signal(
            6,
            "low",
            f"Moderately Long URL ({features['url_length']} chars)",
            "URL length is above typical homepage length.",
        )

    if features["has_double_slash_redirect"]:
        add_signal(
            12,
            "medium",
            "Unexpected '//' in Path",
            "Double slashes outside the protocol prefix can indicate open-redirect patterns.",
        )

    if features["num_percent"] >= 3 or features["num_special_chars"] >= 8:
        add_signal(
            12,
            "medium",
            "High Special Character / Encoding Density",
            "URL contains numerous special characters or percent-encoded sequences.",
        )

    if features["has_non_standard_port"]:
        add_signal(
            14,
            "medium",
            f"Non-Standard Port ({parsed.port})",
            "Legitimate consumer websites rarely serve pages on non-standard ports.",
        )

    if features["digit_ratio"] > 0.25 or features["hostname_entropy"] > 3.9:
        add_signal(
            12,
            "medium",
            "High Randomness / Numeric Density",
            "Hostname or URL shows elevated entropy or high digit ratio common in generated links.",
        )

    # Integrate RDAP domain age without penalizing unavailable lookups
    if domain_age_info is not None:
        pts = int(domain_age_info.get("rule_points", 0) or 0)
        sev = str(domain_age_info.get("severity", "info"))
        age_cat = str(domain_age_info.get("age_category", "Unavailable"))
        detail = str(domain_age_info.get("detail", ""))
        if pts > 0:
            add_signal(pts, sev, f"Domain Age: {age_cat}", detail)
        else:
            signals.append(
                {
                    "severity": sev,
                    "title": f"Domain Age: {age_cat}",
                    "detail": detail,
                }
            )

    if not any(s["severity"] in {"high", "medium", "low"} for s in signals):
        signals.append(
            {
                "severity": "safe",
                "title": "Clean Lexical Structure",
                "detail": "No suspicious structural patterns, obfuscation tricks, or risky TLDs were found.",
            }
        )

    bounded_score = min(100, score)
    return {
        "rule_score": bounded_score,
        "signals": signals,
    }
