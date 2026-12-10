"""
Domain Age Detection Module via RDAP (Registration Data Access Protocol).

Queries public domain registration metadata (rdap.org) only—never opens,
fetches, or connects to the target website itself. Missing, unsupported,
or timed-out RDAP responses are handled gracefully and never penalized.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import requests


RDAP_BASE_URL = "https://rdap.org/domain/"
DEFAULT_TIMEOUT_SECONDS = 3.0
_RDAP_CACHE: dict[str, dict[str, Any]] = {}


def _parse_iso_datetime(value: str) -> datetime | None:
    """Parse an RDAP ISO-8601 timestamp into a timezone-aware UTC datetime."""
    if not value or not isinstance(value, str):
        return None
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_registrar(payload: dict[str, Any]) -> str | None:
    """Extract registrar name from RDAP entities vCard if available."""
    for entity in payload.get("entities", []) or []:
        roles = [str(r).lower() for r in (entity.get("roles") or [])]
        if "registrar" not in roles:
            continue
        vcard = entity.get("vcardArray")
        if isinstance(vcard, list) and len(vcard) >= 2 and isinstance(vcard[1], list):
            for prop in vcard[1]:
                if isinstance(prop, list) and len(prop) >= 4 and prop[0] == "fn":
                    return str(prop[3]).strip() or None
        handle = entity.get("handle")
        if handle:
            return str(handle).strip()
    return None


def _categorize_age(age_days: int) -> dict[str, Any]:
    """Classify domain age into human-readable risk tiers."""
    if age_days < 30:
        return {
            "age_category": "Newly Registered (< 30 days)",
            "is_newly_registered": True,
            "rule_points": 25,
            "severity": "high",
            "detail": f"Domain was registered only {age_days} day(s) ago; newly created domains are often used in phishing.",
        }
    if age_days < 180:
        return {
            "age_category": "Recent Domain (1-6 months)",
            "is_newly_registered": True,
            "rule_points": 15,
            "severity": "medium",
            "detail": f"Domain is {age_days} days old (under 6 months); treat unfamiliar links carefully.",
        }
    if age_days < 365:
        return {
            "age_category": "Young Domain (6-12 months)",
            "is_newly_registered": False,
            "rule_points": 5,
            "severity": "low",
            "detail": f"Domain is {age_days} days old (under 1 year).",
        }
    years = round(age_days / 365.25, 1)
    return {
        "age_category": f"Established Domain ({years} yrs)",
        "is_newly_registered": False,
        "rule_points": 0,
        "severity": "safe",
        "detail": f"Domain has been registered for {age_days} days (~{years} years).",
    }


def lookup_domain_age(
    registrable_domain: str,
    *,
    is_ip: bool = False,
    enable_lookup: bool = True,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """
    Retrieve domain registration metadata using RDAP and compute domain age in days.

    Never treats unavailable RDAP metadata as evidence of phishing.
    """
    if is_ip or not registrable_domain:
        return {
            "domain": registrable_domain,
            "status": "skipped",
            "domain_age_days": None,
            "registered_date": None,
            "registrar": None,
            "age_category": "Not Applicable (IP Host)",
            "is_newly_registered": False,
            "rule_points": 0,
            "severity": "info",
            "detail": "Domain age lookup is skipped because the host is an IP address.",
        }

    domain = registrable_domain.lower().strip(".")
    if domain in _RDAP_CACHE:
        return dict(_RDAP_CACHE[domain])

    if not enable_lookup:
        return {
            "domain": domain,
            "status": "unavailable",
            "domain_age_days": None,
            "registered_date": None,
            "registrar": None,
            "age_category": "Unavailable (Lookup Disabled)",
            "is_newly_registered": False,
            "rule_points": 0,
            "severity": "info",
            "detail": "RDAP domain age lookup was skipped; missing age data is not penalized.",
        }

    try:
        response = requests.get(
            f"{RDAP_BASE_URL}{domain}",
            timeout=timeout,
            headers={"Accept": "application/rdap+json, application/json"},
        )
        if response.status_code != 200:
            return {
                "domain": domain,
                "status": "unavailable",
                "domain_age_days": None,
                "registered_date": None,
                "registrar": None,
                "age_category": "Unavailable",
                "is_newly_registered": False,
                "rule_points": 0,
                "severity": "info",
                "detail": f"RDAP registration data unavailable (HTTP {response.status_code}); not treated as phishing.",
            }

        payload = response.json()
    except (requests.RequestException, ValueError):
        return {
            "domain": domain,
            "status": "unavailable",
            "domain_age_days": None,
            "registered_date": None,
            "registrar": None,
            "age_category": "Unavailable (Timeout/Offline)",
            "is_newly_registered": False,
            "rule_points": 0,
            "severity": "info",
            "detail": "RDAP lookup timed out or could not be reached; missing age data is not penalized.",
        }

    reg_dt: datetime | None = None
    for event in payload.get("events", []) or []:
        action = str(event.get("eventAction", "")).lower()
        if action in {"registration", "registered"}:
            reg_dt = _parse_iso_datetime(str(event.get("eventDate", "")))
            if reg_dt is not None:
                break

    registrar = _extract_registrar(payload)
    if reg_dt is None:
        return {
            "domain": domain,
            "status": "unavailable",
            "domain_age_days": None,
            "registered_date": None,
            "registrar": registrar,
            "age_category": "Unavailable (No Registration Date)",
            "is_newly_registered": False,
            "rule_points": 0,
            "severity": "info",
            "detail": "RDAP record did not include a registration date; not treated as phishing.",
        }

    age_days = max(0, (datetime.now(timezone.utc) - reg_dt).days)
    category_info = _categorize_age(age_days)
    result = {
        "domain": domain,
        "status": "ok",
        "domain_age_days": age_days,
        "registered_date": reg_dt.strftime("%Y-%m-%d"),
        "registrar": registrar,
        **category_info,
    }
    _RDAP_CACHE[domain] = dict(result)
    return result
