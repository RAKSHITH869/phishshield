"""
Stage 3: Flask Web Application & Dashboard for PhishShield.

Run locally:
    python app.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, redirect, render_template, request, url_for

from database import DEFAULT_DB_PATH, HistoryStore
from detector import FeatureMismatchError, PhishingDetector


FEATURE_LABELS: dict[str, str] = {
    "url_length": "Total URL Length",
    "hostname_length": "Hostname Length",
    "path_length": "Path Length",
    "query_length": "Query String Length",
    "num_dots": "Dot Count (.)",
    "num_hyphens": "Hyphens in Hostname (-)",
    "num_underscores": "Underscore Count (_)",
    "num_slashes": "Path/Query Slashes (/)",
    "path_depth": "Path Depth",
    "num_digits": "Digit Count",
    "digit_ratio": "Digit Ratio",
    "num_special_chars": "Special Characters",
    "num_percent": "Percent Encodings (%)",
    "num_question_marks": "Query Markers (?)",
    "num_equals": "Equals Signs (=)",
    "num_ampersands": "Query Separators (&)",
    "subdomain_count": "Subdomain Levels",
    "has_ip_address": "IP Address Hostname",
    "has_at_symbol": "Contains '@' Symbol",
    "has_double_slash_redirect": "Double-Slash '//' in Path",
    "is_https": "Uses HTTPS",
    "has_suspicious_tld": "High-Risk TLD",
    "is_shortened_url": "URL Shortener",
    "is_free_hosting": "Free Hosting / DDNS",
    "has_suspicious_extension": "Script/Page Extension",
    "has_suspicious_path_segment": "Suspicious Path Segment",
    "has_long_hex_or_random_token": "Long Hex / Random Token",
    "has_embedded_domain_in_path": "Embedded Domain in Path",
    "suspicious_keyword_count": "Suspicious Keywords",
    "brand_impersonation_signal": "Brand Impersonation Cue",
    "lookalike_brand_signal": "Lookalike Brand Variation",
    "has_punycode": "Punycode ('xn--')",
    "has_non_standard_port": "Non-Standard Port",
    "hostname_entropy": "Hostname Entropy",
    "path_entropy": "Path/Query Entropy",
}

SAMPLE_URLS: list[dict[str, str]] = [
    {"label": "Safe: GitHub Login", "url": "https://github.com/login", "kind": "legit"},
    {"label": "Safe: Python Docs", "url": "https://docs.python.org/3/library/urllib.parse.html", "kind": "legit"},
    {"label": "Phishing (Kaggle): Hex + Validation", "url": "http://shadetreetechnology.com/V4/validation/a111aedc8ae390eabcfa130e041a10a4", "kind": "phish"},
    {"label": "Phishing (Kaggle): Embedded Brand + PHP", "url": "nobell.it/70ffb52d079109dca5664cce6f317373782/login.SkyPe.com/en/cgi-bin/verification/login/index.php?cmd=_profile-ach", "kind": "phish"},
    {"label": "Phishing: Lookalike Brand (paypa1)", "url": "http://paypa1-secure-login.xyz/claim/payment", "kind": "phish"},
    {"label": "Phishing: Raw IP + Brand Path", "url": "http://192.168.45.12:8080/microsoft/login.php", "kind": "phish"},
]


def _format_feature_rows(features: dict[str, Any]) -> list[dict[str, str]]:
    boolean_keys = {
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
        "brand_impersonation_signal",
        "lookalike_brand_signal",
        "has_punycode",
        "has_non_standard_port",
    }
    rows: list[dict[str, str]] = []
    for key, label in FEATURE_LABELS.items():
        val = features.get(key)
        if key in boolean_keys:
            display = "Yes" if val else "No"
        else:
            display = str(val)
        rows.append({"key": key, "label": label, "value": display})
    return rows


def _build_chart_data(stats: dict[str, int], model_metrics: dict[str, Any]) -> dict[str, Any]:
    """Prepare SVG donut & bar chart geometry for the Flask dashboard."""
    total = max(0, int(stats.get("total_scans", 0)))
    safe_count = int(stats.get("legitimate_count", 0))
    phish_count = int(stats.get("phishing_count", 0))

    circumference = 2 * 3.14159265 * 52  # r=52 -> ~326.73
    if total > 0:
        safe_pct = round((safe_count / total) * 100, 1)
        phish_pct = round((phish_count / total) * 100, 1)
        safe_arc = round((safe_count / total) * circumference, 2)
        phish_arc = round((phish_count / total) * circumference, 2)
    else:
        safe_pct = 0.0
        phish_pct = 0.0
        safe_arc = 0.0
        phish_arc = 0.0

    risk_bars = [
        {"label": "Low Risk (0-29)", "count": stats.get("low_risk_count", 0), "slug": "low"},
        {"label": "Medium Risk (30-49)", "count": stats.get("medium_risk_count", 0), "slug": "medium"},
        {"label": "High Risk (50-74)", "count": stats.get("high_risk_count", 0), "slug": "high"},
        {"label": "Critical Risk (75-100)", "count": stats.get("critical_risk_count", 0), "slug": "critical"},
    ]
    max_risk_count = max([bar["count"] for bar in risk_bars] + [1])
    for bar in risk_bars:
        bar["width_pct"] = round((bar["count"] / max_risk_count) * 100, 1) if total > 0 else 0

    top_features = []
    raw_top = model_metrics.get("top_features", []) or []
    max_imp = max([float(item.get("importance", 0)) for item in raw_top] + [0.01])
    for item in raw_top:
        fname = str(item.get("feature", ""))
        imp = float(item.get("importance", 0))
        top_features.append(
            {
                "label": FEATURE_LABELS.get(fname, fname),
                "pct": round(imp * 100, 1),
                "bar_width": round((imp / max_imp) * 100, 1),
            }
        )

    comparison_bars = []
    for item in model_metrics.get("feature_comparison", []) or []:
        s_num = float(item.get("safe_num", 0) or 0)
        p_num = float(item.get("phishing_num", 0) or 0)
        peak = max(s_num, p_num, 0.01)
        comparison_bars.append(
            {
                "metric": item.get("metric", ""),
                "safe_disp": item.get("safe_avg", "0"),
                "phish_disp": item.get("phishing_avg", "0"),
                "safe_width": round((s_num / peak) * 100, 1),
                "phish_width": round((p_num / peak) * 100, 1),
            }
        )

    return {
        "total": total,
        "safe_count": safe_count,
        "phish_count": phish_count,
        "safe_pct": safe_pct,
        "phish_pct": phish_pct,
        "circumference": round(circumference, 2),
        "safe_arc": safe_arc,
        "phish_arc": phish_arc,
        "risk_bars": risk_bars,
        "top_features": top_features,
        "comparison_bars": comparison_bars,
    }


def create_app(db_path: Path = DEFAULT_DB_PATH, *, enable_rdap: bool = True) -> Flask:
    """Application factory for PhishShield."""
    app = Flask(__name__)
    detector = PhishingDetector(enable_rdap=enable_rdap)
    history_store = HistoryStore(db_path=db_path)

    def _build_dashboard_context(
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        entered_url: str = "",
        active_filter: str = "all",
    ) -> dict[str, Any]:
        valid_filters = {"all", "low", "medium", "high_critical"}
        normalized_filter = active_filter if active_filter in valid_filters else "all"
        db_filter = None if normalized_filter == "all" else normalized_filter
        stats = history_store.get_stats()
        return {
            "result": result,
            "feature_rows": _format_feature_rows(result["features"]) if result else [],
            "error": error,
            "entered_url": entered_url,
            "active_filter": normalized_filter,
            "history": history_store.get_recent(limit=25, filter_risk=db_filter),
            "stats": stats,
            "chart_data": _build_chart_data(stats, detector.metrics),
            "model_metrics": detector.metrics,
            "ml_ready": detector.ml_ready,
            "sample_urls": SAMPLE_URLS,
        }

    @app.get("/")
    def index():
        active_filter = request.args.get("filter", "all")
        return render_template("index.html", **_build_dashboard_context(active_filter=active_filter))

    @app.post("/analyze")
    def analyze():
        raw_url = request.form.get("url", "")
        active_filter = request.form.get("filter", "all")
        try:
            result = detector.analyze(raw_url)
            history_store.record_detection(result)
            return render_template(
                "index.html",
                **_build_dashboard_context(
                    result=result,
                    entered_url=raw_url,
                    active_filter=active_filter,
                ),
            )
        except FeatureMismatchError as exc:
            return (
                render_template(
                    "index.html",
                    **_build_dashboard_context(
                        error=str(exc),
                        entered_url=raw_url,
                        active_filter=active_filter,
                    ),
                ),
                500,
            )
        except ValueError as exc:
            return (
                render_template(
                    "index.html",
                    **_build_dashboard_context(
                        error=str(exc),
                        entered_url=raw_url,
                        active_filter=active_filter,
                    ),
                ),
                400,
            )

    @app.post("/history/clear")
    def clear_history():
        history_store.clear_history()
        return redirect(url_for("index"))

    @app.post("/api/analyze")
    def api_analyze():
        payload = request.get_json(silent=True) or {}
        raw_url = payload.get("url", "")
        try:
            result = detector.analyze(raw_url)
            record_id = history_store.record_detection(result)
            return jsonify({"id": record_id, **result}), 200
        except FeatureMismatchError as exc:
            return jsonify({"error": str(exc)}), 500
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/history")
    def api_history():
        return jsonify(
            {
                "stats": history_store.get_stats(),
                "history": history_store.get_recent(limit=50),
            }
        )

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    app.run(debug=True, host="127.0.0.1", port=port)
