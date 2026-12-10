"""
Automated test suite for PhishShield – Phishing Website Detection System.
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from app import create_app
from database import HistoryStore
from detector import HIGH_RISK_WARNING, FeatureMismatchError, PhishingDetector, classify_risk
from domain_age import _RDAP_CACHE, lookup_domain_age
from feature_extractor import (
    FEATURE_NAMES,
    detect_url_cues,
    evaluate_rules,
    extract_features,
    normalize_and_parse_url,
)
from train_model import load_external_csv_dataset


class FeatureExtractorTests(unittest.TestCase):
    def test_valid_urls_and_feature_completeness(self) -> None:
        parsed, features = extract_features("https://github.com/login")
        self.assertEqual(parsed.hostname, "github.com")
        self.assertEqual(parsed.registrable_domain, "github.com")
        self.assertEqual(set(features.keys()), set(FEATURE_NAMES))
        self.assertEqual(features["is_https"], 1)
        self.assertEqual(features["brand_impersonation_signal"], 0)
        self.assertEqual(features["lookalike_brand_signal"], 0)

    def test_bare_domain_normalization(self) -> None:
        parsed = normalize_and_parse_url("shaijal.online")
        self.assertEqual(parsed.normalized_url, "http://shaijal.online")
        self.assertEqual(parsed.hostname, "shaijal.online")
        self.assertFalse(parsed.scheme_explicit)

    def test_rejects_empty_spaces_and_unsafe_schemes(self) -> None:
        for bad_url in ["", "   ", "https://exa mple.com", "javascript:alert(1)", "localhost"]:
            with self.assertRaises(ValueError):
                normalize_and_parse_url(bad_url)

    def test_new_suspicious_keywords_detected(self) -> None:
        parsed, features = extract_features(
            "http://free-gift-followers-claim.xyz/payment/alert/reset"
        )
        cues = detect_url_cues(parsed)
        for expected in ("free", "gift", "followers", "claim", "payment", "alert", "reset"):
            self.assertIn(expected, cues["matched_keywords"])
        self.assertGreaterEqual(features["suspicious_keyword_count"], 7)

    def test_lookalike_brand_detection(self) -> None:
        lookalikes = [
            "http://paypa1-secure.xyz/login",
            "https://g00gle-verify.com/auth",
            "http://arnazon-billing.top/claim",
            "https://m1crosoft-alert.com/reset",
            "http://paypall.com/signin",
        ]
        for url in lookalikes:
            _, features = extract_features(url)
            self.assertEqual(features["lookalike_brand_signal"], 1, msg=f"Missed lookalike: {url}")

        for official in [
            "https://www.paypal.com/signin",
            "https://accounts.google.com/signin/v2/identifier",
            "https://appleid.apple.com/auth/authorize",
        ]:
            _, features = extract_features(official)
            self.assertEqual(features["lookalike_brand_signal"], 0, msg=f"False lookalike on {official}")
            self.assertEqual(features["brand_impersonation_signal"], 0, msg=f"False brand on {official}")

    def test_kaggle_phishing_url_cues_detected(self) -> None:
        _, hex_feat = extract_features(
            "http://shadetreetechnology.com/V4/validation/a111aedc8ae390eabcfa130e041a10a4"
        )
        self.assertEqual(hex_feat["has_long_hex_or_random_token"], 1)
        self.assertEqual(hex_feat["has_suspicious_path_segment"], 1)

        _, embed_feat = extract_features(
            "nobell.it/70ffb52d079109dca5664cce6f317373782/login.SkyPe.com/en/cgi-bin/verification/login/index.php?cmd=_profile-ach"
        )
        self.assertEqual(embed_feat["has_embedded_domain_in_path"], 1)
        self.assertEqual(embed_feat["brand_impersonation_signal"], 1)
        self.assertEqual(embed_feat["has_suspicious_extension"], 1)

        _, free_host_feat = extract_features(
            "https://paypal-secure-verification-update.000webhostapp.com/login.html"
        )
        self.assertEqual(free_host_feat["is_free_hosting"], 1)
        self.assertEqual(free_host_feat["brand_impersonation_signal"], 1)

    def test_detects_ip_at_symbol_and_brand_impersonation(self) -> None:
        parsed, features = extract_features("http://www.paypal.com@192.168.1.50/verify/login")
        self.assertEqual(features["has_ip_address"], 1)
        self.assertEqual(features["has_at_symbol"], 1)
        self.assertEqual(features["brand_impersonation_signal"], 1)
        rule_result = evaluate_rules(parsed, features)
        self.assertGreaterEqual(rule_result["rule_score"], 55)


class DomainAgeTests(unittest.TestCase):
    def setUp(self) -> None:
        _RDAP_CACHE.clear()

    def test_newly_registered_domain_flagged(self) -> None:
        recent_date = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
        mock_resp = Mock(status_code=200)
        mock_resp.json.return_value = {
            "events": [{"eventAction": "registration", "eventDate": recent_date}],
            "entities": [{"roles": ["registrar"], "vcardArray": ["vcard", [["fn", {}, "text", "DemoRegistrar"]]]}],
        }
        with patch("domain_age.requests.get", return_value=mock_resp):
            info = lookup_domain_age("brandnew-test-site.xyz")

        self.assertEqual(info["status"], "ok")
        self.assertLess(info["domain_age_days"], 30)
        self.assertTrue(info["is_newly_registered"])
        self.assertEqual(info["registrar"], "DemoRegistrar")
        self.assertEqual(info["rule_points"], 25)

    def test_unavailable_rdap_is_not_penalized(self) -> None:
        with patch("domain_age.requests.get", side_effect=requests.Timeout("timed out")):
            info = lookup_domain_age("timeout-domain.example")
        self.assertEqual(info["status"], "unavailable")
        self.assertIsNone(info["domain_age_days"])
        self.assertEqual(info["rule_points"], 0)

        ip_info = lookup_domain_age("192.168.1.1", is_ip=True)
        self.assertEqual(ip_info["status"], "skipped")
        self.assertEqual(ip_info["rule_points"], 0)


class DetectorAndDatabaseTests(unittest.TestCase):
    def test_risk_category_thresholds(self) -> None:
        self.assertEqual(classify_risk(0)[0], "Low Risk")
        self.assertEqual(classify_risk(29.9)[0], "Low Risk")
        self.assertEqual(classify_risk(30.0)[0], "Medium Risk")
        self.assertEqual(classify_risk(49.9)[0], "Medium Risk")
        self.assertEqual(classify_risk(50.0)[0], "High Risk")
        self.assertEqual(classify_risk(74.9)[0], "High Risk")
        self.assertEqual(classify_risk(75.0)[0], "Critical Risk")
        self.assertEqual(classify_risk(100.0)[0], "Critical Risk")

    def test_detector_distinguishes_safe_and_kaggle_phishing(self) -> None:
        detector = PhishingDetector(enable_rdap=False)
        self.assertTrue(detector.ml_ready, "Trained ML model should be present.")

        safe_cases = [
            "https://github.com/login",
            "https://docs.python.org/3/library/urllib.parse.html",
            "https://www.amazon.in/dp/B09G9FPHY6",
            "https://en.wikipedia.org/wiki/Phishing",
            "https://accounts.google.com/signin/v2/identifier",
        ]
        for url in safe_cases:
            res = detector.analyze(url)
            self.assertEqual(res["prediction"], "Safe URL", msg=f"Misclassified safe {url}: {res}")
            self.assertEqual(res["risk_level"], "Low Risk", msg=f"Unexpected risk for {url}: {res}")
            self.assertIsNone(res["safety_warning"])
            self.assertFalse(res["is_phishing"])

        phishing_cases = [
            "http://shadetreetechnology.com/V4/validation/a111aedc8ae390eabcfa130e041a10a4",
            "nobell.it/70ffb52d079109dca5664cce6f317373782/login.SkyPe.com/en/cgi-bin/verification/login/index.php?cmd=_profile-ach",
            "http://www.dghjdgf.com/paypal.co.uk/cycgi-bin/webscrcmd=_home-customer&nav=1/loading.php",
            "https://paypal-secure-verification-update.000webhostapp.com/login.html",
            "http://paypa1-secure-login.xyz/claim/payment",
            "http://free-followers-gift-claim.top/alert/reset",
            "http://192.168.45.12:8080/microsoft/login.php",
            "http://www.google.com@verify-account-918.tk/auth",
        ]
        for url in phishing_cases:
            res = detector.analyze(url)
            self.assertEqual(res["prediction"], "Potential Phishing URL", msg=f"Missed phishing {url}: {res}")
            self.assertTrue(res["is_phishing"], msg=f"Missed {url}: {res}")
            self.assertIn(res["risk_level"], {"High Risk", "Critical Risk"})
            self.assertEqual(res["safety_warning"], HIGH_RISK_WARNING)
            if res["rule_score"] >= 50:
                self.assertGreaterEqual(res["risk_score"], res["rule_score"])

    def test_history_store_crud_and_csv_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = HistoryStore(db_path=Path(tmpdir) / "test_history.db")
            detector = PhishingDetector(enable_rdap=False)
            res = detector.analyze("https://github.com/")
            row_id = store.record_detection(res)
            self.assertGreater(row_id, 0)
            stats = store.get_stats()
            self.assertEqual(stats["total_scans"], 1)
            self.assertEqual(stats["low_risk_count"], 1)

            recent = store.get_recent()
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["hostname"], "github.com")

            store.clear_history()
            self.assertEqual(store.get_stats()["total_scans"], 0)

            csv_path = Path(tmpdir) / "kaggle_sample.csv"
            lines = ["URL,Label"]
            for i in range(12):
                lines.append(f"https://example{i}.org/docs,good")
                lines.append(f"http://paypa1-verify-{i}.xyz/login,bad")
            csv_path.write_text("\n".join(lines), encoding="utf-8")

            loaded = load_external_csv_dataset(csv_path)
            self.assertEqual(len(loaded), 24)
            self.assertEqual(sum(lbl for _, lbl in loaded), 12)

    def test_feature_mismatch_validation_raises_clear_error(self) -> None:
        detector = PhishingDetector(enable_rdap=False)
        self.assertEqual(detector.model.n_features_in_, len(FEATURE_NAMES))

        # Simulate a stale 24-feature model loaded against 35-feature extraction
        stale_model = Mock()
        stale_model.n_features_in_ = 24
        detector.model = stale_model

        with self.assertRaises(FeatureMismatchError) as ctx:
            detector.analyze("https://github.com/login")
        self.assertIn("generated 35 features", str(ctx.exception))
        self.assertIn("expects 24 features", str(ctx.exception))


class FlaskAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.app = create_app(db_path=Path(self.tmpdir.name) / "app_test.db", enable_rdap=False)
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_dashboard_charts_and_form_analysis_flow(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"PhishShield", resp.data)
        self.assertIn(b"Scan Verdict &amp; Risk Breakdown", resp.data)
        self.assertIn(b"Top ML Model Features (Bar Graph)", resp.data)
        self.assertIn(b"Safe vs. Phishing URL Comparison (Bar Graph)", resp.data)

        resp = self.client.post(
            "/analyze",
            data={"url": "http://paypa1-secure-login.xyz/claim/payment"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Potential Phishing URL", resp.data)
        self.assertIn(b"Domain Registration Metadata (RDAP)", resp.data)
        self.assertIn(b"Avoid entering personal information", resp.data)
        self.assertIn(b"Prediction only", resp.data)
        self.assertNotIn(b'href="http://paypa1-secure-login.xyz/claim/payment"', resp.data)

    def test_invalid_url_returns_400(self) -> None:
        resp = self.client.post("/analyze", data={"url": "javascript:alert(1)"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn(b"Unsupported or unsafe URI scheme", resp.data)

    def test_api_analyze_and_history_endpoints(self) -> None:
        resp = self.client.post("/api/analyze", json={"url": "https://scikit-learn.org/stable/"})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["prediction"], "Safe URL")
        self.assertEqual(data["risk_level"], "Low Risk")
        self.assertIn("domain_age", data)

        hist_resp = self.client.get("/api/history")
        self.assertEqual(hist_resp.status_code, 200)
        hist_data = hist_resp.get_json()
        self.assertEqual(hist_data["stats"]["total_scans"], 1)

        clear_resp = self.client.post("/history/clear", follow_redirects=True)
        self.assertEqual(clear_resp.status_code, 200)
        hist_after = self.client.get("/api/history").get_json()
        self.assertEqual(hist_after["stats"]["total_scans"], 0)


if __name__ == "__main__":
    unittest.main()
