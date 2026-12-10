"""
Combined Phishing Detection Engine for PhishShield.

Integrates:
- Stage 1: Advanced static URL feature extraction & rule-based analysis
- Domain Age: RDAP registration metadata lookup (no target website access)
- Stage 2: Scikit-learn Random Forest classification

Never fetches, connects to, or opens analyzed URLs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from domain_age import lookup_domain_age
from feature_extractor import (
    FEATURE_NAMES,
    evaluate_rules,
    extract_features,
    feature_vector,
)


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "phishshield_model.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

PREDICTION_DISCLAIMER = (
    "Prediction only: This result is an automated heuristic, RDAP domain-age, and "
    "machine learning estimate based on URL characteristics. It does not guarantee "
    "that a website is safe or malicious. Never open suspicious URLs automatically."
)

THRESHOLD_NOTE = "These are proposed project thresholds, not verified probability levels."

HIGH_RISK_WARNING = (
    "Warning: This URL contains suspicious characteristics. Avoid entering personal "
    "information unless you have independently verified the website."
)

RISK_CATEGORIES: tuple[tuple[float, str, str], ...] = (
    (75.0, "Critical Risk", "Several strong phishing indicators detected."),
    (50.0, "High Risk", "Multiple suspicious indicators detected."),
    (30.0, "Medium Risk", "Some suspicious URL characteristics detected."),
    (0.0, "Low Risk", "No major suspicious indicators detected."),
)


class FeatureMismatchError(RuntimeError):
    """Raised when extracted URL features do not match the loaded ML model schema."""


def classify_risk(risk_score: float) -> tuple[str, str]:
    """Map a 0-100 risk score to one of the four project risk categories."""
    for min_score, label, description in RISK_CATEGORIES:
        if risk_score >= min_score:
            return label, description
    return "Low Risk", "No major suspicious indicators detected."


class PhishingDetector:
    """Evaluates URLs using Stage 1 rules, RDAP domain age, and the Stage 2 ML classifier."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        metrics_path: Path = METRICS_PATH,
        enable_rdap: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.enable_rdap = enable_rdap
        self.model = None
        self.metrics: dict[str, Any] = {}
        self._model_mtime: float | None = None
        self.load_model()

    def load_model(self) -> None:
        """Load trained Scikit-learn model and saved evaluation metrics if present."""
        if self.model_path.exists():
            self.model = joblib.load(self.model_path)
            self._model_mtime = self.model_path.stat().st_mtime
        else:
            self.model = None
            self._model_mtime = None

        if self.metrics_path.exists():
            self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        else:
            self.metrics = {}

    def ensure_fresh_model(self) -> None:
        """Reload model artifacts automatically if retrained on disk."""
        if not self.model_path.exists():
            if self.model is not None:
                self.model = None
                self._model_mtime = None
            return

        current_mtime = self.model_path.stat().st_mtime
        if self.model is None or self._model_mtime != current_mtime:
            self.load_model()

    def validate_model_features(self, vector: list[float]) -> None:
        """
        Verify that the extracted prediction feature vector matches model.n_features_in_
        and the saved feature order before running inference.
        """
        if self.model is None:
            return

        expected_count = getattr(self.model, "n_features_in_", None)
        actual_count = len(vector)
        if expected_count is not None and actual_count != int(expected_count):
            raise FeatureMismatchError(
                f"Feature mismatch: prediction generated {actual_count} features, "
                f"but the loaded RandomForestClassifier expects {int(expected_count)} "
                f"features (model.n_features_in_={int(expected_count)}). "
                "Please retrain the model by running 'python train_model.py'."
            )

        saved_names = self.metrics.get("feature_names")
        if isinstance(saved_names, list) and saved_names and saved_names != FEATURE_NAMES:
            raise FeatureMismatchError(
                f"Feature order mismatch: current FEATURE_NAMES ({len(FEATURE_NAMES)} features) "
                f"differs from saved model metadata ({len(saved_names)} features). "
                "Please retrain the model by running 'python train_model.py'."
            )

    @property
    def ml_ready(self) -> bool:
        return self.model is not None

    def analyze(self, raw_url: str, *, check_domain_age: bool | None = None) -> dict[str, Any]:
        """Run static feature extraction, RDAP domain age lookup, Stage 1 rules, and ML prediction."""
        self.ensure_fresh_model()
        parsed, features = extract_features(raw_url)
        use_rdap = self.enable_rdap if check_domain_age is None else check_domain_age
        domain_age_info = lookup_domain_age(
            parsed.registrable_domain,
            is_ip=bool(features["has_ip_address"]),
            enable_lookup=use_rdap,
        )

        rule_result = evaluate_rules(parsed, features, domain_age_info=domain_age_info)
        rule_score = float(rule_result["rule_score"])

        if self.model is not None:
            vector = feature_vector(features)
            self.validate_model_features(vector)
            phish_prob = float(self.model.predict_proba([vector])[0][1]) * 100.0
            ml_probability = round(phish_prob, 1)
            blended_score = 0.60 * ml_probability + 0.40 * rule_score

            # Preserve strong rule/domain indicators so ML never suppresses obvious threats
            has_strong_indicator = bool(
                rule_score >= 50.0
                or features["has_ip_address"]
                or features["has_at_symbol"]
                or features["lookalike_brand_signal"]
                or features["brand_impersonation_signal"]
                or features["has_embedded_domain_in_path"]
                or features["is_free_hosting"]
                or features["has_long_hex_or_random_token"]
                or domain_age_info.get("is_newly_registered")
            )
            if has_strong_indicator:
                combined_score = max(blended_score, rule_score)
            elif rule_score >= 30.0:
                combined_score = max(blended_score, rule_score * 0.90)
            else:
                combined_score = blended_score

            engine_mode = "Hybrid (Scikit-learn ML + Rule-Based + RDAP)"
        else:
            ml_probability = None
            combined_score = rule_score
            engine_mode = "Rule-Based + RDAP Fallback (Run train_model.py to enable ML)"

        risk_score = round(min(100.0, max(0.0, combined_score)), 1)
        risk_level, risk_description = classify_risk(risk_score)

        is_phishing = risk_score >= 50.0
        prediction = "Potential Phishing URL" if is_phishing else "Safe URL"

        safety_warning = HIGH_RISK_WARNING if risk_level in {"High Risk", "Critical Risk"} else None

        flagged_titles = [
            sig["title"]
            for sig in rule_result["signals"]
            if sig["severity"] in {"high", "medium", "low"}
        ]
        summary_reason = "; ".join(flagged_titles[:3]) if flagged_titles else "Clean URL structure"

        return {
            "input_url": parsed.original_input,
            "normalized_url": parsed.normalized_url,
            "hostname": parsed.hostname,
            "registrable_domain": parsed.registrable_domain,
            "scheme": parsed.scheme,
            "prediction": prediction,
            "is_phishing": is_phishing,
            "is_suspicious": risk_score >= 30.0,
            "risk_level": risk_level,
            "risk_description": risk_description,
            "risk_score": risk_score,
            "ml_probability": ml_probability,
            "rule_score": round(rule_score, 1),
            "engine_mode": engine_mode,
            "domain_age": domain_age_info,
            "signals": rule_result["signals"],
            "summary_reason": summary_reason,
            "features": features,
            "safety_warning": safety_warning,
            "threshold_note": THRESHOLD_NOTE,
            "disclaimer": PREDICTION_DISCLAIMER,
        }
