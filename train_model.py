"""
Stage 2: Machine Learning Model Training Pipeline for PhishShield.

Generates a balanced, diverse dataset of legitimate and phishing-pattern URLs,
extracts lexical/structural features using feature_extractor.py, trains a
Scikit-learn RandomForestClassifier, evaluates performance, and saves the
trained model and metrics for the Flask dashboard.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from feature_extractor import FEATURE_NAMES, extract_features, feature_vector


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DATASET_PATH = DATA_DIR / "urls_dataset.csv"
MODEL_PATH = MODELS_DIR / "phishshield_model.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"


def build_url_dataset(seed: int = 42) -> list[tuple[str, int]]:
    """
    Create a diverse labeled URL dataset (0 = Legitimate, 1 = Potential Phishing).

    Combines curated real-world-style examples with controlled pattern variations
    so the classifier learns structural phishing cues without over-penalizing
    normal paths, query parameters, or official login pages.
    """
    rng = random.Random(seed)
    samples: list[tuple[str, int]] = []

    legit_domains = [
        "google.com",
        "github.com",
        "python.org",
        "wikipedia.org",
        "microsoft.com",
        "apple.com",
        "amazon.com",
        "amazon.in",
        "stackoverflow.com",
        "mozilla.org",
        "cloudflare.com",
        "linkedin.com",
        "paypal.com",
        "netflix.com",
        "dropbox.com",
        "bbc.co.uk",
        "ox.ac.uk",
        "iitb.ac.in",
        "mit.edu",
        "stanford.edu",
        "gov.in",
        "openai.com",
        "shaijal.online",
        "flask.palletsprojects.com",
        "scikit-learn.org",
        "realpython.com",
        "coursera.org",
        "edx.org",
        "hdfcbank.com",
        "icicibank.com",
        "sbi.co.in",
        "paytm.com",
        "youtube.com",
        "reddit.com",
        "medium.com",
        "kaggle.com",
        "arxiv.org",
        "w3.org",
        "npmjs.com",
        "pypi.org",
        "docker.com",
        "ubuntu.com",
        "khanacademy.org",
        "nasa.gov",
    ]

    legit_paths = [
        "",
        "/",
        "/about",
        "/docs",
        "/search?q=python+flask",
        "/products/laptop-stand",
        "/blog/2026/security-basics",
        "/en/latest/quickstart/",
        "/wiki/Phishing",
        "/login",
        "/signin",
        "/account/settings",
        "/pricing?plan=student",
        "/contact-us",
        "/help/articles/10293",
        "/repositories/phishshield",
        "/gift-cards",
        "/payment-options",
        "/password/reset",
        "/courses/cybersecurity",
    ]

    # Curated legitimate URLs (with https, www, subdomains, and occasional bare domains)
    for domain in legit_domains:
        samples.append((f"https://{domain}", 0))
        samples.append((f"https://www.{domain}/", 0))
        samples.append((domain, 0))
        for path in rng.sample(legit_paths, 7):
            prefix = rng.choice(["https://", "https://www.", "https://docs.", "https://support."])
            if domain.count(".") >= 2 and prefix in {"https://docs.", "https://support."}:
                prefix = "https://"
            samples.append((f"{prefix}{domain}{path}", 0))

    # Official brand login subdomains (must still classify as legitimate)
    official_auth_urls = [
        "https://accounts.google.com/signin/v2/identifier",
        "https://login.microsoftonline.com/common/oauth2/authorize",
        "https://appleid.apple.com/auth/authorize",
        "https://github.com/login?return_to=%2Fsettings",
        "https://www.paypal.com/signin",
        "https://www.amazon.in/ap/signin",
        "https://netbanking.hdfcbank.com/netbanking/",
        "https://retail.onlinesbi.sbi/retail/login.htm",
        "https://www.linkedin.com/login",
        "https://www.dropbox.com/login",
        "https://docs.python.org/3/library/urllib.parse.html",
        "https://scikit-learn.org/stable/modules/ensemble.html",
        "https://flask.palletsprojects.com/en/stable/quickstart/",
        "https://www.coursera.org/learn/machine-learning",
        "https://en.wikipedia.org/wiki/Transport_Layer_Security",
        "https://portal.azure.com/",
        "https://console.cloud.google.com/home/dashboard",
        "https://myaccount.google.com/security",
    ]
    for url in official_auth_urls:
        samples.append((url, 0))

    # Add random legitimate university/company/blog URLs
    legit_words = [
        "alpha", "beacon", "campus", "delta", "harbor", "horizon", "library",
        "meadow", "north", "portal", "research", "studio", "summit", "valley",
    ]
    legit_tlds = ["com", "org", "edu", "net", "io", "co.uk", "ac.in"]
    for _ in range(180):
        w1 = rng.choice(legit_words)
        w2 = rng.choice(legit_words)
        tld = rng.choice(legit_tlds)
        sub = rng.choice(["", "www.", "blog.", "portal.", "docs."])
        path = rng.choice(legit_paths)
        scheme = "https://" if rng.random() > 0.1 else "http://"
        samples.append((f"{scheme}{sub}{w1}{w2}.{tld}{path}", 0))

    # Phishing pattern generators (label = 1)
    brands = [
        "paypal", "google", "apple", "microsoft", "amazon", "netflix",
        "facebook", "instagram", "hdfc", "icici", "sbi", "paytm", "github",
        "dropbox", "outlook", "chase", "binance",
    ]
    phish_tlds = ["tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "icu", "buzz", "loan", "work"]
    phish_actions = [
        "login", "signin", "verify", "update", "secure", "account",
        "confirm", "unlock", "suspend", "billing", "wallet", "kyc", "otp",
        "free", "gift", "followers", "claim", "payment", "alert", "reset",
    ]
    shorteners = ["bit.ly", "tinyurl.com", "cutt.ly", "rb.gy", "is.gd", "shorturl.at"]
    lookalike_brands = [
        "paypa1", "paypall", "g00gle", "gogle", "arnazon", "amaz0n",
        "micros0ft", "m1crosoft", "app1e", "netfl1x", "faceb00k",
        "1nstagram", "l1nkedin", "githb", "dropb0x", "0utlook",
    ]

    # Pattern 1: Brand impersonation in hyphenated domain or suspicious TLD
    for _ in range(140):
        brand = rng.choice(brands)
        a1 = rng.choice(phish_actions)
        a2 = rng.choice(phish_actions)
        tld = rng.choice(phish_tlds + ["com", "net", "info"])
        scheme = rng.choice(["http://", "https://"])
        path = f"/{rng.choice(phish_actions)}/{rng.choice(['index.php', 'auth.html', 'session', 'confirm'])}"
        if rng.random() < 0.5:
            host = f"{brand}-{a1}-{a2}.{tld}"
        else:
            host = f"{a1}-{brand}-{a2}.{tld}"
        samples.append((f"{scheme}{host}{path}?id={rng.randint(10000, 999999)}", 1))

    # Pattern 2: Brand impersonation via deceptive subdomains
    for _ in range(110):
        brand = rng.choice(brands)
        a1 = rng.choice(phish_actions)
        a2 = rng.choice(phish_actions)
        filler = rng.choice(["webhost", "cloudapp", "servicedesk", "authnode", "portalaccess"])
        tld = rng.choice(phish_tlds + ["com", "site", "online"])
        scheme = rng.choice(["http://", "https://"])
        host = f"{brand}.{a1}.{a2}.{filler}.{tld}"
        samples.append((f"{scheme}{host}/{a1}?token={rng.randint(1000, 9999)}ab{rng.randint(10, 99)}", 1))

    # Pattern 3: Raw IP address URLs
    for _ in range(70):
        ip = f"{rng.randint(11, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
        brand = rng.choice(brands)
        action = rng.choice(phish_actions)
        port = rng.choice(["", "", ":8080", ":8443", ":8000"])
        samples.append((f"http://{ip}{port}/{brand}/{action}.php", 1))

    # Pattern 4: '@' symbol trick & double-slash redirects
    for _ in range(60):
        brand = rng.choice(brands)
        evil_host = f"{rng.choice(phish_actions)}-{rng.randint(100, 999)}.{rng.choice(phish_tlds)}"
        if rng.random() < 0.5:
            samples.append((f"http://www.{brand}.com@{evil_host}/login/verify", 1))
        else:
            samples.append((f"https://{evil_host}/redirect//https://{brand}.com/account", 1))

    # Pattern 5: Punycode / IDN homograph lookalikes & high-entropy generated domains
    for _ in range(60):
        brand = rng.choice(brands)
        tld = rng.choice(phish_tlds + ["com", "net"])
        if rng.random() < 0.5:
            host = f"xn--{brand[:4]}{rng.randint(10, 99)}-{rng.choice(phish_actions)}.{tld}"
        else:
            rand_slug = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=16))
            host = f"{rand_slug}-{rng.choice(phish_actions)}.{tld}"
        samples.append((f"http://{host}/auth/login?session={rng.randint(100000, 999999)}", 1))

    # Pattern 6: Shorteners + suspicious parameters or brand-lure paths
    for _ in range(40):
        short = rng.choice(shorteners)
        slug = "".join(rng.choices("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", k=7))
        brand = rng.choice(brands)
        action = rng.choice(phish_actions)
        samples.append((f"https://{short}/{slug}?target={brand}-{action}", 1))

    # Pattern 7: Lookalike / typosquatted brand domains (e.g., paypa1, g00gle, arnazon)
    for _ in range(110):
        lookalike = rng.choice(lookalike_brands)
        a1 = rng.choice(phish_actions)
        a2 = rng.choice(phish_actions)
        tld = rng.choice(phish_tlds + ["com", "net", "org", "online"])
        scheme = rng.choice(["http://", "https://"])
        if rng.random() < 0.5:
            host = f"{lookalike}-{a1}.{tld}"
        else:
            host = f"{lookalike}.{tld}"
        samples.append((f"{scheme}{host}/{a2}?ref={rng.randint(1000, 9999)}", 1))

    # Pattern 8: Free/gift/followers/claim/payment/alert/reset lure phishing URLs
    lure_terms = ["free", "gift", "followers", "claim", "payment", "alert", "reset"]
    for _ in range(90):
        l1 = rng.choice(lure_terms)
        l2 = rng.choice(lure_terms)
        while l2 == l1:
            l2 = rng.choice(lure_terms)
        action = rng.choice(["verify", "login", "account", "confirm", "secure"])
        tld = rng.choice(phish_tlds + ["com", "site", "online"])
        scheme = rng.choice(["http://", "https://"])
        host = f"{l1}-{l2}-{action}.{tld}"
        samples.append((f"{scheme}{host}/{rng.choice(lure_terms)}?token={rng.randint(10000, 99999)}", 1))

    # Pattern 9: Kaggle-style compromised host, hex-hash, CMS, embedded domain, and free-hosting phishing
    compromised_hosts = [
        "nobell.it", "shadetreetechnology.com", "dghjdgf.com", "crestonwood.com",
        "rastreamento-entrega.online", "portal-clientes.com.br", "webmail-service.info",
        "office-portal.biz", "verificacao-cadastro.net", "secure-docs.site",
    ]
    free_hosts = [
        "000webhostapp.com", "blogspot.com", "weebly.com", "wixsite.com",
        "firebaseapp.com", "web.app", "duckdns.org", "herokuapp.com",
    ]
    cms_segments = ["wp-content/plugins", "wp-includes/js", "cgi-bin", "V4/validation", "tmp/cache", "includes/auth"]
    kit_files = ["index.php", "login.php", "loading.php", "auth.html", "verify.htm", "signin.php"]
    kaggle_brands = ["PayPal.com", "SkyPe.com", "apple.com", "microsoft.com", "amazon.com", "dhl.com", "adobe.com"]

    for _ in range(130):
        hex_hash = "".join(rng.choices("0123456789abcdef", k=32))
        cms = rng.choice(cms_segments)
        kit = rng.choice(kit_files)
        brand_dom = rng.choice(kaggle_brands)
        scheme = rng.choice(["", "http://", "https://"])
        variant = rng.randint(1, 4)
        if variant == 1:
            host = rng.choice(compromised_hosts)
            samples.append(
                (f"{scheme}{host}/{hex_hash}/login.{brand_dom}/en/{cms}/{kit}?cmd=_profile-ach&err=1", 1)
            )
        elif variant == 2:
            host = rng.choice(compromised_hosts)
            samples.append((f"http://{host}/{cms}/{hex_hash}", 1))
        elif variant == 3:
            free_dom = rng.choice(free_hosts)
            b_stem = brand_dom.split(".")[0].lower()
            act = rng.choice(["secure", "verify", "update", "login"])
            samples.append((f"https://{b_stem}-{act}-{rng.randint(10, 99)}.{free_dom}/{kit}", 1))
        else:
            host = rng.choice(compromised_hosts)
            samples.append(
                (f"http://www.{host}/{brand_dom.lower()}/{cms}/webscr?cmd=_home&dispatch={hex_hash[:20]}", 1)
            )

    # Extra benign documentation & e-commerce URLs with .html / IDs / query strings
    benign_extra = [
        "https://docs.python.org/3/tutorial/datastructures.html",
        "https://flask.palletsprojects.com/en/stable/patterns/sqlite3/",
        "https://www.amazon.in/dp/B09G9FPHY6",
        "https://www.amazon.com/gp/bestsellers/electronics",
        "https://en.wikipedia.org/wiki/Phishing",
        "https://developer.mozilla.org/en-US/docs/Web/HTTP/Overview",
        "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html",
        "https://stackoverflow.com/questions/tagged/python?tab=Votes",
        "https://github.com/pallets/flask/blob/main/src/flask/app.py",
        "https://www.bbc.co.uk/news/technology",
        "https://www.kaggle.com/datasets",
        "https://archive.ics.uci.edu/datasets",
    ]
    for url in benign_extra:
        samples.append((url, 0))

    # Deduplicate while preserving deterministic ordering
    seen: set[str] = set()
    unique_samples: list[tuple[str, int]] = []
    for url, label in samples:
        if url not in seen:
            seen.add(url)
            unique_samples.append((url, label))

    rng.shuffle(unique_samples)
    return unique_samples


def load_external_csv_dataset(csv_path: Path) -> list[tuple[str, int]]:
    """
    Load an external Kaggle or UCI phishing URL CSV file.

    Supports common column names such as 'url'/'URL' and
    'label'/'Label'/'status'/'Result'/'type'.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    samples: list[tuple[str, int]] = []
    phishing_tokens = {"1", "phishing", "bad", "malicious", "spam", "phish", "yes", "true", "defacement"}
    legit_tokens = {"0", "-1", "legitimate", "good", "benign", "safe", "ham", "no", "false"}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV file has no header row.")

        col_lookup = {col.strip().lower(): col for col in reader.fieldnames}
        url_col = next((col_lookup[c] for c in ("url", "urls", "domain", "link") if c in col_lookup), None)
        label_col = next(
            (col_lookup[c] for c in ("label", "status", "result", "type", "class", "target") if c in col_lookup),
            None,
        )
        if not url_col or not label_col:
            raise ValueError(
                "Could not locate URL and label columns in CSV. "
                "Expected columns like 'url' and 'label'/'status'/'Result'."
            )

        for row in reader:
            raw_url = (row.get(url_col) or "").strip()
            raw_label = (row.get(label_col) or "").strip().lower()
            if not raw_url:
                continue
            if raw_label in phishing_tokens:
                label = 1
            elif raw_label in legit_tokens:
                label = 0
            else:
                continue

            try:
                extract_features(raw_url)
            except ValueError:
                continue
            samples.append((raw_url, label))

    if len(samples) < 20:
        raise ValueError("External CSV produced fewer than 20 valid labeled URLs.")
    return samples


def compute_safe_vs_phishing_comparison(
    feature_dicts: list[dict[str, float | int]],
    labels: list[int],
) -> list[dict[str, object]]:
    """Compare average structural characteristics between Safe and Phishing URLs."""
    comparison_specs = [
        ("url_length", "Average URL Length (chars)", False),
        ("num_special_chars", "Average Special Characters", False),
        ("has_ip_address", "IP Address in URL (%)", True),
        ("suspicious_keyword_count", "Average Suspicious Keywords", False),
        ("lookalike_brand_signal", "Lookalike Brand Spelling (%)", True),
        ("hostname_entropy", "Average Hostname Entropy", False),
    ]
    safe_rows = [feat for feat, lbl in zip(feature_dicts, labels) if lbl == 0]
    phish_rows = [feat for feat, lbl in zip(feature_dicts, labels) if lbl == 1]

    summary: list[dict[str, object]] = []
    for key, label, is_percent in comparison_specs:
        safe_avg = sum(float(row[key]) for row in safe_rows) / max(1, len(safe_rows))
        phish_avg = sum(float(row[key]) for row in phish_rows) / max(1, len(phish_rows))
        if is_percent:
            safe_val = round(safe_avg * 100, 1)
            phish_val = round(phish_avg * 100, 1)
            safe_disp = f"{safe_val:.1f}%"
            phish_disp = f"{phish_val:.1f}%"
        else:
            safe_val = round(safe_avg, 2)
            phish_val = round(phish_avg, 2)
            safe_disp = f"{safe_val:.2f}"
            phish_disp = f"{phish_val:.2f}"
        summary.append(
            {
                "metric": label,
                "safe_avg": safe_disp,
                "phishing_avg": phish_disp,
                "safe_num": safe_val,
                "phishing_num": phish_val,
            }
        )
    return summary


def save_dataset_csv(samples: list[tuple[str, int]], path: Path) -> None:
    """Save labeled URL dataset to CSV for transparency and reproducibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["url", "label", *FEATURE_NAMES])
        for url, label in samples:
            _, features = extract_features(url)
            writer.writerow([url, label, *(features[name] for name in FEATURE_NAMES)])


def _discover_external_csv() -> Path | None:
    """Check data/ for common Kaggle or UCI phishing CSV filenames."""
    candidates = (
        DATA_DIR / "kaggle_phishing.csv",
        DATA_DIR / "phishing_site_urls.csv",
        DATA_DIR / "malicious_phish.csv",
        DATA_DIR / "phishing.csv",
    )
    for path in candidates:
        if path.exists():
            return path
    return None


def train_and_save_model(csv_path: Path | None = None) -> dict[str, object]:
    """Train the Random Forest phishing classifier and persist artifacts."""
    resolved_csv = csv_path or _discover_external_csv()
    if resolved_csv is not None:
        samples = load_external_csv_dataset(resolved_csv)
        dataset_source = f"External Kaggle/UCI CSV ({resolved_csv.name})"
    else:
        samples = build_url_dataset(seed=42)
        save_dataset_csv(samples, DATASET_PATH)
        dataset_source = "Built-in Kaggle-Pattern + Curated Dataset (CSV supported via --csv)"

    if len(FEATURE_NAMES) != len(set(FEATURE_NAMES)):
        raise ValueError("Duplicate entries found in FEATURE_NAMES.")

    X: list[list[float]] = []
    y: list[int] = []
    extracted_dicts: list[dict[str, float | int]] = []
    for url, label in samples:
        _, features = extract_features(url)
        vector = feature_vector(features)
        if len(vector) != len(FEATURE_NAMES):
            raise ValueError(
                f"Feature vector length {len(vector)} does not match FEATURE_NAMES ({len(FEATURE_NAMES)})."
            )
        extracted_dicts.append(features)
        X.append(vector)
        y.append(label)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_split=3,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    if int(model.n_features_in_) != len(FEATURE_NAMES):
        raise RuntimeError(
            f"Trained model expected {model.n_features_in_} features, "
            f"but FEATURE_NAMES defines {len(FEATURE_NAMES)}."
        )

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    report_text = classification_report(
        y_test,
        y_pred,
        target_names=["Safe (0)", "Phishing (1)"],
        digits=4,
    )

    importances = sorted(
        (
            {"feature": name, "importance": round(float(score), 4)}
            for name, score in zip(FEATURE_NAMES, model.feature_importances_)
        ),
        key=lambda item: item["importance"],
        reverse=True,
    )

    metrics = {
        "model_type": "RandomForestClassifier (Scikit-learn)",
        "dataset_source": dataset_source,
        "dataset_size": len(samples),
        "legitimate_count": sum(1 for label in y if label == 0),
        "phishing_count": sum(1 for label in y if label == 1),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_text,
        "feature_comparison": compute_safe_vs_phishing_comparison(extracted_dicts, y),
        "top_features": importances[:8],
        "feature_names": FEATURE_NAMES,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PhishShield URL classifier.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to a Kaggle or UCI Phishing URL CSV dataset.",
    )
    args = parser.parse_args()

    results = train_and_save_model(csv_path=args.csv)
    print("PhishShield ML Model Training Complete")
    print(f"Dataset source   : {results['dataset_source']}")
    print(f"Model saved to   : {MODEL_PATH}")
    print(f"Samples          : {results['dataset_size']} "
          f"(Legitimate={results['legitimate_count']}, Phishing={results['phishing_count']})")
    print(f"Accuracy         : {results['accuracy'] * 100:.2f}%")
    print(f"Precision        : {results['precision'] * 100:.2f}%")
    print(f"Recall           : {results['recall'] * 100:.2f}%")
    print(f"F1 Score         : {results['f1_score'] * 100:.2f}%")
    print(f"ROC-AUC          : {results['roc_auc']:.4f}")
    print("\nClassification / Accuracy Report:")
    print(results["classification_report"])
