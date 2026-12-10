# PhishShield – Advanced Phishing Website Detection System

PhishShield is a college microproject built with **Python**, **Flask**, **Scikit-learn**, **RDAP Domain Metadata**, **SQLite**, and **HTML/CSS** to classify website URLs as **Safe URL** or **Potential Phishing URL** with explainable risk scoring and visual analytics.

> **Important Safety Note:** PhishShield performs strictly static URL string analysis and RDAP domain-registration metadata lookups (`rdap.org`). It **never** fetches, visits, or automatically opens submitted websites, and all results are presented as predictions rather than safety guarantees.

---

## Project Alignment & Specification

- **Analyse:** Studies phishing URL characteristics (length, special characters, IP in URL, domain age, subdomains, HTTPS, lure keywords, brand impersonation, lookalike domains, hex/CMS paths) and compares them visually against safe URLs.
- **Build:** 35-feature string analyzer (`DSA I Strings`) + RDAP domain-age lookup + Scikit-learn Random Forest classifier (`ML`) + accuracy report (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, and `classification_report`).
- **Data:** Supports external **Kaggle or UCI Phishing URL CSV datasets** via `python train_model.py --csv path/to/dataset.csv` (or auto-loads `data/kaggle_phishing.csv`, `data/phishing_site_urls.csv`, or `data/malicious_phish.csv` if placed in `data/`), alongside the built-in Kaggle-pattern + curated dataset (`data/urls_dataset.csv`).
- **Topics:** *DSA I (Strings)*, *Cyber Security*, *Machine Learning*.

---

## Setup & Running Locally

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Machine Learning model
Built-in dataset:
```bash
python train_model.py
```
Or with a Kaggle / UCI CSV dataset:
```bash
python train_model.py --csv path/to/phishing_site_urls.csv
```

### 3. Run the Flask web dashboard
Double-click **`run_dashboard.bat`** inside `Phishing A`, or run:
```bash
python app.py
```
Then open **http://127.0.0.1:5050** in your browser.

### 4. Run automated tests
```bash
python -m unittest discover -s tests -v
```

---

## Project Structure

```text
Phishing A/
├── app.py                     # Flask web app, charts data & REST API
├── feature_extractor.py       # Stage 1: 35 DSA string features & rule engine
├── domain_age.py              # RDAP domain registration age lookup (safe metadata only)
├── train_model.py             # Stage 2: Dataset builder, Kaggle/UCI CSV loader & RF trainer
├── detector.py                # Combined ML + Rule-Based + RDAP detection engine
├── database.py                # SQLite history & dashboard statistics
├── run_dashboard.bat          # One-click Windows launcher
├── requirements.txt           # Python dependencies
├── data/
│   ├── urls_dataset.csv       # Generated labeled dataset (after training)
│   └── history.db             # SQLite scan history (created at runtime)
├── models/
│   ├── phishshield_model.pkl  # Saved Scikit-learn model (after training)
│   └── model_metrics.json     # Model accuracy/F1/ROC-AUC & comparison stats
├── templates/
│   └── index.html             # Flask Jinja2 dashboard with SVG Pie & Bar charts
├── static/
│   └── style.css              # Dashboard styling
└── tests/
    └── test_phishshield.py    # Unit, RDAP, Kaggle-URL & Flask integration tests
```
