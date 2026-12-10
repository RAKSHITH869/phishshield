"""
SQLite Persistence Layer for PhishShield Detection History & Dashboard Metrics.
"""

from __future__ import annotations

from contextlib import contextmanager
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "history.db"


class HistoryStore:
    """Stores and retrieves URL scan history in a local SQLite database."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    hostname TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    ml_probability REAL,
                    rule_score REAL NOT NULL,
                    domain_age_days INTEGER,
                    summary_reason TEXT NOT NULL,
                    checked_at TEXT NOT NULL
                )
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(detections)").fetchall()}
            if "domain_age_days" not in cols:
                conn.execute("ALTER TABLE detections ADD COLUMN domain_age_days INTEGER")
            conn.commit()

    def record_detection(self, result: dict[str, Any]) -> int:
        """Persist a detection result and return the inserted row id."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        domain_age_days = (result.get("domain_age") or {}).get("domain_age_days")
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO detections (
                    url, hostname, prediction, risk_level, risk_score,
                    ml_probability, rule_score, domain_age_days, summary_reason, checked_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result["normalized_url"],
                    result["hostname"],
                    result["prediction"],
                    result["risk_level"],
                    result["risk_score"],
                    result["ml_probability"],
                    result["rule_score"],
                    domain_age_days,
                    result["summary_reason"],
                    timestamp,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def get_recent(self, limit: int = 25, filter_risk: str | None = None) -> list[dict[str, Any]]:
        """Fetch recent detection records, optionally filtered by risk category."""
        query = "SELECT * FROM detections"
        params: list[Any] = []
        if filter_risk == "low":
            query += " WHERE risk_level = 'Low Risk'"
        elif filter_risk == "medium":
            query += " WHERE risk_level = 'Medium Risk'"
        elif filter_risk == "high_critical":
            query += " WHERE risk_level IN ('High Risk', 'Critical Risk')"
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_stats(self) -> dict[str, int]:
        """Return aggregate dashboard counts across all four risk levels."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_scans,
                    SUM(CASE WHEN risk_level = 'Low Risk' THEN 1 ELSE 0 END) AS low_risk_count,
                    SUM(CASE WHEN risk_level = 'Medium Risk' THEN 1 ELSE 0 END) AS medium_risk_count,
                    SUM(CASE WHEN risk_level = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_count,
                    SUM(CASE WHEN risk_level = 'Critical Risk' THEN 1 ELSE 0 END) AS critical_risk_count,
                    SUM(CASE WHEN prediction IN ('Potential Phishing URL', 'Potential Phishing Website') THEN 1 ELSE 0 END) AS phishing_count,
                    SUM(CASE WHEN prediction IN ('Safe URL', 'Legitimate Website') THEN 1 ELSE 0 END) AS legitimate_count
                FROM detections
                """
            ).fetchone()
        return {
            "total_scans": int(row["total_scans"] or 0),
            "low_risk_count": int(row["low_risk_count"] or 0),
            "medium_risk_count": int(row["medium_risk_count"] or 0),
            "high_risk_count": int(row["high_risk_count"] or 0),
            "critical_risk_count": int(row["critical_risk_count"] or 0),
            "phishing_count": int(row["phishing_count"] or 0),
            "legitimate_count": int(row["legitimate_count"] or 0),
        }

    def clear_history(self) -> None:
        """Delete all saved detection records."""
        with self._connect() as conn:
            conn.execute("DELETE FROM detections")
            conn.commit()
