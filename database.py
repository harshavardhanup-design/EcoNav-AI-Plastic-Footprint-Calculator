"""
database.py - SQLite Storage for Plastic Footprint Assessments.
Manages connection lifecycles cleanly without leaking file handles, supports
CRUD operations, target updates, and CSV/JSON export helpers.
"""

import csv
import io
import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "plastic_footprint.db")


def _resolve_db_path(db_path: Optional[str] = None) -> str:
    """Resolve a writable SQLite path, falling back to /tmp on read-only/serverless hosts."""
    target = db_path or DB_PATH
    if db_path is not None:
        return target
    target_dir = os.path.dirname(os.path.abspath(target)) or "."
    if os.environ.get("VERCEL") or not os.access(target_dir, os.W_OK):
        tmp_db = os.path.join(tempfile.gettempdir(), "plastic_footprint.db")
        if not os.path.exists(tmp_db) and os.path.exists(target):
            try:
                shutil.copy2(target, tmp_db)
            except OSError:
                pass
        return tmp_db
    return target


@contextmanager
def get_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """Open, commit/rollback, and deterministically close an SQLite connection."""
    resolved = _resolve_db_path(db_path)
    conn = sqlite3.connect(resolved, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        with closing(conn):
            yield conn
            conn.commit()
    except Exception:
        conn.rollback()
        raise


def init_db(db_path: Optional[str] = None) -> None:
    """Create the assessments table if it does not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                display_date TEXT NOT NULL,
                weekly_kg REAL NOT NULL,
                monthly_kg REAL NOT NULL,
                annual_kg REAL NOT NULL,
                reduction_target_pct REAL NOT NULL,
                target_annual_kg REAL NOT NULL,
                highest_contributor TEXT NOT NULL,
                breakdown_json TEXT NOT NULL
            );
            """
        )


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    record = dict(row)
    try:
        record["breakdown"] = json.loads(record.get("breakdown_json") or "{}")
    except json.JSONDecodeError:
        record["breakdown"] = {}
    return record


def save_assessment(
    footprint_results: Dict[str, Any],
    reduction_pct: float,
    target_annual_kg: float,
    db_path: Optional[str] = None,
) -> int:
    """Persist a new plastic footprint assessment and return its database row ID."""
    init_db(db_path)
    now = datetime.now()
    timestamp_iso = now.isoformat()
    display_date = now.strftime("%b %d, %Y - %I:%M %p")
    breakdown_json = json.dumps(footprint_results.get("category_breakdown", {}))

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO assessments (
                timestamp, display_date, weekly_kg, monthly_kg, annual_kg,
                reduction_target_pct, target_annual_kg, highest_contributor, breakdown_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp_iso,
                display_date,
                float(footprint_results.get("weekly_kg", 0.0)),
                float(footprint_results.get("monthly_kg", 0.0)),
                float(footprint_results.get("annual_kg", 0.0)),
                float(reduction_pct),
                float(target_annual_kg),
                str(footprint_results.get("highest_contributor", "Unknown")),
                breakdown_json,
            ),
        )
        return int(cursor.lastrowid)


def get_all_assessments(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Fetch all assessments ordered newest-first."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM assessments ORDER BY id DESC").fetchall()
        return [_row_to_dict(row) for row in rows]


def get_latest_assessment(db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetch only the most recent assessment via LIMIT 1."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM assessments ORDER BY id DESC LIMIT 1").fetchone()
        return _row_to_dict(row) if row else None


def update_assessment_target(
    assessment_id: int,
    reduction_pct: float,
    target_annual_kg: float,
    db_path: Optional[str] = None,
) -> bool:
    """Update the reduction target percentage and target mass for an existing record."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE assessments
            SET reduction_target_pct = ?, target_annual_kg = ?
            WHERE id = ?
            """,
            (float(reduction_pct), float(target_annual_kg), int(assessment_id)),
        )
        return cursor.rowcount > 0


def delete_assessment(assessment_id: int, db_path: Optional[str] = None) -> bool:
    """Delete a single assessment record by ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM assessments WHERE id = ?", (int(assessment_id),))
        return cursor.rowcount > 0


def clear_history(db_path: Optional[str] = None) -> bool:
    """Delete all stored assessments."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM assessments")
    return True


def export_assessments_csv(assessments: List[Dict[str, Any]]) -> str:
    """Serialize assessment summaries to CSV string."""
    output = io.StringIO()
    fieldnames = [
        "id",
        "timestamp",
        "display_date",
        "weekly_kg",
        "monthly_kg",
        "annual_kg",
        "reduction_target_pct",
        "target_annual_kg",
        "highest_contributor",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in assessments:
        writer.writerow(row)
    return output.getvalue()


def export_assessments_json(assessments: List[Dict[str, Any]]) -> str:
    """Serialize full assessment records (without duplicate breakdown_json string) to JSON."""
    cleaned = []
    for row in assessments:
        item = {k: v for k, v in row.items() if k != "breakdown_json"}
        cleaned.append(item)
    return json.dumps(cleaned, indent=2)
