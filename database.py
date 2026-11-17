"""
Database Operations — Deepfake Detection Assistant
Uses SQLite for persistent storage of multi-modal analysis history and analytics telemetry.
"""
from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "detections.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id          TEXT PRIMARY KEY,
    type        TEXT NOT NULL CHECK(type IN ('text', 'video', 'image')),
    input_name  TEXT NOT NULL,
    prediction  TEXT,
    score       REAL,
    model_ready INTEGER NOT NULL DEFAULT 0,
    details     TEXT,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_type ON analyses(type);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at);
"""


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db() -> None:
    """Initialize database tables and indexes."""
    with _get_connection() as conn:
        conn.executescript(SCHEMA)


def save_analysis(
    type_: str,
    input_name: str,
    prediction: str | None,
    score: float | None,
    model_ready: bool,
    details: str | None = None,
) -> str:
    """Save an analysis record and return its unique 8-character ID."""
    aid = f"DFA-{uuid.uuid4().hex[:6].upper()}"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO analyses (id, type, input_name, prediction, score, model_ready, details, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                aid,
                type_.lower(),
                input_name,
                prediction,
                score,
                1 if model_ready else 0,
                details,
                now,
            ),
        )
    return aid


def get_all_analyses(limit: int = 200, type_filter: str | None = None) -> list[dict[str, Any]]:
    """Retrieve history records ordered by newest first."""
    with _get_connection() as conn:
        if type_filter and type_filter in ("text", "video", "image"):
            rows = conn.execute(
                "SELECT * FROM analyses WHERE type = ? ORDER BY created_at DESC LIMIT ?",
                (type_filter, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM analyses ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def get_analysis_by_id(aid: str) -> dict[str, Any] | None:
    """Find a specific analysis by its ID."""
    with _get_connection() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (aid,)).fetchone()
    return dict(row) if row else None


def delete_analysis(aid: str) -> bool:
    """Delete an analysis record."""
    with _get_connection() as conn:
        cursor = conn.execute("DELETE FROM analyses WHERE id = ?", (aid,))
    return cursor.rowcount > 0


